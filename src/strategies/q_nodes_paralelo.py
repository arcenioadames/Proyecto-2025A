"""
QNodesParalelo (v3): paralelización del bucle de iteraciones (k) de QNodes.

Qué cambia respecto al secuencial
---------------------------------
En el secuencial, `System.memo` hace que ~70 % de las evaluaciones (N=15) sean aciertos de
caché: solo ~1 200 de ~4 500 claves son distintas y cada una cuesta ~3 ms. Si cada proceso
tuviera su propia caché, repetiría ese trabajo (v1: hasta 50 % de trabajo extra con 8 procesos).

Por eso aquí:
  1. El padre calcula la clave de cada evaluación (barato) y guarda los resultados en dos
     diccionarios pequeños (claves -> EMD).
  2. En cada ciclo solo se envían a los procesos las claves NUEVAS y sin repetir.
  3. La reducción (mejor delta, empates, salida anticipada por emd_delta == 0) se reaplica
     en el mismo orden k que el secuencial, así que el resultado es idéntico.
  4. (v3) El pool se crea en un hilo en segundo plano. Mientras los procesos arrancan (en
     Windows ~0,4 s por proceso), el padre ya calcula los primeros ciclos por su cuenta; cuando
     el pool está listo, empieza a repartir. Si el pool falla, el padre sigue solo (más lento,
     mismo resultado).
"""
import multiprocessing as mp
import os
import pickle
import threading
import time

from src.constants.base import INFTY_POS, INT_ZERO, LAST_IDX
from src.models.base.application import aplicacion
from src.strategies import _qnodes_worker as w
from src.strategies.q_nodes import QNodes


class QNodesParalelo(QNodes):
    def __init__(
        self,
        tpm,
        n_procesos: int | None = None,
        umbral: int = 2,
        arranque_en_segundo_plano: bool = True,
    ):
        """
        n_procesos: procesos trabajadores (por defecto, os.cpu_count()).
        umbral:     si en un ciclo hay menos de `umbral` claves nuevas, las calcula el padre
                    (enviar tan poco trabajo cuesta más de lo que ahorra).
        arranque_en_segundo_plano: True (v3) crea el pool en un hilo mientras el padre calcula;
                    False (v2) espera a que todos los procesos estén listos antes de empezar.
        """
        super().__init__(tpm)
        self.n_procesos = n_procesos or os.cpu_count() or 1
        self.umbral = umbral
        self.segundo_plano = arranque_en_segundo_plano
        self.t_arranque = 0.0  # segundos, desde el inicio del algoritmo, hasta que el pool estuvo listo
        self.stats = {"ciclos": 0, "ciclos_despachados": 0, "claves_nuevas": 0, "evaluaciones": 0}
        self._listo = threading.Event()
        self._cancelar = threading.Event()
        self._pool_listo = None
        self._hilo = None
        self._t0 = 0.0
        self._pool = None
        self._cache_union: dict = {}  # clave -> emd de la unión delta U omegas
        self._cache_delta: dict = {}  # clave -> (emd, vector marginal) del delta solo

    # ------------------------------------------------------------------ #
    def _evaluar_ciclo(self, deltas, omegas):
        """Devuelve [(emd_union, emd_delta, vector_delta)] en el orden de `deltas`."""
        claves_d, claves_u, pendientes, vistos = [], [], [], set()
        for delta in deltas:
            kd = w.claves_de([delta])
            ku = w.claves_de([delta, *omegas])
            claves_d.append(kd)
            claves_u.append(ku)
            if kd not in self._cache_delta and ("d", kd) not in vistos:
                vistos.add(("d", kd))
                pendientes.append(("d", kd))
            if ku not in self._cache_union and ("u", ku) not in vistos:
                vistos.add(("u", ku))
                pendientes.append(("u", ku))

        self.stats["ciclos"] += 1
        self.stats["evaluaciones"] += len(deltas)
        self.stats["claves_nuevas"] += len(pendientes)

        if pendientes:
            if self._pool_disponible() is None or len(pendientes) < self.umbral:
                salidas = [w.evaluar_lote(pendientes)]
            else:
                self.stats["ciclos_despachados"] += 1
                tam = lambda t: len(t[1][0]) + len(t[1][1])  # proxy del costo: nº de vértices
                n = min(self.n_procesos, len(pendientes))
                lotes, cargas = [[] for _ in range(n)], [0] * n
                for tarea in sorted(pendientes, key=tam, reverse=True):  # reparto voraz (LPT)
                    i = cargas.index(min(cargas))
                    lotes[i].append(tarea)
                    cargas[i] += tam(tarea)
                salidas = self._pool.map(w.evaluar_lote, lotes, chunksize=1)
            for lote in salidas:
                for tag, clave, res in lote:
                    (self._cache_union if tag == "u" else self._cache_delta)[clave] = res

        return [
            (self._cache_union[ku], *self._cache_delta[kd])
            for kd, ku in zip(claves_d, claves_u)
        ]

    # ------------------------------------------------------------------ #
    def _pool_disponible(self):
        """Devuelve el pool si ya está listo (publicado por el hilo de arranque); si no, None."""
        if self._pool is None and self._listo.is_set():
            self._pool = self._pool_listo
        return self._pool

    def _crear_pool(self, payload):
        """Crea el pool y espera a que todos los procesos estén vivos. Se ejecuta en un hilo."""
        pool = None
        try:
            ctx = mp.get_context("spawn")  # igual en Windows, Linux y macOS
            pool = ctx.Pool(self.n_procesos, initializer=w.inicializar_bytes, initargs=(payload,))
            self._pool_listo = pool  # para que el cierre lo encuentre aunque se cancele
            if not self._cancelar.is_set():
                pool.map(w.calentar, range(self.n_procesos), chunksize=1)
                self.t_arranque = self.stats["pool_listo_en"] = time.perf_counter() - self._t0
        except BaseException as e:  # si falla, el padre sigue solo
            self.stats["error_pool"] = repr(e)
            self._cancelar.set()
        finally:
            self._listo.set()

    def algorithm(self, vertices):
        args_init = (
            self.sia_subsistema,
            self.sia_dists_marginales,
            aplicacion.notacion_indexado,
            aplicacion.indexado_llegada,
        )
        # Se serializa AHORA, antes de que el padre empiece a modificar las cachés.
        payload = pickle.dumps(args_init, protocol=pickle.HIGHEST_PROTOCOL)
        w.inicializar(*args_init)  # el padre también evalúa ciclos

        self._t0 = time.perf_counter()
        self._hilo = threading.Thread(target=self._crear_pool, args=(payload,), daemon=True)
        self._hilo.start()
        try:
            if not self.segundo_plano:
                self._hilo.join()  # v2: esperar a que el pool esté listo
            return self._algorithm_paralelo(vertices)
        finally:
            self._cancelar.set()
            self._hilo.join()  # si el pool aún se estaba creando, esperar a que termine para cerrarlo
            if self._pool_listo is not None:
                self._pool_listo.terminate()
                self._pool_listo.join()
            self._pool = None

    def _algorithm_paralelo(self, vertices):
        """Copia fiel de QNodes.algorithm; solo cambia cómo se obtienen los resultados del bucle k."""
        indice_emd = INT_ZERO

        for i in range(len(vertices) - 1):
            omegas_ciclo = [vertices[0]]
            deltas_ciclo = vertices[1:]

            emd_particion_candidata = INFTY_POS
            dist_particion_candidata = None

            for j in range(len(deltas_ciclo) - 1):
                emd_local = 1e5
                indice_mip: int

                resultados = self._evaluar_ciclo(deltas_ciclo, omegas_ciclo)  # <- paralelo

                for k in range(len(deltas_ciclo)):  # <- reducción en orden k, como el original
                    emd_union, emd_delta, dist_marginal_delta = resultados[k]

                    emd_iteracion = emd_union - emd_delta

                    if emd_iteracion < emd_local:
                        if emd_delta == INT_ZERO:
                            clave = (
                                tuple(deltas_ciclo[k])
                                if isinstance(deltas_ciclo[k], list)
                                else (deltas_ciclo[k],)
                            )
                            self.memoria_grupo_candidato[clave] = (
                                emd_delta,
                                dist_marginal_delta,
                            )
                            return clave

                        emd_local = emd_iteracion
                        indice_mip = k
                        emd_particion_candidata = emd_delta
                        dist_particion_candidata = dist_marginal_delta

                omegas_ciclo.append(deltas_ciclo[indice_mip])
                deltas_ciclo.pop(indice_mip)

            self.memoria_grupo_candidato[
                tuple(
                    deltas_ciclo[LAST_IDX]
                    if isinstance(deltas_ciclo[LAST_IDX], list)
                    else deltas_ciclo
                )
            ] = emd_particion_candidata, dist_particion_candidata

            par_candidato = (
                [omegas_ciclo[LAST_IDX]]
                if isinstance(omegas_ciclo[LAST_IDX], tuple)
                else omegas_ciclo[LAST_IDX]
            ) + (
                deltas_ciclo[LAST_IDX]
                if isinstance(deltas_ciclo[LAST_IDX], list)
                else deltas_ciclo
            )

            omegas_ciclo.pop()
            omegas_ciclo.append(par_candidato)

            vertices = omegas_ciclo

        return min(
            self.memoria_grupo_candidato,
            key=lambda k: self.memoria_grupo_candidato[k][indice_emd],
        )
