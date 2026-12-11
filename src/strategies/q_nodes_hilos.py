"""
QNodesHilos: misma estrategia que QNodesParalelo (caché de resultados en el padre y reparto
de las claves nuevas de cada ciclo), pero con HILOS (`threading`) en vez de procesos.

Ventajas esperadas: no hay arranque de procesos ni copia/serialización de los n-cubos (todos los
hilos comparten memoria). Límite esperado: el GIL. Solo habrá aceleración si NumPy libera el
GIL durante `np.mean` sobre los n-cubos; si el tiempo es sobre todo código Python, los hilos no
escalan. Esto se decide midiendo, no se asume.

Seguridad entre hilos
---------------------
- Cada hilo trabaja con su PROPIA copia superficial del System (comparte los n-cubos, pero
  tiene su propio `System.memo`), porque `bipartir` lee y escribe ese diccionario.
- La caché `NCube.memo` sí es compartida: solo recibe inserciones del mismo valor
  (determinista), así que dos hilos que coincidan solo repiten un cálculo.
- La reducción final sigue ocurriendo en el hilo principal, en orden k: el resultado es idéntico.
"""
import copy
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from src.funcs.iit import emd_efecto
from src.models.base.application import aplicacion
from src.strategies import _qnodes_worker as w
from src.strategies.q_nodes_paralelo import QNodesParalelo

_local = threading.local()


def _subsistema_del_hilo():
    sub = getattr(_local, "sub", None)
    base = w._SUB
    if sub is None or getattr(_local, "origen", None) is not base:  # nueva ejecución -> nueva copia
        sub = copy.copy(base)
        sub.memo = {}
        _local.sub, _local.origen = sub, base
    return sub


def evaluar_lote_hilo(lote):
    """Igual que `_qnodes_worker.evaluar_lote`, pero con el System propio del hilo."""
    sub = _subsistema_del_hilo()
    salida = []
    for tag, (actual, efecto) in lote:
        particion = sub.bipartir(
            np.array(efecto, dtype=np.int8), np.array(actual, dtype=np.int8)
        )
        vector = particion.distribucion_marginal()
        sub.memo.clear()
        emd = emd_efecto(vector, w._DISTS)
        salida.append((tag, (actual, efecto), emd if tag == "u" else (emd, vector)))
    return salida


class QNodesHilos(QNodesParalelo):
    def __init__(self, tpm, n_procesos: int | None = None, umbral: int = 2):
        """n_procesos = número de hilos trabajadores (se mantiene el nombre por compatibilidad)."""
        super().__init__(tpm, n_procesos=n_procesos, umbral=umbral, arranque_en_segundo_plano=False)
        self._fn_lote = evaluar_lote_hilo

    def algorithm(self, vertices):
        w.inicializar(
            self.sia_subsistema,
            self.sia_dists_marginales,
            aplicacion.notacion_indexado,
            aplicacion.indexado_llegada,
        )
        with ThreadPoolExecutor(max_workers=self.n_procesos) as ejecutor:
            self._pool = ejecutor  # _pool_disponible() lo devuelve tal cual; no hay arranque que esperar
            try:
                return self._algorithm_paralelo(vertices)
            finally:
                self._pool = None
