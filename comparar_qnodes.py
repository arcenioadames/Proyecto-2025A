"""
Compara QNodes secuencial vs. QNodesParalelo y verifica que el resultado sea idéntico.

Cada medición (una repetición de una configuración) se ejecuta en un PROCESO NUEVO con
tiempo límite, así que no se acumula estado entre corridas y nada puede quedarse colgado.

Uso (desde la raíz del repositorio, con _qnodes_worker.py y q_nodes_paralelo.py en src/strategies/):

    python comparar_qnodes.py <N> [pagina] [estado] [procesos] [repeticiones]

Ejemplos:
    python comparar_qnodes.py 10
    python comparar_qnodes.py 15 A 111111111111111 1,2,4,8 3

Variables opcionales:
    QN_TIMEOUT=<segundos>      tiempo límite por corrida (por defecto max(60, 5 x secuencial)).
    QN_BACKEND=hilos           usa hilos (threading) en vez de procesos (multiprocessing).
    QN_BACKEND=todos           mide procesos (v3), procesos bloqueante (v2) e hilos en la misma sesión.
                               Diseño por rondas: cada ronda mide el secuencial y luego cada variante,
                               y la aceleración usa el secuencial de la misma ronda (cancela la deriva).
    QN_ARRANQUE=bloqueante     espera a que los procesos arranquen antes de calcular (versión v2),
                               para comparar con el arranque en segundo plano (v3, por defecto).

Métricas de la Unidad 3 del curso:
    aceleración = t_secuencial / t_paralelo        eficiencia = aceleración / P
    f_p efectiva (despejada de Amdahl): S = 1 / ((1 - f_p) + f_p / P)
"""
import csv
import hashlib
import json
import os
import statistics
import subprocess
import sys
import time


def cargar_tpm(manager):
    """Carga la TPM; para no releer un CSV grande en cada corrida, guarda una copia .npy exacta
    (mismos valores float64 que `np.genfromtxt`) junto al CSV y la reutiliza."""
    import numpy as np

    csv_ruta = manager.tpm_filename
    npy = csv_ruta.with_suffix(".npy")
    if npy.exists() and npy.stat().st_mtime >= csv_ruta.stat().st_mtime:
        return np.load(npy)
    datos = manager.cargar_red()
    np.save(npy, datos)
    return datos


# --------------------------------------------------------------------------- #
#  Modo hijo: una sola ejecución                                               #
# --------------------------------------------------------------------------- #
def ejecutar_una(modo, N, pagina, estado):
    sys.path.insert(0, os.getcwd())
    from src.models.base.application import aplicacion

    aplicacion.profiler_habilitado = False  # antes de importar q_nodes
    from src.models.enums.notation import Notation

    aplicacion.set_pagina_red_muestra(pagina)
    aplicacion.indexado_llegada = Notation.LIL_ENDIAN  # ajuste de notación (ver informe final, sección 8)
    aplicacion.set_notacion(Notation.LIL_ENDIAN)

    from src.controllers.manager import Manager
    from src.strategies.q_nodes import QNodes

    unos = "1" * N
    tpm = cargar_tpm(Manager(estado))
    if modo == "seq":
        q = QNodes(tpm)
    else:
        from src.strategies.q_nodes_paralelo import QNodesParalelo

        bloqueante = os.environ.get("QN_ARRANQUE", "") == "bloqueante"  # v2: esperar al pool
        if os.environ.get("QN_BACKEND", "") == "hilos":
            from src.strategies.q_nodes_hilos import QNodesHilos

            q = QNodesHilos(tpm, n_procesos=int(modo))
        else:
            q = QNodesParalelo(tpm, n_procesos=int(modo), arranque_en_segundo_plano=not bloqueante)

    t0 = time.perf_counter()
    sol = q.aplicar_estrategia(estado, unos, unos, unos)
    t = time.perf_counter() - t0

    # Firma exacta (bit a bit) de todas las biparticiones candidatas y sus distribuciones.
    h = hashlib.sha256()
    for clave, (emd, dist) in q.memoria_grupo_candidato.items():
        h.update(repr(clave).encode())
        h.update(repr(float(emd)).encode())
        h.update(dist.tobytes() if dist is not None else b"-")
    out = {
        "t": t,
        "arranque": getattr(q, "t_arranque", 0.0),
        "perdida": float(sol.perdida),
        "particion": sol.particion,
        "firma": h.hexdigest(),
        "stats": getattr(q, "stats", {}),
    }
    print("RESULTADO:" + json.dumps(out), flush=True)


# --------------------------------------------------------------------------- #
#  Modo padre: orquesta las corridas                                           #
# --------------------------------------------------------------------------- #
def correr_aislado(modo, N, pagina, estado, limite, env_extra=None):
    """Lanza una corrida en un proceso nuevo; si excede `limite` s mata TODO su árbol de procesos.
    Devuelve el resultado (dict) o None; en caso de fallo imprime la causa."""
    cmd = [sys.executable, os.path.abspath(__file__), "--una", str(modo), str(N), pagina, estado]
    kw = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt" else {"start_new_session": True}
    env = {**os.environ, **(env_extra or {})}
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                         errors="replace", env=env, **kw)
    try:
        salida, _ = p.communicate(timeout=limite)
    except subprocess.TimeoutExpired:
        if os.name == "nt":
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(p.pid)], capture_output=True)
        else:
            import signal

            os.killpg(p.pid, signal.SIGKILL)
        p.communicate()
        print(f"  [modo {modo}] excedió el tiempo límite de {limite:.0f} s y se canceló.")
        return None
    for linea in salida.splitlines():
        if linea.startswith("RESULTADO:"):
            return json.loads(linea[len("RESULTADO:"):])
    cola = "\n    ".join(salida.strip().splitlines()[-12:])
    print(f"  [modo {modo}] terminó sin resultado (código {p.returncode}). Últimas líneas:\n    {cola}")
    print(f"  Python usado: {sys.executable}")
    return None


def info_maquina():
    txt = f"CPU lógicas={os.cpu_count()}"
    try:
        import psutil

        m = psutil.virtual_memory()
        txt += f"  RAM total={m.total / 2**30:.1f} GiB  disponible={m.available / 2**30:.1f} GiB"
    except ImportError:
        txt += "  (instala psutil para ver también la RAM)"
    return txt


def main():
    N = int(sys.argv[1])
    pagina = sys.argv[2] if len(sys.argv) > 2 else "A"
    estado = sys.argv[3] if len(sys.argv) > 3 else "1" + "0" * (N - 1)
    procesos = [int(p) for p in (sys.argv[4] if len(sys.argv) > 4 else "1,2,4,8").split(",")]
    reps = int(sys.argv[5]) if len(sys.argv) > 5 else 3
    print(f"\nN={N} página={pagina} estado={estado} rondas={reps}  {info_maquina()}")

    backend_env = os.environ.get("QN_BACKEND", "") or "procesos"
    arranque_env = os.environ.get("QN_ARRANQUE", "") or "segundo_plano"
    if backend_env == "todos":  # compara las tres variantes en la MISMA sesión
        configs = [("procesos", "segundo_plano"), ("procesos", "bloqueante"), ("hilos", "n/a")]
    elif backend_env == "hilos":
        configs = [("hilos", "n/a")]
    else:
        configs = [("procesos", arranque_env)]
    orden_base = [(cfg, P) for cfg in configs for P in procesos]

    # Diseño por RONDAS: en cada ronda se mide primero el secuencial y después una vez cada
    # variante (en orden rotado). La aceleración de cada corrida se calcula contra el secuencial
    # de SU PROPIA ronda, así que si la máquina se calienta o cambia de carga entre rondas,
    # el efecto se cancela en la razón.
    limite0 = float(os.environ.get("QN_TIMEOUT", 0)) or 120.0
    limite = limite0
    rondas, ref = [], None
    for r in range(reps):
        sq = correr_aislado("seq", N, pagina, estado, limite0)
        if sq is None:
            print(f"  ronda {r + 1}/{reps}: el secuencial no produjo resultado; se omite la ronda.")
            continue
        if ref is None:
            ref = sq
            if not os.environ.get("QN_TIMEOUT"):
                limite = max(60.0, 5 * sq["t"])
        ronda = {"seq": sq}
        k = r % len(orden_base)
        for cfg, P in orden_base[k:] + orden_base[:k]:  # orden rotado entre rondas
            env_extra = {"QN_BACKEND": "hilos" if cfg[0] == "hilos" else "",
                         "QN_ARRANQUE": "bloqueante" if cfg[1] == "bloqueante" else ""}
            ronda[(cfg, P)] = correr_aislado(P, N, pagina, estado, limite, env_extra)
        rondas.append(ronda)
        print(f"  ronda {r + 1}/{reps} lista (secuencial de esta ronda: {sq['t']:.2f} s)", flush=True)
    if not rondas:
        print("Ninguna ronda produjo resultado secuencial; ver los motivos arriba.")
        return

    seqs = [ro["seq"]["t"] for ro in rondas]
    t_seq = statistics.median(seqs)
    variacion = (max(seqs) - min(seqs)) / t_seq * 100
    print(f"\nsecuencial: mediana {t_seq:.3f} s, rango {min(seqs):.3f} a {max(seqs):.3f} s "
          f"(variación {variacion:.0f} %)  pérdida={ref['perdida']}  límite por corrida={limite:.0f} s")
    if variacion > 10:
        print("  AVISO: el secuencial varió más de 10 % entre rondas. Las aceleraciones usan el secuencial de "
              "la MISMA ronda, así que la comparación sigue siendo válida; los tiempos absolutos, no tanto.")

    filas = []
    for cfg in configs:
        backend, arranque = cfg
        print(f"\nbackend: {backend}   arranque de procesos: {arranque}")
        print(f"{'P':>3} {'t_mediana':>10} {'t_min':>8} {'pool_listo':>10} {'acel':>6} {'efic':>6} "
              f"{'f_p_efec':>9} {'ciclos_desp':>12} {'tareas':>10} {'resultado':>10}")
        for P in procesos:
            pares = [(ro["seq"]["t"], ro.get((cfg, P))) for ro in rondas]
            fallidas = sum(x is None for _, x in pares)
            ok_pares = [(ts, x) for ts, x in pares if x]
            if not ok_pares:
                print(f"{P:>3}  todas las corridas excedieron {limite:.0f} s o fallaron")
                continue
            tiempos = [x["t"] for _, x in ok_pares]
            t = statistics.median(tiempos)
            S = statistics.median(ts / x["t"] for ts, x in ok_pares)  # mediana de razones por ronda
            arr = statistics.median(x["arranque"] for _, x in ok_pares)
            ok = all(x["firma"] == ref["firma"] and x["perdida"] == ref["perdida"]
                     and x["particion"] == ref["particion"] for _, x in ok_pares)
            fp = (1 - 1 / S) / (1 - 1 / P) if (P > 1 and S > 1) else float("nan")
            st = ok_pares[0][1]["stats"]
            if st.get("error_pool"):
                print(f"  AVISO: el pool falló y el padre calculó solo: {st['error_pool']}")
            tareas = f"{st.get('claves_nuevas', 0)}/{st.get('evaluaciones', 0)}"
            ciclos_d = f"{st.get('ciclos_despachados', 0)}/{st.get('ciclos', 0)}"
            marca = "IDENTICO" if ok else "DIFERENTE"
            if fallidas:
                marca += f" ({fallidas} fallida/s)"
            arr_txt = f"{arr:.3f}" if arr else "n/a"
            print(f"{P:>3} {t:>10.3f} {min(tiempos):>8.3f} {arr_txt:>10} {S:>6.2f} {S / P:>6.2f} "
                  f"{fp:>9.2f} {ciclos_d:>12} {tareas:>10} {marca:>10}")
            filas.append([N, estado, P, reps, backend, arranque, t_seq, t, min(tiempos), arr, S, S / P,
                          fp, ok, fallidas, round(variacion, 1)])

    with open("resultados_qnodes.csv", "a", newline="", encoding="utf-8") as f:
        wtr = csv.writer(f)
        if f.tell() == 0:
            wtr.writerow(["N", "estado", "P", "rondas", "backend", "arranque", "t_seq_mediana", "t_par_mediana",
                          "t_par_min", "t_pool_listo", "aceleracion", "eficiencia", "f_p_efectiva",
                          "identico", "corridas_fallidas", "variacion_seq_pct"])
        wtr.writerows(filas)
    print("\nResultados añadidos a resultados_qnodes.csv")
    print("acel        = mediana, entre rondas, de t_secuencial(de la misma ronda) / t_paralelo")
    print("pool_listo  = segundos desde el inicio hasta que los procesos estuvieron listos")
    print("ciclos_desp = ciclos repartidos a los trabajadores / ciclos totales")
    print("tareas      = claves nuevas calculadas / evaluaciones totales pedidas por el algoritmo")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--una":
        ejecutar_una(sys.argv[2], int(sys.argv[3]), sys.argv[4], sys.argv[5])
    else:
        main()
