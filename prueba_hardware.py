"""
Prueba de escalabilidad del HARDWARE, independiente de QNodes.

Cada trabajador hace exactamente el mismo trabajo, sin comunicarse con los demás. Si el equipo
escalara perfecto, P trabajadores tardarían lo mismo que 1. Lo que se mide es cuánto se aleja
de eso, y eso es el techo que ningún algoritmo puede superar en esta máquina.

Dos tipos de trabajo y dos mecanismos:
    numpy    : marginalizar un n-cubo (lo que hace QNodes), libera el GIL en gran parte
    python   : bucle de Python puro, NO libera el GIL (contraste para ver el efecto del GIL)
    hilos / procesos (multiprocessing, spawn)

Uso:   python prueba_hardware.py            (tarda 1-2 minutos)
Salida: 'escala' = P x t(1) / t(P).  Ideal = P.  Eficiencia = escala / P.
"""
import multiprocessing as mp
import os
import statistics
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np


def trabajo_numpy(args):
    semilla, k = args
    a = np.random.default_rng(semilla).random((2,) * 15)  # n-cubo de 15 dimensiones (256 KiB)
    s = 0.0
    for _ in range(k):
        s += float(np.mean(a, axis=(1, 3, 5, 7, 9)).sum())
    return s


def trabajo_python(args):
    semilla, k = args
    s = 0
    for i in range(k):
        s += (i * 7 + semilla) % 13
    return s


def calentar(_):
    return 0


def calibrar(fn, objetivo=0.4):
    """Busca k tal que una ejecución dure ~objetivo segundos."""
    k = 50
    while True:
        t = time.perf_counter()
        fn((0, k))
        d = time.perf_counter() - t
        if d >= objetivo / 4:
            return max(1, int(k * objetivo / d))
        k *= 2


def medir(ejecutar, fn, k, P, reps=3):
    tiempos = []
    for _ in range(reps):
        t = time.perf_counter()
        ejecutar(fn, [(i, k) for i in range(P)])
        tiempos.append(time.perf_counter() - t)
    return statistics.median(tiempos)


def main():
    cpu = os.cpu_count()
    print(f"CPU lógicas: {cpu}")
    try:
        import psutil

        print(f"Núcleos físicos: {psutil.cpu_count(logical=False)}  "
              f"RAM disponible: {psutil.virtual_memory().available / 2**30:.1f} GiB")
    except ImportError:
        pass
    Ps = [p for p in (1, 2, 4, 8) if p <= max(cpu, 1) * 2]
    ctx = mp.get_context("spawn")

    for nombre, fn in (("numpy (marginalizar n-cubo)", trabajo_numpy), ("python puro", trabajo_python)):
        k = calibrar(fn)
        print(f"\n=== Trabajo: {nombre}  (k={k}) ===")
        print(f"{'P':>3} | {'hilos t(s)':>10} {'escala':>7} {'efic':>6} | {'procesos t(s)':>13} {'escala':>7} {'efic':>6}")
        base_h = base_p = None
        for P in Ps:
            def con_hilos(f, tareas):
                with ThreadPoolExecutor(P) as ex:
                    list(ex.map(f, tareas))

            th = medir(con_hilos, fn, k, P)
            with ctx.Pool(P) as pool:
                pool.map(calentar, range(P), chunksize=1)  # el arranque no se cuenta

                def con_procesos(f, tareas):
                    pool.map(f, tareas, chunksize=1)

                tp = medir(con_procesos, fn, k, P)
            base_h = base_h or th
            base_p = base_p or tp
            sh, sp = P * base_h / th, P * base_p / tp
            print(f"{P:>3} | {th:>10.3f} {sh:>7.2f} {sh / P:>6.2f} | {tp:>13.3f} {sp:>7.2f} {sp / P:>6.2f}")
    print("\nescala = trabajo hecho por segundo respecto a 1 trabajador (ideal = P).")


if __name__ == "__main__":
    main()
