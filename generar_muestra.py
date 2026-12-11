"""
Genera una TPM SINTÉTICA (estado-nodo) de N nodos con el mismo formato que las muestras del
repositorio (2^N filas x N columnas, valores = probabilidades), para medir tiempos con
sistemas más grandes que los 15 nodos que trae el repositorio.

IMPORTANTE: los datos son aleatorios. La partición y la pérdida que salgan NO tienen
significado científico; sirven solo para medir tiempos y comprobar que secuencial y paralelo
dan exactamente lo mismo.

Uso (desde la raíz del repositorio):
    python generar_muestra.py <N> [pagina] [semilla]
Crea src/.samples/N<N><pagina>.csv  (pagina por defecto: S, para no confundirla con las reales).
"""
import os
import sys

import numpy as np

N = int(sys.argv[1])
pagina = sys.argv[2] if len(sys.argv) > 2 else "S"
semilla = int(sys.argv[3]) if len(sys.argv) > 3 else 12345
rng = np.random.default_rng(semilla)

filas = 2**N
destino = os.path.join("src", ".samples", f"N{N}{pagina}.csv")
print(f"Generando {destino}  ({filas} filas x {N} columnas) ...")
with open(destino, "w", encoding="utf-8") as f:
    por_bloque = 2**14  # se escribe por bloques para no gastar memoria
    for ini in range(0, filas, por_bloque):
        n = min(por_bloque, filas - ini)
        no_nulo = rng.random((n, N)) < 0.75           # el 25 % de los valores son 0, como en N15A
        m = rng.integers(10, 61, size=(n, N))         # los valores reales son del tipo 1/m
        bloque = np.where(no_nulo, 1.0 / m, 0.0)
        np.savetxt(f, bloque, delimiter=",", fmt="%.8g")
print("Listo.", round(os.path.getsize(destino) / 2**20, 1), "MiB")
