"""
Medición de la línea base secuencial de QNodes (Proyecto-2025A).

Uso (desde la raíz del repositorio clonado):
    python medir_base_qnodes.py <N> [pagina] [estado_inicial]
Ejemplo:
    python medir_base_qnodes.py 15 A 111111111111111

- Desactiva el profiler para medir tiempo limpio.
- Asigna los Enum de notación que el repositorio compara mal (ver informe final, sección 8),
  sin modificar el repositorio.
- Cuenta llamadas y tiempo de funcion_submodular, System.bipartir,
  System.distribucion_marginal y emd_efecto.
"""
import collections
import os
import sys
import time

sys.path.insert(0, os.getcwd())

from src.models.base.application import aplicacion

aplicacion.profiler_habilitado = False  # debe ir antes de importar q_nodes
from src.models.enums.notation import Notation

aplicacion.set_pagina_red_muestra(sys.argv[2] if len(sys.argv) > 2 else "A")
aplicacion.indexado_llegada = Notation.LIL_ENDIAN
aplicacion.set_notacion(Notation.LIL_ENDIAN)

import src.strategies.q_nodes as qn
from src.controllers.manager import Manager
from src.models.core.system import System

N = int(sys.argv[1])
estado = sys.argv[3] if len(sys.argv) > 3 else "1" + "0" * (N - 1)
unos = "1" * N

cnt, tim = collections.Counter(), collections.Counter()


def medir(f, clave):
    def g(*a, **k):
        t = time.perf_counter()
        r = f(*a, **k)
        tim[clave] += time.perf_counter() - t
        cnt[clave] += 1
        return r

    return g


qn.QNodes.funcion_submodular = medir(qn.QNodes.funcion_submodular, "funcion_submodular")
System.bipartir = medir(System.bipartir, "bipartir")
System.distribucion_marginal = medir(System.distribucion_marginal, "dist_marginal")
qn.emd_efecto = medir(qn.emd_efecto, "emd_efecto")

tpm = Manager(estado).cargar_red()
q = qn.QNodes(tpm)

t0 = time.perf_counter()
sol = q.aplicar_estrategia(estado, unos, unos, unos)
total = time.perf_counter() - t0

print(f"\nN={N} pagina={aplicacion.pagina_red_muestra} estado={estado}")
print(f"tiempo total = {total:.4f} s   perdida = {sol.perdida}")
print(f"particion = {sol.particion!r}")
for k in ("funcion_submodular", "bipartir", "dist_marginal", "emd_efecto"):
    print(
        f"  {k:20s} llamadas={cnt[k]:8d}  tiempo={tim[k]:9.4f} s "
        f"({100 * tim[k] / total:5.1f} %)  {1e6 * tim[k] / max(cnt[k], 1):9.1f} us/llamada"
    )
print(f"  memoria_delta: {len(q.memoria_delta)} entradas")
