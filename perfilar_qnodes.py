"""
Perfila QNodes secuencial con el profiler DEL REPOSITORIO (pyinstrument) y deja los informes
HTML en review/profiling/ (se abren arrastrándolos al navegador).

Uso (desde la raíz del repositorio):
    python perfilar_qnodes.py <N> [pagina] [estado]
Ejemplo:
    python perfilar_qnodes.py 15 A 111111111111111
"""
import os
import sys

sys.path.insert(0, os.getcwd())
from src.models.base.application import aplicacion

aplicacion.profiler_habilitado = True  # debe ir ANTES de importar q_nodes (el decorador lo lee al importar)
from src.models.enums.notation import Notation

N = int(sys.argv[1])
aplicacion.set_pagina_red_muestra(sys.argv[2] if len(sys.argv) > 2 else "A")
aplicacion.indexado_llegada = Notation.LIL_ENDIAN  # ajuste de notación (ver informe final, sección 8)
aplicacion.set_notacion(Notation.LIL_ENDIAN)
estado = sys.argv[3] if len(sys.argv) > 3 else "1" + "0" * (N - 1)

from src.controllers.manager import Manager
from src.strategies.q_nodes import QNodes

unos = "1" * N
q = QNodes(Manager(estado).cargar_red())
sol = q.aplicar_estrategia(estado, unos, unos, unos)
print(f"perdida={sol.perdida}")
print("Informes HTML en:", os.path.abspath(os.path.join("review", "profiling")))
