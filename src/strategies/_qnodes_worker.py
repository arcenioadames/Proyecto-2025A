"""
Funciones de trabajo de QNodes paralelo (módulo ligero: lo importan los procesos hijos).

Cada proceso trabajador recibe UNA sola vez el subsistema (n-cubos) mediante `inicializar`.
Después solo recibe lotes de *claves* a evaluar. Una clave identifica una bipartición:
    clave = (índices_actual_ordenados, índices_efecto_ordenados)
y su EMD depende únicamente de la clave, así que el proceso padre puede guardar los
resultados y no pedir nunca dos veces la misma clave.
"""
import os
import pickle
import time

import numpy as np

from src.constants.base import ACTUAL, EFFECT
from src.funcs.iit import emd_efecto
from src.models.base.application import aplicacion

_SUB = None
_DISTS = None


def inicializar(subsistema, dists_marginales, notacion, indexado_llegada):
    """Se ejecuta una vez por proceso. Replica la configuración que el proceso padre cambió
    en el singleton `aplicacion` (los hijos 'spawn' arrancan con la configuración por defecto)."""
    global _SUB, _DISTS
    aplicacion.notacion_indexado = notacion
    aplicacion.indexado_llegada = indexado_llegada
    _SUB = subsistema
    _DISTS = dists_marginales


def inicializar_bytes(payload):
    """Igual que `inicializar`, pero recibe los argumentos ya serializados (bytes).
    El padre los serializa una sola vez, antes de empezar a calcular, para que el hilo que
    crea el pool nunca recorra estructuras que el padre esté modificando."""
    retardo = float(os.environ.get("QN_RETARDO_ARRANQUE", 0))  # solo para pruebas
    if retardo:
        time.sleep(retardo)
    inicializar(*pickle.loads(payload))


def claves_de(conjuntos):
    """Clave (actual, efecto) de una lista de vértices o grupos de vértices."""
    claves = ([], [])
    for conjunto in conjuntos:
        vertices = (conjunto,) if isinstance(conjunto, tuple) else conjunto
        for tiempo, indice in vertices:
            claves[tiempo].append(indice)
    claves[ACTUAL].sort()
    claves[EFFECT].sort()
    return tuple(claves[ACTUAL]), tuple(claves[EFFECT])


def _emd_biparticion(actual, efecto):
    particion = _SUB.bipartir(
        np.array(efecto, dtype=np.int8),
        np.array(actual, dtype=np.int8),
    )
    vector = particion.distribucion_marginal()
    # La caché por clave de System.memo no se reutiliza aquí (el padre ya deduplica):
    # se vacía para que no crezca sin control. La caché de cada NCube sí se conserva.
    _SUB.memo.clear()
    return emd_efecto(vector, _DISTS), vector


def evaluar_lote(lote):
    """lote = [(tag, clave), ...]  ->  [(tag, clave, resultado), ...]
    tag 'u' (unión delta U omegas): resultado = emd
    tag 'd' (delta solo):           resultado = (emd, vector_marginal)"""
    salida = []
    for tag, clave in lote:
        emd, vector = _emd_biparticion(*clave)
        salida.append((tag, clave, emd if tag == "u" else (emd, vector)))
    return salida


def calentar(_):
    """Tarea vacía para esperar a que todos los procesos hayan arrancado."""
    return 0
