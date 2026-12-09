"""Funciones de transferencia H(u, v) (Tabla I de la propuesta).

D y D0 están en ciclos/píxel (ver fourier.py). Todas las H son reales y
simétricas respecto al centro, por lo que la imagen filtrada es real.
"""

from __future__ import annotations

import numpy as np

from .fourier import distancia, malla_frecuencias

TRANSICIONES = ("ideal", "butterworth", "gaussiano")
FILTROS = ("pasabajas", "pasaaltas", "highboost", "notch")


def pasabajas_desde_D(D: np.ndarray, D0: float, transicion: str, n: float = 2) -> np.ndarray:
    if D0 <= 0:
        raise ValueError("D0 debe ser positiva")
    if transicion == "ideal":
        return (D <= D0).astype(np.float64)
    if transicion == "butterworth":
        return 1.0 / (1.0 + (D / D0) ** (2 * n))          # ec. (3)
    if transicion == "gaussiano":
        return np.exp(-(D * D) / (2 * D0 * D0))           # ec. (4)
    raise ValueError(f"Transición desconocida: {transicion}")


def pasabajas(P, Q, D0, transicion, n=2):
    return pasabajas_desde_D(distancia(P, Q), D0, transicion, n)


def pasaaltas(P, Q, D0, transicion, n=2):
    """H_hp = 1 - H_lp."""
    return 1.0 - pasabajas(P, Q, D0, transicion, n)


def highboost(P, Q, D0, transicion, n=2, k=1.0):
    """g = f + k * f_hp  =>  H_hb = 1 + k * H_hp."""
    return 1.0 + k * pasaaltas(P, Q, D0, transicion, n)


def notch(P, Q, centros, D0, transicion="gaussiano", n=2):
    """Rechazo de banda en pares de puntos simétricos (u_k, v_k), (-u_k, -v_k).

    centros: lista de (u_k, v_k) en ciclos/píxel. D0 es el radio de cada muesca.
    H = prod_k [1 - H_lp(D_k)] [1 - H_lp(D_-k)].
    """
    U, V = malla_frecuencias(P, Q)
    H = np.ones((P, Q), dtype=np.float64)
    for uk, vk in centros:
        for s in (1.0, -1.0):
            Dk = np.sqrt((U - s * uk) ** 2 + (V - s * vk) ** 2)
            H *= 1.0 - pasabajas_desde_D(Dk, D0, transicion, n)
    return H


def construir_H(P, Q, filtro, transicion, D0, n=2, k=1.0, centros=(), radio_notch=0.02):
    if filtro == "pasabajas":
        return pasabajas(P, Q, D0, transicion, n)
    if filtro == "pasaaltas":
        return pasaaltas(P, Q, D0, transicion, n)
    if filtro == "highboost":
        return highboost(P, Q, D0, transicion, n, k)
    if filtro == "notch":
        return notch(P, Q, centros, radio_notch, transicion, n)
    raise ValueError(f"Filtro desconocido: {filtro}")
