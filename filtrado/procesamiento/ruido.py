"""Ruido de características conocidas (metodología IV-A)."""

from __future__ import annotations

import numpy as np

from .color import a_uint8


def patron_periodico(M: int, N: int, amplitud: float, u0: float, v0: float) -> np.ndarray:
    """A sin(2π(u0·fila + v0·columna)); produce picos en (±u0, ±v0) c/p."""
    filas = np.arange(M)[:, None]
    cols = np.arange(N)[None, :]
    return amplitud * np.sin(2 * np.pi * (u0 * filas + v0 * cols))


def agregar_ruido(img: np.ndarray, sigma: float = 0.0, periodicos=(), semilla: int = 0) -> np.ndarray:
    """Agrega ruido gaussiano (σ en niveles de gris) y senoidal periódico.

    periodicos: lista de (amplitud, u0, v0). En imágenes a color el patrón
    periódico se suma igual a los tres canales (como una interferencia) y el
    gaussiano es independiente por canal. El resultado se cuantiza a 8 bits.
    """
    f = img.astype(np.float64)
    M, N = img.shape[:2]
    if sigma > 0:
        f = f + np.random.default_rng(semilla).normal(0.0, sigma, size=f.shape)
    for A, u0, v0 in periodicos:
        p = patron_periodico(M, N, A, u0, v0)
        f = f + (p[..., None] if f.ndim == 3 else p)
    return a_uint8(f)
