"""Objetivo 3: el filtrado en frecuencia equivale a la convolución espacial."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import convolve, gaussian_filter

from .filtros import pasabajas
from .fourier import filtrar_canal

NUCLEOS = {
    "laplaciano": np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=float),
    "sobel_x": np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=float),
    "promedio_5x5": np.full((5, 5), 1 / 25.0),
}


def nucleo_gaussiano(sigma: float, truncar: float = 4.0) -> np.ndarray:
    r = int(truncar * sigma + 0.5)
    x = np.arange(-r, r + 1)
    g = np.exp(-(x * x) / (2 * sigma * sigma))
    g /= g.sum()
    return np.outer(g, g)


def convolucion_por_fft(f: np.ndarray, h: np.ndarray) -> np.ndarray:
    """Convolución lineal de f con un núcleo h usando el teorema de convolución.

    Se rellena a P >= M + K - 1 para que la convolución circular de la DFT
    coincida con la lineal, y se recorta la parte 'same' (centrada).
    """
    M, N = f.shape
    K, J = h.shape
    P, Q = M + K - 1, N + J - 1
    G = np.fft.fft2(f, s=(P, Q)) * np.fft.fft2(h, s=(P, Q))
    g = np.fft.ifft2(G).real
    return g[K // 2:K // 2 + M, J // 2:J // 2 + N]


def comparar_nucleo(f: np.ndarray, h: np.ndarray) -> dict:
    """Frecuencia vs. scipy.ndimage.convolve con ceros fuera de la imagen."""
    a = convolucion_por_fft(f.astype(float), h)
    b = convolve(f.astype(float), h, mode="constant", cval=0.0)
    d = np.abs(a - b)
    return {"max_abs": float(d.max()), "media_abs": float(d.mean())}


def sigma_equivalente(D0: float) -> float:
    """exp(-D²/2D0²) en frecuencia <-> gaussiana espacial de σ = 1/(2π D0)."""
    return 1.0 / (2 * np.pi * D0)


def comparar_gaussiano(f: np.ndarray, D0: float) -> dict:
    """Pasabajas gaussiano (ec. 4, con relleno) vs. convolución espacial gaussiana.

    No es idéntico bit a bit: H está muestreada en una grilla finita y el
    núcleo espacial se trunca en 4σ; la diferencia debe ser una fracción de
    nivel de gris.
    """
    f = f.astype(float)
    M, N = f.shape
    H = pasabajas(2 * M, 2 * N, D0, "gaussiano")
    g_freq, _ = filtrar_canal(f, H, relleno=True)
    s = sigma_equivalente(D0)
    g_esp = gaussian_filter(f, s, mode="constant", cval=0.0, truncate=4.0)
    d = np.abs(g_freq - g_esp)
    return {"sigma": s, "max_abs": float(d.max()), "media_abs": float(d.mean())}
