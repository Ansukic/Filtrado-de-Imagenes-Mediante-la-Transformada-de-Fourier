"""Transformada de Fourier 2D, padding y filtrado en frecuencia.

Convenciones (idénticas a las de static/filtrado/js/motor.js):

* La imagen es un arreglo (M, N) indexado como [fila, columna].
* Con relleno, la imagen se coloca en la esquina superior izquierda de un
  arreglo de ceros de tamaño P x Q = 2M x 2N (Gonzalez & Woods, 4.7).
* El espectro se centra con fftshift: la frecuencia cero queda en
  (P // 2, Q // 2).
* Las frecuencias se expresan en ciclos por píxel: u = (i - P//2) / P a lo
  largo de las filas y v = (k - Q//2) / Q a lo largo de las columnas, de modo
  que D(u, v) = sqrt(u^2 + v^2) y la frecuencia de Nyquist es 0,5. Así D0 no
  depende de si se usa relleno o no.
"""

from __future__ import annotations

import numpy as np


def tamano_trabajo(M: int, N: int, relleno: bool) -> tuple[int, int]:
    """Tamaño P x Q sobre el que se calcula la DFT."""
    return (2 * M, 2 * N) if relleno else (M, N)


def malla_frecuencias(P: int, Q: int) -> tuple[np.ndarray, np.ndarray]:
    """Mallas U, V (ciclos/píxel) del espectro centrado de P x Q."""
    u = (np.arange(P) - P // 2) / P
    v = (np.arange(Q) - Q // 2) / Q
    return np.meshgrid(u, v, indexing="ij")


def distancia(P: int, Q: int) -> np.ndarray:
    """D(u, v): distancia al centro del espectro, en ciclos/píxel."""
    U, V = malla_frecuencias(P, Q)
    return np.sqrt(U * U + V * V)


def rellenar(canal: np.ndarray, relleno: bool) -> np.ndarray:
    M, N = canal.shape
    P, Q = tamano_trabajo(M, N, relleno)
    f = np.zeros((P, Q), dtype=np.float64)
    f[:M, :N] = canal
    return f


def espectro_centrado(canal: np.ndarray, relleno: bool) -> np.ndarray:
    """F(u, v) centrado (complejo) de un canal, con o sin relleno."""
    return np.fft.fftshift(np.fft.fft2(rellenar(canal, relleno)))


def espectro_log(F: np.ndarray) -> np.ndarray:
    """Magnitud en escala logarítmica, log(1 + |F|), para visualizar."""
    return np.log1p(np.abs(F))


def filtrar_canal(canal: np.ndarray, H: np.ndarray, relleno: bool):
    """Aplica G = H F y devuelve (g recortada a M x N, |parte imaginaria| máx.).

    La parte imaginaria residual debe ser del orden del error de redondeo si
    H respeta la simetría H(u, v) = H(-u, -v).
    """
    M, N = canal.shape
    F = espectro_centrado(canal, relleno)
    if H.shape != F.shape:
        raise ValueError(f"H tiene forma {H.shape} y el espectro {F.shape}")
    g = np.fft.ifft2(np.fft.ifftshift(H * F))
    return g.real[:M, :N], float(np.max(np.abs(g.imag)))
