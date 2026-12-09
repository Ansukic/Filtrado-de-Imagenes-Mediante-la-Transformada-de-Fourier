"""Conversión de color (BT.601, rango completo, la misma de JPEG)."""

from __future__ import annotations

import numpy as np


def redondear(x: np.ndarray) -> np.ndarray:
    """Redondeo a la mitad hacia arriba (igual que Math.round en JS)."""
    return np.floor(x + 0.5)


def a_uint8(x: np.ndarray) -> np.ndarray:
    return np.clip(redondear(x), 0, 255).astype(np.uint8)


def rgb_a_ycbcr(rgb: np.ndarray) -> np.ndarray:
    rgb = rgb.astype(np.float64)
    R, G, B = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    Y = 0.299 * R + 0.587 * G + 0.114 * B
    Cb = 128.0 - 0.168736 * R - 0.331264 * G + 0.5 * B
    Cr = 128.0 + 0.5 * R - 0.418688 * G - 0.081312 * B
    return np.stack([Y, Cb, Cr], axis=-1)


def ycbcr_a_rgb(ycc: np.ndarray) -> np.ndarray:
    Y, Cb, Cr = ycc[..., 0], ycc[..., 1] - 128.0, ycc[..., 2] - 128.0
    R = Y + 1.402 * Cr
    G = Y - 0.344136 * Cb - 0.714136 * Cr
    B = Y + 1.772 * Cb
    return np.stack([R, G, B], axis=-1)


def a_gris(rgb: np.ndarray) -> np.ndarray:
    """Blanco y negro = luminancia Y cuantizada a 8 bits."""
    if rgb.ndim == 2:
        return rgb.astype(np.uint8)
    rgb = rgb.astype(np.float64)
    Y = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    return a_uint8(Y)
