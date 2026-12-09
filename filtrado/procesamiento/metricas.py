"""MSE, PSNR (ec. 5 y 6) y SSIM (Wang et al., 2004).

El SSIM propio reproduce skimage.metrics.structural_similarity con
gaussian_weights=True, sigma=1.5, use_sample_covariance=False y
data_range=255; la versión JS usa exactamente el mismo cálculo.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.ndimage import gaussian_filter

L = 255.0


def mse(f: np.ndarray, g: np.ndarray) -> float:
    d = f.astype(np.float64) - g.astype(np.float64)
    return float(np.mean(d * d))


def psnr(f: np.ndarray, g: np.ndarray) -> float:
    e = mse(f, g)
    return math.inf if e == 0 else 10.0 * math.log10(L * L / e)


def _ssim_canal(x: np.ndarray, y: np.ndarray, sigma=1.5, K1=0.01, K2=0.03) -> float:
    x = x.astype(np.float64)
    y = y.astype(np.float64)
    trunc = 3.5
    pad = int(trunc * sigma + 0.5)
    filt = lambda a: gaussian_filter(a, sigma, truncate=trunc, mode="reflect")
    ux, uy = filt(x), filt(y)
    vx = filt(x * x) - ux * ux
    vy = filt(y * y) - uy * uy
    vxy = filt(x * y) - ux * uy
    C1, C2 = (K1 * L) ** 2, (K2 * L) ** 2
    S = ((2 * ux * uy + C1) * (2 * vxy + C2)) / ((ux * ux + uy * uy + C1) * (vx + vy + C2))
    return float(S[pad:-pad, pad:-pad].mean())


def ssim(f: np.ndarray, g: np.ndarray) -> float:
    """SSIM medio; en color, promedio de los tres canales."""
    if f.ndim == 3:
        return float(np.mean([_ssim_canal(f[..., c], g[..., c]) for c in range(f.shape[2])]))
    return _ssim_canal(f, g)


def todas(f: np.ndarray, g: np.ndarray) -> dict:
    p = psnr(f, g)
    return {"mse": mse(f, g), "psnr": None if math.isinf(p) else p, "ssim": ssim(f, g)}
