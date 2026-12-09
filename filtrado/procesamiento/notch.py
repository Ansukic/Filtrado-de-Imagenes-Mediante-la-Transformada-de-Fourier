"""Detección automática de picos de ruido periódico (riesgo 4 de IV-F).

Procedimiento, con umbral explícito:
1. L = log(1 + |F|) del canal sin relleno (picos más nítidos), tras restar la
   media y multiplicar por una ventana de Hann. La ventana reduce la fuga
   espectral de una frecuencia que no cae en la grilla y la cruz de los ejes.
2. Fondo local B = mediana en ventana 7x7 (bordes por reflexión).
3. Residuo R = L - B. Es candidato todo punto que cumpla:
   R > umbral, sea máximo de L en su vecindad 5x5, esté a más de r_min del
   centro (no tocar las bajas frecuencias) y, si ignorar_ejes, no esté sobre
   los ejes u = 0 o v = 0 (la cruz que produce la periodicidad de la DFT).
4. De cada par simétrico se conserva un representante (u > 0, o u = 0 y v > 0).
5. Supresión de no máximos: se descartan candidatos a menos de `separacion`
   de un pico más fuerte (o de su simétrico), que suelen ser lóbulos laterales
   de una frecuencia que no cae justo en un punto de la grilla.
Las posiciones se devuelven en ciclos/píxel, así sirven con o sin relleno.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import maximum_filter, median_filter

from .fourier import espectro_centrado, espectro_log


def detectar_picos(canal: np.ndarray, umbral: float = 2.5, r_min: float = 0.04,
                   ignorar_ejes: bool = True, max_picos: int = 8,
                   separacion: float = 0.03) -> list[dict]:
    M, N = canal.shape
    wf = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(M) / M)
    wc = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(N) / N)
    x = canal.astype(np.float64)
    x = (x - x.mean()) * wf[:, None] * wc[None, :]
    Lg = espectro_log(espectro_centrado(x, relleno=False))
    B = median_filter(Lg, size=7, mode="reflect")
    R = Lg - B
    es_max = Lg == maximum_filter(Lg, size=5, mode="reflect")
    i = np.arange(M)[:, None] - M // 2
    k = np.arange(N)[None, :] - N // 2
    u = i / M
    v = k / N
    mascara = (R > umbral) & es_max & (np.sqrt(u * u + v * v) > r_min)
    mascara &= (i > 0) | ((i == 0) & (k > 0))
    if ignorar_ejes:
        mascara &= (np.abs(i) > 1) & (np.abs(k) > 1)
    filas, cols = np.nonzero(mascara)
    picos = [
        {"u": float((f - M // 2) / M), "v": float((c - N // 2) / N), "residuo": float(R[f, c])}
        for f, c in zip(filas, cols)
    ]
    picos.sort(key=lambda p: (-p["residuo"], p["u"], p["v"]))
    elegidos: list[dict] = []
    for p in picos:
        lejos = all(
            min(np.hypot(p["u"] - q["u"], p["v"] - q["v"]),
                np.hypot(p["u"] + q["u"], p["v"] + q["v"])) > separacion
            for q in elegidos
        )
        if lejos:
            elegidos.append(p)
        if len(elegidos) == max_picos:
            break
    return elegidos
