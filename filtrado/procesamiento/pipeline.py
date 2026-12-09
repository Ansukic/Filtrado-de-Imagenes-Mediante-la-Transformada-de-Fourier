"""Flujo completo de la Fig. 1 para una imagen (referencia en Python).

(i) blanco y negro o YCbCr  (ii) padding  (iii) FFT 2D centrada
(iv) espectro log  (v) G = H F  (vi) inversa, recorte y ajuste a 0..255
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import metricas
from .color import a_gris, a_uint8, rgb_a_ycbcr, ycbcr_a_rgb
from .filtros import construir_H
from .fourier import espectro_centrado, espectro_log, filtrar_canal, tamano_trabajo
from .ruido import agregar_ruido

MODOS = ("gris", "luminancia", "rgb")


@dataclass
class Parametros:
    modo: str = "gris"                 # gris | luminancia | rgb
    relleno: bool = True
    filtro: str = "pasabajas"          # pasabajas | pasaaltas | highboost | notch
    transicion: str = "gaussiano"      # ideal | butterworth | gaussiano
    D0: float = 0.1                    # ciclos/píxel
    n: float = 2.0
    k: float = 1.0
    centros: list = field(default_factory=list)   # [(u, v), ...] para notch
    radio_notch: float = 0.02
    sigma_ruido: float = 0.0
    periodicos: list = field(default_factory=list)  # [(A, u0, v0), ...]
    semilla: int = 0
    ajuste: str = "auto"               # auto | recortar | normalizar

    def ajuste_efectivo(self) -> str:
        if self.ajuste != "auto":
            return self.ajuste
        return "normalizar" if self.filtro == "pasaaltas" else "recortar"


def normalizar(canales: list[np.ndarray]) -> list[np.ndarray]:
    lo = min(float(c.min()) for c in canales)
    hi = max(float(c.max()) for c in canales)
    esc = 255.0 / (hi - lo) if hi > lo else 0.0
    return [(c - lo) * esc for c in canales]


def referencia(img: np.ndarray, modo: str) -> np.ndarray:
    """Imagen limpia de 8 bits con la que se miden las métricas."""
    if modo == "gris" or img.ndim == 2:
        return a_gris(img)
    return img[..., :3].astype(np.uint8)


def procesar(img: np.ndarray, p: Parametros) -> dict:
    ref = referencia(img, p.modo)
    entrada = agregar_ruido(ref, p.sigma_ruido, p.periodicos, p.semilla)
    color = entrada.ndim == 3
    M, N = entrada.shape[:2]
    P, Q = tamano_trabajo(M, N, p.relleno)
    H = construir_H(P, Q, p.filtro, p.transicion, p.D0, p.n, p.k, p.centros, p.radio_notch)

    if not color:
        canales = [entrada.astype(np.float64)]
    elif p.modo == "luminancia":
        ycc = rgb_a_ycbcr(entrada)
        canales = [ycc[..., 0]]
    else:
        canales = [entrada[..., c].astype(np.float64) for c in range(3)]

    crudos, imag = [], 0.0
    for c in canales:
        g, im = filtrar_canal(c, H, p.relleno)
        crudos.append(g)
        imag = max(imag, im)

    ajustados = normalizar(crudos) if p.ajuste_efectivo() == "normalizar" else crudos
    if not color:
        salida = a_uint8(ajustados[0])
    elif p.modo == "luminancia":
        ycc_out = ycc.copy()
        ycc_out[..., 0] = ajustados[0]
        salida = a_uint8(ycbcr_a_rgb(ycc_out))
    else:
        salida = a_uint8(np.stack(ajustados, axis=-1))

    # Espectro para visualizar: el del canal filtrado (gris o Y). En modo RGB se
    # muestra el de la luminancia; por linealidad, H·F_Y es el espectro de la
    # luminancia de la salida antes del ajuste.
    vis = canales[0] if not (color and p.modo == "rgb") else rgb_a_ycbcr(entrada)[..., 0]
    F = espectro_centrado(vis, p.relleno)

    return {
        "referencia": ref,
        "entrada": entrada,
        "salida": salida,
        "crudos": crudos,
        "H": H,
        "espectro_log": espectro_log(F),
        "espectro_filtrado_log": espectro_log(H * F),
        "max_imag": imag,
        "metricas_entrada": metricas.todas(ref, entrada),
        "metricas_salida": metricas.todas(ref, salida),
        "P": P,
        "Q": Q,
    }
