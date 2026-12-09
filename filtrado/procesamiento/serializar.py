"""Serialización compacta de arreglos para la API (base64, little-endian)."""

from __future__ import annotations

import base64

import numpy as np


def arreglo_b64(a: np.ndarray, tipo: str = "f8") -> dict:
    a = np.ascontiguousarray(a, dtype=np.dtype(tipo).newbyteorder("<"))
    return {"dtype": tipo, "forma": list(a.shape), "datos": base64.b64encode(a.tobytes()).decode()}


def planar_u8(img: np.ndarray) -> list[dict]:
    """Imagen (M,N) o (M,N,3) -> lista de canales uint8 en base64."""
    if img.ndim == 2:
        return [arreglo_b64(img, "u1")]
    return [arreglo_b64(img[..., c], "u1") for c in range(img.shape[2])]


def resultado_a_json(img: np.ndarray, params, out: dict, picos=None) -> dict:
    """Datos que la página de verificación compara contra el motor JS."""
    return {
        "imagen": planar_u8(img),
        "params": {
            "modo": params.modo, "relleno": params.relleno, "filtro": params.filtro,
            "transicion": params.transicion, "D0": params.D0, "n": params.n, "k": params.k,
            "centros": [list(c) for c in params.centros], "radioNotch": params.radio_notch,
            "sigmaRuido": params.sigma_ruido, "periodicos": [list(p) for p in params.periodicos],
            "ajuste": params.ajuste,
        },
        "M": int(out["entrada"].shape[0]), "N": int(out["entrada"].shape[1]),
        "P": out["P"], "Q": out["Q"],
        "H": arreglo_b64(out["H"]),
        "espectro_log": arreglo_b64(out["espectro_log"]),
        "crudos": [arreglo_b64(c) for c in out["crudos"]],
        "salida": planar_u8(out["salida"]),
        "max_imag": out["max_imag"],
        "metricas_entrada": out["metricas_entrada"],
        "metricas_salida": out["metricas_salida"],
        "picos": picos,
    }
