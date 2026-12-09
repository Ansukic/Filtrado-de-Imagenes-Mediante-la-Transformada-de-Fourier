"""Casos de verificación JS vs. NumPy (los usa la página /verificacion/ y
pruebas/verificar_motor.mjs). Solo usan imágenes de ejemplo del servidor y
ruido determinista (periódico), nunca imágenes del usuario."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from .notch import detectar_picos
from .pipeline import Parametros, procesar, referencia
from .color import rgb_a_ycbcr
from .serializar import resultado_a_json

DIR_EJEMPLOS = Path(__file__).resolve().parent.parent / "static" / "filtrado" / "ejemplos"

RUIDO = [(30.0, 0.12, 0.2), (25.0, -0.25, 0.1)]

CASOS = {
    "lp_ideal": ("Pasabajas ideal, B/N, con relleno (256x256 → 512x512)", "camara",
                 dict(modo="gris", filtro="pasabajas", transicion="ideal", D0=0.08)),
    "lp_butter_sin_relleno": ("Butterworth n=3 sin relleno, tamaño impar (171x256, Bluestein)", "cafe",
                              dict(modo="gris", relleno=False, filtro="pasabajas", transicion="butterworth", D0=0.1, n=3)),
    "hp_gauss": ("Pasa altas gaussiano, normalizado a 0-255", "camara",
                 dict(modo="gris", filtro="pasaaltas", transicion="gaussiano", D0=0.05)),
    "highboost_lum": ("High-boost k=1,5 sobre la luminancia (YCbCr)", "astronauta",
                      dict(modo="luminancia", filtro="highboost", transicion="butterworth", D0=0.1, n=2, k=1.5)),
    "lp_rgb": ("Pasabajas gaussiano por canal RGB (170x256 → 340x512)", "gato",
               dict(modo="rgb", filtro="pasabajas", transicion="gaussiano", D0=0.12)),
    "notch": ("Notch gaussiano con picos detectados automáticamente", "ladrillo",
              dict(modo="gris", filtro="notch", transicion="gaussiano", radio_notch=0.02, periodicos=RUIDO)),
}


def cargar_ejemplo(clave: str) -> np.ndarray:
    ruta = DIR_EJEMPLOS / f"{clave}.png"
    if not ruta.is_file():
        raise FileNotFoundError(clave)
    return np.array(Image.open(ruta))


def ejecutar_caso(nombre: str) -> dict:
    titulo, ejemplo, kw = CASOS[nombre]
    img = cargar_ejemplo(ejemplo)
    p = Parametros(**kw)
    picos = None
    if p.filtro == "notch":
        from .ruido import agregar_ruido
        entrada = agregar_ruido(referencia(img, p.modo), 0, p.periodicos)
        canal = entrada if entrada.ndim == 2 else rgb_a_ycbcr(entrada)[..., 0]
        picos = detectar_picos(canal)
        p.centros = [(q["u"], q["v"]) for q in picos]
    out = procesar(img, p)
    datos = resultado_a_json(img, p, out, picos)
    datos.update({"caso": nombre, "titulo": titulo, "ejemplo": ejemplo})
    return datos
