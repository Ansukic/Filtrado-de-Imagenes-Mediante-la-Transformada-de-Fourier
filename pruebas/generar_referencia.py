"""Genera pruebas/referencia/*.json con los resultados de NumPy para cada caso.

Uso:  python pruebas/generar_referencia.py   (luego: node pruebas/verificar_motor.mjs)
"""
import json
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))

from filtrado.procesamiento.casos import CASOS, ejecutar_caso  # noqa: E402

destino = RAIZ / "pruebas" / "referencia"
destino.mkdir(exist_ok=True)
for nombre in CASOS:
    (destino / f"{nombre}.json").write_text(json.dumps(ejecutar_caso(nombre)))
    print("ok", nombre)
