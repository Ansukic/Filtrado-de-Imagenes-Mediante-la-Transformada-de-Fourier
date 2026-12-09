import json
from functools import lru_cache

from django.conf import settings
from django.http import Http404, HttpResponse, JsonResponse
from django.shortcuts import render
from django.views.decorators.http import require_GET

from .procesamiento.casos import CASOS, ejecutar_caso

INTEGRANTES = [
    "Nathalia Milena Díaz Acosta",
    "Luis Alejandro Sánchez Moreno",
    "José Alejandro Solano Garces",
]


def inicio(request):
    return render(request, "filtrado/inicio.html", {"seccion": "inicio"})


def laboratorio(request):
    return render(request, "filtrado/laboratorio.html", {"seccion": "laboratorio"})


def verificacion(request):
    casos = [{"clave": k, "titulo": v[0]} for k, v in CASOS.items()]
    return render(request, "filtrado/verificacion.html", {"seccion": "verificacion", "casos": casos})


def experimentos(request):
    ruta = settings.MEDIA_ROOT / "resumen.json"
    resumen = json.loads(ruta.read_text(encoding="utf-8")) if ruta.is_file() else None
    return render(request, "filtrado/experimentos.html", {
        "seccion": "experimentos", "resumen": resumen, "media_url": settings.MEDIA_URL,
    })


def acerca(request):
    return render(request, "filtrado/acerca.html", {"seccion": "acerca", "integrantes": INTEGRANTES})


@require_GET
def api_casos(request):
    return JsonResponse({"casos": [{"clave": k, "titulo": v[0], "ejemplo": v[1]} for k, v in CASOS.items()]})


@lru_cache(maxsize=None)
def _referencia(caso: str) -> str:
    return json.dumps(ejecutar_caso(caso))


@require_GET
def api_referencia(request, caso):
    """Resultado de NumPy para un caso fijo (solo imágenes de ejemplo del servidor)."""
    if caso not in CASOS:
        raise Http404("Caso desconocido")
    return HttpResponse(_referencia(caso), content_type="application/json")
