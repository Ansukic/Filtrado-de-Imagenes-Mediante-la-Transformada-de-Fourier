"""Configuración de Django para el proyecto «Filtrado de imágenes mediante la
transformada de Fourier».

La app no guarda imágenes de usuarios ni usa base de datos: el filtrado se
hace en el navegador. Django sirve las páginas, los archivos estáticos (motor
JS), la referencia en Python para verificar la FFT y los resultados de los
experimentos.
"""
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

SECRET_KEY = os.environ.get("DJANGO_SECRET_KEY", "solo-para-desarrollo-cambiar-en-produccion")
DEBUG = os.environ.get("DJANGO_DEBUG", "1") == "1"
ALLOWED_HOSTS = [h for h in os.environ.get("DJANGO_ALLOWED_HOSTS", "localhost,127.0.0.1").split(",") if h]

INSTALLED_APPS = [
    "django.contrib.staticfiles",
    "filtrado",
]

MIDDLEWARE = [
    "django.middleware.security.SecurityMiddleware",
    "django.middleware.common.CommonMiddleware",
    "django.middleware.clickjacking.XFrameOptionsMiddleware",
]

ROOT_URLCONF = "config.urls"

TEMPLATES = [
    {
        "BACKEND": "django.template.backends.django.DjangoTemplates",
        "DIRS": [],
        "APP_DIRS": True,
        "OPTIONS": {"context_processors": ["django.template.context_processors.request"]},
    },
]

WSGI_APPLICATION = "config.wsgi.application"

DATABASES = {}

LANGUAGE_CODE = "es-co"
TIME_ZONE = "America/Bogota"
USE_I18N = True
USE_TZ = True

STATIC_URL = "static/"
STATIC_ROOT = BASE_DIR / "staticfiles"

# Figuras y tablas que genera «python manage.py experimentos».
MEDIA_URL = "resultados/"
MEDIA_ROOT = BASE_DIR / "resultados"

# Fotografías propias del grupo para los experimentos.
FOTOS_DIR = BASE_DIR / "datos" / "fotos"

DEFAULT_AUTO_FIELD = "django.db.models.BigAutoField"
