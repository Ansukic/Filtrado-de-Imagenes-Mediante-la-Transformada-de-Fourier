from django.urls import path

from . import views

app_name = "filtrado"

urlpatterns = [
    path("", views.inicio, name="inicio"),
    path("laboratorio/", views.laboratorio, name="laboratorio"),
    path("verificacion/", views.verificacion, name="verificacion"),
    path("experimentos/", views.experimentos, name="experimentos"),
    path("acerca/", views.acerca, name="acerca"),
    path("api/casos/", views.api_casos, name="api_casos"),
    path("api/referencia/<slug:caso>/", views.api_referencia, name="api_referencia"),
]
