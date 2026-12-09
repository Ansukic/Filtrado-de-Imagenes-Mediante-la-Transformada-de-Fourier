# Filtrado de imágenes mediante la transformada de Fourier

Aplicación web en Django del proyecto final. El filtrado se hace **en el navegador** (FFT 2D escrita en JavaScript), así que las imágenes que carga el usuario no se envían a ningún servidor. Django sirve las páginas, expone la implementación de referencia en Python/NumPy para verificar la FFT y muestra los resultados de los experimentos.

## Instalación y ejecución

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python manage.py runserver
```

Abrir http://127.0.0.1:8000/. No hace falta `migrate`: el proyecto no usa base de datos.

## Páginas

| Ruta | Qué hay |
|---|---|
| `/` | **Cómo funciona**: el flujo imagen → espectro → filtro → resultado paso a paso, cómo leer el espectro, aliasing (placa zonal), voz vs. imagen, magnitud vs. fase, B/N vs. color y métricas. |
| `/laboratorio/` | La aplicación interactiva: cargar una imagen propia o de ejemplo, B/N o color (luminancia Y o canales RGB), ruido gaussiano y periódico, pasabajas/pasa altas/high-boost/notch con transición ideal, Butterworth o gaussiana, D₀, n, k, relleno con ceros. Muestra entrada, espectro, H, espectro filtrado, resultado, MSE/PSNR/SSIM, perfil de intensidad por fila y la comparación con la convolución espacial. En notch, los picos se detectan solos (umbral explícito) o se marcan con clic sobre el espectro. |
| `/experimentos/` | Figuras y tablas que genera `python manage.py experimentos`. |
| `/verificacion/` | Corre en el navegador 6 casos fijos y los compara contra NumPy (diferencias ≈ 10⁻¹³). |
| `/acerca/` | Integrantes, alcance y referencias. |

## Experimentos con las fotos del grupo

1. Copiar las fotografías originales (sin recomprimir) en `datos/fotos/`.
2. Ejecutar:

```bash
python manage.py experimentos              # opciones: --lado 256 --sigma 20 --semilla 0
```

Se borra y regenera `resultados/` con figuras PNG, tablas CSV y `resumen.json`, que se ve en `/experimentos/`. Si la carpeta está vacía se usan las imágenes de ejemplo (las que vienen en el zip ya están procesadas así).

Secciones: conjunto de imágenes y formatos · espectros (y YCbCr) · PSNR/SSIM vs. D₀ por transición · anillado y orden del Butterworth · pasa altas y high-boost · notch con detección automática (y efecto del radio y del relleno) · equivalencia frecuencia ↔ convolución espacial · RGB por canal vs. solo luminancia.

## Verificación

```bash
python manage.py test                       # 15 pruebas del núcleo Python, métricas y vistas
python pruebas/generar_referencia.py        # resultados de NumPy para los casos fijos
node pruebas/verificar_motor.mjs            # el mismo motor JS del navegador, comparado con NumPy (Node 18+)
```

## Estructura

```
config/                       configuración de Django
filtrado/
  procesamiento/              referencia en Python (NumPy, SciPy, scikit-image)
    fourier.py                padding, FFT 2D centrada, filtrado G = H·F
    filtros.py                H(u,v): ideal, Butterworth (3), gaussiano (4), pasa altas, high-boost, notch
    color.py  ruido.py        YCbCr BT.601; ruido gaussiano y senoidal
    metricas.py               MSE (5), PSNR (6), SSIM (igual a scikit-image)
    notch.py                  detección de picos con umbral explícito
    equivalencia.py           frecuencia vs. convolución espacial (objetivo 3)
    pipeline.py               flujo completo de la Fig. 1
    casos.py serializar.py    casos y formato de la verificación JS vs. NumPy
  management/commands/experimentos.py
  static/filtrado/js/
    motor.js                  FFT (radix-2 + Bluestein), filtros, métricas, notch: lo mismo que procesamiento/ en JS
    laboratorio.js inicio.js  páginas
    comparar.js vista.js      verificación y dibujo
  static/filtrado/ejemplos/   imágenes de ejemplo (skimage.data, CC0 / dominio público)
  templates/filtrado/
  tests/
pruebas/                      verificación del motor JS con Node
datos/fotos/                  fotografías del grupo
resultados/                   salida de los experimentos
```

## Convenciones (iguales en Python y JavaScript)

- Relleno con ceros a 2M × 2N con la imagen en la esquina superior izquierda; se puede desactivar para ver el efecto de la convolución circular.
- Espectro centrado con `fftshift`; frecuencias en **ciclos/píxel** (`u = (i − P/2)/P`), así D₀ no cambia con o sin relleno y Nyquist = 0,5.
- B/N = luminancia Y = 0,299R + 0,587G + 0,114B redondeada; color en YCbCr BT.601 de rango completo (el de JPEG).
- Ajuste a 0–255: se recorta, salvo en pasa altas, donde se normaliza mín–máx (configurable).
- High-boost: H = 1 + k·H_hp. Notch: producto de (1 − H_lp) centrado en cada pico y su simétrico.
- SSIM: ventana gaussiana σ = 1,5 de 11×11, K₁ = 0,01, K₂ = 0,03; en color, promedio de los tres canales.
- Detección de picos: espectro sin relleno con ventana de Hann, residuo log|F| − mediana 7×7 > umbral (2,5 por defecto), máximo local 5×5, fuera de D < 0,04 y, opcionalmente, de los ejes, con supresión de no máximos.

## Diseño

El estilo sigue la plantilla «weekly-voice-grower» (rejilla tipo bento, degradados pastel, botones de píldora) y está en `filtrado/static/filtrado/css/estilos.css`. Fuentes: **IBM Plex Sans Hebrew** para el texto y **Bree Serif** para los títulos (más IBM Plex Mono para cifras). Van incluidas en `static/filtrado/fuentes/` (licencia SIL OFL 1.1), así que la página se ve igual sin conexión a internet.

## Despliegue

Definir `DJANGO_DEBUG=0`, `DJANGO_SECRET_KEY` y `DJANGO_ALLOWED_HOSTS`, ejecutar `python manage.py collectstatic` y servir con gunicorn (u otro servidor WSGI) más un servidor de estáticos (por ejemplo WhiteNoise o nginx) para `staticfiles/` y `resultados/`.
