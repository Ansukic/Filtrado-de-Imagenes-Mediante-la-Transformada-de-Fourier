"""Experimentos de la Tabla I y la sección IV-C/IV-D de la propuesta.

    python manage.py experimentos [--lado 256] [--sigma 20] [--semilla 0]

Lee las fotografías del grupo en datos/fotos/ (o las imágenes de ejemplo si la
carpeta está vacía) y escribe en resultados/:
  * figuras PNG y tablas CSV de cada experimento,
  * resumen.json, que muestra la página /experimentos/.
"""

from __future__ import annotations

import csv
import json
import shutil
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from django.conf import settings  # noqa: E402
from django.core.management.base import BaseCommand  # noqa: E402
from PIL import Image, ImageOps  # noqa: E402
from scipy.ndimage import sobel  # noqa: E402
from skimage.transform import resize  # noqa: E402

from filtrado.procesamiento import equivalencia, metricas  # noqa: E402
from filtrado.procesamiento.casos import DIR_EJEMPLOS  # noqa: E402
from filtrado.procesamiento.color import a_gris, a_uint8, rgb_a_ycbcr  # noqa: E402
from filtrado.procesamiento.fourier import espectro_centrado, espectro_log  # noqa: E402
from filtrado.procesamiento.notch import detectar_picos  # noqa: E402
from filtrado.procesamiento.pipeline import Parametros, procesar  # noqa: E402
from filtrado.procesamiento.ruido import agregar_ruido  # noqa: E402

PRINCIPAL = "img2"
EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
RUIDO_PERIODICO = [(30.0, 0.12, 0.2), (25.0, -0.25, 0.1)]
COLORES = {"ideal": "#d1495b", "butterworth": "#2e86ab", "gaussiano": "#3d9970"}

plt.rcParams.update({
    "figure.dpi": 110, "savefig.bbox": "tight", "font.size": 9,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": .3,
})


def f2(x, d=2):
    if x is None:
        return "∞"
    return f"{x:.{d}f}"


class Command(BaseCommand):
    help = "Ejecuta los experimentos de filtrado en frecuencia y guarda figuras y tablas en resultados/."

    def add_arguments(self, parser):
        parser.add_argument("--fotos", type=Path, default=settings.FOTOS_DIR)
        parser.add_argument("--lado", type=int, default=256, help="lado mayor del tamaño de trabajo")
        parser.add_argument("--sigma", type=float, default=20.0, help="σ del ruido gaussiano agregado")
        parser.add_argument("--semilla", type=int, default=0)
        parser.add_argument("--salida", type=Path, default=settings.MEDIA_ROOT)

    # ───────────────────────── utilidades ─────────────────────────

    def guardar_fig(self, fig, nombre):
        fig.savefig(self.salida / nombre)
        plt.close(fig)
        return nombre

    def guardar_csv(self, nombre, columnas, filas):
        with open(self.salida / nombre, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(columnas)
            w.writerows(filas)
        return nombre

    def cargar_imagenes(self, carpeta: Path, lado: int):
        rutas = sorted(p for p in carpeta.glob("*") if p.suffix.lower() in EXT) if carpeta.is_dir() else []
        fuente = f"fotografías propias en {carpeta.name}/"
        if not rutas:
            rutas = sorted(DIR_EJEMPLOS.glob("*.png"))
            fuente = "imágenes de ejemplo (no había fotos en datos/fotos/)"
        imgs = []
        for r in rutas:
            pil = Image.open(r)
            formato = pil.format
            pil = ImageOps.exif_transpose(pil)
            arr = np.array(pil.convert("L") if pil.mode in ("L", "I", "I;16", "1") else pil.convert("RGB"))
            if arr.ndim == 3:
                # B/N guardado como RGB: la compresión JPEG deja diferencias de unos pocos niveles entre canales
                a = arr.astype(float)
                croma = (abs(a[..., 0] - a[..., 1]) + abs(a[..., 1] - a[..., 2]) + abs(a[..., 0] - a[..., 2])).mean() / 3
                if croma < 2.0:
                    arr = np.round(a @ np.array([0.299, 0.587, 0.114])).astype(np.uint8)
            h, w = arr.shape[:2]
            s = min(1.0, lado / max(h, w))
            nh, nw = round(h * s), round(w * s)
            red = resize(arr, (nh, nw) + arr.shape[2:], anti_aliasing=True, preserve_range=True)
            imgs.append({"nombre": r.stem, "img": a_uint8(red), "formato": formato,
                         "original": f"{w}×{h}", "trabajo": f"{nw}×{nh}", "color": arr.ndim == 3})
        # La imagen principal (figuras de realce, color, notch y equivalencia) es img2.
        imgs.sort(key=lambda i: i["nombre"] != PRINCIPAL)
        return imgs, fuente

    # ───────────────────────── experimentos ─────────────────────────

    def handle(self, *args, **o):
        self.salida = o["salida"]
        if self.salida.exists():
            shutil.rmtree(self.salida)
        self.salida.mkdir(parents=True)
        self.sigma, self.semilla = o["sigma"], o["semilla"]
        imgs, fuente = self.cargar_imagenes(o["fotos"], o["lado"])
        self.stdout.write(f"{len(imgs)} imágenes ({fuente})")

        secciones = [self.sec_imagenes(imgs)]
        for metodo in (self.sec_espectros, self.sec_pasabajas, self.sec_anillado, self.sec_realce,
                       self.sec_notch, self.sec_equivalencia, self.sec_color):
            self.stdout.write(f"· {metodo.__name__}")
            s = metodo(imgs)
            if s:
                secciones.append(s)

        resumen = {
            "fecha": datetime.now().strftime("%Y-%m-%d %H:%M"), "fuente": fuente, "lado": o["lado"],
            "sigma": self.sigma, "semilla": self.semilla,
            "imagenes": [i["nombre"] for i in imgs], "secciones": secciones,
        }
        (self.salida / "resumen.json").write_text(json.dumps(resumen, ensure_ascii=False, indent=1), encoding="utf-8")
        self.stdout.write(self.style.SUCCESS(f"Listo: {self.salida}"))

    def sec_imagenes(self, imgs):
        filas = [[i["nombre"], i["formato"] or "—", i["original"], i["trabajo"], "color" if i["color"] else "B/N"] for i in imgs]
        cols = ["Imagen", "Formato del archivo", "Tamaño original", "Tamaño de trabajo", "Tipo"]
        return {"titulo": "0 · Conjunto de imágenes", "texto":
                "Formato de cada archivo (riesgo 3: la compresión JPEG del celular puede dejar artefactos de bloques de 8×8 "
                "que aparecen en el espectro como picos periódicos). Las imágenes se reducen al tamaño de trabajo con filtro antialiasing.",
                "tablas": [{"columnas": cols, "filas": filas, "csv": self.guardar_csv("imagenes.csv", cols, filas)}], "figuras": []}

    def sec_espectros(self, imgs):
        sel = imgs[:6]
        fig, ax = plt.subplots(len(sel), 3, figsize=(9, 3 * len(sel)), squeeze=False)
        for fila, i in zip(ax, sel):
            g = a_gris(i["img"]).astype(float)
            M, N = g.shape
            w = np.outer(0.5 - 0.5 * np.cos(2 * np.pi * np.arange(M) / M), 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(N) / N))
            fila[0].imshow(i["img"], cmap="gray", vmin=0, vmax=255)
            fila[1].imshow(espectro_log(espectro_centrado(g, False)), cmap="inferno")
            fila[2].imshow(espectro_log(espectro_centrado((g - g.mean()) * w, False)), cmap="inferno")
            fila[0].set_title(i["nombre"])
            fila[1].set_title("log(1+|F|)")
            fila[2].set_title("con ventana de Hann")
            for a in fila:
                a.axis("off")
        figs = [{"archivo": self.guardar_fig(fig, "espectros.png"),
                 "pie": "Espectros centrados. La cruz sobre los ejes de la columna central viene de la discontinuidad entre bordes opuestos "
                        "(la DFT supone la imagen periódica); desaparece al aplicar una ventana de Hann, lo que confirma que no es contenido real."}]
        color = next((i for i in imgs if i["color"]), None)
        if color:
            ycc = rgb_a_ycbcr(color["img"])
            fig, ax = plt.subplots(2, 3, figsize=(9, 6))
            for c, nom in enumerate(["Y", "Cb", "Cr"]):
                ax[0, c].imshow(ycc[..., c], cmap="gray")
                ax[0, c].set_title(nom)
                ax[1, c].imshow(espectro_log(espectro_centrado(ycc[..., c], False)), cmap="inferno", vmin=0, vmax=None)
                ax[1, c].set_title(f"espectro de {nom}")
            for a in ax.ravel():
                a.axis("off")
            energia = [float(np.sum(np.abs(espectro_centrado(ycc[..., c] - ycc[..., c].mean(), False)) ** 2)) for c in range(3)]
            tot = sum(energia)
            figs.append({"archivo": self.guardar_fig(fig, "espectros_ycbcr.png"),
                         "pie": f"{color['nombre']}: canales YCbCr y sus espectros. Fracción de la energía (sin el valor medio) en Y, Cb y Cr: "
                                + ", ".join(f"{100 * e / tot:.1f} %" for e in energia) + ". La luminancia concentra el detalle."})
        return {"titulo": "1 · Espectros de magnitud", "texto": "Objetivo 1: relacionar las regiones del espectro con las características de la imagen.",
                "tablas": [], "figuras": figs}

    def sec_pasabajas(self, imgs):
        D0s = np.round(np.linspace(0.02, 0.5, 25), 3)
        trans = ["ideal", "butterworth", "gaussiano"]
        filas, curvas = [], {t: {"psnr": [], "ssim": []} for t in trans}
        entrada_psnr = []
        for i in imgs:
            base = Parametros(modo="gris", sigma_ruido=self.sigma, semilla=self.semilla)
            for t in trans:
                ps, ss = [], []
                for D0 in D0s:
                    base.transicion, base.D0 = t, float(D0)
                    out = procesar(i["img"], base)
                    m = out["metricas_salida"]
                    filas.append([i["nombre"], t, D0, f2(m["mse"]), f2(m["psnr"]), f2(m["ssim"], 4)])
                    ps.append(m["psnr"])
                    ss.append(m["ssim"])
                curvas[t]["psnr"].append(ps)
                curvas[t]["ssim"].append(ss)
            entrada_psnr.append(out["metricas_entrada"])
        cols = ["imagen", "transicion", "D0", "MSE", "PSNR_dB", "SSIM"]
        csv_n = self.guardar_csv("pasabajas_vs_D0.csv", cols, filas)

        fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
        resumen = []
        for t in trans:
            p = np.mean(curvas[t]["psnr"], axis=0)
            s = np.mean(curvas[t]["ssim"], axis=0)
            ax[0].plot(D0s, p, label=t, color=COLORES[t])
            ax[1].plot(D0s, s, label=t, color=COLORES[t])
            resumen.append([t, f2(D0s[p.argmax()], 3), f2(p.max()), f2(D0s[s.argmax()], 3), f2(s.max(), 4)])
        pe = np.mean([m["psnr"] for m in entrada_psnr])
        se = np.mean([m["ssim"] for m in entrada_psnr])
        for a, ref, nom in ((ax[0], pe, "PSNR (dB)"), (ax[1], se, "SSIM")):
            a.axhline(ref, color="gray", ls="--", lw=1, label="entrada con ruido")
            a.set_xlabel("D₀ (ciclos/píxel)")
            a.set_ylabel(nom)
        ax[0].legend()
        self.mejor_D0 = {r[0]: float(r[1]) for r in resumen}
        self.mejor_D0_ssim = {r[0]: float(r[3]) for r in resumen}
        mejor = max(resumen, key=lambda r: float(r[2]))
        texto = (f"Imágenes en B/N con ruido gaussiano σ = {self.sigma:g} (PSNR medio de la entrada: {pe:.2f} dB, SSIM {se:.3f}). "
                 f"Un D₀ pequeño elimina ruido pero borra detalle; uno grande conserva detalle y ruido. El mejor PSNR medio lo dio el "
                 f"filtro {mejor[0]} con D₀ = {mejor[1]} ({mejor[2]} dB). Que el óptimo por SSIM no coincida con el óptimo por PSNR muestra "
                 "por qué las métricas se usan junto a la inspección visual.")
        return {"titulo": "2 · Pasabajas: compromiso entre ruido y detalle", "texto": texto,
                "tablas": [{"titulo": "Óptimos (promedio sobre las imágenes)",
                            "columnas": ["Transición", "D₀ óptimo (PSNR)", "PSNR máx (dB)", "D₀ óptimo (SSIM)", "SSIM máx"],
                            "filas": resumen, "csv": csv_n}],
                "figuras": [{"archivo": self.guardar_fig(fig, "pasabajas_vs_D0.png"),
                             "pie": "PSNR y SSIM medios en función de la frecuencia de corte (Butterworth n = 2)."}]}

    def sec_anillado(self, imgs):
        def bordes_aislados(x):
            d = np.abs(np.diff(a_gris(x["img"]).astype(float), axis=1))
            return float(np.mean(d > 100) / (np.mean(d) + 1e-9))   # saltos fuertes vs. textura
        i = max(imgs, key=bordes_aislados)
        g = a_gris(i["img"])
        grad = (np.abs(np.diff(g.astype(float), axis=1)) > 100).sum(axis=1)   # fila con más bordes fuertes
        fila = int(np.argmax(grad[10:-10]) + 10)
        D0 = 0.05
        fig = plt.figure(figsize=(10, 6.2))
        gs = fig.add_gridspec(2, 4, height_ratios=[1, .8])
        salidas = {}
        for c, t in enumerate(["original", "ideal", "butterworth", "gaussiano"]):
            ax = fig.add_subplot(gs[0, c])
            img = g if t == "original" else procesar(g, Parametros(transicion=t, D0=D0, n=2))["salida"]
            salidas[t] = img
            ax.imshow(img, cmap="gray", vmin=0, vmax=255)
            ax.axhline(fila, color="#f5a524", lw=.8, ls="--")
            ax.set_title(t)
            ax.axis("off")
        ax = fig.add_subplot(gs[1, :])
        ax.plot(g[fila], color="gray", lw=1, label="original")
        for t in ["ideal", "butterworth", "gaussiano"]:
            ax.plot(salidas[t][fila], color=COLORES[t], lw=1.2, label=t)
        ax.set_xlabel("columna")
        ax.set_ylabel("nivel de gris")
        ax.legend(ncol=4)

        filas = []
        base = Parametros(modo="gris", sigma_ruido=self.sigma, semilla=self.semilla, transicion="butterworth",
                          D0=self.mejor_D0.get("butterworth", 0.1))
        for n in range(1, 11):
            base.n = n
            m = procesar(g, base)["metricas_salida"]
            filas.append([str(n), f2(m["psnr"]), f2(m["ssim"], 4)])
        cols = ["Orden n", "PSNR (dB)", "SSIM"]
        mejor_n = max(filas, key=lambda f: float(f[1]))[0]
        return {"titulo": "3 · Anillado y orden del Butterworth",
                "texto": f"Imagen «{i['nombre']}» (la de más bordes nítidos en proporción a su textura), D₀ = {D0}. El filtro ideal produce oscilaciones a ambos lados de "
                         "cada borde (fenómeno de Gibbs); el gaussiano no, porque su respuesta al impulso es positiva. El Butterworth pasa de "
                         "parecerse al gaussiano (n bajo) a parecerse al ideal (n alto). "
                         f"En la tabla, con ruido, el mejor PSNR se obtuvo con n = {mejor_n}. El oscurecimiento junto a los bordes de la "
                         "imagen viene del relleno con ceros: cerca del borde el filtro promedia la imagen con el relleno.",
                "tablas": [{"titulo": f"Butterworth con ruido σ = {self.sigma:g}, D₀ = {base.D0}", "columnas": cols, "filas": filas,
                            "csv": self.guardar_csv("butterworth_orden.csv", cols, filas)}],
                "figuras": [{"archivo": self.guardar_fig(fig, "anillado.png"),
                             "pie": f"Resultados y perfil de intensidad sobre la fila {fila} (línea discontinua)."}]}

    def sec_realce(self, imgs):
        def nitidez(x):
            x = x.astype(float)
            return float(np.mean(np.hypot(sobel(x, 0), sobel(x, 1))))
        filas = []
        i0 = imgs[0]
        g0 = a_gris(i0["img"])
        casos = [("pasa altas gaussiano D₀=0.05", Parametros(filtro="pasaaltas", transicion="gaussiano", D0=0.05)),
                 ("high-boost k=0.5", Parametros(filtro="highboost", transicion="gaussiano", D0=0.1, k=0.5)),
                 ("high-boost k=1", Parametros(filtro="highboost", transicion="gaussiano", D0=0.1, k=1.0)),
                 ("high-boost k=2", Parametros(filtro="highboost", transicion="gaussiano", D0=0.1, k=2.0))]
        fig, ax = plt.subplots(1, 5, figsize=(13, 3))
        ax[0].imshow(g0, cmap="gray", vmin=0, vmax=255)
        ax[0].set_title("original")
        for c, (nom, p) in enumerate(casos, start=1):
            ax[c].imshow(procesar(g0, p)["salida"], cmap="gray", vmin=0, vmax=255)
            ax[c].set_title(nom)
        for a in ax:
            a.axis("off")
        for i in imgs:
            g = a_gris(i["img"])
            n0 = nitidez(g)
            for nom, p in casos[1:]:
                out = procesar(g, p)
                sat = float(np.mean((out["salida"] == 0) | (out["salida"] == 255)) * 100)
                filas.append([i["nombre"], nom, f2(nitidez(out["salida"]) / n0), f2(sat, 1), f2(out["metricas_salida"]["ssim"], 3)])
        cols = ["Imagen", "Realce", "Nitidez relativa", "% píxeles saturados", "SSIM vs original"]
        return {"titulo": "4 · Pasa altas y high-boost",
                "texto": "Nitidez = gradiente medio (Sobel) relativo a la original. El high-boost suma k veces el pasa altas: aumenta la nitidez "
                         "pero también satura píxeles en 0 o 255 y amplifica el ruido. Aquí no hay imagen «correcta», así que se evalúa visualmente.",
                "tablas": [{"columnas": cols, "filas": filas, "csv": self.guardar_csv("realce.csv", cols, filas)}],
                "figuras": [{"archivo": self.guardar_fig(fig, "realce.png"), "pie": f"{i0['nombre']}: pasa altas (normalizado) y high-boost."}]}

    def sec_notch(self, imgs):
        filas = []
        for idx, i in enumerate(imgs):
            g = a_gris(i["img"])
            ent = agregar_ruido(g, 0, RUIDO_PERIODICO)
            picos = detectar_picos(ent)
            centros = [(p["u"], p["v"]) for p in picos]
            pn = Parametros(filtro="notch", transicion="gaussiano", centros=centros, radio_notch=0.02, periodicos=RUIDO_PERIODICO)
            on = procesar(g, pn)
            mejor = max((procesar(g, Parametros(transicion="gaussiano", D0=float(d), periodicos=RUIDO_PERIODICO)) for d in np.arange(0.04, 0.26, 0.02)),
                        key=lambda r: r["metricas_salida"]["psnr"])
            me, mn, ml = on["metricas_entrada"], on["metricas_salida"], mejor["metricas_salida"]
            filas.append([i["nombre"], str(len(picos)), "; ".join(f"({p['u']:+.3f}, {p['v']:+.3f})" for p in picos),
                          f2(me["psnr"]), f2(mn["psnr"]), f2(mn["ssim"], 3), f2(ml["psnr"]), f2(ml["ssim"], 3)])
            if idx == 0:
                fig, ax = plt.subplots(1, 5, figsize=(14, 3))
                M, N = g.shape
                L = espectro_log(espectro_centrado(ent.astype(float), False))
                ax[0].imshow(ent, cmap="gray", vmin=0, vmax=255)
                ax[0].set_title("con ruido periódico")
                ax[1].imshow(L, cmap="inferno")
                for p in picos:
                    for s in (1, -1):
                        ax[1].add_patch(plt.Circle((N // 2 + s * p["v"] * N, M // 2 + s * p["u"] * M), 6, fill=False, color="#4cc38a"))
                ax[1].set_title("picos detectados")
                ax[2].imshow(on["H"], cmap="viridis")
                ax[2].set_title("H notch")
                ax[3].imshow(on["salida"], cmap="gray", vmin=0, vmax=255)
                ax[3].set_title(f"notch: {f2(mn['psnr'])} dB")
                ax[4].imshow(mejor["salida"], cmap="gray", vmin=0, vmax=255)
                ax[4].set_title(f"mejor pasabajas: {f2(ml['psnr'])} dB")
                for a in ax:
                    a.axis("off")
                fig_n = self.guardar_fig(fig, "notch.png")
                radios = []
                for rel in (True, False):
                    fila = ["con relleno" if rel else "sin relleno"]
                    for r in (0.01, 0.02, 0.03, 0.05):
                        fila.append(f2(procesar(g, Parametros(filtro="notch", centros=centros, radio_notch=r, relleno=rel,
                                                             periodicos=RUIDO_PERIODICO))["metricas_salida"]["psnr"]))
                    radios.append(fila)
        cols = ["Imagen", "Picos", "Posiciones (u, v) c/p", "PSNR entrada", "PSNR notch", "SSIM notch", "PSNR mejor pasabajas", "SSIM pasabajas"]
        cr = ["", "radio 0.01", "radio 0.02", "radio 0.03", "radio 0.05"]
        ruido = ", ".join(f"A={a:g} en ({u:+g}, {v:+g})" for a, u, v in RUIDO_PERIODICO)
        return {"titulo": "5 · Ruido periódico y filtro notch",
                "texto": f"Ruido senoidal agregado: {ruido}. Los picos se detectan con un umbral explícito de 2,5 sobre el residuo "
                         "log|F| − mediana local (ver notch.py). El notch elimina el ruido casi sin tocar el resto del espectro, mientras que el "
                         "pasabajas tiene que borrar todo el detalle por encima de la frecuencia del ruido.",
                "tablas": [{"columnas": cols, "filas": filas, "csv": self.guardar_csv("notch.csv", cols, filas)},
                           {"titulo": f"PSNR (dB) del notch en «{imgs[0]['nombre']}» según el radio de las muescas", "columnas": cr, "filas": radios,
                            "csv": self.guardar_csv("notch_radio.csv", cr, radios)}],
                "figuras": [{"archivo": fig_n, "pie": "Detección de picos, filtro notch y comparación con el mejor pasabajas gaussiano."}]}

    def sec_equivalencia(self, imgs):
        g = a_gris(imgs[0]["img"]).astype(float)
        filas = []
        for nom, h in equivalencia.NUCLEOS.items():
            r = equivalencia.comparar_nucleo(g, h)
            filas.append([f"núcleo {nom}", "exacta", f"{r['max_abs']:.1e}", f"{r['media_abs']:.1e}"])
        r = equivalencia.comparar_nucleo(g, equivalencia.nucleo_gaussiano(2.0))
        filas.append(["núcleo gaussiano σ=2", "exacta", f"{r['max_abs']:.1e}", f"{r['media_abs']:.1e}"])
        for D0 in (0.03, 0.05, 0.1, 0.2):
            r = equivalencia.comparar_gaussiano(g, D0)
            filas.append([f"H gaussiano D₀={D0} ↔ σ={r['sigma']:.2f}", "muestreo de H", f"{r['max_abs']:.1e}", f"{r['media_abs']:.1e}"])
        from scipy.ndimage import gaussian_filter
        from filtrado.procesamiento.filtros import pasabajas
        from filtrado.procesamiento.fourier import filtrar_canal
        M, N = g.shape
        sin, _ = filtrar_canal(g, pasabajas(M, N, 0.05, "gaussiano"), relleno=False)
        esp = gaussian_filter(g, equivalencia.sigma_equivalente(0.05), mode="constant", truncate=4.0)
        d = np.abs(sin - esp)
        filas.append(["H gaussiano D₀=0.05 SIN relleno", "convolución circular", f"{d.max():.1e}", f"{d.mean():.1e}"])
        cols = ["Comparación", "Tipo", "máx |Δ| (niveles)", "media |Δ|"]
        return {"titulo": "6 · Frecuencia vs. convolución espacial",
                "texto": "Objetivo 3. Para un núcleo espacial dado, multiplicar las DFT con relleno a M+K−1 da exactamente la convolución lineal "
                         "(diferencias de redondeo, ~10⁻¹³). El pasabajas gaussiano definido en frecuencia coincide con una convolución gaussiana "
                         "de σ = 1/(2πD₀) salvo una fracción de nivel de gris; la diferencia crece con D₀ grande (σ pequeño), donde la "
                         "gaussiana espacial muestreada ya no es de banda limitada. Sin relleno aparece el error de la convolución circular en los bordes.",
                "tablas": [{"columnas": cols, "filas": filas, "csv": self.guardar_csv("equivalencia.csv", cols, filas)}], "figuras": []}

    def sec_color(self, imgs):
        colores = [i for i in imgs if i["color"]]
        if not colores:
            return None
        D0 = self.mejor_D0.get("gaussiano", 0.1)

        def croma(ref, img):
            a, b = rgb_a_ycbcr(ref), rgb_a_ycbcr(img)
            return float(np.sqrt(np.mean((a[..., 1:] - b[..., 1:]) ** 2)))

        filas = []
        for i in colores:
            for tarea, base in (("suavizado (ruido σ)", dict(filtro="pasabajas", transicion="gaussiano", D0=D0, sigma_ruido=self.sigma, semilla=self.semilla)),
                                ("high-boost k=2", dict(filtro="highboost", transicion="gaussiano", D0=0.1, k=2.0))):
                for modo in ("rgb", "luminancia"):
                    out = procesar(i["img"], Parametros(modo=modo, **base))
                    m = out["metricas_salida"]
                    filas.append([i["nombre"], tarea, "RGB por canal" if modo == "rgb" else "solo Y (YCbCr)",
                                  f2(m["psnr"]), f2(m["ssim"], 3), f2(croma(out["referencia"], out["salida"]))])
        i0 = colores[0]
        fig, ax = plt.subplots(2, 3, figsize=(10, 6.6))
        ruid = agregar_ruido(i0["img"], self.sigma, (), self.semilla)
        for c, (titulo, img) in enumerate([("con ruido", ruid),
                                           ("pasabajas RGB", procesar(i0["img"], Parametros(modo="rgb", transicion="gaussiano", D0=D0, sigma_ruido=self.sigma, semilla=self.semilla))["salida"]),
                                           ("pasabajas solo Y", procesar(i0["img"], Parametros(modo="luminancia", transicion="gaussiano", D0=D0, sigma_ruido=self.sigma, semilla=self.semilla))["salida"])]):
            ax[0, c].imshow(img)
            ax[0, c].set_title(titulo)
        for c, (titulo, img) in enumerate([("original", i0["img"]),
                                           ("high-boost RGB", procesar(i0["img"], Parametros(modo="rgb", filtro="highboost", transicion="gaussiano", D0=0.1, k=2))["salida"]),
                                           ("high-boost solo Y", procesar(i0["img"], Parametros(modo="luminancia", filtro="highboost", transicion="gaussiano", D0=0.1, k=2))["salida"])]):
            ax[1, c].imshow(img)
            ax[1, c].set_title(titulo)
        for a in ax.ravel():
            a.axis("off")
        cols = ["Imagen", "Tarea", "Modo", "PSNR (dB)", "SSIM", "Error de crominancia (RMS Cb,Cr)"]
        return {"titulo": "7 · Blanco y negro frente a color",
                "texto": "Error de crominancia: diferencia RMS en Cb y Cr frente a la original. Con ruido gaussiano independiente por canal, filtrar "
                         "solo Y deja intacto el ruido de color, así que para suavizar conviene filtrar los tres canales. Para realzar bordes ocurre "
                         "lo contrario: filtrar solo Y conserva los colores, mientras que el realce por canal satura cada canal por separado y "
                         "crea bordes de color falsos.",
                "tablas": [{"columnas": cols, "filas": filas, "csv": self.guardar_csv("color.csv", cols, filas)}],
                "figuras": [{"archivo": self.guardar_fig(fig, "color.png"), "pie": f"{i0['nombre']}: suavizado (D₀ = {D0}) y realce, por canal RGB y solo en la luminancia."}]}
