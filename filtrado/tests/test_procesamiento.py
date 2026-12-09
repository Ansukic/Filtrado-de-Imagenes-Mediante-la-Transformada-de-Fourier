import json
import math

import numpy as np
from django.test import SimpleTestCase
from django.urls import reverse
from skimage.metrics import structural_similarity

from filtrado.procesamiento import equivalencia, filtros, metricas
from filtrado.procesamiento.casos import CASOS, cargar_ejemplo
from filtrado.procesamiento.color import rgb_a_ycbcr, ycbcr_a_rgb
from filtrado.procesamiento.fourier import espectro_centrado, filtrar_canal, malla_frecuencias
from filtrado.procesamiento.notch import detectar_picos
from filtrado.procesamiento.pipeline import Parametros, procesar
from filtrado.procesamiento.ruido import agregar_ruido


class FourierTests(SimpleTestCase):
    def setUp(self):
        self.img = cargar_ejemplo("camara")

    def test_parseval(self):
        f = self.img.astype(float)
        F = espectro_centrado(f, relleno=False)
        self.assertAlmostEqual(np.sum(f ** 2), np.sum(np.abs(F) ** 2) / f.size, delta=1e-6 * np.sum(f ** 2))

    def test_centro_es_valor_medio(self):
        f = self.img.astype(float)
        F = espectro_centrado(f, relleno=True)
        P, Q = F.shape
        self.assertAlmostEqual(F[P // 2, Q // 2].real, f.sum(), places=4)

    def test_H_simetrica_y_resultado_real(self):
        for nombre in ("pasabajas", "pasaaltas", "highboost"):
            for t in filtros.TRANSICIONES:
                H = filtros.construir_H(64, 64, nombre, t, 0.1, 2, 1.5)
                # H(u,v) = H(-u,-v): índice i <-> (P - i) % P en el arreglo centrado (P par)
                Hs = np.roll(H[::-1, ::-1], (1, 1), axis=(0, 1))
                np.testing.assert_allclose(H, Hs, atol=1e-12)
        _, im = filtrar_canal(self.img, filtros.pasabajas(512, 512, 0.1, "ideal"), relleno=True)
        self.assertLess(im, 1e-9)

    def test_pasaaltas_complemento(self):
        lp = filtros.pasabajas(32, 32, 0.2, "butterworth", 3)
        hp = filtros.pasaaltas(32, 32, 0.2, "butterworth", 3)
        np.testing.assert_allclose(lp + hp, 1.0)

    def test_H_unitaria_devuelve_la_imagen(self):
        g, _ = filtrar_canal(self.img, np.ones((512, 512)), relleno=True)
        np.testing.assert_allclose(g, self.img, atol=1e-9)

    def test_ruido_periodico_da_picos_en_su_frecuencia(self):
        ent = agregar_ruido(self.img, 0, [(30, 0.125, 0.25)])
        picos = detectar_picos(ent)
        self.assertTrue(any(abs(p["u"] - 0.125) < 0.01 and abs(p["v"] - 0.25) < 0.01 for p in picos))
        self.assertEqual(detectar_picos(self.img), [])

    def test_notch_mejora_psnr(self):
        per = [(30, 0.12, 0.2)]
        ent = agregar_ruido(self.img, 0, per)
        centros = [(p["u"], p["v"]) for p in detectar_picos(ent)]
        out = procesar(self.img, Parametros(filtro="notch", centros=centros, periodicos=per))
        self.assertGreater(out["metricas_salida"]["psnr"], out["metricas_entrada"]["psnr"] + 8)

    def test_malla_en_ciclos_por_pixel(self):
        U, V = malla_frecuencias(8, 8)
        self.assertEqual(U[0, 0], -0.5)
        self.assertEqual(U[4, 4], 0.0)


class EquivalenciaTests(SimpleTestCase):
    def test_convolucion_exacta(self):
        f = cargar_ejemplo("ladrillo").astype(float)
        for h in equivalencia.NUCLEOS.values():
            self.assertLess(equivalencia.comparar_nucleo(f, h)["max_abs"], 1e-9)

    def test_gaussiano_equivalente(self):
        f = cargar_ejemplo("camara").astype(float)
        self.assertLess(equivalencia.comparar_gaussiano(f, 0.05)["max_abs"], 0.1)


class MetricasTests(SimpleTestCase):
    def test_ssim_igual_a_scikit_image(self):
        a = cargar_ejemplo("gato")
        b = agregar_ruido(a, 15, semilla=3)
        ref = structural_similarity(a, b, gaussian_weights=True, sigma=1.5, use_sample_covariance=False,
                                    data_range=255, channel_axis=-1)
        self.assertAlmostEqual(metricas.ssim(a, b), ref, places=10)

    def test_psnr(self):
        a = np.zeros((4, 4))
        self.assertTrue(math.isinf(metricas.psnr(a, a)))
        self.assertAlmostEqual(metricas.psnr(a, a + 1), 10 * math.log10(255 ** 2), places=10)

    def test_ycbcr_ida_y_vuelta(self):
        rgb = cargar_ejemplo("astronauta").astype(float)
        np.testing.assert_allclose(ycbcr_a_rgb(rgb_a_ycbcr(rgb)), rgb, atol=1e-3)


class VistasTests(SimpleTestCase):
    def test_paginas(self):
        for nombre in ("inicio", "laboratorio", "verificacion", "experimentos", "acerca"):
            self.assertEqual(self.client.get(reverse(f"filtrado:{nombre}")).status_code, 200)

    def test_api_referencia(self):
        r = self.client.get(reverse("filtrado:api_referencia", args=["lp_ideal"]))
        self.assertEqual(r.status_code, 200)
        d = json.loads(r.content)
        self.assertEqual((d["P"], d["Q"]), (512, 512))
        self.assertEqual(len(d["crudos"]), 1)
        self.assertEqual(self.client.get("/api/referencia/no-existe/").status_code, 404)
        self.assertEqual(len(self.client.get(reverse("filtrado:api_casos")).json()["casos"]), len(CASOS))
