/*
 * Compara el motor JS con un resultado de referencia calculado en Python
 * (NumPy). Se usa en la página /verificacion/ y en pruebas/verificar_motor.mjs.
 */
import { procesar, detectarPicos, rgbAYcbcr, agregarRuido, referencia } from "./motor.js";

export function decodificar({ dtype, datos }) {
  const bin = typeof atob === "function" ? atob(datos) : Buffer.from(datos, "base64").toString("binary");
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return dtype === "u1" ? bytes : new Float64Array(bytes.buffer);
}

function difMax(a, b) {
  let m = 0, ref = 0;
  for (let i = 0; i < a.length; i++) {
    m = Math.max(m, Math.abs(a[i] - b[i]));
    ref = Math.max(ref, Math.abs(b[i]));
  }
  return { abs: m, rel: ref > 0 ? m / ref : m };
}

export function compararCaso(d) {
  const img = { M: d.M, N: d.N, canales: d.imagen.map(decodificar) };
  const p = { ...d.params, semilla: 0 };
  const t0 = performance.now();
  let picosJs = null;
  if (p.filtro === "notch") {
    const ent = agregarRuido(referencia(img, p.modo), 0, p.periodicos);
    const canal = ent.canales.length === 1 ? Float64Array.from(ent.canales[0]) : rgbAYcbcr(...ent.canales)[0];
    picosJs = detectarPicos(canal, d.M, d.N);
    p.centros = picosJs.map((q) => [q.u, q.v]);
  }
  const r = procesar(img, p);
  const ms = performance.now() - t0;

  const H = difMax(r.H, decodificar(d.H));
  const esp = difMax(r.espectroLog, decodificar(d.espectro_log));
  let crudo = { abs: 0, rel: 0 };
  d.crudos.forEach((c, i) => {
    const x = difMax(r.crudos[i], decodificar(c));
    crudo = { abs: Math.max(crudo.abs, x.abs), rel: Math.max(crudo.rel, x.rel) };
  });
  let pixDistintos = 0, pixMax = 0;
  d.salida.forEach((c, i) => {
    const ref = decodificar(c), js = r.salida.canales[i];
    for (let j = 0; j < ref.length; j++) {
      const dd = Math.abs(ref[j] - js[j]);
      if (dd) pixDistintos++;
      pixMax = Math.max(pixMax, dd);
    }
  });
  const m = (a, b) => (a === null || b === null ? (a === b || (a === null && !isFinite(b)) ? 0 : NaN) : Math.abs(a - b));
  const met = {
    mse: m(r.metricasSalida.mse, d.metricas_salida.mse),
    psnr: m(isFinite(r.metricasSalida.psnr) ? r.metricasSalida.psnr : null, d.metricas_salida.psnr),
    ssim: m(r.metricasSalida.ssim, d.metricas_salida.ssim),
  };
  let picosIguales = null;
  if (d.picos) {
    picosIguales = picosJs.length === d.picos.length &&
      picosJs.every((q, i) => Math.abs(q.u - d.picos[i].u) < 1e-12 && Math.abs(q.v - d.picos[i].v) < 1e-12);
  }
  const ok = H.abs < 1e-12 && esp.abs < 1e-9 && crudo.abs < 1e-8 && pixMax <= 1 &&
    met.mse < 1e-6 && met.ssim < 1e-9 && (picosIguales !== false);
  return { caso: d.caso, titulo: d.titulo, ms, H, esp, crudo, pixDistintos, pixMax, met, picosJs, picosIguales,
           maxImagJs: r.maxImag, maxImagPy: d.max_imag, ok, resultado: r };
}
