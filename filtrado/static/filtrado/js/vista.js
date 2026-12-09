/* Utilidades de dibujo compartidas por las páginas. */

function lut(paradas) {
  const hex = (h) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16));
  const cols = paradas.map(hex), t = new Uint8ClampedArray(256 * 3);
  for (let i = 0; i < 256; i++) {
    const x = (i / 255) * (cols.length - 1), a = Math.min(cols.length - 2, Math.floor(x)), f = x - a;
    for (let c = 0; c < 3; c++) t[i * 3 + c] = cols[a][c] + (cols[a + 1][c] - cols[a][c]) * f;
  }
  return t;
}

export const MAPAS = {
  inferno: lut(["#000004", "#1b0c41", "#4a0c6b", "#781c6d", "#a52c60", "#cf4446", "#ed6925", "#fb9b06", "#fcffa4"]),
  viridis: lut(["#440154", "#3b528b", "#21918c", "#5ec962", "#fde725"]),
  gris: lut(["#000000", "#ffffff"]),
};

/** Dibuja una imagen {M, N, canales:[Uint8Array]} (1 o 3 canales). */
export function dibujarImagen(canvas, img) {
  const { M, N } = img;
  canvas.width = N; canvas.height = M;
  const ctx = canvas.getContext("2d"), d = ctx.createImageData(N, M);
  const [a, b = a, c = a] = img.canales;
  for (let i = 0; i < M * N; i++) {
    d.data[4 * i] = a[i]; d.data[4 * i + 1] = b[i]; d.data[4 * i + 2] = c[i]; d.data[4 * i + 3] = 255;
  }
  ctx.putImageData(d, 0, 0);
}

/** Dibuja un arreglo real P x Q con un mapa de color, escalado entre min y max. */
export function dibujarMapa(canvas, arr, P, Q, { mapa = "inferno", min = null, max = null } = {}) {
  canvas.width = Q; canvas.height = P;
  let lo = min, hi = max;
  if (lo === null || hi === null) {
    let a = Infinity, b = -Infinity;
    for (let i = 0; i < arr.length; i++) { if (arr[i] < a) a = arr[i]; if (arr[i] > b) b = arr[i]; }
    if (lo === null) lo = a;
    if (hi === null) hi = b;
  }
  const e = hi > lo ? 255 / (hi - lo) : 0, t = MAPAS[mapa];
  const ctx = canvas.getContext("2d"), d = ctx.createImageData(Q, P);
  for (let i = 0; i < P * Q; i++) {
    const j = Math.max(0, Math.min(255, Math.round((arr[i] - lo) * e))) * 3;
    d.data[4 * i] = t[j]; d.data[4 * i + 1] = t[j + 1]; d.data[4 * i + 2] = t[j + 2]; d.data[4 * i + 3] = 255;
  }
  ctx.putImageData(d, 0, 0);
  return { lo, hi };
}

export function maximo(arr) {
  let m = -Infinity;
  for (let i = 0; i < arr.length; i++) if (arr[i] > m) m = arr[i];
  return m;
}

/** Gráfica de líneas simple. series: [{datos, color, nombre, ancho}] */
export function graficar(canvas, series, { ymin = 0, ymax = 255, etiquetaX = "", etiquetaY = "" } = {}) {
  const dpr = window.devicePixelRatio || 1;
  const W = canvas.clientWidth || 600, Hc = canvas.clientHeight || 220;
  canvas.width = W * dpr; canvas.height = Hc * dpr;
  const ctx = canvas.getContext("2d");
  ctx.scale(dpr, dpr);
  const m = { i: 44, d: 12, s: 12, b: 30 }, w = W - m.i - m.d, h = Hc - m.s - m.b;
  const estilo = getComputedStyle(document.documentElement);
  const tenue = estilo.getPropertyValue("--linea").trim() || "#333", texto = estilo.getPropertyValue("--texto-2").trim() || "#999";
  ctx.clearRect(0, 0, W, Hc);
  ctx.font = "11px ui-monospace, SFMono-Regular, Menlo, monospace";
  ctx.fillStyle = texto; ctx.strokeStyle = tenue; ctx.lineWidth = 1;
  const n = series[0]?.datos.length || 1;
  const X = (i) => m.i + (i / Math.max(1, n - 1)) * w, Y = (y) => m.s + h - ((y - ymin) / (ymax - ymin)) * h;
  for (let k = 0; k <= 4; k++) {
    const y = ymin + ((ymax - ymin) * k) / 4, py = Y(y);
    ctx.beginPath(); ctx.moveTo(m.i, py); ctx.lineTo(m.i + w, py); ctx.stroke();
    ctx.textAlign = "right"; ctx.fillText(Math.round(y), m.i - 6, py + 4);
  }
  ctx.textAlign = "center";
  for (let k = 0; k <= 4; k++) { const i = Math.round(((n - 1) * k) / 4); ctx.fillText(i, X(i), m.s + h + 16); }
  if (etiquetaX) { ctx.textAlign = "right"; ctx.fillText(etiquetaX, m.i + w, m.s + h + 28); }
  if (etiquetaY) { ctx.textAlign = "left"; ctx.fillText(etiquetaY, m.i + 4, m.s + 10); }
  for (const s of series) {
    ctx.strokeStyle = s.color; ctx.lineWidth = s.ancho || 1.5; ctx.setLineDash(s.guiones || []);
    ctx.beginPath();
    s.datos.forEach((y, i) => (i ? ctx.lineTo(X(i), Y(y)) : ctx.moveTo(X(i), Y(y))));
    ctx.stroke();
  }
  ctx.setLineDash([]);
}

export const fmt = (x, d = 2) =>
  x === null || x === undefined || Number.isNaN(x) ? "—" : !isFinite(x) ? "∞" : Math.abs(x) < 1e-3 && x !== 0 ? x.toExponential(1) : x.toFixed(d);

/** Carga una imagen (URL o File) y la reduce a lado mayor = lado, conservando proporción. */
export function cargarImagen(fuente, lado = 256) {
  return new Promise((resolve, reject) => {
    const im = new Image();
    im.onload = () => {
      const s = Math.min(1, lado / Math.max(im.naturalWidth, im.naturalHeight));
      const N = Math.max(8, Math.round(im.naturalWidth * s)), M = Math.max(8, Math.round(im.naturalHeight * s));
      const c = document.createElement("canvas");
      c.width = N; c.height = M;
      const ctx = c.getContext("2d", { willReadFrequently: true });
      ctx.imageSmoothingEnabled = true; ctx.imageSmoothingQuality = "high";
      ctx.drawImage(im, 0, 0, N, M);
      const d = ctx.getImageData(0, 0, N, M).data;
      const R = new Uint8Array(M * N), G = new Uint8Array(M * N), B = new Uint8Array(M * N);
      let gris = true;
      for (let i = 0; i < M * N; i++) {
        R[i] = d[4 * i]; G[i] = d[4 * i + 1]; B[i] = d[4 * i + 2];
        if (gris && (R[i] !== G[i] || G[i] !== B[i])) gris = false;
      }
      if (typeof fuente !== "string") URL.revokeObjectURL(im.src);
      resolve(gris ? { M, N, canales: [R], color: false } : { M, N, canales: [R, G, B], color: true });
    };
    im.onerror = () => reject(new Error("No se pudo leer la imagen"));
    im.src = typeof fuente === "string" ? fuente : URL.createObjectURL(fuente);
  });
}
