/*
 * Motor de filtrado en frecuencia que corre en el navegador.
 *
 * Reproduce, con las mismas convenciones, la referencia en Python
 * (filtrado/procesamiento/*.py):
 *   - Imágenes planas por canal, indexadas [fila * N + columna].
 *   - Relleno con ceros a P x Q = 2M x 2N, imagen en la esquina superior izq.
 *   - Espectro centrado (fftshift): frecuencia cero en (P>>1, Q>>1).
 *   - Frecuencias en ciclos/píxel: u = (i - P>>1)/P, v = (k - Q>>1)/Q.
 *
 * FFT: radix-2 iterativa para tamaños potencia de 2 y algoritmo de Bluestein
 * (chirp-z) para cualquier otro tamaño, así no hay que deformar las fotos.
 */

// ───────────────────────────── FFT 1D ─────────────────────────────

const cacheGiros = new Map();
function giros(n) {
  let t = cacheGiros.get(n);
  if (!t) {
    const c = new Float64Array(n >> 1), s = new Float64Array(n >> 1);
    for (let k = 0; k < n >> 1; k++) {
      c[k] = Math.cos((2 * Math.PI * k) / n);
      s[k] = Math.sin((2 * Math.PI * k) / n);
    }
    t = { c, s };
    cacheGiros.set(n, t);
  }
  return t;
}

const esPotencia2 = (n) => n > 0 && (n & (n - 1)) === 0;

/** FFT radix-2 in situ. inversa=true usa exp(+j...) y NO escala. */
function fftRadix2(re, im, inversa) {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      let t = re[i]; re[i] = re[j]; re[j] = t;
      t = im[i]; im[i] = im[j]; im[j] = t;
    }
  }
  const { c, s } = giros(n);
  for (let len = 2; len <= n; len <<= 1) {
    const mitad = len >> 1, paso = n / len;
    for (let i = 0; i < n; i += len) {
      for (let k = 0; k < mitad; k++) {
        const wr = c[k * paso], wi = inversa ? s[k * paso] : -s[k * paso];
        const a = i + k, b = a + mitad;
        const xr = re[b] * wr - im[b] * wi;
        const xi = re[b] * wi + im[b] * wr;
        re[b] = re[a] - xr; im[b] = im[a] - xi;
        re[a] += xr; im[a] += xi;
      }
    }
  }
}

const cacheBluestein = new Map();
function planBluestein(n) {
  let p = cacheBluestein.get(n);
  if (p) return p;
  let m = 1;
  while (m < 2 * n - 1) m <<= 1;
  const wr = new Float64Array(n), wi = new Float64Array(n);
  for (let j = 0; j < n; j++) {
    const ang = (Math.PI * ((j * j) % (2 * n))) / n;   // j² mod 2n: precisión
    wr[j] = Math.cos(ang); wi[j] = -Math.sin(ang);       // w_j = exp(-jπj²/n)
  }
  const Br = new Float64Array(m), Bi = new Float64Array(m);
  Br[0] = wr[0]; Bi[0] = -wi[0];
  for (let j = 1; j < n; j++) {
    Br[j] = Br[m - j] = wr[j];
    Bi[j] = Bi[m - j] = -wi[j];                          // conj(w_j)
  }
  fftRadix2(Br, Bi, false);
  p = { m, wr, wi, Br, Bi, Ar: new Float64Array(m), Ai: new Float64Array(m) };
  cacheBluestein.set(n, p);
  return p;
}

function fftBluestein(re, im, inversa) {
  const n = re.length;
  const { m, wr, wi, Br, Bi, Ar, Ai } = planBluestein(n);
  const sg = inversa ? -1 : 1;  // inversa: conj(FFT(conj(x)))
  Ar.fill(0); Ai.fill(0);
  for (let j = 0; j < n; j++) {
    const xr = re[j], xi = sg * im[j];
    Ar[j] = xr * wr[j] - xi * wi[j];
    Ai[j] = xr * wi[j] + xi * wr[j];
  }
  fftRadix2(Ar, Ai, false);
  for (let k = 0; k < m; k++) {
    const r = Ar[k] * Br[k] - Ai[k] * Bi[k];
    Ai[k] = Ar[k] * Bi[k] + Ai[k] * Br[k];
    Ar[k] = r;
  }
  fftRadix2(Ar, Ai, true);
  for (let k = 0; k < n; k++) {
    const cr = Ar[k] / m, ci = Ai[k] / m;
    re[k] = cr * wr[k] - ci * wi[k];
    im[k] = sg * (cr * wi[k] + ci * wr[k]);
  }
}

export function fft1d(re, im, inversa = false) {
  if (re.length <= 1) return;
  if (esPotencia2(re.length)) fftRadix2(re, im, inversa);
  else fftBluestein(re, im, inversa);
}

// ───────────────────────────── FFT 2D ─────────────────────────────

/** DFT 2D separable in situ (filas y luego columnas). La inversa divide por P·Q. */
export function fft2d(re, im, P, Q, inversa = false) {
  const tr = new Float64Array(Q), ti = new Float64Array(Q);
  for (let r = 0; r < P; r++) {
    const o = r * Q;
    for (let k = 0; k < Q; k++) { tr[k] = re[o + k]; ti[k] = im[o + k]; }
    fft1d(tr, ti, inversa);
    for (let k = 0; k < Q; k++) { re[o + k] = tr[k]; im[o + k] = ti[k]; }
  }
  const cr = new Float64Array(P), ci = new Float64Array(P);
  for (let k = 0; k < Q; k++) {
    for (let r = 0; r < P; r++) { cr[r] = re[r * Q + k]; ci[r] = im[r * Q + k]; }
    fft1d(cr, ci, inversa);
    for (let r = 0; r < P; r++) { re[r * Q + k] = cr[r]; im[r * Q + k] = ci[r]; }
  }
  if (inversa) {
    const e = 1 / (P * Q);
    for (let i = 0; i < P * Q; i++) { re[i] *= e; im[i] *= e; }
  }
}

/** fftshift (desplaz = floor(n/2)) o ifftshift (desplaz = ceil(n/2)). */
function desplazar(a, P, Q, inverso) {
  const dP = inverso ? P - (P >> 1) : P >> 1;
  const dQ = inverso ? Q - (Q >> 1) : Q >> 1;
  const out = new Float64Array(P * Q);
  for (let r = 0; r < P; r++) {
    const rr = ((r + dP) % P) * Q;
    for (let k = 0; k < Q; k++) out[rr + ((k + dQ) % Q)] = a[r * Q + k];
  }
  return out;
}

// ─────────────────────── Espectro y filtrado ───────────────────────

export function tamanoTrabajo(M, N, relleno) {
  return relleno ? [2 * M, 2 * N] : [M, N];
}

/** F(u,v) centrado de un canal (Float64Array M·N). */
export function espectroCentrado(canal, M, N, relleno) {
  const [P, Q] = tamanoTrabajo(M, N, relleno);
  const re = new Float64Array(P * Q), im = new Float64Array(P * Q);
  for (let r = 0; r < M; r++) for (let k = 0; k < N; k++) re[r * Q + k] = canal[r * N + k];
  fft2d(re, im, P, Q, false);
  return { re: desplazar(re, P, Q, false), im: desplazar(im, P, Q, false), P, Q, M, N };
}

export function espectroLog(F, H = null) {
  const n = F.P * F.Q, out = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    const h = H ? H[i] : 1;
    out[i] = Math.log1p(Math.hypot(F.re[i] * h, F.im[i] * h));
  }
  return out;
}

/** g = IDFT{H·F}, recortada a M x N. Devuelve {g, maxImag}. */
export function filtrarEspectro(F, H) {
  const { P, Q, M, N } = F;
  const n = P * Q, gr = new Float64Array(n), gi = new Float64Array(n);
  for (let i = 0; i < n; i++) { gr[i] = F.re[i] * H[i]; gi[i] = F.im[i] * H[i]; }
  const re = desplazar(gr, P, Q, true), im = desplazar(gi, P, Q, true);
  fft2d(re, im, P, Q, true);
  const g = new Float64Array(M * N);
  let maxImag = 0;
  for (let r = 0; r < M; r++)
    for (let k = 0; k < N; k++) {
      g[r * N + k] = re[r * Q + k];
      const a = Math.abs(im[r * Q + k]);
      if (a > maxImag) maxImag = a;
    }
  return { g, maxImag };
}

// ──────────────────────────── Filtros H ────────────────────────────

export function pasabajasDesdeD(D, D0, transicion, n) {
  if (transicion === "ideal") return D <= D0 ? 1 : 0;
  if (transicion === "butterworth") return 1 / (1 + Math.pow(D / D0, 2 * n)); // ec. (3)
  return Math.exp(-(D * D) / (2 * D0 * D0));                                   // ec. (4)
}

/**
 * p = {filtro, transicion, D0, n, k, centros:[[u,v],...], radioNotch}
 * Devuelve Float64Array P·Q, real y simétrica respecto al centro.
 */
export function construirH(P, Q, p) {
  const H = new Float64Array(P * Q);
  const cP = P >> 1, cQ = Q >> 1;
  for (let i = 0; i < P; i++) {
    const u = (i - cP) / P;
    for (let k = 0; k < Q; k++) {
      const v = (k - cQ) / Q;
      let h;
      if (p.filtro === "notch") {
        h = 1;
        for (const [uk, vk] of p.centros) {
          for (const s of [1, -1]) {
            const du = u - s * uk, dv = v - s * vk;
            h *= 1 - pasabajasDesdeD(Math.sqrt(du * du + dv * dv), p.radioNotch, p.transicion, p.n);
          }
        }
      } else {
        const lp = pasabajasDesdeD(Math.sqrt(u * u + v * v), p.D0, p.transicion, p.n);
        if (p.filtro === "pasabajas") h = lp;
        else if (p.filtro === "pasaaltas") h = 1 - lp;
        else h = 1 + p.k * (1 - lp);                    // high-boost
      }
      H[i * Q + k] = h;
    }
  }
  return H;
}

// ───────────────────────────── Color ─────────────────────────────

export const redondear = (x) => Math.floor(x + 0.5);
export const aByte = (x) => Math.min(255, Math.max(0, redondear(x)));

export function rgbAYcbcr(R, G, B) {
  const n = R.length;
  const Y = new Float64Array(n), Cb = new Float64Array(n), Cr = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    const r = R[i], g = G[i], b = B[i];
    Y[i] = 0.299 * r + 0.587 * g + 0.114 * b;
    Cb[i] = 128.0 - 0.168736 * r - 0.331264 * g + 0.5 * b;
    Cr[i] = 128.0 + 0.5 * r - 0.418688 * g - 0.081312 * b;
  }
  return [Y, Cb, Cr];
}

export function ycbcrARgb(Y, Cb, Cr) {
  const n = Y.length;
  const R = new Float64Array(n), G = new Float64Array(n), B = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    const cb = Cb[i] - 128.0, cr = Cr[i] - 128.0;
    R[i] = Y[i] + 1.402 * cr;
    G[i] = Y[i] - 0.344136 * cb - 0.714136 * cr;
    B[i] = Y[i] + 1.772 * cb;
  }
  return [R, G, B];
}

export function aGris(img) {
  if (img.canales.length === 1) return img;
  const [R, G, B] = img.canales, n = R.length, Y = new Uint8Array(n);
  for (let i = 0; i < n; i++) Y[i] = aByte(0.299 * R[i] + 0.587 * G[i] + 0.114 * B[i]);
  return { M: img.M, N: img.N, canales: [Y] };
}

// ───────────────────────────── Ruido ─────────────────────────────

function mulberry32(a) {
  return function () {
    a |= 0; a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Ruido gaussiano (σ) y periódico [[A,u0,v0],...]; resultado cuantizado a 8 bits. */
export function agregarRuido(img, sigma = 0, periodicos = [], semilla = 0) {
  const { M, N } = img, azar = mulberry32(semilla + 1);
  const normal = () => {
    let u = 0; while (u === 0) u = azar();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * azar());
  };
  const patron = new Float64Array(M * N);
  for (const [A, u0, v0] of periodicos)
    for (let r = 0; r < M; r++)
      for (let k = 0; k < N; k++) patron[r * N + k] += A * Math.sin(2 * Math.PI * (u0 * r + v0 * k));
  const canales = img.canales.map((c) => {
    const out = new Uint8Array(M * N);
    for (let i = 0; i < M * N; i++) out[i] = aByte(c[i] + (sigma > 0 ? sigma * normal() : 0) + patron[i]);
    return out;
  });
  return { M, N, canales };
}

// ──────────────────────────── Métricas ────────────────────────────

export function mse(a, b) {
  let s = 0, n = 0;
  for (let c = 0; c < a.canales.length; c++) {
    const x = a.canales[c], y = b.canales[c];
    for (let i = 0; i < x.length; i++) { const d = x[i] - y[i]; s += d * d; }
    n += x.length;
  }
  return s / n;
}

export function psnr(a, b) {
  const e = mse(a, b);
  return e === 0 ? Infinity : 10 * Math.log10((255 * 255) / e);
}

/** Índice con reflexión de medio píxel (modo 'reflect' de scipy.ndimage). */
function reflejar(i, n) {
  while (i < 0 || i >= n) i = i < 0 ? -i - 1 : 2 * n - i - 1;
  return i;
}

/** Convolución separable con núcleo 1D w (radio r); borde 'reflect' o 'cero'. */
export function convSeparable(x, M, N, w, borde = "reflect") {
  const r = (w.length - 1) >> 1, tmp = new Float64Array(M * N), out = new Float64Array(M * N);
  for (let f = 0; f < M; f++)                  // eje 0 (filas), como scipy
    for (let k = 0; k < N; k++) {
      let s = 0;
      for (let j = -r; j <= r; j++) {
        let ff = f + j;
        if (ff < 0 || ff >= M) { if (borde === "cero") continue; ff = reflejar(ff, M); }
        s += w[j + r] * x[ff * N + k];
      }
      tmp[f * N + k] = s;
    }
  for (let f = 0; f < M; f++)
    for (let k = 0; k < N; k++) {
      let s = 0;
      for (let j = -r; j <= r; j++) {
        let kk = k + j;
        if (kk < 0 || kk >= N) { if (borde === "cero") continue; kk = reflejar(kk, N); }
        s += w[j + r] * tmp[f * N + kk];
      }
      out[f * N + k] = s;
    }
  return out;
}

export function nucleoGaussiano1d(sigma, truncar) {
  const r = Math.floor(truncar * sigma + 0.5), w = new Float64Array(2 * r + 1);
  let s = 0;
  for (let x = -r; x <= r; x++) { w[x + r] = Math.exp((-0.5 / (sigma * sigma)) * x * x); s += w[x + r]; }
  for (let i = 0; i < w.length; i++) w[i] /= s;
  return w;
}

function ssimCanal(x8, y8, M, N) {
  const sigma = 1.5, w = nucleoGaussiano1d(sigma, 3.5), pad = (w.length - 1) >> 1;
  const n = M * N, x = Float64Array.from(x8), y = Float64Array.from(y8);
  const xx = new Float64Array(n), yy = new Float64Array(n), xy = new Float64Array(n);
  for (let i = 0; i < n; i++) { xx[i] = x[i] * x[i]; yy[i] = y[i] * y[i]; xy[i] = x[i] * y[i]; }
  const f = (a) => convSeparable(a, M, N, w, "reflect");
  const ux = f(x), uy = f(y), uxx = f(xx), uyy = f(yy), uxy = f(xy);
  const C1 = (0.01 * 255) ** 2, C2 = (0.03 * 255) ** 2;
  let s = 0, cnt = 0;
  for (let r = pad; r < M - pad; r++)
    for (let k = pad; k < N - pad; k++) {
      const i = r * N + k;
      const vx = uxx[i] - ux[i] * ux[i], vy = uyy[i] - uy[i] * uy[i], vxy = uxy[i] - ux[i] * uy[i];
      s += ((2 * ux[i] * uy[i] + C1) * (2 * vxy + C2)) /
           ((ux[i] * ux[i] + uy[i] * uy[i] + C1) * (vx + vy + C2));
      cnt++;
    }
  return s / cnt;
}

/** SSIM (Wang et al. 2004), ventana gaussiana σ=1.5 de 11x11; en color, promedio de canales. */
export function ssim(a, b) {
  let s = 0;
  for (let c = 0; c < a.canales.length; c++) s += ssimCanal(a.canales[c], b.canales[c], a.M, a.N);
  return s / a.canales.length;
}

export function metricas(ref, img) {
  return { mse: mse(ref, img), psnr: psnr(ref, img), ssim: ssim(ref, img) };
}

// ───────────────────── Detección de picos (notch) ─────────────────────

function filtroVentana(a, M, N, tam, op) {
  const r = tam >> 1, out = new Float64Array(M * N), buf = new Float64Array(tam * tam);
  for (let f = 0; f < M; f++)
    for (let k = 0; k < N; k++) {
      let c = 0;
      for (let df = -r; df <= r; df++) {
        const ff = reflejar(f + df, M) * N;
        for (let dk = -r; dk <= r; dk++) buf[c++] = a[ff + reflejar(k + dk, N)];
      }
      if (op === "max") { let m = -Infinity; for (let j = 0; j < c; j++) if (buf[j] > m) m = buf[j]; out[f * N + k] = m; }
      else { buf.sort(); out[f * N + k] = buf[c >> 1]; }
    }
  return out;
}

/**
 * Igual que notch.detectar_picos en Python: ventana de Hann, residuo
 * L - mediana7x7(L) > umbral, máximo local 5x5, D > rMin, opcionalmente fuera
 * de los ejes, un representante por par simétrico y supresión de no máximos.
 */
export function detectarPicos(canal, M, N, { umbral = 2.5, rMin = 0.04, ignorarEjes = true, maxPicos = 8, separacion = 0.03 } = {}) {
  let media = 0;
  for (let i = 0; i < M * N; i++) media += canal[i];
  media /= M * N;
  const x = new Float64Array(M * N);
  for (let f = 0; f < M; f++) {
    const wf = 0.5 - 0.5 * Math.cos((2 * Math.PI * f) / M);
    for (let k = 0; k < N; k++) {
      const wc = 0.5 - 0.5 * Math.cos((2 * Math.PI * k) / N);
      x[f * N + k] = (canal[f * N + k] - media) * wf * wc;
    }
  }
  const L = espectroLog(espectroCentrado(x, M, N, false));
  const B = filtroVentana(L, M, N, 7, "mediana");
  const Mx = filtroVentana(L, M, N, 5, "max");
  const cM = M >> 1, cN = N >> 1, cand = [];
  for (let f = 0; f < M; f++)
    for (let k = 0; k < N; k++) {
      const i = f - cM, j = k - cN, idx = f * N + k;
      const u = i / M, v = j / N, R = L[idx] - B[idx];
      if (!(R > umbral) || L[idx] !== Mx[idx]) continue;
      if (Math.sqrt(u * u + v * v) <= rMin) continue;
      if (!(i > 0 || (i === 0 && j > 0))) continue;
      if (ignorarEjes && (Math.abs(i) <= 1 || Math.abs(j) <= 1)) continue;
      cand.push({ u, v, residuo: R });
    }
  cand.sort((a, b) => b.residuo - a.residuo || a.u - b.u || a.v - b.v);
  const elegidos = [];
  for (const p of cand) {
    const lejos = elegidos.every((q) =>
      Math.min(Math.hypot(p.u - q.u, p.v - q.v), Math.hypot(p.u + q.u, p.v + q.v)) > separacion);
    if (lejos) elegidos.push(p);
    if (elegidos.length === maxPicos) break;
  }
  return elegidos;
}

// ─────────────────────────── Flujo completo ───────────────────────────

export function referencia(img, modo) {
  return modo === "gris" ? aGris(img) : img;
}

/**
 * Pasos (i)-(iv): entrada con ruido, canales a filtrar y sus espectros.
 * Se separa del filtrado para no repetir la FFT directa al mover un control
 * del filtro.
 */
export function prepararEntrada(img, p) {
  const ref = referencia(img, p.modo);
  const entrada = agregarRuido(ref, p.sigmaRuido || 0, p.periodicos || [], p.semilla || 0);
  const { M, N } = entrada, color = entrada.canales.length === 3;
  let canales, ycc = null;
  if (!color) canales = [Float64Array.from(entrada.canales[0])];
  else if (p.modo === "luminancia") { ycc = rgbAYcbcr(...entrada.canales); canales = [ycc[0]]; }
  else canales = entrada.canales.map((c) => Float64Array.from(c));
  const espectros = canales.map((c) => espectroCentrado(c, M, N, p.relleno));
  // Espectro a mostrar: el del canal filtrado (gris o Y); en RGB, el de la luminancia.
  let Fvis = espectros[0];
  if (color && p.modo === "rgb") Fvis = espectroCentrado(rgbAYcbcr(...entrada.canales)[0], M, N, p.relleno);
  return { ref, entrada, M, N, color, canales, ycc, espectros, Fvis, P: Fvis.P, Q: Fvis.Q };
}

export function ajusteEfectivo(p) {
  return p.ajuste && p.ajuste !== "auto" ? p.ajuste : p.filtro === "pasaaltas" ? "normalizar" : "recortar";
}

/** Pasos (v)-(vi): H, producto, inversa, recorte y ajuste a 0..255. */
export function aplicarFiltro(prep, p) {
  const { M, N, P, Q, color } = prep;
  const H = construirH(P, Q, p);
  let maxImag = 0;
  const crudos = prep.espectros.map((F) => {
    const r = filtrarEspectro(F, H);
    maxImag = Math.max(maxImag, r.maxImag);
    return r.g;
  });
  let aj = crudos;
  if (ajusteEfectivo(p) === "normalizar") {
    let lo = Infinity, hi = -Infinity;
    for (const c of crudos) for (let i = 0; i < c.length; i++) { if (c[i] < lo) lo = c[i]; if (c[i] > hi) hi = c[i]; }
    const e = hi > lo ? 255 / (hi - lo) : 0;
    aj = crudos.map((c) => c.map((x) => (x - lo) * e));
  }
  const cuant = (a) => Uint8Array.from(a, aByte);
  let salida;
  if (!color) salida = { M, N, canales: [cuant(aj[0])] };
  else if (p.modo === "luminancia") salida = { M, N, canales: ycbcrARgb(aj[0], prep.ycc[1], prep.ycc[2]).map(cuant) };
  else salida = { M, N, canales: aj.map(cuant) };
  return {
    H, crudos, salida, maxImag,
    espectroLog: espectroLog(prep.Fvis),
    espectroFiltradoLog: espectroLog(prep.Fvis, H),
    metricasEntrada: metricas(prep.ref, prep.entrada),
    metricasSalida: metricas(prep.ref, salida),
  };
}

export function procesar(img, p) {
  const prep = prepararEntrada(img, p);
  return { prep, ...aplicarFiltro(prep, p) };
}

/** Objetivo 3 en el navegador: pasabajas gaussiano vs convolución espacial σ = 1/(2πD0). */
export function equivalenciaGaussiana(canal, M, N, D0, gFrecuencia) {
  const sigma = 1 / (2 * Math.PI * D0);
  const gEsp = convSeparable(canal, M, N, nucleoGaussiano1d(sigma, 4.0), "cero");
  let max = 0, media = 0;
  for (let i = 0; i < M * N; i++) {
    const d = Math.abs(gEsp[i] - gFrecuencia[i]);
    if (d > max) max = d;
    media += d;
  }
  return { sigma, maxAbs: max, mediaAbs: media / (M * N), gEspacial: gEsp };
}
