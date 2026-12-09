import { prepararEntrada, aplicarFiltro, procesar, espectroCentrado, espectroLog, filtrarEspectro, aByte } from "./motor.js";
import { dibujarImagen, dibujarMapa, cargarImagen, maximo } from "./vista.js";

const RUTA = (n) => `${window.STATIC_URL}filtrado/ejemplos/${n}.png`;
const $ = (s, r = document) => r.querySelector(s);
const num = (x, d = 3) => x.toFixed(d).replace(".", ",");

// ───────────── Hero y proceso paso a paso ─────────────

const demo = { transicion: "gaussiano", D0: 0.08 };
let prepDemo = null;

const TEXTO_FILTRO = {
  ideal: "Pasabajas ideal: H = 1 si D(u, v) ≤ D₀ y 0 en otro caso. El corte abrupto equivale en el espacio a una función tipo sinc con lóbulos que producen anillos junto a los bordes (fenómeno de Gibbs).",
  butterworth: "Pasabajas Butterworth: H = 1 / [1 + (D/D₀)^{2n}], ec. (3). La transición es gradual y su pendiente crece con el orden n; con n = 2 casi no hay anillado.",
  gaussiano: "Pasabajas gaussiano: H = exp(−D² / 2D₀²), ec. (4). Su respuesta al impulso también es gaussiana, siempre positiva, así que no produce anillos.",
};

function parametrosDemo() {
  return { modo: "gris", relleno: true, filtro: "pasabajas", transicion: demo.transicion, D0: demo.D0, n: 2, k: 1, centros: [], radioNotch: 0.02, ajuste: "recortar" };
}

function rellenoVisible(img, P, Q) {
  const a = new Float64Array(P * Q);
  for (let r = 0; r < img.M; r++) for (let k = 0; k < img.N; k++) a[r * Q + k] = img.canales[0][r * img.N + k];
  return a;
}

function actualizarDemo() {
  const p = parametrosDemo();
  const r = aplicarFiltro(prepDemo, p);
  const { P, Q, entrada } = prepDemo;
  const maxEsp = maximo(r.espectroLog);
  // Hero
  dibujarImagen($('[data-hero="imagen"]'), entrada);
  dibujarMapa($('[data-hero="espectro"]'), r.espectroLog, P, Q, { min: 0, max: maxEsp });
  dibujarMapa($('[data-hero="filtro"]'), r.H, P, Q, { mapa: "viridis", min: 0, max: 1 });
  dibujarImagen($('[data-hero="resultado"]'), r.salida);
  $('[data-hero="filtro"]').nextElementSibling.textContent = `H(u, v) · pasabajas ${demo.transicion}`;
  // Flujo
  dibujarMapa($('[data-c="imagen"]'), rellenoVisible(entrada, P, Q), P, Q, { mapa: "gris", min: 0, max: 255 });
  dibujarMapa($('[data-c="espectro"]'), r.espectroLog, P, Q, { min: 0, max: maxEsp });
  dibujarMapa($('[data-c="filtrado"]'), r.espectroFiltradoLog, P, Q, { min: 0, max: maxEsp });
  dibujarImagen($('[data-c="resultado"]'), r.salida);
  $("#texto-filtro").textContent = TEXTO_FILTRO[demo.transicion];
  $("#texto-anillado").textContent =
    demo.transicion === "ideal"
      ? `Con el filtro ideal fíjate en los halos paralelos a los bordes del fotógrafo: es el anillado. Parte imaginaria máxima en esta ejecución: ${r.maxImag.toExponential(1)}.`
      : `Parte imaginaria máxima en esta ejecución: ${r.maxImag.toExponential(1)}. Prueba el filtro ideal para ver el anillado.`;
  $("#d0-demo-val").textContent = `${num(demo.D0)} ciclos/píxel`;
}

function elegirPaso(i) {
  document.querySelectorAll(".paso").forEach((e) => e.classList.toggle("activo", +e.dataset.paso === i));
  document.querySelectorAll("[data-texto]").forEach((e) => (e.hidden = +e.dataset.texto !== i));
}

// ───────────── Galería de patrones ─────────────

const T = 128;
function sintetica(fn) {
  const a = new Float64Array(T * T);
  for (let r = 0; r < T; r++) for (let k = 0; k < T; k++) a[r * T + k] = fn(r - T / 2, k - T / 2, r, k);
  return a;
}
const seno = (u, v) => (y, x, r, k) => 127.5 + 100 * Math.sin(2 * Math.PI * (u * r + v * k));
const rot = (ang, w, h) => (y, x) => {
  const c = Math.cos(ang), s = Math.sin(ang), xr = c * x + s * y, yr = -s * x + c * y;
  return Math.abs(xr) <= w / 2 && Math.abs(yr) <= h / 2 ? 255 : 0;
};

const PATRONES = [
  { id: "sh", nombre: "Seno horizontal", fn: seno(0, 0.0625),
    texto: "Franjas verticales: la intensidad cambia solo a lo largo de x, con 0,0625 ciclos/píxel (8 franjas en 128 píxeles). El espectro tiene el punto central (el valor medio) y dos puntos sobre el eje horizontal en ±0,0625. Un seno puro es un par de impulsos simétricos." },
  { id: "sv", nombre: "Seno vertical", fn: seno(0.1, 0),
    texto: "Franjas horizontales con 0,1 ciclos/píxel: los dos puntos aparecen ahora sobre el eje vertical, un poco más lejos del centro porque la frecuencia es mayor." },
  { id: "sd", nombre: "Seno diagonal", fn: seno(0.08, 0.12),
    texto: "Franjas inclinadas: los picos están en (±0,08, ±0,12). La recta que los une es perpendicular a las franjas. Este es el aspecto del ruido periódico que elimina el filtro notch." },
  { id: "rj", nombre: "Malla", fn: (y, x, r, k) => 127.5 + 60 * Math.sin(2 * Math.PI * 0.125 * r) + 60 * Math.sin(2 * Math.PI * 0.125 * k),
    texto: "La suma de dos senos perpendiculares (como una tela o una malla) da cuatro picos más el centro. La DFT es lineal: el espectro de una suma es la suma de los espectros." },
  { id: "rc", nombre: "Rectángulo", fn: rot(0, 24, 48),
    texto: "Un rectángulo produce una sinc 2D: una cruz de lóbulos sobre los ejes. El lado más corto (horizontal) da lóbulos más anchos en esa dirección: lo que es estrecho en el espacio es ancho en frecuencia." },
  { id: "rr", nombre: "Rectángulo rotado", fn: rot(Math.PI / 6, 24, 48),
    texto: "Al rotar la imagen 30°, el espectro rota exactamente lo mismo. Los bordes rectos producen líneas de energía perpendiculares a ellos." },
  { id: "dc", nombre: "Disco", fn: (y, x) => (x * x + y * y <= 14 * 14 ? 255 : 0),
    texto: "Un disco tiene simetría circular, así que su espectro también: anillos concéntricos (el patrón de Airy de la óptica). Por eso los filtros D(u, v) que dependen solo de la distancia al centro no privilegian ninguna dirección." },
  { id: "ft", nombre: "Fotografía", fn: null,
    texto: "En una foto real casi toda la energía está cerca del centro (zonas suaves) y decae hacia afuera. Las líneas que salen del centro corresponden a bordes dominantes. La cruz brillante sobre los ejes no es contenido real: viene de la discontinuidad entre bordes opuestos, porque la DFT supone que la imagen se repite periódicamente." },
];

let foto128 = null;
function mostrarPatron(id) {
  const p = PATRONES.find((x) => x.id === id);
  document.querySelectorAll("#patrones button").forEach((b) => b.classList.toggle("activo", b.dataset.id === id));
  $("#texto-patron").innerHTML = `<h3 style="margin-top:0">${p.nombre}</h3><p style="margin:0">${p.texto}</p>`;
  let a, M = T, N = T;
  if (p.fn) a = sintetica(p.fn);
  else { a = Float64Array.from(foto128.canales[0]); M = foto128.M; N = foto128.N; }
  dibujarMapa($("#patron-img"), a, M, N, { mapa: "gris", min: 0, max: 255 });
  const L = espectroLog(espectroCentrado(a, M, N, false));
  dibujarMapa($("#patron-esp"), L, M, N, { min: 0, max: maximo(L) });
}

// ───────────── Aliasing con placa zonal ─────────────

let zona = null;
function placaZonal() {
  const n = 256, k = 0.48 / 181, c = new Uint8Array(n * n);
  for (let r = 0; r < n; r++)
    for (let q = 0; q < n; q++) {
      const y = r - n / 2, x = q - n / 2;
      c[r * n + q] = aByte(127.5 + 127.5 * Math.cos(Math.PI * k * (x * x + y * y)));
    }
  return { M: n, N: n, canales: [c] };
}
function submuestrear(img, f) {
  const M = Math.floor(img.M / f), N = Math.floor(img.N / f), c = new Uint8Array(M * N);
  for (let r = 0; r < M; r++) for (let k = 0; k < N; k++) c[r * N + k] = img.canales[0][r * f * img.N + k * f];
  return { M, N, canales: [c] };
}
function actualizarZona() {
  const f = +$("#factor").value;
  $("#factor-val").textContent = `×${f}`;
  const filtrada = procesar(zona, { modo: "gris", relleno: true, filtro: "pasabajas", transicion: "butterworth", D0: 0.5 / f, n: 4, ajuste: "recortar" }).salida;
  const a = submuestrear(zona, f), b = submuestrear(filtrada, f);
  dibujarImagen($("#zona-sin"), a);
  dibujarImagen($("#zona-con"), b);
  $("#zona-n1").textContent = $("#zona-n2").textContent = `${a.N} × ${a.M}`;
}

// ───────────── Magnitud vs fase ─────────────

function estirar(g, M, N) {
  const o = Array.from(g).sort((x, y) => x - y);
  const lo = o[Math.floor(o.length * 0.01)], hi = o[Math.floor(o.length * 0.99)];
  return { M, N, canales: [Uint8Array.from(g, (x) => aByte(((x - lo) / (hi - lo || 1)) * 255))] };
}
function demoFase(img) {
  const { M, N } = img, F = espectroCentrado(Float64Array.from(img.canales[0]), M, N, false);
  const n = M * N, uno = new Float64Array(n).fill(1);
  const mag = new Float64Array(n);
  let media = 0;
  for (let i = 0; i < n; i++) { mag[i] = Math.hypot(F.re[i], F.im[i]); media += mag[i]; }
  media /= n;
  const soloMag = { ...F, re: mag, im: new Float64Array(n) };
  const re = new Float64Array(n), im = new Float64Array(n);
  for (let i = 0; i < n; i++) { const t = Math.atan2(F.im[i], F.re[i]); re[i] = media * Math.cos(t); im[i] = media * Math.sin(t); }
  const soloFase = { ...F, re, im };
  dibujarImagen($("#fase-orig"), img);
  dibujarImagen($("#fase-mag"), estirar(filtrarEspectro(soloMag, uno).g, M, N));
  dibujarImagen($("#fase-fase"), estirar(filtrarEspectro(soloFase, uno).g, M, N));
}

// ───────────── Color ─────────────

function demoColor(img) {
  const base = { relleno: true, filtro: "highboost", transicion: "gaussiano", D0: 0.08, k: 3, ajuste: "recortar" };
  dibujarImagen($("#color-orig"), img);
  dibujarImagen($("#color-rgb"), procesar(img, { ...base, modo: "rgb" }).salida);
  dibujarImagen($("#color-y"), procesar(img, { ...base, modo: "luminancia" }).salida);
}

// ───────────── Arranque ─────────────

async function iniciar() {
  const camara = await cargarImagen(RUTA("camara"), 256);
  prepDemo = prepararEntrada(camara, parametrosDemo());
  actualizarDemo();
  document.querySelectorAll(".paso").forEach((e) => e.addEventListener("click", () => elegirPaso(+e.dataset.paso)));
  document.querySelectorAll("#transicion-demo button").forEach((b) =>
    b.addEventListener("click", () => {
      demo.transicion = b.dataset.t;
      document.querySelectorAll("#transicion-demo button").forEach((x) => x.classList.toggle("activo", x === b));
      actualizarDemo();
    }));
  let pendiente = false;
  $("#d0-demo").addEventListener("input", (e) => {
    demo.D0 = +e.target.value;
    if (!pendiente) { pendiente = true; requestAnimationFrame(() => { pendiente = false; actualizarDemo(); }); }
  });

  foto128 = await cargarImagen(RUTA("camara"), 128);
  const chips = $("#patrones");
  for (const p of PATRONES) {
    const b = document.createElement("button");
    b.textContent = p.nombre; b.dataset.id = p.id;
    b.addEventListener("click", () => mostrarPatron(p.id));
    chips.append(b);
  }
  mostrarPatron("sh");

  zona = placaZonal();
  dibujarImagen($("#zona-orig"), zona);
  actualizarZona();
  $("#factor").addEventListener("input", actualizarZona);

  demoFase(camara);
  demoColor(await cargarImagen(RUTA("astronauta"), 256));
}

iniciar();
