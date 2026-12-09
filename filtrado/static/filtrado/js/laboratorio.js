import { prepararEntrada, aplicarFiltro, detectarPicos, rgbAYcbcr, equivalenciaGaussiana } from "./motor.js";
import { dibujarImagen, dibujarMapa, graficar, cargarImagen, maximo, fmt } from "./vista.js";

const $ = (s) => document.querySelector(s);
const coma = (x, d = 3) => x.toFixed(d).replace(".", ",");

const est = {
  fuente: null, imgBase: null, lado: 256, modo: "gris",
  sigma: 0, per: [[0, 0.12, 0.2], [0, -0.25, 0.1]], semilla: 7,
  filtro: "pasabajas", transicion: "gaussiano", D0: 0.1, n: 2, k: 1,
  radio: 0.02, umbral: 2.5, ejes: true, centros: [], relleno: true, ajuste: "auto",
  fila: null,
};
let prep = null, res = null, sucio = { prep: true }, programado = false, tiempo = 0;

function parametros() {
  return {
    modo: est.modo, relleno: est.relleno, filtro: est.filtro, transicion: est.transicion,
    D0: est.D0, n: est.n, k: est.k, centros: est.centros, radioNotch: est.radio, ajuste: est.ajuste,
    sigmaRuido: est.sigma, periodicos: est.per.filter((p) => p[0] > 0), semilla: est.semilla,
  };
}

function programar(rehacerEntrada = false) {
  if (rehacerEntrada) sucio.prep = true;
  if (programado) return;
  programado = true;
  requestAnimationFrame(() => { programado = false; calcular(); });
}

function calcular() {
  if (!est.imgBase) return;
  const t0 = performance.now();
  const p = parametros();
  if (sucio.prep || !prep) { prep = prepararEntrada(est.imgBase, p); sucio.prep = false; }
  res = aplicarFiltro(prep, p);
  tiempo = performance.now() - t0;
  if (est.fila === null || est.fila >= prep.M) est.fila = prep.M >> 1;
  dibujar();
}

// ─────────────── Dibujo ───────────────

let maxEsp = 1;
function dibujar() {
  const { P, Q, M, N } = prep;
  dibujarImagen($("#c-entrada"), prep.entrada);
  maxEsp = maximo(res.espectroLog);
  dibujarMapa($("#espectro-entrada"), res.espectroLog, P, Q, { min: 0, max: maxEsp });
  const maxH = Math.max(1, maximo(res.H));
  dibujarMapa($("#c-H"), res.H, P, Q, { mapa: "viridis", min: 0, max: maxH });
  dibujarMapa($("#c-espectro-filtrado"), res.espectroFiltradoLog, P, Q, { min: 0, max: maxEsp });
  dibujarImagen($("#c-salida"), res.salida);
  $("#tam-entrada").textContent = `${N}×${M}`;
  $("#tam-espectro").textContent = `${Q}×${P}`;
  $("#rango-H").textContent = `0 – ${maxH.toFixed(1)}`;
  dibujarMarcas();
  dibujarMetricas();
  dibujarPerfil();
  const eq = est.filtro === "pasabajas" && est.transicion === "gaussiano";
  $("#equivalencia").hidden = !eq;
  $("#equiv-res").textContent = "";
  $("#estado").innerHTML =
    `<span>${N}×${M} → ${Q}×${P}${est.relleno ? " (con relleno)" : " (sin relleno)"}</span>` +
    `<span>${tiempo.toFixed(0)} ms</span><span>máx |Im g| = ${res.maxImag.toExponential(1)}</span>`;
}

function prepararCapa(c) {
  const ref = c.previousElementSibling;
  const dpr = window.devicePixelRatio || 1;
  c.width = ref.clientWidth * dpr; c.height = ref.clientHeight * dpr;
  const ctx = c.getContext("2d");
  ctx.scale(dpr, dpr);
  return { ctx, w: ref.clientWidth, h: ref.clientHeight };
}

function dibujarMarcas() {
  const c = $("#c-marcas");
  const { ctx, w, h } = prepararCapa(c);
  const { P, Q } = prep;
  const X = (v) => (v * Q + (Q >> 1) + 0.5) * (w / Q), Y = (u) => (u * P + (P >> 1) + 0.5) * (h / P);
  ctx.lineWidth = 1.5;
  if (est.filtro === "notch") {
    ctx.strokeStyle = "#8ff0c4";
    for (const [u, v] of est.centros)
      for (const s of [1, -1]) {
        ctx.beginPath();
        ctx.ellipse(X(s * v), Y(s * u), Math.max(3, est.radio * w), Math.max(3, est.radio * h), 0, 0, 2 * Math.PI);
        ctx.stroke();
      }
  } else {
    ctx.strokeStyle = "rgba(255,255,255,.75)";
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    ctx.ellipse(X(0), Y(0), est.D0 * w, est.D0 * h, 0, 0, 2 * Math.PI);
    ctx.stroke();
    ctx.setLineDash([]);
  }
}

function dibujarMetricas() {
  const a = res.metricasEntrada, b = res.metricasSalida;
  const sinRuido = a.mse === 0;
  const tarjeta = (nombre, vb, va, mejorSiMayor, d) => {
    const mejor = mejorSiMayor ? vb > va : vb < va;
    const clase = sinRuido ? "" : mejor ? "mejor" : "peor";
    return `<div class="metrica"><div class="etiqueta">${nombre}</div><div class="valor ${clase}">${fmt(vb, d)}</div>` +
      `<div class="antes">entrada: ${fmt(va, d)}</div></div>`;
  };
  $("#metricas").innerHTML =
    tarjeta("MSE", b.mse, a.mse, false, 1) + tarjeta("PSNR dB", b.psnr, a.psnr, true, 2) + tarjeta("SSIM", b.ssim, a.ssim, true, 3) +
    (sinRuido ? `<p class="nota" style="grid-column:1/-1;margin:.2rem 0 0">Sin ruido agregado la entrada es la original: las métricas miden cuánto cambió la imagen el filtro.</p>` : "");
}

function filaLuminancia(img, fila) {
  const { N } = img, o = fila * N;
  if (img.canales.length === 1) return Array.from(img.canales[0].subarray(o, o + N));
  const [R, G, B] = img.canales.map((c) => c.subarray(o, o + N));
  return Array.from(rgbAYcbcr(R, G, B)[0]);
}

function dibujarPerfil() {
  const f = est.fila;
  $("#fila-val").textContent = `${f} de ${prep.M}`;
  graficar($("#c-perfil"), [
    { datos: filaLuminancia(prep.ref, f), color: "#9a9a9a", ancho: 1.2 },
    { datos: filaLuminancia(prep.entrada, f), color: "#7fb0e0", ancho: 1 },
    { datos: filaLuminancia(res.salida, f), color: "#e2725b", ancho: 2 },
  ], { etiquetaX: "columna", etiquetaY: prep.color ? "Y" : "nivel de gris" });
  for (const id of ["#c-entrada-linea", "#c-salida-linea"]) {
    const { ctx, w, h } = prepararCapa($(id));
    const y = ((f + 0.5) / prep.M) * h;
    ctx.strokeStyle = "rgba(244,165,160,.95)"; ctx.setLineDash([5, 4]); ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(w, y); ctx.stroke();
  }
}

// ─────────────── Notch ───────────────

function normalizarCentro(u, v) {
  return u > 0 || (u === 0 && v > 0) ? [u, v] : [-u, -v];
}

function listarCentros(picos = null) {
  const ul = $("#lista-picos");
  ul.innerHTML = "";
  est.centros.forEach(([u, v], i) => {
    const li = document.createElement("li");
    const r = picos?.[i]?.residuo;
    li.innerHTML = `<span>(±${coma(u)}, ±${coma(v)})${r ? ` · residuo ${r.toFixed(2)}` : ""}</span>`;
    const b = document.createElement("button");
    b.textContent = "✕"; b.title = "Quitar";
    b.onclick = () => { est.centros.splice(i, 1); listarCentros(); programar(); };
    li.append(b);
    ul.append(li);
  });
  if (!est.centros.length) ul.innerHTML = `<li><span class="nota">Sin muescas: H = 1.</span></li>`;
}

function detectar() {
  if (!prep) return;
  const ent = prep.entrada;
  const canal = ent.canales.length === 1 ? Float64Array.from(ent.canales[0]) : rgbAYcbcr(...ent.canales)[0];
  const picos = detectarPicos(canal, ent.M, ent.N, { umbral: est.umbral, ignorarEjes: est.ejes });
  est.centros = picos.map((p) => [p.u, p.v]);
  listarCentros(picos);
  programar();
}

function posEspectro(e) {
  const r = e.target.getBoundingClientRect(), { P, Q } = prep;
  const fila = Math.min(P - 1, Math.floor(((e.clientY - r.top) / r.height) * P));
  const col = Math.min(Q - 1, Math.floor(((e.clientX - r.left) / r.width) * Q));
  return { fila, col, u: (fila - (P >> 1)) / P, v: (col - (Q >> 1)) / Q };
}

// ─────────────── Imagen ───────────────

async function cargar() {
  const img = await cargarImagen(est.fuente, est.lado);
  est.imgBase = img;
  const botonesColor = document.querySelectorAll('#modo button:not([data-v="gris"])');
  botonesColor.forEach((b) => (b.disabled = !img.color));
  if (!img.color && est.modo !== "gris") marcar("#modo", (est.modo = "gris"));
  est.centros = []; listarCentros(); est.fila = null;
  programar(true);
  if (est.filtro === "notch") setTimeout(detectar, 30);
}

function marcar(grupo, valor) {
  document.querySelectorAll(`${grupo} button`).forEach((b) => b.classList.toggle("activo", b.dataset.v === valor));
}

function visibilidad() {
  document.querySelectorAll("[data-solo]").forEach((e) => (e.hidden = !e.dataset.solo.split(" ").includes(est.filtro)));
  document.querySelectorAll("[data-solo-t]").forEach((e) => (e.hidden = est.transicion !== e.dataset.soloT));
}

// ─────────────── Controles ───────────────

function enlazarRango(id, aplicar, texto, rehacer = false) {
  const el = $(`#${id}`), out = $(`#${id}-val`);
  const act = () => { aplicar(+el.value); if (out) out.textContent = texto(+el.value); };
  el.addEventListener("input", () => { act(); programar(rehacer); });
  act();
}

function chips(grupo, aplicar) {
  document.querySelectorAll(`${grupo} button`).forEach((b) =>
    b.addEventListener("click", () => {
      if (b.disabled) return;
      marcar(grupo, b.dataset.v);
      aplicar(b.dataset.v);
    }));
}

async function iniciar() {
  const ejemplos = await (await fetch(`${window.STATIC_URL}filtrado/ejemplos/ejemplos.json`)).json();
  const sel = $("#ejemplo");
  for (const e of ejemplos) sel.add(new Option(e.descripcion, e.clave));
  sel.addEventListener("change", () => { est.fuente = `${window.STATIC_URL}filtrado/ejemplos/${sel.value}.png`; $("#archivo").value = ""; cargar(); });
  $("#archivo").addEventListener("change", (e) => { if (e.target.files[0]) { est.fuente = e.target.files[0]; cargar(); } });
  $("#lado").addEventListener("change", (e) => { est.lado = +e.target.value; cargar(); });

  chips("#modo", (v) => { est.modo = v; programar(true); });
  chips("#filtro", (v) => {
    est.filtro = v;
    visibilidad();
    if (v === "notch" && !est.centros.length) detectar();
    programar();
  });
  chips("#transicion", (v) => { est.transicion = v; visibilidad(); programar(); });

  enlazarRango("sigma", (x) => (est.sigma = x), (x) => `${x} niveles`, true);
  [1, 2].forEach((i) => {
    enlazarRango(`A${i}`, (x) => (est.per[i - 1][0] = x), (x) => (x ? `${x} niveles` : "apagado"), true);
    enlazarRango(`u${i}`, (x) => (est.per[i - 1][1] = x), (x) => `${coma(x)} c/p`, true);
    enlazarRango(`v${i}`, (x) => (est.per[i - 1][2] = x), (x) => `${coma(x)} c/p`, true);
  });
  enlazarRango("D0", (x) => (est.D0 = x), (x) => `${coma(x)} c/p · ${Math.round((x / 0.5) * 100)} % Nyquist`);
  enlazarRango("n", (x) => (est.n = x), (x) => `${x}`);
  enlazarRango("k", (x) => (est.k = x), (x) => x.toFixed(1).replace(".", ","));
  enlazarRango("radio", (x) => (est.radio = x), (x) => `${coma(x)} c/p`);
  enlazarRango("umbral", (x) => (est.umbral = x), (x) => x.toFixed(1).replace(".", ","));
  $("#umbral").addEventListener("change", () => est.filtro === "notch" && detectar());
  $("#ejes").addEventListener("change", (e) => { est.ejes = e.target.checked; if (est.filtro === "notch") detectar(); });
  $("#detectar").addEventListener("click", detectar);
  $("#borrar").addEventListener("click", () => { est.centros = []; listarCentros(); programar(); });
  $("#relleno").addEventListener("change", (e) => { est.relleno = e.target.checked; programar(true); });
  $("#ajuste").addEventListener("change", (e) => { est.ajuste = e.target.value; programar(); });

  const esp = $("#espectro-entrada"), coord = $("#coord");
  esp.addEventListener("mousemove", (e) => {
    if (!prep) return;
    const p = posEspectro(e), i = p.fila * prep.Q + p.col;
    coord.hidden = false;
    coord.textContent = `u=${coma(p.u)} v=${coma(p.v)} D=${coma(Math.hypot(p.u, p.v))} log|F|=${res.espectroLog[i].toFixed(1)}`;
  });
  esp.addEventListener("mouseleave", () => (coord.hidden = true));
  esp.addEventListener("click", (e) => {
    if (!prep || est.filtro !== "notch") return;
    const p = posEspectro(e);
    const cerca = est.centros.findIndex(([u, v]) =>
      Math.min(Math.hypot(p.u - u, p.v - v), Math.hypot(p.u + u, p.v + v)) < Math.max(est.radio * 1.5, 0.01));
    if (cerca >= 0) est.centros.splice(cerca, 1);
    else if (Math.hypot(p.u, p.v) > 0) est.centros.push(normalizarCentro(p.u, p.v));
    listarCentros();
    programar();
  });

  for (const id of ["#c-entrada", "#c-salida"])
    $(id).addEventListener("click", (e) => {
      const r = e.target.getBoundingClientRect();
      est.fila = Math.min(prep.M - 1, Math.floor(((e.clientY - r.top) / r.height) * prep.M));
      dibujarPerfil();
    });

  $("#descargar").addEventListener("click", (e) => {
    e.preventDefault();
    $("#c-salida").toBlob((b) => {
      const a = document.createElement("a");
      a.href = URL.createObjectURL(b);
      a.download = `filtrada_${est.filtro}_${est.transicion}.png`;
      a.click();
      setTimeout(() => URL.revokeObjectURL(a.href), 1000);
    });
  });

  $("#comparar-esp").addEventListener("click", () => {
    const { M, N } = prep;
    const r = equivalenciaGaussiana(prep.canales[0], M, N, est.D0, res.crudos[0]);
    const extra = est.relleno
      ? "Con relleno con ceros, la diferencia es una fracción de nivel de gris: los dos caminos son equivalentes."
      : "Sin relleno, la DFT hace convolución circular: los bordes se mezclan con el lado opuesto y la diferencia crece cerca de ellos.";
    $("#equiv-res").innerHTML = `σ = ${r.sigma.toFixed(2)} px · máx |Δ| = ${r.maxAbs.toFixed(4)} · media |Δ| = ${r.mediaAbs.toFixed(4)} niveles de gris<br><span class="nota">${extra}</span>`;
  });

  window.addEventListener("resize", () => res && (dibujarMarcas(), dibujarPerfil()));
  visibilidad();
  listarCentros();
  est.fuente = `${window.STATIC_URL}filtrado/ejemplos/${ejemplos[0].clave}.png`;
  await cargar();
}

iniciar();
