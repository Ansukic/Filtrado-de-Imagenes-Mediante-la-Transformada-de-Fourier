// Ejecuta el motor JS (el mismo que usa el navegador) sobre los casos de
// referencia generados con NumPy y reporta las diferencias.
import { readdirSync, readFileSync } from "node:fs";
import { compararCaso } from "../filtrado/static/filtrado/js/comparar.js";

const dir = new URL("./referencia/", import.meta.url);
let fallos = 0;
for (const f of readdirSync(dir).filter((x) => x.endsWith(".json")).sort()) {
  const r = compararCaso(JSON.parse(readFileSync(new URL(f, dir), "utf8")));
  fallos += r.ok ? 0 : 1;
  console.log(
    `${r.ok ? "OK  " : "FALLA"} ${r.caso.padEnd(22)} H:${r.H.abs.toExponential(1)} ` +
    `espectro:${r.esp.abs.toExponential(1)} imagen(float):${r.crudo.abs.toExponential(1)} ` +
    `px≠:${r.pixDistintos} (máx ${r.pixMax}) ΔSSIM:${r.met.ssim.toExponential(1)} ` +
    `picos:${r.picosIguales ?? "-"} ${r.ms.toFixed(0)} ms`);
}
process.exit(fallos ? 1 : 0);
