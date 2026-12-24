// Build-time data for the course shell: the course map, palettes, notation and the trained gate networks.
// Everything is read from the repository's own files, so the pages can never drift from the sources.
import fs from "node:fs";
import path from "node:path";
import vm from "node:vm";
import katex from "katex";

export const ROOT = path.resolve(process.cwd(), "..");          // builds run from web/
export const read = p => fs.readFileSync(path.join(ROOT, p), "utf-8");
const json = p => JSON.parse(read(p));

export const course = json("design/course.json");
export const palettes = json("design/palettes.json");
export const notation = Object.fromEntries(json("design/notation.json").symbols.map(s => [s.key, s]));

/** Every lesson in course order, with its track attached. */
export const lessons = course.tracks.flatMap(t => t.lessons.map(l => ({ ...l, track: t })));

/** The trained networks from transparent_transformer/logic_gates.py (web/public/data/gates.js). */
export function gates() {
  const js = read("web/public/data/gates.js");
  return JSON.parse(js.slice(js.indexOf("{"), js.lastIndexOf("}") + 1));
}

/** Source of one Python function, exactly as it runs, for the Code angle. */
export function pySource(file, name) {
  const src = read(file), start = src.indexOf(`def ${name}(`);
  if (start < 0) throw new Error(`${name} not found in ${file}`);
  const rest = src.slice(start), end = rest.slice(1).search(/\n(?=def |class |# ---)/);
  return (end < 0 ? rest : rest.slice(0, end + 1)).trimEnd();
}

export const tex = (s, display = false) => katex.renderToString(s, { displayMode: display, throwOnError: true, strict: "ignore", output: "html" });

/** CSS custom properties for a light/dark pair of palettes; dark follows the system unless the reader picks. */
export function worldCss(light, dark) {
  const vars = p => Object.entries(palettes[p]).filter(([k, v]) => typeof v === "string" && !k.startsWith("_")).map(([k, v]) => `--${k}:${v};`).join("");
  return `:root{color-scheme:light;${vars(light)}}` +
    `@media (prefers-color-scheme: dark){:root:not([data-theme="light"]){color-scheme:dark;${vars(dark)}}}` +
    `:root[data-theme="dark"]{color-scheme:dark;${vars(dark)}}`;
}

export const angles = [
  ["intuition", "Intuition"], ["picture", "Picture"], ["math", "Math"], ["hand", "By hand"],
  ["code", "Code"], ["try", "Try it"], ["check", "Check"],
];
export const angleInk = palettes["riso-angles"];
export const trackInk = palettes.tracks;
export const fmt = (v, d = 4) => (Object.is(Math.round(v * 10 ** d), -0) ? 0 : v).toFixed(d).replace(/^-(0\.0+)$/, "$1");

/** Source of one method of a Python class, dedented, for the Code angle (Python file, class name, method name). */
export function pyMethod(file, cls, name) {
  const src = read(file), c = src.indexOf(`class ${cls}`);
  if (c < 0) throw new Error(`class ${cls} not found in ${file}`);
  const body = src.slice(c), m = body.indexOf(`    def ${name}(`);
  if (m < 0) throw new Error(`${cls}.${name} not found in ${file}`);
  const rest = body.slice(m), end = rest.slice(1).search(/\n(?=    def |    @|class |\S)/);
  return (end < 0 ? rest : rest.slice(0, end + 1)).trimEnd().split("\n").map(l => l.slice(4)).join("\n");
}

/** Track D's stages in order (the living textbook's sidebar), and each track's number of stops. */
export const trackOf = id => course.tracks.find(t => t.lessons.some(l => l.id === id));

/** The lesson model itself, run at build time with the same files the browser runs (docs/model.js, engine.js,
 *  concepts/trace.js, concepts/steps.js, web/public/js/tb.js), so numbers quoted in a lesson's prose are computed,
 *  never typed in. Returns the sandbox: { Engine, Trace, Steps, TB, Trainer, ToolAgent, AgentHarness, JOURNEY }. */
let lessonModel = null;
export function model() {
  if (lessonModel) return lessonModel;
  const ctx = { console, TextEncoder, TextDecoder, Float32Array, Float64Array, Uint8Array, Math, JSON, Array, Map, Set, Object, Number, String, Infinity, isFinite,
                atob: s => Buffer.from(s, "base64").toString("binary"), document: { querySelector: () => null } };
  ctx.window = ctx; ctx.globalThis = ctx; vm.createContext(ctx);
  for (const f of ["docs/model.js", "docs/engine.js", "docs/concepts/trace.js", "docs/concepts/steps.js", "web/public/js/tb.js", "docs/agent.js", "docs/agent_harness.js", "docs/trainer.js", "web/public/js/journey-core.js"]) vm.runInContext(read(f), ctx, { filename: f });
  return (lessonModel = ctx);
}

/** The course's signature: the 35 raw UTF-8 bytes of the journey question as a barcode, one bar per byte, its height
 *  the byte's value (0 to 255). Every page header carries it: the data every lesson follows, before any processing. */
export function byteMark(text = "What is the weather in Los Angeles?") {
  const b = Array.from(new TextEncoder().encode(text)), W = 2.4, H = 22;
  const bars = b.map((v, i) => { const h = Math.max(2, (v / 255) * H); return `<rect x="${(i * W).toFixed(1)}" y="${(H - h).toFixed(2)}" width="${(W - 0.8).toFixed(1)}" height="${h.toFixed(2)}" rx="0.5"><title>byte ${i}: ${v}</title></rect>`; }).join("");
  return `<svg class="bytes-mark" viewBox="0 0 ${(b.length * W).toFixed(1)} ${H}" aria-hidden="true" focusable="false">${bars}</svg>`;
}
