# Phase 0 · Proposed architecture

Principle: **build on what works**. The NumPy package, the plain-JavaScript engines, the tests and the GitHub Pages site all stay; new layers wrap them. Items marked **Ask** change working parts and wait for your yes.

```mermaid
flowchart LR
    subgraph Python["Python (source of truth)"]
      TT["transparent_transformer<br/>NumPy, readable"] --> EXP["tools/export_*<br/>weights as .bin + meta"]
      TT -. "same outputs, tested" .- PT["torch_twin (new, optional)<br/>PyTorch, fast, GPU"]
      DATA["collect/ (now scrape/)<br/>Open-Meteo + Wikipedia APIs"] --> TT
    end
    subgraph Web["Web app (Astro + TypeScript)"]
      MD["lessons/*.md<br/>README-readable"] --> AST["Astro pages<br/>static HTML first"]
      AST --> ISL["islands: Inspector, step-through,<br/>3D scenes, try-it, quiz"]
      ENG["engine.ts + trace.ts<br/>(today's engine.js, trace.js)"] --> ISL
      EXP --> ENG
    end
    subgraph Desktop["Desktop"]
      SHELL["Tauri 2 or Electron (Ask)"] --> AST
      SHELL --> SIDE["Python sidecar:<br/>Train Your Own, real checkpoints"]
      PT --> SIDE
    end
```

## Decisions

| Area | Proposal | Why | Alternative |
|---|---|---|---|
| **Web framework** | **Astro** with TypeScript and React islands (**Ask**) | Lesson pages are mostly text: static HTML first keeps LCP low; only the interactive parts load JavaScript ([islands](https://docs.astro.build/es/concepts/islands/)). React where the brief asks for it. | React + Vite single-page app, as in the brief: simpler mental model, but every page ships the whole app, and lessons are not real pages for search or GitHub. |
| **Lesson format** | Plain Markdown with directive blocks, for example `::: widget attention-explorer` | Reads cleanly on GitHub (the directive shows a static image and text fallback); a remark plugin turns it into an island on the site. MDX tags render as raw text on GitHub. | MDX: more flexible, but the README-first course suffers. |
| **Engines** | Keep the custom engines; convert `engine.js` and `trace.js` to TypeScript; run them in a Web Worker | They are what makes every intermediate tensor visible. Already tested equal to Python. | ONNX Runtime Web: fast, but the graph is opaque, which defeats the Tensor Inspector. Use only for a large model in the Playground, if ever. |
| **Weights** | Binary `.bin` + small JSON meta, fetched after first paint (as the flagship already does) | The 3.3 MB JavaScript literal costs parse time on every page. | Keep `model.js` (works, but slow). |
| **3D** | three.js (already vendored), instanced meshes, render on demand, `?fps` meter, 2D fallback for reduced motion and no-WebGL | Concept B draws 29,584 cubes in 38 draw calls. | WebGPU renderer later, where supported. |
| **Equations** | KaTeX (vendored), macros generated from `notation.yml` | Fast, works offline, matches the notation lint. | MathJax: heavier. |
| **Training on the web** | Real training in a Web Worker for the small models (the trainer already exists); recorded runs replayed and labelled "replay" for anything bigger | The brief's honesty rule. | WebGPU training: later, where available. |
| **PyTorch** | An optional `torch_twin` module: the same model in PyTorch, used for fast and GPU training and for parity tests against NumPy (**Ask** about scope) | NumPy stays the readable reference; PyTorch adds speed, not a second truth. | Rewrite the package in PyTorch: loses the "read every line" property. |
| **Desktop** | **Ask.** Option 1: keep Electron (works today, installers built in CI). Option 2: Tauri 2 with a PyInstaller sidecar ([sidecars](https://v2.tauri.app/develop/sidecar)) | Tauri's shell is small, but a PyTorch sidecar is hundreds of MB, and there is a Windows reinstall bug ([tauri#15134](https://github.com/tauri-apps/tauri/issues/15134)). Middle way: Tauri, with the sidecar using a Python environment that `setup.sh` creates instead of bundling PyTorch. | |
| **Progress** | `localStorage` with export and import as a JSON file; a file in the user's folder on desktop | No accounts needed. | Accounts and sync: out of scope. |
| **Notation** | `notation.json` produces the tooltips, the glossary table and a lint test (JSON, so no YAML dependency) | One symbol, one meaning ([table](../NOTATION.md), generated from [`notation.json`](../notation.json)). | |

## Tests and budgets

| Check | Tool | Status |
|---|---|---|
| Maths against hand-computed values | pytest | exists, extend per lesson |
| Browser engines equal to Python | pytest + Node (`tests/test_concepts.py`, `test_flagship_js.py`) | exists |
| Lesson code and notebooks run | `nbclient` over `notebooks/`, plus code blocks extracted from lessons | to add in Phase 1 |
| Visual regression | Playwright screenshots at 1440 and 390, light and dark, reduced motion | to add in Phase 1 (the Phase 0 screenshots become the first goldens) |
| Accessibility | axe-core in Playwright, WCAG 2 AA | run by hand in Phase 0 (0 violations); into CI in Phase 1 |
| Performance | LCP under 2.5 s, script budget per page; 60 fps checked with `?fps` on a mid-range laptop | LCP measured in Phase 0; fps needs your laptop (see the gate questions) |

## Repository layout after Phase 1 (proposal)

```
transparent_transformer/   unchanged: the NumPy package
lessons/                   new: tracks A–E as Markdown, one folder per lesson, five angles each
web/                       new: Astro site; builds into docs/ so GitHub Pages keeps working
  src/engine/              engine.ts, trace.ts, inspector (from docs/concepts/)
  src/islands/             interactive components
desktop/                   Electron today; Tauri if you choose it
design/                    PRODUCT notes, DESIGN.md (after the concept is chosen), phase reports
stages/ math/ angles/ advanced/   stay readable until their content has moved into lessons/, then become redirects
```
