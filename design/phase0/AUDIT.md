# Phase 0 · Audit of the existing repo

Snapshot of v37 against the brief in [`PRODUCT.md`](../../PRODUCT.md). Measured, not estimated: the coverage numbers come from a script that counted markers in every lesson file (headings, `$$` blocks, numeric tables, code fences, links, "try it" and quiz blocks).

## The short version

- **Most of the content already exists. It is just spread over four tracks.** The *intuition* lives in `stages/`, the *equations* in `math/`, the *references* in `angles/`, the *numbers* in `advanced/`. No single page gives one concept all five angles. Phase 2 and 3 are mostly **assembly and verification**, not writing from scratch.
- **Several "new" tools exist in an early form**: a real 3D loss landscape (`docs/3d.html`, `landscape.js`), in-browser training with the Python math (`docs/train.html`, `trainer.js`), backprop by hand (`backprop_by_hand.py`), a tool-use agent, flashcards, and a chat studio.
- **The biggest gaps**: Track A (Foundations) is nearly empty; Track B lacks linear and logistic regression, regularisation and data splits; no lesson has all five angles; there is no shared notation; the site is 16 separate hand-written pages with no shared shell or progress.

## Five angles: where each lesson stands

| Area | Pages | Intuition | Visual | Math (equations) | Worked numbers | Code | References | Try it | Quiz |
|---|---|---|---|---|---|---|---|---|---|
| `stages/01–12` (Track D) | 12 | ✅ all | ✅ all | ❌ none inline | ⚠️ 5 of 12 | ✅ all | ❌ none | ✅ 11 of 12 | ✅ all |
| `math/01–06` | 6 | ❌ | ⚠️ thin | ✅ 63–157 markers each | ⚠️ 3 of 6 | ✅ | ⚠️ 2 of 6 | ❌ | ⚠️ 1 question each |
| `angles/01–12` | 12 | ✅ | ⚠️ | ⚠️ inline only | ✅ measured on this model | ⚠️ | ✅ 11–26 each | ⚠️ 2 experiments | ✅ 3 each |
| `advanced/01–09` | 9 | ✅ | ⚠️ 1 figure each | ❌ | ✅ | ✅ | ⚠️ 0–15 | ❌ | ✅ 2–4 |

## Coverage against the five tracks

| Track | Have | Missing |
|---|---|---|
| **A · Foundations** | dot products and softmax appear inside other lessons | vectors, matrices, derivatives, chain rule, probability as their own short lessons |
| **B · Classic ML** | perceptron (`math/01`, `perceptron/`, `docs/perceptron.html`), gradient descent (`math/02`, `docs/3d.html`), softmax and cross-entropy (`math/03`) | linear regression, logistic regression, loss-function comparison, batch / stochastic / mini-batch, overfitting and regularisation, train / validation / test |
| **C · Neural networks** | MLP (`docs/network.html`, `mlp.js`), backprop by hand (`backprop_by_hand.py`, stage 07, `math/04`), AdamW and clipping (`optimizer.py`), layer norm | activation-function lesson, initialisation, SGD with momentum shown next to Adam, a step-through backward pass in the browser |
| **D · LLM pipeline** | all 10 stages, 3 models (base, SFT, aligned), DPO, sampling, notebooks for 10 stages | equations and citations inside each stage; RLHF is described, DPO is implemented (fine, but say so) |
| **E · Beyond** | RNN, LSTM and scans (`recurrent.py`), other families (`advanced/08`), scaling (`scaling.py`), interpretability (`interpret.py`, `inside.html`), agents and harness (stages 11–12) | CNNs, evaluation and benchmarks as a lesson, scaling laws with real fits |

## Interactive tools from the brief

| Tool | Status |
|---|---|
| Tensor Inspector | **New in Phase 0** (`docs/concepts/inspector.js`): every tensor of a forward pass, shape, equation, values, independent re-check |
| Step-through mode | **New in Phase 0** for attention (concept C). Backward pass: not yet |
| 3D Loss Landscape | Exists (`docs/3d.html`): real landscape from `tools/make_landscape.py`. Needs learning-rate, momentum and start controls |
| Attention Explorer | Seeds in `docs/inside.html` and concept C (per block, per head, per token, your own sentence in concept A) |
| Train Your Own | Web: exists (`docs/train.html`, real training in the browser). Desktop: Electron studio, NumPy only, no PyTorch |
| Playground | Exists (`docs/app.html` studio, flagship chat). Per-token probabilities: partly |

## Technical debt and risks

1. **Page weight and loading.** `docs/index.html` (78 KB of hand-written HTML) loads 3.9 MB of script synchronously, 3.3 MB of it the lesson model as a JavaScript literal. LCP (Largest Contentful Paint) is still fine because the first text paints early (0.96 s measured locally with the CPU slowed 4×), but the page took 9.1 s to finish loading under the same slowdown and the main thread is blocked meanwhile. Fix: weights as a binary file, fetched after first paint (the flagship already does this).
2. **No shared shell.** 16 pages each carry their own header, styles and copies of helpers. Progress, notation and theme cannot be shared.
3. **No notation system.** The same quantity has different symbols across `math/`, `angles/` and the stage READMEs (for example *V* is used both for values and for the vocabulary size). Now in [`design/NOTATION.md`](../NOTATION.md), generated from [`design/notation.json`](../notation.json) (v39).
4. **Desktop is Electron, the brief says Tauri.** Electron works today, with CI-built installers for three systems. Switching is a rewrite of `desktop/`: asking before doing it (see [`ARCHITECTURE.md`](ARCHITECTURE.md)).
5. **NumPy only, no PyTorch.** The brief asks for PyTorch for real training. NumPy stays the readable reference; PyTorch is proposed as an optional fast twin, tested equal to it.
6. **The data folder is called `scrape/`.** It already does the right thing (Open-Meteo API and the Wikipedia API, a named User-Agent, `SOURCES.md` with CC BY 4.0 and CC BY-SA 4.0 credits), but the name says otherwise. Suggest renaming to `collect/`.
7. **Placeholders**: `YOUR_GITHUB_USERNAME` appears in READMEs and links.
8. **Tests**: 27 test files, all passing except the service-worker freshness check, which fails by design whenever `docs/` changes until `tools/make_app.py` reruns (done by `tools/publish.sh`). No visual-regression or accessibility tests yet.

## Design check of the current site (Impeccable detector on `docs/index.html`)

6 cramped-padding warnings, 2 gradient-text, a pulsing dot, a radial halo and a grid background: the "generated UI" signatures the brief wants gone. The new concepts avoid them: on `docs/concepts/` the detector reports one fixed glow, and advisory notes on two textures that carry meaning (the moving conveyor belt, and hatching for masked attention cells).

## Accessibility check of the concepts (axe-core 4.10, WCAG 2 A and AA rules, plus best practice)

0 violations on all four concept pages, textbook in both light and dark. The first run found 4 issue types on the textbook (faded equation steps below AA contrast, `role="button"` on list items, maths-only table headers with no text for screen readers); all fixed.
