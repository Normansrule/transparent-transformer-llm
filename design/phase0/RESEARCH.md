# Phase 0 · Research

What already exists, what we borrow, and where this course should be different.

## Prior art: seeing inside a transformer

| Project | What it does well | Its limit, for us |
|---|---|---|
| **LLM Visualization** by Brendan Bycroft ([readme](https://cdn.jsdelivr.net/gh/bbycroft/llm-viz@main/README.md), [discussion](https://brianlovin.com/hn/38505211)) | A 3D walk-through of a GPT-style model at true shape, with working weights for a tiny minGPT model that sorts the letters A, B and C. The gold standard for "every number is there". | The working model sorts letters, not language. No lessons, equations step by step, quizzes or training. |
| **Transformer Explainer**, Cho et al. ([paper page](https://huggingface.co/papers/2408.04619), [AAAI 2025](https://ojs.aaai.org/index.php/AAAI/article/view/35347)) | Live GPT-2 in the browser; a temperature slider; a Sankey-style flow; zooming from pipeline to single operations. Aimed at non-experts. | Inference runs through ONNX Runtime, so the graph is opaque to the learner: you see results, not every intermediate tensor. One model, one lesson. |
| **AnimatedLLM** ([paper](https://www.alphaxiv.org/abs/2601.04213)) | A static React app with step-by-step animations of tokenisation, attention and prediction, for school and university classes. | Uses pre-computed traces of hand-picked prompts, so you cannot type your own sentence. |

**Where Transparent Transformer is different.**
1. **The model is trained by the course's own code.** Every number on screen traces back to Python the learner can read and rerun (`transparent_transformer/`), and the browser engine is tested equal to it (`tests/test_concepts.py`).
2. **Your own sentence, live.** The lesson model is small enough (153,344 parameters) to run every tensor in the browser in milliseconds, so nothing is pre-recorded unless it is labelled "replay".
3. **Five angles per concept, one notation**, with equations that step in lockstep with the real tensors (concept C).
4. **Shown, then checked.** The Tensor Inspector prints the gap between two independent implementations for every tensor (largest so far: 4.3 × 10⁻⁷, float32 rounding).

## Design references (techniques to borrow, not layouts)

| Reference | Technique | Where it lands |
|---|---|---|
| apple.com, AirPods Pro page | Pinned sections driven by scroll; huge confident type; one idea per screen | Concept B's scroll story; the website (Phase 7) |
| rive.app | State machines: UI that reacts to the cursor and to state, not just time | Machines that light up when they work (A); cursor parallax and hover readouts (B) |
| igloo.inc, dogstudio.co | Cinematic WebGL moments and section-to-section camera moves | Camera flights between stops (B) |
| bruno-simon.com | A world you explore instead of read | Free camera mode for B in Phase 7 |
| 1minus1.com | Not studied closely in this round. Will review before Phase 7 instead of guessing | |

Rules taken from the three design skills (Impeccable, taste-skill, emil-design-eng) and applied to the concepts: no eyebrow labels above headings, no gradient text, no decorative glows, monospace only for numbers and code, self-hosted type with character (Archivo with its width axis, Source Serif 4, IBM Plex Mono), custom ease-out curves, UI motion under 300 ms, and `:active` press feedback.

**The Instagram reel** you sent could not be opened from here (Instagram blocks automated access). If you describe it or send two or three screenshots, I will fold it into the chosen direction.

## Technology facts checked

- **WebGPU** now ships in Chrome and Edge, Firefox and Safari 26, with Linux in Chrome still in progress, according to [web.dev, November 2025](https://web.dev/blog/webgpu-supported-major-browsers) (background: [Wikipedia](https://en.wikipedia.org/wiki/WebGPU)). Good enough to *use where available*, not yet good enough to *require*.
- **Astro islands**: pages render to static HTML with no JavaScript by default; only components marked `client:load`, `client:idle` or `client:visible` hydrate ([Astro docs](https://docs.astro.build/es/concepts/islands/)). This is the mechanism that keeps LCP low on lesson pages.
- **Tauri 2 sidecars**: external binaries are declared under `bundle.externalBin`, need a copy named with the target triple (for example `-x86_64-unknown-linux-gnu`), and are started from Rust or from JavaScript through the shell plugin ([Tauri docs](https://v2.tauri.app/develop/sidecar)). Known issue: the Windows NSIS installer may not replace a sidecar on reinstall ([tauri#15134](https://github.com/tauri-apps/tauri/issues/15134)).
- **PyInstaller** bundles a Python program and its dependencies into one executable ([pyinstaller.org](https://www.pyinstaller.org/)). Bundling PyTorch this way produces a large sidecar (hundreds of MB for CPU builds), which is the main cost of the Tauri plan.
- **LCP** target of 2.5 s is the "good" threshold in Core Web Vitals ([web.dev](https://web.dev/lcp/)).

## Sources for the lesson content in concept C

Vaswani et al. 2017, *Attention Is All You Need*, section 3.2.1 and footnote 4 ([arXiv:1706.03762](https://arxiv.org/abs/1706.03762)); Bahdanau, Cho and Bengio 2015 ([arXiv:1409.0473](https://arxiv.org/abs/1409.0473)); Jurafsky and Martin, *Speech and Language Processing*, 3rd edition draft ([site](https://web.stanford.edu/~jurafsky/slp3/)); Alammar 2018, *The Illustrated Transformer* ([blog](https://jalammar.github.io/illustrated-transformer/)).
