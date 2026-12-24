# Design

How Transparent Transformer looks, and why. The colours live in [`palettes.json`](palettes.json), the symbols in [`notation.json`](notation.json); both are checked by tests.

![The colour palettes of the three concepts](../assets/palettes.svg)

## Principles

1. **Colour is a map, not decoration.** Every hue tells you *where you are*: which stage of the pipeline (the eight machines of concept A), which track of the course (A to E), which teaching angle (the seven riso inks of concept C). Learn the colours once and they work everywhere.
2. **No neutral black or white grounds.** Each world has a coloured ground (cobalt blueprint, aurora violet, peach paper, forest green) and a warm, tinted ink. Attention follows colour; grey pages lose it.
3. **Data colours are a separate system.** Negative numbers are cool (cyan, sky or teal), positive numbers are warm (tangerine, rose or pink), zero is the surface itself, so a tensor can never be confused with the interface around it. Scales are interpolated in OKLab (Ottosson 2020) so equal steps look equal; signed tensors saturate at the 99th percentile of |value|, probabilities use a log scale. The legend always prints the true range.
4. **Real numbers only.** Every coloured cell is a value from the lesson model, re-derived by a second implementation; the Tensor Inspector prints the difference.
5. **Contrast is tested, not eyeballed.** `python tools/check_palette.py` checks every text pair against WCAG AA (4.5:1) and every control border against 3:1; `tests/test_concepts.py` runs it. axe-core reports 0 violations on all concept pages.

## The worlds

| Concept | World | Ground | Ink | Signature accents |
|---|---|---|---|---|
| A · Assembly line | an engineering blueprint come alive | cobalt `#0f2c66` | cream `#fdf6e3` | eight enamel machine colours, sunflower `#ffc23d` for actions |
| B · Glass transformer | an aurora night | violet `#1a0b3d` fading to sea green | lavender white `#f7f0ff` | mint `#3cf2d0`, rose `#ff5c8a`, glass tinted per block |
| C · Living textbook | a risograph-printed book | peach paper `#ffe9d6` (dark: plum `#221137`) | midnight `#1f2557` | fluorescent pink `#d4006f`, one riso ink per angle |
| Concept index | a forest at dusk | forest `#0b3d2e` | cream | each card painted in its own world |
| Every step | the risograph book, one ink per part of the pipeline | peach paper (dark: plum) | midnight | input yellow, embedding orange, attention pink, MLP teal, output blue, sampling green, learning purple |
| Scale | the forest at dusk, numbers first | forest `#0b3d2e` | cream | mint `#47e6a8` = trained here, gold `#ffc23d` = open weights, hatched cream = for scale only; parts: embedding `#ffa25c`, attention `#ff86bd`, MLP `#7ee8ef`, norms `#fdf6e3`, output `#bba2ff` |
| Agent Workshop | a kiln: fired clay and glazes | clay `#2a140e` | cream `#fff1e4` | kiln orange `#ff8a3d`; one glaze per bench: choose sunflower, collect turquoise, clean sage, tokenize pink, pretrain ember, teach lilac, test sky, talk mint |
| Field guide | a natural-history plate | lichen paper `#eef1dc` | moss `#1d2a20` | one specimen ink per family: attention vermilion, linear indigo, state space teal, hybrid plum, experts ochre, diffusion madder, memory slate, beyond olive, sliding window rust |
| Course shell (map) | a star atlas | blue-tinted paper `#e9eefa` (dark: ink navy `#0d1330`) | navy `#111a3c` (dark: `#eef1ff`) | ultramarine `#2f3fd0` (dark: periwinkle `#93a0ff`), the one signature accent; track colours on the spines |
| Lesson C1 · logic gates | an oscilloscope screen | deep petrol `#04242c` (light: mint paper `#e3f3ee`) | phosphor white `#e8fff6` | phosphor green `#7dffb0` for actions; amber `#ffb547` = positive weight / on, cyan `#4cc9f0` = negative weight |
| Track D lessons (D1–D3, D5–D8, D12) | the living textbook, as in concept C | riso peach paper `#ffe9d6` (dark: plum `#221137`) | midnight ink `#1f2557` | fluorescent pink `#d4006f`; one riso ink per angle, as on the original page |

**Stage colours (concept A).** Text in coral, tokenizer tangerine, embedding sunflower, block 0 mint, block 1 aqua, output head lilac, softmax pink, sampler lime. The crate a machine produces carries the machine's colour.

**Track colours.** A Foundations sunflower `#ffd23f`, B Classic ML mint `#47e6a8`, C Neural networks aqua `#4fd8ff`, D The LLM pipeline coral `#ff7a6b`, E Beyond lilac `#bba2ff`.

**Angle inks (concept C), after real risograph inks.** Intuition yellow, picture teal, math fluorescent pink, by-hand blue, code purple, try-it orange, check green. Each angle's heading badge, section rule and navigation pill use its ink.

## Type

| Role | Face | Why |
|---|---|---|
| Display and interface | **Archivo** (variable width 62–125%) | stretched wide for headlines and machine nameplates, normal width for controls |
| Reading | **Source Serif 4** (optical sizes) | long-form lessons; pairs with KaTeX's Computer Modern maths |
| Numbers and code | **IBM Plex Mono** | tabular figures, only where numbers or code are printed |

All self-hosted (SIL Open Font License; see [`docs/vendor/fonts/LICENSE.md`](../docs/vendor/fonts/LICENSE.md)), so the app works offline and the desktop build needs no network.

## Motion

- One authored moment per view: the line running (A), the camera flight (B), the step-through (C).
- Interface motion under 300 ms with a strong ease-out, `cubic-bezier(0.23, 1, 0.32, 1)`; camera moves 1.3 s ease-in-out; buttons scale to 0.97 when pressed.
- `prefers-reduced-motion` turns animations off, cuts camera moves to jumps and keeps every number available.
- Sound is off; there is none yet.

## Components

- **Tensor Inspector** (`docs/concepts/inspector.js`): a docked panel, not a modal. Shape, equation, heatmap with exact values by pointer or arrow keys, statistics, "made from" and "feeds into" links, the re-derivation check and a table view as the text equivalent.
- **Symbol tooltips** (concept C): any symbol marked `data-sym` explains itself on hover or focus, from `notation.json`.
- **Sampler dials** (concept A): temperature, top-k and top-p on the real next-token distribution, with seeded sampling of whole answers.
- **Step card** (`docs/concepts/steps.js`): three columns per step: the equation; the same equation with this sentence's numbers (with a "matches the model's own tensor" check); a small heatmap of the tensor with the used cells outlined, which opens the Inspector. Long equations break only at top-level `\\` or `\qquad`, never inside a matrix.
- **Recorded data is always labelled** (`recorded.js`): a 1–2B model never runs in the browser; its numbers come from `open_model.py trace`, and every page names the model, the date and that the numbers are recorded float16.
- **Bench** (`docs/concepts/workshop.js`): a numbered glaze badge, one plain sentence of what happens, the controls, the live result, and an "In a real lab" note with the real-world scale and a source.
- **Specimen card** (`docs/concepts/species.js`): seal, name and field-guide nickname, the defining equation, then memory, work per token, good at, weak at, where you meet it, "measured here" from this repository's own runs, and the first paper.

- **Lesson template** (`web/src/components/Lesson.astro`): kicker with track badge, title, lede, a sticky bar of the seven angles (each pill gets a check once its section has crossed the middle of the screen), the angles in order, sources, previous and next lesson. Equations are typeset at build time (KaTeX), so they read without JavaScript.
- **Network wall** (`web/public/js/gates-view.js`): one card per network; wires coloured by weight sign, thickness by size, brightness by the signal they carry now (h·w); a wave runs layer by layer (200 ms each) when an input flips, instant with reduced motion; a decision map beside every 2-input network; a truth table with the real outputs under each card as the text equivalent.

## Checks before calling UI work done

`python -m pytest -q` (palettes, notation, engine against Python), axe-core on every page in light and dark, the Impeccable detector (`impeccable detect`), screenshots at 1440 and 390 px and with reduced motion.
