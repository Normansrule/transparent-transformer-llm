# Recorded traces

Traces of open 1–2 billion parameter models, written by

```bash
python -m transparent_transformer.open_model trace models/SmolLM2-1.7B-Instruct "Is 17 a prime number?"
```

Each folder holds `trace.json` (the model's shapes, the tokens, the answer, every step of the maths with real numbers) and `trace.bin` (the recorded tensors in float16). `index.json` and `index.js` list them; the pages in `docs/concepts/` (Every step, Scale) offer them in their model menus. The browser never runs these models: it shows what the Python engine (`transparent_transformer/open_model.py`) computed, and the pages label them as recorded.

Large traces stay on your computer unless you choose to commit them (a 1.7B trace is a few megabytes with the default two recorded blocks; `--all-layers` records every block).
