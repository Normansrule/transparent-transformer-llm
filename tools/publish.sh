#!/usr/bin/env bash
# Test, commit and push in one go:   ./tools/publish.sh "what changed"
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-$(command -v python || command -v python3 || true)}"   # works with python (conda/venv) or python3 (Ubuntu)
[ -n "$PY" ] || { echo "no python found: activate your environment first (conda activate ...)"; exit 1; }
"$PY" -c "import numpy" 2>/dev/null || { echo "$PY has no numpy: activate the environment you use for this repo (conda env list), or: $PY -m pip install -r requirements.txt pytest"; exit 1; }
"$PY" tools/make_angles.py                 # rebuild the angles matrix, references and explorer data
"$PY" tools/make_notation.py              # rebuild the symbol tooltips and design/NOTATION.md from design/notation.json
"$PY" tools/make_swatches.py              # redraw assets/palettes.svg from design/palettes.json
"$PY" tools/make_workshop.py              # the Agent Workshop starter kit (docs/concepts/workshop_data.js)
"$PY" tools/make_models.py                # model shapes and parameter counts for the Scale page (docs/concepts/models.js)
"$PY" tools/make_app.py                   # refresh the offline cache list for the web app
"$PY" -m pytest -q
"$PY" classroom/check.py --solutions > /dev/null && echo "reference solutions: 10/10"
git add -A
git commit -m "${1:-update}" || { echo "nothing to commit"; exit 0; }
git push
echo "pushed. Pages rebuilds in about a minute: https://normansrule.github.io/transparent-transformer-llm/"
