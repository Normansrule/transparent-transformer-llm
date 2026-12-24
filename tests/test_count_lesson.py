"""The Count any transformer lesson counts with web/public/js/count.js. Its two counters must agree with the Python
package's: GPT-2 style with tools/make_visuals.n_params (the formula transformer.py builds), LLaMA style with
OpenConfig.n_params for every open model in design/models.json. The page build checks the published totals."""
import json
import shutil
import subprocess
import sys

import pytest

from transparent_transformer import paths
from transparent_transformer.open_model import OpenConfig

sys.path.insert(0, str(paths.ROOT / "tools"))
from make_visuals import n_params  # noqa: E402

NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(NODE is None, reason="needs Node.js")


def _count(configs: list[dict]) -> list[int]:
    src = (paths.ROOT / "web/public/js/count.js").read_text()
    js = f"const w = {{}}; new Function('window', {json.dumps(src)})(w);" \
         f"console.log(JSON.stringify({json.dumps(configs)}.map(c => w.COUNT.count(c).total)));"
    return json.loads(subprocess.run([NODE, "-e", js], capture_output=True, text=True, check=True).stdout)


def test_gpt2_counter_matches_the_python_formula():
    shapes = [(768, 64, 64, 2, 256), (50257, 1024, 768, 12, 3072), (50257, 1024, 1600, 48, 6400), (1536, 96, 128, 4, 512)]
    got = _count([{"style": "gpt2", "vocab": V, "ctx": C, "d": d, "L": L, "dff": f} for V, C, d, L, f in shapes])
    assert got == [sum(n_params(*s).values()) for s in shapes]


def test_llama_counter_matches_open_config_for_every_open_model():
    models = [m for m in json.loads((paths.ROOT / "design/models.json").read_text())["models"] if "config" in m]
    cfgs = [OpenConfig.from_hf(m["config"], m["key"]) for m in models]
    js = [{"style": "llama", "vocab": c.vocab_size, "d": c.d, "L": c.n_layers, "H": c.n_heads, "kv": c.n_kv_heads, "hd": c.head_dim,
           "dff": c.d_ff, "tie": c.tie, "bias": c.attn_bias, "qkNorm": c.qk_norm} for c in cfgs]
    assert len(cfgs) >= 5
    assert _count(js) == [c.n_params()["total"] for c in cfgs]
