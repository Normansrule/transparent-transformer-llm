"""The Frontier designs lesson. Its stored-against-used numbers come from web/public/js/count.js; they must equal
moe.active_parameters and num_parameters of the real ModernGPT for every expert design the course trained, and the
recorded moe.json. The page build also checks that speculative decoding gives greedy text for k = 1, 2, 3, 4, 6."""
import json
import shutil
import subprocess

import pytest

from transparent_transformer import paths
from transparent_transformer.modern import BASE, ModernConfig, ModernGPT
from transparent_transformer.moe import RUNS, active_parameters

NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(NODE is None, reason="needs Node.js")


def _count(configs: list[dict]) -> list[list[int]]:
    src = (paths.ROOT / "web/public/js/count.js").read_text()
    js = f"const w = {{}}; new Function('window', {json.dumps(src)})(w);" \
         f"console.log(JSON.stringify({json.dumps(configs)}.map(c => {{ const r = w.COUNT.count(c); return [r.total, r.active ?? r.total]; }})));"
    return json.loads(subprocess.run([NODE, "-e", js], capture_output=True, text=True, check=True).stdout)


def test_count_js_matches_the_trained_expert_models():
    models = [ModernGPT(ModernConfig(**BASE, **flags)) for _, flags in RUNS]
    js = [{"style": "llama", "vocab": BASE["vocab_size"], "d": BASE["d_model"], "L": BASE["n_layers"], "H": BASE["n_heads"],
           "kv": m.cfg.kv_heads, "dff": m.cfg.d_ff, "tie": True, **({"E": m.cfg.n_experts, "k": m.cfg.top_k} if m.cfg.mlp == "moe" else {})}
          for m in models]
    assert _count(js) == [[m.num_parameters(), active_parameters(m)] for m in models]
    recorded = {r["name"]: (r["params"], r["active"]) for r in json.loads((paths.ARTIFACTS / "moe.json").read_text())["runs"]}
    assert [list(recorded[name]) for name, _ in RUNS] == [[m.num_parameters(), active_parameters(m)] for m in models]


def test_recorded_experts_are_on_the_page_data():
    built = (paths.ROOT / "docs/learn/frontier.html").read_text()
    assert "js/e-frontier.js" in built and "advanced_data.js" in built
