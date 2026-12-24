"""Stage 13: the six harness parts (transparent_transformer/agent_harness.py) and their browser twin (docs/agent_harness.js)."""
import json
import subprocess

import pytest

from transparent_transformer import paths
from transparent_transformer.agent_harness import DEMO, PARTS, Session, expand_aliases, rewrite_followup
from transparent_transformer.tool_use import LocalClient

pytestmark = pytest.mark.skipif(not paths.TOOLS_MODEL.exists(), reason="needs artifacts/tools.npz")


@pytest.fixture(scope="module")
def runs():
    client = LocalClient()
    py = {}
    for off in [None, *PARTS]:
        s = Session(client, [p for p in PARTS if p != off])
        py[off or "all"] = [s.ask(q) for q in DEMO]
    js = json.loads(subprocess.run(["node", str(paths.ROOT / "tests" / "js" / "check_harness.js")],
                                   capture_output=True, text=True, check=True).stdout)
    return py, js


def test_browser_matches_python(runs):
    py, js = runs
    for cfg in py:
        for p, j in zip(py[cfg], js[cfg]):
            for k in ("question", "asked", "answer", "memory", "plain", "cached", "max_prompt"):
                assert p[k] == j[k], (cfg, p["question"], k)
            assert [list(r) for r in p["rewrites"]] == j["rewrites"]
            assert [(s["prompt"], s["reply"], s.get("result"), s["plain"], s["cached"]) for s in p["steps"]] == \
                   [(s["prompt"], s["reply"], s.get("result"), s["plain"], s["cached"]) for s in j["steps"]]


def test_each_part_does_its_job(runs):
    py, _ = runs
    good = [t["answer"] for t in py["all"]]
    assert good == ["It is 57 degrees and foggy in Los Angeles.", "It is 97 degrees and rainy in Tokio.", "97 F is 36 C.",
                    "Cairo is warmer: 82 degrees, against 36 in Paris."]
    changed = {cfg: [k for k, t in enumerate(py[cfg]) if t["answer"] != good[k]] for cfg in PARTS}
    assert changed == {"context": [0], "cache": [], "tools": [1, 2], "compact": [1, 2], "memory": [1, 2], "subagents": [3]}
    assert py["tools"][1]["steps"][0]["reply"] == "<tool>weather Tokimo</tool>"           # the gate copied "Tokio" instead
    all_on, no_compact = py["all"], py["compact"]
    assert all(t["max_prompt"] <= 64 for t in all_on) and max(t["max_prompt"] for t in no_compact) > 64
    for t in all_on:                                         # the cache never changes an answer, only the work
        assert t["cached"] < t["plain"] / 10


def test_rewrites():
    assert expand_aliases("Weather in LA or L.A. or NYC?") == "Weather in Los Angeles or Los Angeles or New York?"
    assert expand_aliases("LAX and FLAG") == "LAX and FLAG"
    mem = {"task": "weather", "city": "Paris", "f": 36}
    assert rewrite_followup("And in Celsius?", mem) == "What is 36 F in Celsius?"
    assert rewrite_followup("What about Long Beach?", mem) == "What is the weather in Long Beach right now?"
    assert rewrite_followup("what about it?", mem) == "what about it?"
    assert rewrite_followup("What is 50 F in Celsius?", mem) == "What is 50 F in Celsius?"
