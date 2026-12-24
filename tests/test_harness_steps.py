"""v75: every step of a harness (transparent_transformer/harness_steps.py, web/public/js/hsteps.js, harness-steps.html).
The Python reference must reproduce its record, and the browser twin must reproduce the same turn, prompts, answers
and retry summaries."""
import json
import shutil
import subprocess

import pytest

from transparent_transformer import harness_steps as hs, paths
from transparent_transformer.tool_use import LocalClient, TOOLS

ROOT = paths.ROOT
REC = json.loads((paths.ARTIFACTS / "harness_steps.json").read_text())


@pytest.fixture(scope="module")
def client():
    return LocalClient()


def test_turn_is_one_call_then_the_answer(client):
    t = hs.turn(client.model("tools"), client.tok)
    assert [c["kind"] for c in t["calls"]] == ["tool", "final"]
    c1, c2 = t["calls"]
    assert c1["reply"] == "<tool>weather Los Angeles</tool>" and c1["result"] == TOOLS["weather"]("Los Angeles")
    assert t["answer"] == f"It is {c1['result'].replace(',', ' and')} in Los Angeles."
    # the labelled prompt is exactly the prompt the agent builds, and the roles say who wrote each token
    assert {x["role"] for x in c2["tokens"]} == {"special", "question", "call", "harness", "result"}
    assert t["cached"] < t["plain"] and t == REC["turn"]


def test_tool_math_is_the_tool():
    for city in ("Los Angeles", "Torrance", "Zürich"):
        m = hs.tool_math(city)
        assert m["result"] == TOOLS["weather"](city) and m["h"] == sum(t["v"] for t in m["terms"])


def test_cache_count_by_hand():
    c1 = REC["turn"]["calls"][0]
    n, g = len(c1["tokens"]), len(c1["steps"])
    assert c1["plain"] == sum(min(n + k, 64) for k in range(g)) and c1["cached"] == n + g - 1


def test_record_reproduces(client):
    m, tok = client.model("tools"), client.tok
    assert hs.prefixes(m, tok) == REC["prefixes"]
    assert hs.conversation(client) == REC["chat"]
    assert hs.retries(m, tok) == REC["retries"]


def test_findings():
    assert not REC["prefixes"][1]["ok"] and REC["prefixes"][0]["ok"]           # a 'system prompt' derails the untrained model
    right = lambda k: [t["answer"] for t in REC["chat"][k]]
    assert right("memory")[3] == "91 F is 33 C." and right("raw")[1] != right("memory")[1]
    assert max(c["n"] for c in REC["chat"]["raw"][3]["calls"]) > 64             # raw history overflows the window
    r = REC["retries"]["1.5"]
    assert r["within"][0] < r["within"][-1] <= r["repaired"][-1]                 # more tries help; the argument check helps more


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_browser_twin_agrees():
    out = json.loads(subprocess.run(["node", str(ROOT / "tests/js/check_hsteps.js")], capture_output=True, text=True, check=True, timeout=600).stdout)
    for a, b in zip(out["turn"]["calls"], REC["turn"]["calls"]):
        assert [t["id"] for t in a["tokens"]] == [t["id"] for t in b["tokens"]]
        assert [s["id"] for s in a["steps"]] == [s["id"] for s in b["steps"]]
        assert max(abs(x["p"] - y["p"]) for x, y in zip(a["steps"], b["steps"])) < 1e-4
        assert (a["plain"], a["cached"], a["reply"]) == (b["plain"], b["cached"], b["reply"])
    assert [p["reply"] for p in out["prefixes"]] == [p["reply"] for p in REC["prefixes"]]
    for k in REC["chat"]:
        assert [t["answer"] for t in out["chat"][k]] == [t["answer"] for t in REC["chat"][k]]
    same = total = 0
    for T, r in REC["retries"].items():
        o = out["retries"][T]
        assert (o["within"], o["repaired"], o["greedy_ok"]) == (r["within"], r["repaired"], r["greedy_ok"])
        for x, y in zip(o["rows"], r["rows"]):
            for d, e in zip(x["drafts"], y["drafts"]):
                total += 1; same += d["ids"] == e["ids"]
    # float32 in the browser against NumPy: a draw can land on the other side of a near-tie at high temperature
    assert same >= total - 2, f"{same} of {total} draws identical"
