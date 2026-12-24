"""Centurion-100 (v79): the design's figures recounted in Python, independently of web/public/js/centspec.js; the
browser engine's new operations against finite differences (tests/js/check_centurion.js); and the shipped record."""
import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
node = pytest.mark.skipif(shutil.which("node") is None, reason="needs node")

G = dict(L=100, d=7168, Hq=56, Hkv=8, dh=128, E=128, shared=1, topk=8, eh=2048, dense=3, ff=18432, V=200000, ctx=262144, win=4096, R=64, gdn_heads=32, gdn_dim=128, mtp=2)
PATTERN = ["sliding", "sliding", "linear", "sliding", "global"]


def recount(c):
    att = c["d"] * c["Hq"] * c["dh"] * 2 + 2 * c["d"] * c["Hkv"] * c["dh"]          # W_q, W_o and W_k, W_v
    expert = 3 * c["d"] * c["eh"]
    moe_layers = c["L"] - c["dense"]
    total_att, experts, dense = att * c["L"], expert * (c["E"] + c["shared"]) * moe_layers, 3 * c["d"] * c["ff"] * c["dense"]
    emb = 2 * c["V"] * c["d"]
    routers = c["d"] * c["E"] * moe_layers
    active_experts = expert * (c["topk"] + c["shared"]) * moe_layers
    return dict(att_layer=att, expert=expert, attention=total_att, experts=experts, dense=dense, embeddings=emb, routers=routers, active_experts=active_experts,
                total_core=total_att + experts + dense + emb + routers, active_core=total_att + dense + active_experts + c["V"] * c["d"] + routers)


def test_design_figures_hold():
    r = recount(G)
    assert round(r["att_layer"] / 1e6) == 117                          # 117.4M: the design's "~118M"
    assert round(r["attention"] / 1e9, 1) == 11.7
    assert round(r["expert"] / 1e6, 1) == 44.0
    assert round(r["experts"] / 1e9) == 551
    assert round(r["dense"] / 1e9, 1) == 1.2
    assert round(r["embeddings"] / 1e9, 1) == 2.9
    assert round(r["active_experts"] / 1e9, 1) == 38.4
    assert 566.5e9 < r["total_core"] < 567.5e9                         # plus correction/taps/registers (millions): ~567B
    assert 52.5e9 < r["active_core"] < 53.5e9                           # ~53B
    kinds = [PATTERN[i % 5] for i in range(G["L"])]
    assert (kinds.count("sliding"), kinds.count("linear"), kinds.count("global")) == (60, 20, 20)
    per_tok = 2 * G["Hkv"] * G["dh"] * 1                                # K and V, FP8
    assert kinds.count("global") * per_tok == 40960                     # 40 KiB a token
    assert round(kinds.count("global") * per_tok * G["ctx"] / 1e9, 2) == 10.74
    assert round(kinds.count("sliding") * per_tok * G["win"] / 1e9, 3) == 0.503
    assert round(kinds.count("linear") * G["gdn_heads"] * G["gdn_dim"] ** 2 * 2 / 1e6, 1) == 21.0


@node
def test_centspec_matches_python():
    js = (ROOT / "web" / "public" / "js" / "centspec.js").read_text(encoding="utf-8")
    out = subprocess.run(["node", "-e", "const w={};new Function('window','globalThis',require('fs').readFileSync(0,'utf8'))(w,w);const S=w.CSPEC,c=S.count(S.GIANT),k=S.cache(S.GIANT);"
                          "console.log(JSON.stringify({att:c.perLayerAtt,experts:c.experts,dense:c.dense,emb:c.embeddings,ae:c.activeExperts,total:c.total,active:c.active,kv:k.perTokenGlobal,nodes:S.nodes(S.GIANT).nodes.length}))"],
                         input=js, capture_output=True, text=True, check=True, timeout=60).stdout
    j, r = json.loads(out), recount(G)
    assert j["att"] == r["att_layer"] and j["experts"] == r["experts"] and j["dense"] == r["dense"] and j["emb"] == r["embeddings"] and j["ae"] == r["active_experts"]
    assert 0 < j["total"] - r["total_core"] < 2e8 and 0 < j["active"] - r["active_core"] < 2e8   # correction, taps, registers
    assert j["kv"] == 40960 and j["nodes"] > 800


@node
def test_new_operations_match_finite_differences():
    out = subprocess.run(["node", str(ROOT / "tests" / "js" / "check_centurion.js")], capture_output=True, text=True, timeout=600)
    assert out.returncode == 0, out.stdout + out.stderr
    assert "ok" in out.stdout


def record():
    s = (ROOT / "docs" / "centurion_record.js").read_text(encoding="utf-8")
    return json.loads(s[s.index("{"): s.rindex("}") + 1])


def test_record_is_complete():
    R = record()
    kinds = [k for k in R["kinds"] if k != "c100"]
    have = {(r["kind"], r["seed"]) for r in R["runs"]}
    assert ("c100", 0) in have
    assert all((k, s) in have for k in kinds for s in R["run"]["seeds"]), "arena runs missing: rerun tools/centurion_train.js"
    assert {(d["mode"], d["seed"]) for d in R["distill"]} == {(m, s) for m in R["distillRun"]["modes"] for s in R["distillRun"]["seeds"]}
    assert set(R["weights"]) >= {"c100_0", "full_0", "plain_0", "distill_hard_0", "distill_mix_0", "distill_soft_0"}
    c = R["c100"]
    assert len(c["ablate"]) == 100 and len(c["lens"]) == 100 and len(c["gates"]) == 3
    assert all(s["full"] <= 40 and s["kept"] <= s["drafted"] for s in c["spec"])
    assert 0.5 <= c["verifierAUC"] <= 1
    twin = next(r for r in R["runs"] if r["kind"] == "c100")
    assert twin["evalFP8"]["loss"] == c["eval"]["loss"]
    assert abs(twin["evalFP8"]["loss"] - twin["eval"]["loss"]) < 0.05     # FP8 shipping costs little


def test_page_is_built_and_wired():
    html = (ROOT / "docs" / "learn" / "centurion.html").read_text(encoding="utf-8")
    for i in ["cx-map", "cx-node", "at-maps", "lv-dash", "ar-table", "ds-go", "in-lens", "ml-grad", "ml-probe", "sc-cards"]:
        assert f'id="{i}"' in html, i
    assert "../corpus.js" in html and "js/cent-ml.js" in html
    course = json.loads((ROOT / "design" / "course.json").read_text(encoding="utf-8"))
    assert any(l["id"] == "centurion" for t in course["tracks"] for l in t["lessons"])
    assert re.search(r'href="centurion\.html"', (ROOT / "docs" / "learn" / "index.html").read_text(encoding="utf-8"))
