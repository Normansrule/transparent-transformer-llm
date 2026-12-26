"""v80 "Look ahead" on the Centurion page: minimax and alpha-beta over the model's own next characters.

tests/js/check_centsearch.js grows the game tree with the shipped Centurion-20 and searches it with
web/public/js/centsearch.js. Here the same tree is searched again by a separate Python version (Russell and Norvig's
alpha-beta, fail-hard), and every value, count and best line must agree; perfect move order must score exactly
Knuth and Moore's b^ceil(d/2) + b^floor(d/2) - 1 lines.
"""
import json
import math
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
node = pytest.mark.skipif(shutil.which("node") is None, reason="needs node")


@pytest.fixture(scope="module")
def out():
    r = subprocess.run(["node", str(ROOT / "tests" / "js" / "check_centsearch.js"), "3", "4"], capture_output=True, text=True, check=True, timeout=600)
    return json.loads(r.stdout)


def py_search(tree, kind, order, depth):
    nodes = tree["nodes"]
    vals = {}

    def leaf(n):
        return n["depth"] == depth or not n["kids"]

    def exact(i):
        n = nodes[i]
        if leaf(n):
            vals[i] = n["path"]
        else:
            ks = [exact(k) for k in n["kids"]]
            vals[i] = max(ks) if n["depth"] % 2 == 0 else min(ks)
        return vals[i]

    exact(0)

    def ordered(n):
        ks = list(n["kids"])
        mx = n["depth"] % 2 == 0
        if order == "guess":
            return ks if mx else ks[::-1]
        if order == "worst":
            return ks[::-1] if mx else ks
        if order == "alpha":
            return sorted(ks, key=lambda k: nodes[k]["ch"])
        if order == "perfect":
            return sorted(ks, key=lambda k: -vals[k] if mx else vals[k])
        return ks

    st = {"leaves": 0, "visited": 0, "cuts": 0}
    best = {}

    def rec(i, a, b):
        n = nodes[i]
        st["visited"] += 1
        if leaf(n):
            st["leaves"] += 1
            return n["path"]
        mx = n["depth"] % 2 == 0
        if kind == "expectimax" and not mx:                               # chance node: top-b draw, renormalised
            z = sum(math.exp(nodes[k]["lp"]) for k in n["kids"])
            best[i] = n["kids"][0]
            return sum(math.exp(nodes[k]["lp"]) / z * rec(k, a, b) for k in n["kids"])
        v = -math.inf if mx else math.inf
        ks = ordered(n)
        for j, k in enumerate(ks):
            x = rec(k, a, b)
            if (x > v) if mx else (x < v):
                v, best[i] = x, k
            if kind == "alphabeta":
                if mx:
                    a = max(a, v)
                else:
                    b = min(b, v)
                if (v >= b if mx else v <= a) and j < len(ks) - 1:
                    st["cuts"] += 1
                    break
        return v

    value = rec(0, -math.inf, math.inf)
    pv, at = [], 0
    while at in best:
        at = best[at]
        pv.append(at)
    return value, st, pv, vals[0]


@node
def test_tree_is_the_models_top_choices(out):
    nodes = out["tree"]["nodes"]
    b = out["tree"]["b"]
    for n in nodes:
        if n["kids"]:
            assert len(n["kids"]) == b
            lps = [nodes[k]["lp"] for k in n["kids"]]
            assert lps == sorted(lps, reverse=True)                        # stored most likely first
            assert sum(math.exp(x) for x in lps) <= 1 + 1e-9
            for k in n["kids"]:
                assert abs(nodes[k]["path"] - (n["path"] + nodes[k]["lp"])) < 1e-12


@node
def test_every_search_agrees_with_python(out):
    tree = out["tree"]
    for r in out["runs"]:
        value, st, pv, exact = py_search(tree, r["kind"], r["order"], r["depth"])
        if r["kind"] == "expectimax":                                      # Math.exp and math.exp may differ in the last bit
            assert abs(value - r["value"]) < 1e-12 and value >= exact - 1e-12, r   # the draw is never worse for the writer than the saboteur
        else:
            assert value == r["value"] == exact, r                             # same leaves, same comparisons: bit for bit
        assert (st["leaves"], st["visited"], st["cuts"]) == (r["leaves"], r["visited"], r["cuts"]), r
        assert pv == r["pv"], r


@node
def test_knuth_moore_and_the_order_of_moves(out):
    b = out["tree"]["b"]
    by = {(r["kind"], r["order"], r["depth"]): r for r in out["runs"]}
    for d in range(1, out["tree"]["d"] + 1):
        assert by[("minimax", "model", d)]["leaves"] == b ** d
        assert by[("alphabeta", "perfect", d)]["leaves"] == b ** math.ceil(d / 2) + b ** (d // 2) - 1
        for o in ["guess", "model", "alpha", "worst"]:
            r = by[("alphabeta", o, d)]
            assert by[("alphabeta", "perfect", d)]["leaves"] <= r["leaves"] <= b ** d
            assert r["leaves"] + r["pruned"] == b ** d                    # every line is either scored or skipped
    assert by[("alphabeta", "guess", 4)]["leaves"] < by[("alphabeta", "worst", 4)]["leaves"]


@node
def test_pruning_counts(out):
    p = out["prune"]
    assert p["zeroed"] == round(0.3 * p["total"])
    assert p["zeros"] >= p["zeroed"]                                       # exact zeros already in FP8 add to the count
    assert p["zeros"] - p["zeroed"] < 0.02 * p["total"]


def test_page_has_the_look_ahead_section():
    html = (ROOT / "docs" / "learn" / "centurion.html").read_text(encoding="utf-8")
    for needle in ['id="look"', 'href="#look"', "js/centsearch.js", "js/cent-look.js", 'id="lk-tree"', 'id="lk-prune"', "Knuth and Moore"]:
        assert needle in html, needle
    for f in ["centsearch.js", "cent-look.js"]:
        assert (ROOT / "docs" / "learn" / "js" / f).read_text(encoding="utf-8") == (ROOT / "web" / "public" / "js" / f).read_text(encoding="utf-8")


@node
def test_expectimax_scores_everything(out):
    b, D = out["tree"]["b"], out["tree"]["d"]
    for r in out["runs"]:
        if r["kind"] == "expectimax":
            assert r["leaves"] == b ** r["depth"] and r["cuts"] == 0
