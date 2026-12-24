"""Track F, lesson 5: the Python reference (transparent_transformer/classic_track.py) and its browser twin
(web/public/js/track.js) must give the same hidden runs, the same exact beliefs and the same particles, draw for draw.
Also checks the facts the lesson states."""
import json
import shutil
import subprocess

import pytest

from transparent_transformer import classic_track as T
from transparent_transformer import paths

NODE = shutil.which("node")
node_only = pytest.mark.skipif(NODE is None, reason="needs Node.js")
K = lambda s: s[0] * 100 + s[1]


def node(js: str):
    pre = 'require("./web/public/js/track.js"); const T = globalThis.TRACK;'
    return json.loads(subprocess.run([NODE, "-e", pre + js], capture_output=True, text=True, check=True, cwd=paths.ROOT).stdout)


def test_sensor_and_motion_are_probabilities():
    C = T.cells(T.YARD)
    for d in range(0, 20):
        assert abs(sum(T.likelihood(e, d) for e in range(0, 25)) - 1) < 1e-12
    B = T.predict(T.YARD, {x: 1 / len(C) for x in C}, C)
    assert abs(sum(B.values()) - 1) < 1e-12
    P = T.patrol(T.YARD)
    assert len(set(P)) == len(P) and all(T.distance(P[i], P[(i + 1) % len(P)]) == 1 for i in range(len(P)))


def test_forward_is_bayes_and_beats_the_sensor_alone():
    run = T.simulate(T.YARD, 30, 4)
    C, F = T.cells(T.YARD), T.forward(T.YARD, run)
    for B in F:
        assert abs(sum(B.values()) - 1) < 1e-9
    # every cell the belief rules out is one the reading rules out
    for B, s in zip(F, run):
        for x in C:
            if T.likelihood(s["reading"], T.distance(x, s["robot"])) == 0:
                assert B[x] == 0
    sc = T.score(T.YARD, runs=20, steps=30, sizes=(10, 1000))
    assert sc["exact"] < sc["sensor"]
    assert sc["particles"][1000]["gap"] < sc["particles"][10]["gap"]


@node_only
def test_browser_twin():
    js = node("""const run = T.simulate(T.YARD, 30, 7), F = T.forward(T.YARD, run), S = T.sensorOnly(T.YARD, run), P = T.particles(T.YARD, run, 50, 9);
      console.log(JSON.stringify({ run, F: F.map(b => [...b]), S: S.map(b => [...b]), P, score: T.score(T.YARD, 5, 20, [10, 50]) }));""")
    run = T.simulate(T.YARD, 30, 7)
    assert js["run"] == [{"drone": K(s["drone"]), "robot": K(s["robot"]), "reading": s["reading"]} for s in run]
    F, S, P = T.forward(T.YARD, run), T.sensor_only(T.YARD, run), T.particles(T.YARD, run, 50, 9)
    assert [dict(b) for b in js["F"]] == [{K(x): v for x, v in b.items()} for b in F]
    assert [dict(b) for b in js["S"]] == [{K(x): v for x, v in b.items()} for b in S]
    assert js["P"] == [{"moved": [K(x) for x in p["moved"]], "w": p["w"], "after": [K(x) for x in p["after"]]} for p in P]
    sc = T.score(T.YARD, 5, 20, (10, 50))
    assert js["score"]["exact"] == sc["exact"] and js["score"]["hits"] == sc["hits"]
    assert js["score"]["byStep"] == sc["byStep"]
    assert {int(k): v for k, v in js["score"]["particles"].items()} == sc["particles"]


def test_yard_matches():
    src = (paths.ROOT / "web/public/js/track.js").read_text()
    for row in T.YARD:
        assert f'"{row}"' in src
