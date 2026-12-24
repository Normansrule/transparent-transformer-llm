"""Track F, lessons 3 and 4: the Python reference (transparent_transformer/classic_mdp.py) and its browser twin
(web/public/js/mdp.js) must give the same values sweep for sweep, the same policies, and the same Q-tables, weights and
episode logs, draw for draw. Also checks the facts the lessons state."""
import json
import shutil
import subprocess

import pytest

from transparent_transformer import classic_mdp as M
from transparent_transformer import paths

NODE = shutil.which("node")
node_only = pytest.mark.skipif(NODE is None, reason="needs Node.js")
K = lambda s: s[0] * 100 + s[1]


def node(js: str):
    pre = 'require("./web/public/js/mdp.js"); const M = globalThis.MDP;'
    return json.loads(subprocess.run([NODE, "-e", pre + js], capture_output=True, text=True, check=True, cwd=paths.ROOT).stdout)


def test_bellman_fixed_point_and_policies():
    for noise, gamma, living in [(0.2, 0.9, -0.1), (0.2, 0.9, -2.0), (0.0, 0.9, -0.1)]:
        vi = M.value_iteration(M.BRIDGE, noise, gamma, living)
        assert vi["deltas"][-1] < 1e-6 and len(vi["sweeps"]) == len(vi["deltas"]) + 1
        for s, v in vi["V"].items():   # the values satisfy the Bellman equation
            if not M.terminal(M.BRIDGE, s):
                assert abs(v - max(M.q_from(M.BRIDGE, vi["V"], s, a, noise, gamma, living) for a in M.ACTIONS)) < 1e-5
    careful = M.value_iteration(M.BRIDGE)["policy"]
    hurry = M.value_iteration(M.BRIDGE, living=-2.0)["policy"]
    # careful: from the start, go up and round; hurry: straight along the bridge
    assert careful[M.find(M.BRIDGE, "S")] == "north" and hurry[M.find(M.BRIDGE, "S")] == "east"
    # on the bridge the careful robot pushes against the wall: north into a wall can only slide sideways, never into a pit
    assert careful[(3, 2)] == "north" and M.BRIDGE[2][2] == "#"
    assert M.run_policy(M.BRIDGE, lambda s: careful[s])["P"] == 0


def test_learning_reaches_the_charger():
    vi = M.value_iteration(M.BRIDGE)
    q = M.q_learning(M.BRIDGE)
    pol = lambda s: M.ACTIONS[M.greedy(q["Q"][s])]
    assert M.run_policy(M.BRIDGE, pol)["C"] >= 990
    agree = sum(pol(s) == vi["policy"][s] for s in vi["policy"])
    assert agree >= 0.8 * len(vi["policy"])
    a = M.approx_q(M.BRIDGE)
    hv = M.value_iteration(M.HALL)
    best = M.run_policy(M.HALL, lambda s: hv["policy"][s])["C"]
    D = M.charger_distance(M.HALL)
    got = M.run_policy(M.HALL, lambda s: M.ACTIONS[M.greedy([M.dot(a["w"], M.features(M.HALL, D, s, x, 0.2)) for x in M.ACTIONS])])["C"]
    assert got >= best - 60       # weights learned on the bridge, used on a hall the robot never saw
    assert a["w"][1] < 0 and a["w"][2] < 0 and a["w"][3] > 0
    assert max(abs(x) for t in a["trace"] for x in t) < 50   # the weights settle; they do not run away


@node_only
def test_browser_twin_value_iteration():
    js = node("""const out = [];
      for (const [n, g, l] of [[0.2, 0.9, -0.1], [0.2, 0.9, -2], [0, 0.9, -0.1], [0.3, 0.5, -0.5]]) {
        const v = M.valueIteration(M.BRIDGE, { noise: n, gamma: g, living: l });
        out.push({ deltas: v.deltas, V: [...v.V], pol: [...v.policy], mid: [...v.sweeps[3]] }); }
      console.log(JSON.stringify(out));""")
    for got, (n, g, l) in zip(js, [(0.2, 0.9, -0.1), (0.2, 0.9, -2.0), (0.0, 0.9, -0.1), (0.3, 0.5, -0.5)]):
        vi = M.value_iteration(M.BRIDGE, n, g, l)
        assert got["deltas"] == vi["deltas"]
        assert dict(got["V"]) == {K(s): v for s, v in vi["V"].items()}
        assert dict(got["mid"]) == {K(s): v for s, v in vi["sweeps"][3].items()}
        assert dict(got["pol"]) == {K(s): a for s, a in vi["policy"].items()}


@node_only
def test_browser_twin_learners():
    js = node("""const t = M.learner(M.BRIDGE, { seed: 3 }).run(200), f = M.learner(M.BRIDGE, { kind: "features", seed: 3 }).run(300);
      console.log(JSON.stringify({ Q: [...t.Q], log: t.log, w: f.w, trace: f.trace, flog: f.log,
        run: M.runPolicy(M.HALL, k => M.ACTIONS[M.greedy(M.ACTIONS.map(a => M.dot(f.w, M.features(M.HALL, M.chargerDistance(M.HALL), k, a, 0.2))))]) }));""")
    q = M.q_learning(M.BRIDGE, episodes=200, seed=3)
    assert dict((k, v) for k, v in js["Q"]) == {K(s): v for s, v in q["Q"].items()}
    assert js["log"] == q["log"]
    a = M.approx_q(M.BRIDGE, episodes=300, seed=3)
    assert js["w"] == a["w"] and js["trace"] == a["trace"] and js["flog"] == a["log"]
    D = M.charger_distance(M.HALL)
    run = M.run_policy(M.HALL, lambda s: M.ACTIONS[M.greedy([M.dot(a["w"], M.features(M.HALL, D, s, x, 0.2)) for x in M.ACTIONS])])
    assert js["run"] == run


def test_worlds_match():
    src = (paths.ROOT / "web/public/js/mdp.js").read_text()
    for name in ("BRIDGE", "HALL"):
        for row in getattr(M, name):
            assert f'"{row}"' in src
