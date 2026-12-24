"""Track F, classic AI: the Python references (transparent_transformer/classic_search.py and classic_games.py) and
their browser twins (web/public/js/search.js and games.js) must expand the same cells in the same order, choose the
same moves with the same values, visit the same number of states and play the same games, seed for seed."""
import json
import shutil
import subprocess

import pytest

from transparent_transformer import classic_games as CG
from transparent_transformer import classic_search as CS
from transparent_transformer import paths

NODE = shutil.which("node")
node_only = pytest.mark.skipif(NODE is None, reason="needs Node.js")


def node(js: str):
    pre = 'require("./web/public/js/search.js"); require("./web/public/js/games.js");'
    return json.loads(subprocess.run([NODE, "-e", pre + js], capture_output=True, text=True, check=True, cwd=paths.ROOT).stdout)


def test_search_tradeoffs():
    got = {k: CS.search(CS.MAZE, k) for k in ("dfs", "bfs", "ucs", "astar")}
    # breadth-first finds the fewest moves; uniform cost and A* the lowest cost; A* expands fewer cells than uniform cost
    assert len(got["bfs"].path) == min(len(r.path) for r in got.values())
    assert got["ucs"].cost == got["astar"].cost == min(r.cost for r in got.values())
    assert len(got["astar"].expanded) < len(got["ucs"].expanded)
    assert got["dfs"].cost > got["bfs"].cost > got["ucs"].cost
    for r in got.values():                                   # every path is a chain of legal moves whose costs add up
        assert sum(CS.COST[CS.MAZE[a][b]] for a, b in r.path[1:]) == r.cost
        assert all(abs(p[0] - q[0]) + abs(p[1] - q[1]) == 1 for p, q in zip(r.path, r.path[1:]))


@node_only
def test_search_browser_twin():
    js = node(f"const M = {json.dumps(CS.MAZE)}; console.log(JSON.stringify(['dfs','bfs','ucs','astar'].map(k => {{ const r = SEARCH.search(M, k); return [r.expanded, r.path, r.cost]; }})))")
    for k, (exp, path, cost) in zip(("dfs", "bfs", "ucs", "astar"), js):
        r = CS.search(CS.MAZE, k)
        assert [tuple(c) for c in exp] == r.expanded, k
        assert [tuple(c) for c in path] == r.path and cost == r.cost, k


def test_alphabeta_agrees_with_minimax_and_prunes():
    s = CG.start()
    for depth in (1, 2, 3):
        m, a = CG.Search(kind="minimax", depth=depth), CG.Search(kind="alphabeta", depth=depth)
        assert m.choose(s) == a.choose(s)
        assert a.visited < m.visited


@node_only
def test_games_browser_twin():
    js = node("""
const G = GAMES.setup(), out = { choose: [], play: [] };
for (const kind of ["minimax", "alphabeta", "expectimax"]) for (const d of [1, 2, 3]) { const c = GAMES.searcher(G, kind, d).choose(G.state); out.choose.push([kind, d, c.move, c.value, c.visited]); }
for (const [kind, d, policy, seed] of [["minimax", 2, "chase", 0], ["expectimax", 2, "chase", 0], ["minimax", 2, "random", 3], ["expectimax", 3, "random", 5], ["alphabeta", 3, "random", 1]]) {
  const g = GAMES.play(kind, d, policy, seed); out.play.push([kind, d, policy, seed, g.outcome, g.score, g.trail]);
}
console.log(JSON.stringify(out));""")
    s = CG.start()
    for kind, d, move, value, visited in js["choose"]:
        S = CG.Search(kind=kind, depth=d)
        assert S.choose(s) == (move, pytest.approx(value)) and S.visited == visited, (kind, d)
    for kind, d, policy, seed, outcome, score, trail in js["play"]:
        o, sc, _, tr = CG.play(kind, d, policy, seed)
        assert (o, sc, tr) == (outcome, score, trail), (kind, d, policy, seed)
