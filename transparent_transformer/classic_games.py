"""Adversarial search on a small maze game (Track F, lesson 2): minimax, alpha-beta pruning and expectimax.

The game is our own. A robot ('R') gathers batteries ('b') while a drone ('D') chases it; they move in turn, robot first.
A move goes north, east, south or west into any cell that is not a wall; the robot may also stay. Score: +10 for each
battery, -1 for each robot move, +500 when the last battery is gathered, -500 when the drone reaches the robot.
Search looks `depth` robot moves ahead (each followed by a drone move) and scores the states at the edge with
`evaluate`. Minimax assumes the drone plays its best (lowest) move, expectimax that it picks uniformly at random
(Russell and Norvig, 4th ed., ch. 5). Every search counts the states it visits, so the browser twin
(web/public/js/games.js) is checked against this file, and pruning can be measured.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

ARENA = [
    "#########",
    "#b..#..b#",
    "#.#...#.#",
    "#...R...#",
    "#.#.#.#.#",
    "#b..D..b#",
    "#########",
]
MOVES = {"north": (-1, 0), "east": (0, 1), "south": (1, 0), "west": (0, -1)}
WIN, LOSE, BATTERY, STEP = 500, -500, 10, -1


@dataclass(frozen=True)
class State:
    robot: tuple
    drone: tuple
    batteries: frozenset
    score: int = 0

    @property
    def over(self):
        return self.robot == self.drone or not self.batteries


def start(arena=ARENA):
    cells = {(r, c): x for r, row in enumerate(arena) for c, x in enumerate(row)}
    pick = lambda ch: next(p for p, x in cells.items() if x == ch)
    return State(pick("R"), pick("D"), frozenset(p for p, x in cells.items() if x == "b"))


@lru_cache(maxsize=None)
def _walls(arena):
    return frozenset((r, c) for r, row in enumerate(arena) for c, x in enumerate(row) if x == "#")


def walls(arena=ARENA):
    return _walls(tuple(arena))


def legal(arena, pos, stay):
    w, out = walls(arena), []
    for name, (dr, dc) in MOVES.items():
        nxt = (pos[0] + dr, pos[1] + dc)
        if nxt not in w:
            out.append((name, nxt))
    if stay:
        out.append(("stay", pos))
    return out


def robot_moves(arena, s):
    out = []
    for name, p in legal(arena, s.robot, True):
        got = p in s.batteries
        left = s.batteries - {p}
        score = s.score + STEP + (BATTERY if got else 0) + (WIN if not left else 0) + (LOSE if p == s.drone else 0)
        out.append((name, State(p, s.drone, left, score)))
    return out


def drone_moves(arena, s):
    return [(name, State(s.robot, p, s.batteries, s.score + (LOSE if p == s.robot else 0))) for name, p in legal(arena, s.drone, False)]


_DIST = {}


def maze_dist(arena, a, b):
    """Shortest number of moves from a to b (breadth-first, cached per arena and start cell)."""
    k = (tuple(arena), a)
    if k not in _DIST:
        _DIST[k] = _bfs(arena, a)
    return _DIST[k].get(b, 10**6)


def _bfs(arena, a):
    w, seen, frontier, out = walls(arena), {a}, [a], {}
    d = 0
    while frontier:
        for p in frontier:
            out[p] = d
        nxt = []
        for p in frontier:
            for dr, dc in MOVES.values():
                q = (p[0] + dr, p[1] + dc)
                if q not in w and q not in seen:
                    seen.add(q)
                    nxt.append(q)
        frontier, d = nxt, d + 1
    return out


def evaluate(arena, s):
    """Score now, minus 2 for each move to the nearest battery, minus 20 if the drone is two moves away or closer."""
    if s.over:
        return s.score
    near = min(maze_dist(arena, s.robot, b) for b in s.batteries)
    danger = 20 if maze_dist(arena, s.robot, s.drone) <= 2 else 0
    return s.score - 2 * near - danger


class Search:
    def __init__(self, arena=ARENA, kind="minimax", depth=2):
        self.arena, self.kind, self.depth, self.visited = arena, kind, depth, 0

    def value(self, s, d, robot_turn, alpha=float("-inf"), beta=float("inf")):
        self.visited += 1
        if s.over or (robot_turn and d == self.depth):
            return evaluate(self.arena, s)
        if robot_turn:
            best = float("-inf")
            for _, t in robot_moves(self.arena, s):
                best = max(best, self.value(t, d, False, alpha, beta))
                if self.kind == "alphabeta":
                    if best > beta:
                        return best
                    alpha = max(alpha, best)
            return best
        if self.kind == "expectimax":
            vals = [self.value(t, d + 1, True) for _, t in drone_moves(self.arena, s)]
            return sum(vals) / len(vals)
        best = float("inf")
        for _, t in drone_moves(self.arena, s):
            best = min(best, self.value(t, d + 1, True, alpha, beta))
            if self.kind == "alphabeta":
                if best < alpha:
                    return best
                beta = min(beta, best)
        return best

    def choose(self, s):
        """The robot's move: the first of the best (moves in the order north, east, south, west, stay)."""
        self.visited = 1
        best, pick, alpha = float("-inf"), None, float("-inf")
        for name, t in robot_moves(self.arena, s):
            v = self.value(t, 0, False, alpha, float("inf"))
            if v > best:
                best, pick = v, name
            if self.kind == "alphabeta":
                alpha = max(alpha, best)
        return pick, best


def rng(seed):
    """mulberry32, the generator grad.js and the browser twin use, so a seeded game plays the same in both."""
    a = seed & 0xFFFFFFFF

    def nxt():
        nonlocal a
        a = (a + 0x6D2B79F5) & 0xFFFFFFFF
        t = a
        t = ((t ^ (t >> 15)) * (1 | t)) & 0xFFFFFFFF
        t = ((t + (((t ^ (t >> 7)) * (61 | t)) & 0xFFFFFFFF)) & 0xFFFFFFFF) ^ t
        t ^= t >> 14
        return (t & 0xFFFFFFFF) / 4294967296
    return nxt


def drone_step(arena, s, policy, r):
    """The drone's own move: 'chase' takes the move that brings it nearest the robot (first in order on ties),
    'random' picks uniformly with the seeded generator r."""
    moves = drone_moves(arena, s)
    if policy == "random":
        return moves[int(r() * len(moves))]
    return min(moves, key=lambda m: maze_dist(arena, m[1].drone, s.robot))


def play(kind="minimax", depth=2, policy="chase", seed=0, limit=60, arena=ARENA):
    """One game: the robot searches, the drone follows its policy. Returns (outcome, score, robot moves, trail)."""
    s, r, trail = start(arena), rng(seed), []
    for _ in range(limit):
        name, _v = Search(arena, kind, depth).choose(s)
        s = dict(robot_moves(arena, s))[name]
        trail.append(name)
        if s.over:
            break
        _, s = drone_step(arena, s, policy, r)
        trail.append("drone")
        if s.over:
            break
    out = "win" if not s.batteries and s.robot != s.drone else "caught" if s.robot == s.drone else "time"
    return out, s.score, sum(1 for t in trail if t != "drone"), trail


if __name__ == "__main__":
    s = start()
    for kind in ("minimax", "alphabeta", "expectimax"):
        for depth in (1, 2, 3):
            S = Search(kind=kind, depth=depth)
            move, v = S.choose(s)
            print(f"{kind:10s} depth {depth}: {move:5s} value {v:8.2f}  states visited {S.visited}")
