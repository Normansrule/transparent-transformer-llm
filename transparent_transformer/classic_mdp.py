"""Track F, lessons 3 and 4: a robot on a slippery floor (a Markov decision process), solved by value iteration when
the robot knows how the floor behaves, and learned by Q-learning when it does not. Then Q-learning with features and
weights, whose update is one step of gradient descent. The browser twin is web/public/js/mdp.js; tests/test_classic_mdp.py
checks that both give the same numbers. The worlds are this course's own.

A world is a list of strings: '#' wall, '.' floor, 'S' start, 'C' the charger (+10, the episode ends), 'P' a pit
(-10, the episode ends). Every move also pays the living reward (a small cost per move). The floor is slippery: a move
goes where it was meant with probability 1 - noise and slides to each side with probability noise / 2. A move into a
wall leaves the robot where it was."""
from collections import deque

from .classic_games import rng

BRIDGE = [
    "###########",
    "#.........#",
    "#.#.#.#.#.#",
    "#S.......C#",
    "#PPPPPPPPP#",
    "###########",
]
# a second floor the robot has never seen, for the features lesson
HALL = [
    "##############",
    "#S....#......#",
    "#.##..#.##.#.#",
    "#.#P......P#.#",
    "#.#.####.#.#.#",
    "#...P..#.#...#",
    "###.##.#.#P#.#",
    "#......P....C#",
    "##############",
]
ACTIONS = ("north", "east", "south", "west")
STEP = {"north": (-1, 0), "east": (0, 1), "south": (1, 0), "west": (0, -1)}
SIDES = {"north": ("west", "east"), "east": ("north", "south"), "south": ("east", "west"), "west": ("south", "north")}
REWARD = {"C": 10.0, "P": -10.0}


def find(world, ch):
    for r, row in enumerate(world):
        if ch in row:
            return (r, row.index(ch))
    raise ValueError(ch)


def states(world):
    return [(r, c) for r, row in enumerate(world) for c, ch in enumerate(row) if ch != "#"]


def terminal(world, s):
    return world[s[0]][s[1]] in REWARD


def move(world, s, a):
    dr, dc = STEP[a]
    t = (s[0] + dr, s[1] + dc)
    return s if world[t[0]][t[1]] == "#" else t


def outcomes(world, s, a, noise):
    """(probability, next cell) for each way the move can go: meant, then slid left, then slid right."""
    left, right = SIDES[a]
    return [(1 - noise, move(world, s, a)), (noise / 2, move(world, s, left)), (noise / 2, move(world, s, right))]


def reward(world, t, living):
    return living + REWARD.get(world[t[0]][t[1]], 0.0)


def q_from(world, V, s, a, noise, gamma, living):
    q = 0.0
    for p, t in outcomes(world, s, a, noise):
        q += p * (reward(world, t, living) + gamma * V[t])
    return q


def greedy(qs):
    """index of the best value; ties go to the first (north, east, south, west)"""
    b = 0
    for i in range(1, len(qs)):
        if qs[i] > qs[b]:
            b = i
    return b


def value_iteration(world, noise=0.2, gamma=0.9, living=-0.1, tol=1e-6, cap=500):
    """Sweeps of V_{k+1}(s) = max_a sum_s' T(s,a,s') [R + gamma V_k(s')]. Returns every sweep's values, the biggest
    change in each sweep, and the policy at the end."""
    S = [s for s in states(world) if not terminal(world, s)]
    V = {s: 0.0 for s in states(world)}
    sweeps, deltas = [dict(V)], []
    for _ in range(cap):
        W = dict(V)
        d = 0.0
        for s in S:
            W[s] = max(q_from(world, V, s, a, noise, gamma, living) for a in ACTIONS)
            d = max(d, abs(W[s] - V[s]))
        V = W
        sweeps.append(dict(V))
        deltas.append(d)
        if d < tol:
            break
    policy = {s: ACTIONS[greedy([q_from(world, V, s, a, noise, gamma, living) for a in ACTIONS])] for s in S}
    return {"V": V, "sweeps": sweeps, "deltas": deltas, "policy": policy}


def slide(world, s, a, noise, u):
    """the cell one move ends in, for a uniform number u in [0, 1)"""
    left, right = SIDES[a]
    if u < 1 - noise:
        return move(world, s, a)
    return move(world, s, left) if u < 1 - noise / 2 else move(world, s, right)


def q_learning(world, episodes=500, alpha=0.5, epsilon=0.2, gamma=0.9, noise=0.2, living=-0.1, seed=1, cap=100):
    """Tabular Q-learning from experience only. Each step draws, in order: one number to choose between exploring and
    the best move, one more for the random move if exploring, and one for how the floor slides."""
    r = rng(seed)
    Q = {s: [0.0] * 4 for s in states(world)}
    start = find(world, "S")
    log = []
    for _ in range(episodes):
        s, ret, n = start, 0.0, 0
        while not terminal(world, s) and n < cap:
            i = int(r() * 4) if r() < epsilon else greedy(Q[s])
            t = slide(world, s, ACTIONS[i], noise, r())
            rw = reward(world, t, living)
            nxt = 0.0 if terminal(world, t) else max(Q[t])
            Q[s][i] += alpha * (rw + gamma * nxt - Q[s][i])
            s, ret, n = t, ret + rw, n + 1
        log.append({"ret": ret, "steps": n, "end": world[s[0]][s[1]] if terminal(world, s) else "time"})
    return {"Q": Q, "log": log}


def charger_distance(world):
    """moves to the charger through floor cells only (pits block), by breadth-first search"""
    g = find(world, "C")
    D = {g: 0}
    q = deque([g])
    while q:
        s = q.popleft()
        for a in ACTIONS:
            t = move(world, s, a)
            if t not in D and world[t[0]][t[1]] != "P":
                D[t] = D[s] + 1
                q.append(t)
    return D


FEATURES = ("bias", "distance", "pits near", "charger")


def features(world, D, s, a, noise):
    """What the robot notices about a move, from the cell t it is meant to end in: 1; the charger distance from t, in
    tens of moves; 1 if t is a pit or next to one, else 0; and the chance the move ends on the charger."""
    t = move(world, s, a)
    near = 0.0
    for u in [t] + [move(world, t, b) for b in ACTIONS]:
        if world[u[0]][u[1]] == "P":
            near = 1.0
    ch = 0.0
    for p, u in outcomes(world, s, a, noise):
        if world[u[0]][u[1]] == "C":
            ch += p
    return [1.0, D.get(t, 30) / 10, near, ch]


def dot(w, f):
    q = 0.0
    for i in range(len(w)):
        q += w[i] * f[i]
    return q


def approx_q(world, episodes=1000, alpha=0.1, epsilon=0.2, gamma=0.9, noise=0.2, living=-0.1, seed=1, cap=100):
    """Q(s, a) = w . f(s, a). Each step moves the weights by alpha * delta * f, one gradient-descent step on
    (target - Q)^2 / 2 with the target held fixed. Same order of random draws as q_learning."""
    r = rng(seed)
    D = charger_distance(world)
    w = [0.0] * len(FEATURES)
    start = find(world, "S")
    log, trace = [], [list(w)]
    for _ in range(episodes):
        s, ret, n = start, 0.0, 0
        while not terminal(world, s) and n < cap:
            fs = [features(world, D, s, a, noise) for a in ACTIONS]
            i = int(r() * 4) if r() < epsilon else greedy([dot(w, f) for f in fs])
            t = slide(world, s, ACTIONS[i], noise, r())
            rw = reward(world, t, living)
            nxt = 0.0 if terminal(world, t) else max(dot(w, features(world, D, t, a, noise)) for a in ACTIONS)
            delta = rw + gamma * nxt - dot(w, fs[i])
            w = [w[k] + alpha * delta * fs[i][k] for k in range(len(w))]
            s, ret, n = t, ret + rw, n + 1
        log.append({"ret": ret, "steps": n, "end": world[s[0]][s[1]] if terminal(world, s) else "time"})
        trace.append(list(w))
    return {"w": w, "log": log, "trace": trace}


def run_policy(world, choose, episodes=1000, noise=0.2, living=-0.1, seed=7, cap=100):
    """Plays a fixed policy many times: how often it reaches the charger, falls in a pit or runs out of moves."""
    r = rng(seed)
    start = find(world, "S")
    out = {"C": 0, "P": 0, "time": 0}
    total = 0.0
    for _ in range(episodes):
        s, n, ret = start, 0, 0.0
        while not terminal(world, s) and n < cap:
            t = slide(world, s, choose(s), noise, r())
            ret += reward(world, t, living)
            s, n = t, n + 1
        out[world[s[0]][s[1]] if terminal(world, s) else "time"] += 1
        total += ret
    out["mean"] = total / episodes
    return out
