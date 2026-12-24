"""Track F, lesson 5: tracking what you cannot see. A drone hides in a yard; the robot patrols the edge and hears a
noisy reading of how far away the drone is. Two ways to keep a belief about where the drone is: the forward algorithm
(exact, over every cell) and a particle filter (a cloud of guesses that move, get weighed and are drawn again). The
browser twin is web/public/js/track.js; tests/test_classic_track.py checks that both give the same numbers, draw for
draw. The yard, the drone and the sensor are this course's own.

A yard is a list of strings: '#' wall, '.' floor. Each step the drone stays put or moves to a neighbouring floor cell,
each choice equally likely. The sensor reads the walking distance |dr| + |dc| plus noise -2..2 (chances 0.1, 0.2, 0.4,
0.2, 0.1), and never reads below 0."""
from .classic_games import rng

YARD = [
    "#############",
    "#...........#",
    "#.##.###.##.#",
    "#.#.......#.#",
    "#...#.#.#...#",
    "#.#.......#.#",
    "#.##.###.##.#",
    "#...........#",
    "#############",
]
NOISE = ((-2, 0.1), (-1, 0.2), (0, 0.4), (1, 0.2), (2, 0.1))
STEP = ((-1, 0), (0, 1), (1, 0), (0, -1))   # north, east, south, west


def cells(yard):
    return [(r, c) for r, row in enumerate(yard) for c, ch in enumerate(row) if ch != "#"]


def patrol(yard):
    """the robot's loop: round the edge of the yard, clockwise from the top left"""
    h, w = len(yard) - 2, len(yard[0]) - 2
    top = [(1, c) for c in range(1, w + 1)]
    right = [(r, w) for r in range(2, h + 1)]
    bottom = [(h, c) for c in range(w - 1, 0, -1)]
    left = [(r, 1) for r in range(h - 1, 1, -1)]
    return top + right + bottom + left


def options(yard, x):
    """where the drone can be after one step from x: stay, then north, east, south, west if they are floor"""
    out = [x]
    for dr, dc in STEP:
        t = (x[0] + dr, x[1] + dc)
        if yard[t[0]][t[1]] != "#":
            out.append(t)
    return out


def distance(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def likelihood(e, d):
    """chance the sensor reads e when the drone is d away"""
    p = 0.0
    for o, q in NOISE:
        if max(0, d + o) == e:
            p += q
    return p


def read(d, u):
    acc = 0.0
    for o, q in NOISE:
        acc += q
        if u < acc:
            return max(0, d + o)
    return max(0, d + NOISE[-1][0])


def simulate(yard, steps=30, seed=1):
    """the hidden truth: where the drone is, where the robot is and what the sensor reads, step by step"""
    r, C, P = rng(seed), cells(yard), patrol(yard)
    x = C[int(r() * len(C))]
    out = []
    for t in range(steps):
        opts = options(yard, x)
        x = opts[int(r() * len(opts))]
        me = P[t % len(P)]
        out.append({"drone": x, "robot": me, "reading": read(distance(x, me), r())})
    return out


def normalise(B, C):
    z = 0.0
    for x in C:
        z += B[x]
    if z == 0:
        return {x: 1 / len(C) for x in C}
    return {x: B[x] / z for x in C}


def predict(yard, B, C):
    """one step of the drone's motion applied to a belief: push each cell's chance to where it can go"""
    out = {x: 0.0 for x in C}
    for x in C:
        opts = options(yard, x)
        p = B[x] / len(opts)
        for t in opts:
            out[t] += p
    return out


def observe(B, C, robot, e):
    return normalise({x: B[x] * likelihood(e, distance(x, robot)) for x in C}, C)


def forward(yard, run):
    """the forward algorithm: start sure of nothing, then predict and observe at every step. Returns a belief per step."""
    C = cells(yard)
    B = {x: 1 / len(C) for x in C}
    out = []
    for s in run:
        B = observe(predict(yard, B, C), C, s["robot"], s["reading"])
        out.append(B)
    return out


def sensor_only(yard, run):
    """no memory: the belief from the latest reading alone"""
    C = cells(yard)
    return [observe({x: 1.0 for x in C}, C, s["robot"], s["reading"]) for s in run]


def particles(yard, run, n=200, seed=101):
    """a particle filter with n particles: move each one, weigh it by the reading, then draw n again (systematic
    resampling). Returns, per step, the particles after the move, their weights and the particles after the draw."""
    r, C = rng(seed), cells(yard)
    ps = [C[int(r() * len(C))] for _ in range(n)]
    out = []
    for s in run:
        moved = []
        for x in ps:
            opts = options(yard, x)
            moved.append(opts[int(r() * len(opts))])
        w = [likelihood(s["reading"], distance(x, s["robot"])) for x in moved]
        z = 0.0
        for v in w:
            z += v
        if z == 0:
            ps = [C[int(r() * len(C))] for _ in range(n)]
        else:
            u, acc, j, ps = r() / n, w[0] / z, 0, []
            for i in range(n):
                p = u + i / n
                while p > acc and j < n - 1:
                    j += 1
                    acc += w[j] / z
                ps.append(moved[j])
        out.append({"moved": moved, "w": w, "after": ps})
    return out


def counts(ps, C):
    B = {x: 0.0 for x in C}
    for x in ps:
        B[x] += 1 / len(ps)
    return B


def guess(B, C):
    """the most likely cell; ties go to the first in reading order"""
    b = C[0]
    for x in C:
        if B[x] > B[b]:
            b = x
    return b


def gap(A, B, C):
    """total variation distance: half the summed difference, 0 when the beliefs agree, 1 when they share nothing"""
    t = 0.0
    for x in C:
        t += abs(A[x] - B[x])
    return t / 2


def score(yard, runs=200, steps=30, sizes=(10, 50, 200, 1000)):
    """how far each tracker's best guess is from the drone, averaged over every step of every run"""
    C = cells(yard)
    out = {"exact": 0.0, "sensor": 0.0, "hits": 0, "sensorHits": 0, "particles": {n: {"err": 0.0, "gap": 0.0} for n in sizes},
           "byStep": {"exact": [0.0] * steps, "sensor": [0.0] * steps}}
    total = runs * steps
    for seed in range(1, runs + 1):
        run = simulate(yard, steps, seed)
        F, S = forward(yard, run), sensor_only(yard, run)
        for t, s in enumerate(run):
            g, h = guess(F[t], C), guess(S[t], C)
            out["exact"] += distance(g, s["drone"]) / total
            out["sensor"] += distance(h, s["drone"]) / total
            out["hits"] += g == s["drone"]
            out["sensorHits"] += h == s["drone"]
            out["byStep"]["exact"][t] += distance(g, s["drone"]) / runs
            out["byStep"]["sensor"][t] += distance(h, s["drone"]) / runs
        for n in sizes:
            P = particles(yard, run, n, 100 + seed)
            for t, s in enumerate(run):
                B = counts(P[t]["after"], C)
                out["particles"][n]["err"] += distance(guess(B, C), s["drone"]) / total
                out["particles"][n]["gap"] += gap(B, F[t], C) / total
    return out
