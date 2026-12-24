"""Track F, lesson 6: from the robot to the language model. The robot hears short commands, written for this course,
and learns which job each one asks for: first with the perceptron (fix a mistake, move on), then with softmax
regression trained by gradient descent on cross-entropy. Then the same softmax regression learns to predict the next
word, which is the job a language model does. The browser twin is web/public/js/learn.js; tests/test_classic_learn.py
checks both give the same weights and predictions.

Every fourth command of each job is held out for testing. A command becomes a bag of words: 1 for each word it
contains. Ties in a prediction go to the first job in JOBS order."""
import math

from .classic_games import rng

JOBS = ("charge", "dodge", "careful", "track")
COMMANDS = [
    ("charge", "your battery is low so go to the charger"),
    ("charge", "head back to the charger now"),
    ("charge", "go and charge your battery"),
    ("charge", "the battery is almost empty"),
    ("charge", "find the charger before you run out"),
    ("charge", "you need power so go home to charge"),
    ("charge", "top up your battery at the pad"),
    ("charge", "drive to the charging pad"),
    ("charge", "plug in and charge for a while"),
    ("charge", "your power is running out"),
    ("charge", "charge up before the next job"),
    ("charge", "the charger is at the end of the hall"),
    ("charge", "go home and rest on the pad"),
    ("charge", "recharge your battery please"),
    ("charge", "low power so return to the charger"),
    ("charge", "you are almost out of power"),
    ("charge", "get some power from the charger"),
    ("charge", "the pad will fill your battery"),
    ("charge", "stop and charge now"),
    ("charge", "your battery needs a top up"),
    ("dodge", "the drone is coming so run"),
    ("dodge", "get away from the drone"),
    ("dodge", "run before the drone catches you"),
    ("dodge", "keep away from the drone"),
    ("dodge", "the drone is chasing you so move fast"),
    ("dodge", "hide from the drone behind the wall"),
    ("dodge", "do not let the drone catch you"),
    ("dodge", "escape from the drone now"),
    ("dodge", "the drone is close so run away"),
    ("dodge", "stay far from the drone"),
    ("dodge", "move away before it catches you"),
    ("dodge", "it is chasing you so get out"),
    ("dodge", "run to the far corner away from the drone"),
    ("dodge", "the drone wants to catch you"),
    ("dodge", "go fast the drone is behind you"),
    ("dodge", "keep running and do not stop"),
    ("dodge", "duck behind the wall so it cannot reach you"),
    ("dodge", "get out of its way"),
    ("dodge", "flee from the chasing drone"),
    ("dodge", "the drone is near so get away"),
    ("careful", "watch out for the pits"),
    ("careful", "the floor is slippery so go slowly"),
    ("careful", "careful there is a pit ahead"),
    ("careful", "do not fall into the pit"),
    ("careful", "go round the pits not over the bridge"),
    ("careful", "the bridge is slippery so take the long way"),
    ("careful", "slow down near the edge"),
    ("careful", "mind the pit on your left"),
    ("careful", "keep away from the edge of the bridge"),
    ("careful", "step slowly the floor is wet"),
    ("careful", "the pits are along the bridge"),
    ("careful", "take care you might slide"),
    ("careful", "stay off the slippery bridge"),
    ("careful", "you could slip into a pit"),
    ("careful", "go the safe way round"),
    ("careful", "be careful near the pits"),
    ("careful", "do not slide off the edge"),
    ("careful", "walk slowly and stay safe"),
    ("careful", "the floor slides so take care"),
    ("careful", "avoid the pits on the way"),
    ("track", "where is the drone hiding"),
    ("track", "find the hidden drone"),
    ("track", "listen for the drone and guess where it is"),
    ("track", "the drone is hiding somewhere in the yard"),
    ("track", "can you tell where the drone is"),
    ("track", "look for the drone in the yard"),
    ("track", "which cell is the drone in"),
    ("track", "track the drone as it moves"),
    ("track", "use the sensor to find the drone"),
    ("track", "the sensor says the drone is far"),
    ("track", "guess where the hidden drone went"),
    ("track", "keep a belief about the drone"),
    ("track", "how far away is the drone"),
    ("track", "search the yard for the drone"),
    ("track", "the reading says it is close"),
    ("track", "follow the drone with your sensor"),
    ("track", "where did the drone go"),
    ("track", "the drone moved so update your guess"),
    ("track", "work out where the drone is hiding"),
    ("track", "the hidden drone is near the wall"),
]


def words(text):
    return text.lower().split()


def split():
    train, test = [], []
    seen = {j: 0 for j in JOBS}
    for job, text in COMMANDS:
        (test if seen[job] % 4 == 3 else train).append((job, text))
        seen[job] += 1
    return train, test


def vocabulary(rows):
    V = []
    for _, text in rows:
        for w in words(text):
            if w not in V:
                V.append(w)
    return V


def bag(text, V):
    """the indices of the known words in a command, each once, in vocabulary order"""
    ws = set(words(text))
    return [i for i, w in enumerate(V) if w in ws]


def scores(W, b, ids):
    out = list(b)
    for i in ids:
        for k in range(len(out)):
            out[k] += W[i][k]
    return out


def argmax(xs):
    m = 0
    for i in range(1, len(xs)):
        if xs[i] > xs[m]:
            m = i
    return m


def softmax(z):
    m = max(z)
    e = [math.exp(v - m) for v in z]
    s = 0.0
    for v in e:
        s += v
    return [v / s for v in e]


def order(n, r):
    """a shuffled order of 0..n-1 (Fisher-Yates with the shared generator)"""
    idx = list(range(n))
    for i in range(n - 1, 0, -1):
        j = int(r() * (i + 1))
        idx[i], idx[j] = idx[j], idx[i]
    return idx


def accuracy(W, b, rows, V):
    return sum(argmax(scores(W, b, bag(t, V))) == JOBS.index(j) for j, t in rows) / len(rows)


def perceptron(epochs=10, seed=1):
    """the multi-class perceptron: on a mistake, add the words to the right job and take them from the wrong one"""
    train, test = split()
    V, K, r = vocabulary(train), len(JOBS), rng(seed)
    W, b = [[0.0] * K for _ in V], [0.0] * K
    log = []
    for e in range(epochs):
        mistakes = 0
        for n in order(len(train), r):
            job, text = train[n]
            ids, y = bag(text, V), JOBS.index(job)
            p = argmax(scores(W, b, ids))
            if p != y:
                mistakes += 1
                for i in ids:
                    W[i][y] += 1
                    W[i][p] -= 1
                b[y] += 1
                b[p] -= 1
        log.append({"mistakes": mistakes, "train": accuracy(W, b, train, V), "test": accuracy(W, b, test, V)})
    return {"V": V, "W": W, "b": b, "log": log}


def softmax_regression(epochs=30, lr=0.5, seed=1):
    """softmax regression: one gradient step on the cross-entropy of each command"""
    train, test = split()
    V, K, r = vocabulary(train), len(JOBS), rng(seed)
    W, b = [[0.0] * K for _ in V], [0.0] * K
    log = []
    for e in range(epochs):
        loss = 0.0
        for n in order(len(train), r):
            job, text = train[n]
            ids, y = bag(text, V), JOBS.index(job)
            p = softmax(scores(W, b, ids))
            loss += -math.log(p[y]) / len(train)
            for k in range(K):
                g = p[k] - (1.0 if k == y else 0.0)
                b[k] -= lr * g
                for i in ids:
                    W[i][k] -= lr * g
        log.append({"loss": loss, "train": accuracy(W, b, train, V), "test": accuracy(W, b, test, V)})
    return {"V": V, "W": W, "b": b, "log": log}


START, END = "<s>", "</s>"


def tokens(text):
    return [START] + words(text) + [END]


def next_word(epochs=200, lr=2.0):
    """the smallest language model: softmax regression from the previous word to the next one, trained on the
    training commands by gradient descent. Each step uses every pair: a word's row moves by lr times its average
    gradient over the pairs that start with that word. Also returns the counts a table of pairs would give, which is
    the best this model can do."""
    train, test = split()
    V = [START] + vocabulary(train) + [END]
    ix = {w: i for i, w in enumerate(V)}
    n = len(V)
    count = [[0] * n for _ in V]
    for _, text in train:
        t = tokens(text)
        for i in range(len(t) - 1):
            count[ix[t[i]]][ix[t[i + 1]]] += 1
    total = sum(sum(row) for row in count)
    W = [[0.0] * n for _ in V]
    log = []
    for e in range(epochs):
        loss = 0.0
        for a in range(n):
            na = sum(count[a])
            if na == 0:
                continue
            p = softmax(W[a])
            for k in range(n):
                if count[a][k]:
                    loss -= count[a][k] * math.log(p[k]) / total
            for k in range(n):
                W[a][k] -= lr * (p[k] - count[a][k] / na)
        log.append(loss)
    best = 0.0
    for a in range(n):
        na = sum(count[a])
        for c in count[a]:
            if c:
                best -= c * math.log(c / na) / total
    return {"V": V, "W": W, "log": log, "count": count, "pairs": total, "best": best}


def write(model, first, steps=12):
    """greedy writing: from the start and a first word, always take the likeliest next word"""
    V, W = model["V"], model["W"]
    out = [first]
    for _ in range(steps):
        w = V[argmax(softmax(W[V.index(out[-1])]))]
        if w == END:
            break
        out.append(w)
    return out


def sample(model, first, seed=1, steps=12):
    """writing by drawing each next word with its chance, as a language model samples"""
    V, W, r = model["V"], model["W"], rng(seed)
    out = [first]
    for _ in range(steps):
        p, u, acc, k = softmax(W[V.index(out[-1])]), r(), 0.0, 0
        for k in range(len(V)):
            acc += p[k]
            if u < acc:
                break
        if V[k] == END:
            break
        out.append(V[k])
    return out
