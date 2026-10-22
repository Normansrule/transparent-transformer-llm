"""
CHECK EVERY EQUATION IN math/ AGAINST THE CODE
==============================================
Run:  python math/verify.py            (about 20 seconds; exit code 1 if anything fails)

Each check re-computes a claim made in the math chapters, either by running this repository's own code or by an
independent finite difference, and compares the two. If a derivation and the code ever drift apart, this fails.
tests/test_math.py runs the same checks under pytest.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from transparent_transformer import GPT, paths  # noqa: E402
from transparent_transformer.alignment import dpo_loss_and_grad  # noqa: E402
from transparent_transformer.attention import CausalSelfAttention, softmax  # noqa: E402
from transparent_transformer.efficiency import attach_lora, merge_lora, quantize  # noqa: E402
from transparent_transformer.embedding import Embedding  # noqa: E402
from transparent_transformer.layers import GELU, LayerNorm  # noqa: E402
from transparent_transformer.loss import cross_entropy, log_softmax, sequence_logprob  # noqa: E402
from transparent_transformer.optimizer import AdamW, clip_gradients, cosine_schedule  # noqa: E402
from transparent_transformer.sampling import sample_next  # noqa: E402

CHECKS = []


def check(chapter: str):
    def wrap(fn):
        CHECKS.append((chapter, fn))
        return fn
    return wrap


def close(a, b, tol=1e-6):
    return float(np.max(np.abs(np.asarray(a, float) - np.asarray(b, float)))) <= tol


def rel_err(a, b):
    a, b = float(a), float(b)
    return abs(a - b) / max(1e-12, abs(a) + abs(b))


# ====================================================================== 1. the perceptron
def perceptron(X, y, eta=1.0, epochs=100, order=None):
    w, b, mistakes, last = np.zeros(X.shape[1]), 0.0, 0, None
    for _ in range(epochs):
        errs = 0
        for i in (order if order is not None else range(len(X))):
            yhat = int(w @ X[i] + b >= 0)
            e = y[i] - yhat
            w, b = w + eta * e * X[i], b + eta * e
            errs += e != 0
        mistakes += errs
        last = errs
        if errs == 0:
            break
    return w, b, mistakes, last


OR_X, OR_Y = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], float), np.array([0, 1, 1, 1])


@check("1.4")
def or_gate_trace():
    w, b, m, _ = perceptron(OR_X, OR_Y)
    return close(w, [1, 1]) and b == -1 and m == 5, f"w={w.tolist()}, b={b}, mistakes={m}"


@check("1.3")
def learning_rate_does_not_change_mistakes():
    runs = {eta: perceptron(OR_X, OR_Y, eta) for eta in (0.01, 0.1, 1.0, 7.3)}
    ok = all(r[2] == 5 and close(r[0] / eta, [1, 1]) and abs(r[1] / eta + 1) < 1e-9 for eta, r in runs.items())
    return ok, "eta in {0.01, 0.1, 1, 7.3}: always 5 mistakes, weights = eta * (1, 1, -1)"


@check("1.5")
def novikoff_bound():
    Xa, ys = np.c_[OR_X, np.ones(4)], 2 * OR_Y - 1
    u = np.array([2, 2, -1]) / 3
    gamma, R = (ys * (Xa @ u)).min(), np.linalg.norm(Xa, axis=1).max()
    ok = abs(gamma - 1 / 3) < 1e-12 and abs(R ** 2 - 3) < 1e-12 and 5 <= (R / gamma) ** 2
    rng, worst = np.random.default_rng(0), 0.0
    for _ in range(200):                                   # random separable data, random orders
        u = rng.normal(size=3); u /= np.linalg.norm(u)
        X = rng.uniform(-1, 1, size=(30, 2)); Xa2 = np.c_[X, np.ones(30)]
        marg = Xa2 @ u
        keep = np.abs(marg) > 0.15
        X, yy, Xa2 = X[keep], (marg[keep] > 0).astype(int), Xa2[keep]
        g, R2 = (np.where(yy == 1, 1, -1) * (Xa2 @ u)).min(), np.linalg.norm(Xa2, axis=1).max()
        _, _, m, last = perceptron(X, yy, 1.0, 1000, order=rng.permutation(len(X)))
        ok &= last == 0 and m <= (R2 / g) ** 2
        worst = max(worst, m / (R2 / g) ** 2)
    return ok, f"OR: gamma=1/3, R=sqrt(3), bound 27 >= 5; 200 random datasets: worst mistakes/bound = {worst:.2f}"


@check("1.6")
def xor_needs_two_layers():
    _, _, m, last = perceptron(OR_X, np.array([0, 1, 1, 0]), 1.0, 100)
    grid = np.linspace(-3, 3, 25)
    found = any(all(int(w1 * a + w2 * c + b >= 0) == t for (a, c), t in zip(OR_X, [0, 1, 1, 0]))
                for w1 in grid for w2 in grid for b in grid)
    step = lambda z: (z >= 0).astype(int)                                     # noqa: E731
    h1, h2 = step(OR_X.sum(1) - 0.5), step(OR_X.sum(1) - 1.5)
    two_layer = step(h1 - h2 - 0.5)
    return last > 0 and m == 398 and not found and two_layer.tolist() == [0, 1, 1, 0], \
        f"one layer: {m} mistakes in 100 epochs, none of 15,625 grid weights work; two layers: {two_layer.tolist()}"


@check("1.7")
def sigmoid_derivative_and_mlp_size():
    z = np.linspace(-6, 6, 13); s = 1 / (1 + np.exp(-z)); h = 1e-5
    fd = (1 / (1 + np.exp(-(z + h))) - 1 / (1 + np.exp(-(z - h)))) / (2 * h)
    import json
    js = (ROOT / "docs" / "mlp.js").read_text()
    m = json.loads(js[js.index("{"):js.rindex("}") + 1])
    n = sum(np.array(W).size for W in m["W"]) + sum(np.array(b).size for b in m["b"])
    return close(fd, s * (1 - s), 1e-9) and n == 13002, f"sigma' = sigma(1-sigma) to 1e-9; docs/mlp.js holds {n:,} numbers"


# ====================================================================== 2. gradient descent
@check("2.3")
def quadratic_stability_and_rate():
    lam = np.array([1.0, 10.0])
    run = lambda eta, n=200: np.abs((1 - eta * lam) ** n).max()                # noqa: E731
    eta_star = 2 / 11
    w = np.array([1.0, 1.0])
    for _ in range(60):
        w = w - eta_star * lam * w
    measured = (np.abs(w).max()) ** (1 / 60)
    return run(0.19) < 1e-3 and run(0.21) > 1e3 and abs(measured - 9 / 11) < 1e-9, \
        f"eta 0.19 converges, 0.21 diverges; contraction at eta*=2/11 is {measured:.4f} (theory 9/11 = 0.8182)"


@check("2.2")
def descent_lemma():
    rng, ok = np.random.default_rng(1), True
    for _ in range(100):
        M = rng.normal(size=(5, 5)); A = M @ M.T + 0.1 * np.eye(5)
        beta = np.linalg.eigvalsh(A).max()
        L = lambda w: 0.5 * w @ A @ w                                         # noqa: E731,B023
        w = rng.normal(size=5); g = A @ w
        for eta in (0.3 / beta, 1 / beta, 1.9 / beta):
            ok &= L(w - eta * g) <= L(w) - eta * (1 - beta * eta / 2) * g @ g + 1e-9
    return ok, "L(w - eta g) <= L(w) - eta(1 - beta eta/2)|g|^2 on 100 random quadratics, 3 step sizes"


@check("2.5")
def heavy_ball_rate():
    lam, k = np.array([1.0, 10.0]), 10.0
    eta, mu = 4 / (1 + math.sqrt(10)) ** 2, ((math.sqrt(k) - 1) / (math.sqrt(k) + 1)) ** 2
    w, v, norms = np.array([1.0, 1.0]), np.zeros(2), []
    for _ in range(400):
        v = mu * v - eta * lam * w; w = w + v; norms.append(np.abs(w).max())
    rate = (norms[399] / norms[199]) ** (1 / 200)
    theory = (math.sqrt(k) - 1) / (math.sqrt(k) + 1)
    return abs(rate - theory) < 0.01, f"measured contraction {rate:.4f}, theory {theory:.4f} (plain GD: 0.8182)"


@check("2.4")
def minibatch_is_unbiased():
    rng = np.random.default_rng(2)
    X, t = rng.normal(size=(200, 3)), rng.normal(size=200)
    w = rng.normal(size=3)
    per = (X @ w - t)[:, None] * X                             # gradient of 0.5 (x.w - t)^2 per example
    full, B = per.mean(0), 8
    draws = np.array([per[rng.integers(0, 200, B)].mean(0) for _ in range(40000)])
    var_ratio = draws.var(0).sum() / per.var(0).sum()
    return close(draws.mean(0), full, 0.02) and abs(var_ratio - 1 / B) < 0.01, \
        f"mean of 40,000 batches matches the full gradient; variance ratio {var_ratio:.4f} (theory 1/B = {1 / B:.4f})"


@check("2.7")
def adam_matches_the_formula():
    rng = np.random.default_rng(3)
    p = {"W": rng.normal(size=(4, 3)).astype(np.float64), "b": rng.normal(size=3).astype(np.float64)}
    p0 = {k: v.copy() for k, v in p.items()}
    opt, lr, b1, b2, eps = AdamW(p, lr=0.01, weight_decay=0.0), 0.01, 0.9, 0.95, 1e-8
    m = {k: np.zeros_like(v) for k, v in p.items()}; v2 = {k: np.zeros_like(v) for k, v in p.items()}
    ref = {k: x.copy() for k, x in p0.items()}
    ok = True
    for t in range(1, 6):
        g = {k: rng.normal(size=x.shape) for k, x in p.items()}
        opt.step({k: x.copy() for k, x in g.items()})
        for k in ref:
            m[k] = b1 * m[k] + (1 - b1) * g[k]; v2[k] = b2 * v2[k] + (1 - b2) * g[k] ** 2
            ref[k] = ref[k] - lr * (m[k] / (1 - b1 ** t)) / (np.sqrt(v2[k] / (1 - b2 ** t)) + eps)
        ok &= all(close(p[k], ref[k], 1e-12) for k in p)
    q = {"W": np.zeros((3, 3))}; o2 = AdamW(q, lr=0.01, weight_decay=0.0)
    g = np.array([[1e-3, -5.0, 200.0]] * 3); o2.step({"W": g.copy()})
    first = close(q["W"], -0.01 * np.sign(g), 1e-6)
    r1, r2 = {"W": np.zeros(3)}, {"W": np.zeros(3)}
    o3, o4 = AdamW(r1, lr=0.01), AdamW(r2, lr=0.01)
    for _ in range(5):
        gg = rng.normal(size=3); o3.step({"W": gg.copy()}); o4.step({"W": 1000 * gg})
    return ok and first and close(r1["W"], r2["W"], 1e-8), \
        "5 steps of optimizer.AdamW = the formula to 1e-12; step 1 = -lr*sign(g); gradients x1000 give the same update"


@check("2.8")
def adamw_decays_matrices_only():
    p = {"W": np.ones((2, 2)), "b": np.ones(2)}
    AdamW(p, lr=0.1, weight_decay=0.5).step({"W": np.zeros((2, 2)), "b": np.zeros(2)})
    return close(p["W"], 0.95 * np.ones((2, 2))) and close(p["b"], np.ones(2)), "zero gradient: W shrinks by (1 - 0.1*0.5), b unchanged"


@check("2.9")
def clipping_and_schedule():
    rng = np.random.default_rng(4)
    g = {"a": rng.normal(size=(3, 4)), "b": rng.normal(size=5)}
    before = np.concatenate([x.ravel() for x in g.values()]).copy()
    norm = clip_gradients(g, 1.0)
    after = np.concatenate([x.ravel() for x in g.values()])
    ok = abs(norm - np.linalg.norm(before)) < 1e-9 and abs(np.linalg.norm(after) - 1) < 1e-5 and close(after / np.linalg.norm(after), before / norm, 1e-9)
    N, W, f, peak = 1500, 50, 0.1, 3e-3
    formula = lambda t: peak * (t + 1) / W if t < W else peak * (f + (1 - f) * 0.5 * (1 + math.cos(math.pi * (t - W) / (N - W))))  # noqa: E731
    ok &= all(abs(cosine_schedule(t, N, peak) - formula(t)) < 1e-15 for t in (0, 10, 49, 50, 700, 1499))
    return ok, f"norm {norm:.3f} clipped to 1.000 with direction kept; schedule = formula at 6 points"


# ====================================================================== 3. softmax and cross-entropy
@check("3.1")
def softmax_shift_and_stability():
    z = np.array([2.0, 1.0, 0.1])
    big = log_softmax(np.array([1000.0, 999.0, 998.1]))
    return close(softmax(z), softmax(z + 100), 1e-12) and np.isfinite(big).all() and close(np.exp(big), softmax(z), 1e-12) and \
        close(softmax(z), [0.659, 0.2424, 0.0986], 1e-4), "shift by 100 changes nothing; logits near 1000 stay finite"


@check("3.2")
def softmax_vjp():
    rng = np.random.default_rng(5); z, d = rng.normal(size=6), rng.normal(size=6)
    p, h = softmax(z), 1e-6
    fd = np.array([(d @ softmax(z + h * e) - d @ softmax(z - h * e)) / (2 * h) for e in np.eye(6)])
    return close(fd, p * (d - d @ p), 1e-8), "p * (d - <d, p>) matches finite differences"


@check("3.4")
def cross_entropy_gradient():
    z, y = np.array([[[2.0, 1.0, 0.1]]], np.float64), np.array([[0]])
    loss, dz = cross_entropy(z, y)
    rng = np.random.default_rng(6)
    Z, Y, Mk = rng.normal(size=(2, 5, 7)), rng.integers(0, 7, (2, 5)), (rng.random((2, 5)) > 0.4).astype(float)
    L, D = cross_entropy(Z, Y, Mk)
    P = np.exp(log_softmax(Z)); E = np.eye(7)[Y]
    return abs(loss - 0.41703) < 1e-5 and close(dz[0, 0], [-0.341, 0.2424, 0.0986], 1e-4) and \
        close(D, (P - E) * (Mk / Mk.sum())[..., None], 1e-12), "loss 0.417, gradient (-0.341, 0.242, 0.099); masked mean exact"


@check("3.7")
def sampling_rules():
    z = np.array([3.0, 2.5, 1.0, 0.5, -1.0])
    _, info = sample_next(z, temperature=1.0, top_k=3, top_p=0.9, rng=np.random.default_rng(0))
    H = lambda T: float(-(softmax(np.array([2, 1, 0.1]) / T) * np.log(softmax(np.array([2, 1, 0.1]) / T))).sum())  # noqa: E731
    return close(info["final_probs"], [0.6225, 0.3775, 0, 0, 0], 1e-4) and H(0.5) < H(1) < H(2) < math.log(3), \
        f"top-3 then top-0.9 keeps 2 tokens (0.623, 0.377); entropy {H(0.5):.3f} < {H(1):.3f} < {H(2):.3f}"


# ====================================================================== 4. backpropagation
def fd_check(f, x, grad, n=12, h=1e-5, seed=0):
    rng, worst = np.random.default_rng(seed), 0.0
    for _ in range(n):
        idx = tuple(rng.integers(0, s) for s in x.shape)
        old = x[idx]; x[idx] = old + h; a = f(); x[idx] = old - h; b = f(); x[idx] = old
        worst = max(worst, abs((a - b) / (2 * h) - grad[idx]) / max(1e-8, abs(grad[idx]) + abs((a - b) / (2 * h))))
    return worst


@check("4.4")
def gelu_derivative():
    g, x = GELU(), np.linspace(-4, 4, 33)
    y = g.forward(x); d = g.backward(np.ones_like(x)); h = 1e-6
    fd = (GELU().forward(x + h) - GELU().forward(x - h)) / (2 * h)
    exact_at_minus1 = -1 * 0.5 * (1 + math.erf(-1 / math.sqrt(2)))
    return close(d, fd, 1e-8) and abs(y[12] - exact_at_minus1) < 1e-3, f"derivative matches to 1e-8; GELU(-1) = {y[12]:.4f} (exact x*Phi(x) = {exact_at_minus1:.4f})"


@check("4.5")
def layernorm_backward():
    rng = np.random.default_rng(7)
    ln, x, up = LayerNorm(8), rng.normal(size=(3, 8)), rng.normal(size=(3, 8))
    ln.params["g"] = rng.normal(size=8); ln.params["b"] = rng.normal(size=8)
    ln.forward(x); dx = ln.backward(up)
    err = fd_check(lambda: float((LayerNorm.forward(ln, x) * up).sum()), x, dx)
    return err < 1e-6 and close(dx.sum(-1), 0, 1e-10), f"max relative error {err:.1e}; every row of dx sums to 0"


@check("4.6")
def attention_backward_and_scaling():
    rng = np.random.default_rng(8)
    att = CausalSelfAttention(16, 4, rng); x = rng.normal(size=(2, 5, 16)); up = rng.normal(size=(2, 5, 16))
    for lin in (att.qkv, att.proj):
        for k in lin.params:
            lin.params[k] = lin.params[k].astype(np.float64) * 20
    att.forward(x); dx = att.backward(up)
    err = fd_check(lambda: float((att.forward(x) * up).sum()), x, dx, n=20)
    att.forward(x)
    masked_zero = np.all(att.weights[..., np.triu_indices(5, 1)[0], np.triu_indices(5, 1)[1]] == 0)
    q, k = rng.normal(size=(200000, 16)), rng.normal(size=(200000, 16))
    var = float(((q * k).sum(1)).var())
    return err < 1e-6 and masked_zero and abs(var - 16) < 0.3, f"relative error {err:.1e}; future weights exactly 0; Var(q.k) = {var:.2f} for d_h = 16"


@check("4.8")
def embedding_scatter_add():
    rng = np.random.default_rng(9); e = Embedding(10, 6, 4, rng)
    ids = np.array([[3, 7, 3, 3]]); up = rng.normal(size=(1, 4, 4))
    e.forward(ids); e.backward(up)
    return close(e.grads["tok"][3], up[0, [0, 2, 3]].sum(0), 1e-6) and close(e.grads["tok"][5], 0) and close(e.grads["pos"][:4], up[0], 1e-6), \
        "token 3 used three times collects the sum of three gradients; unused rows get 0"


@check("4.9")
def parameter_count():
    from make_visuals import n_params
    m = GPT.load(paths.ALIGNED_MODEL)
    return m.num_parameters() == 153344 == sum(n_params(768, 64, 64, 2, 256).values()) and sum(n_params(50257, 1024, 768, 12, 3072).values()) == 124439808, \
        "formula = model = 153,344; GPT-2 small = 124,439,808"


@check("4.11")
def whole_model_gradients():
    m = GPT.load(paths.ALIGNED_MODEL)
    for k, v in m.parameters().items():
        m.parameters()[k][...] = v                                   # (float32 weights; use a modest h)
    rng = np.random.default_rng(10)
    x, y = rng.integers(0, 768, (2, 12)), rng.integers(0, 768, (2, 12))
    loss = lambda: cross_entropy(m.forward(x), y)[0]                  # noqa: E731
    _, d = cross_entropy(m.forward(x), y); m.backward(d)
    grads, params = m.gradients(), m.parameters()
    worst = {}
    for name in ("embed.tok", "embed.pos", "block0.attn.qkv.W", "block1.attn.proj.W", "block0.mlp.up.W", "block1.mlp.down.b", "block0.ln1.g", "ln_f.b"):
        P, G = params[name], grads[name]
        idx = np.unravel_index(np.argsort(-np.abs(G).ravel())[:3], G.shape)
        for i in zip(*idx):
            old = P[i]; P[i] = old + 1e-2; a = loss(); P[i] = old - 1e-2; b = loss(); P[i] = old
            worst[name] = max(worst.get(name, 0), rel_err((a - b) / 2e-2, G[i]))
    return max(worst.values()) < 2e-2, "relative error per parameter type: " + ", ".join(f"{k} {v:.0e}" for k, v in worst.items())


# ====================================================================== 5. alignment
@check("5.2")
def kl_regularised_optimum():
    rng, beta = np.random.default_rng(11), 0.5
    ref, r = softmax(rng.normal(size=6)), rng.normal(size=6)
    J = lambda p: p @ r - beta * (p * np.log(p / ref)).sum()          # noqa: E731
    star = ref * np.exp(r / beta); star /= star.sum()
    best = max(J(softmax(np.log(star) + 0.3 * rng.normal(size=6))) for _ in range(2000))
    Z = (ref * np.exp(r / beta)).sum()
    return best < J(star) and abs(J(star) - beta * math.log(Z)) < 1e-12, f"pi* = ref e^(r/beta)/Z beats 2,000 nearby policies; max value = beta log Z = {J(star):.4f}"


@check("5.3")
def bradley_terry_gradient():
    rng = np.random.default_rng(12); fw, fl, w, lam = rng.normal(size=(20, 5)), rng.normal(size=(20, 5)), rng.normal(size=5), 1e-3
    L = lambda w: float(np.mean(np.log1p(np.exp(-(fw - fl) @ w))) + lam / 2 * w @ w)   # noqa: E731
    d = (fw - fl) @ w; s = 1 / (1 + np.exp(-d))
    g = -((1 - s)[:, None] * (fw - fl)).mean(0) + lam * w
    fd = np.array([(L(w + 1e-6 * e) - L(w - 1e-6 * e)) / 2e-6 for e in np.eye(5)])
    return close(fd, g, 1e-8), "the reward model's hand gradient matches finite differences"


@check("5.4")
def dpo_gradient():
    m, rng = GPT.load(paths.ALIGNED_MODEL), np.random.default_rng(13)
    x, y = rng.integers(0, 768, (4, 10)), rng.integers(0, 768, (4, 10))
    mask = np.zeros((4, 10), np.float32); mask[:, 5:] = 1
    ref = sequence_logprob(m.forward(x) + rng.normal(0, 0.5, (4, 10, 768)), y, mask)
    W = m.parameters()["block1.mlp.up.W"]
    loss = lambda: dpo_loss_and_grad(m.forward(x), y, mask, ref, 0.2)[0]   # noqa: E731
    _, d, _ = dpo_loss_and_grad(m.forward(x), y, mask, ref, 0.2); m.backward(d)
    G = m.gradients()["block1.mlp.up.W"]
    i = np.unravel_index(np.argmax(np.abs(G)), G.shape); old = W[i]
    W[i] = old + 1e-2; a = loss(); W[i] = old - 1e-2; b = loss(); W[i] = old
    e = rel_err((a - b) / 2e-2, G[i])
    return e < 2e-2, f"alignment.dpo_loss_and_grad through the whole model: relative error {e:.0e}"


@check("5.5")
def reinforce_estimator():
    rng = np.random.default_rng(14); z, R = rng.normal(size=5), rng.normal(size=5) + 3
    p = softmax(z)
    exact = p * (R - p @ R)                                            # d/dz of E[R] for a softmax policy
    ys = rng.choice(5, size=200000, p=p)
    score = np.eye(5)[ys] - p                                          # grad of log p(y) wrt z
    plain = (R[ys][:, None] * score)
    based = ((R[ys] - p @ R)[:, None] * score)
    return close(plain.mean(0), exact, 0.03) and close(based.mean(0), exact, 0.01) and based.var(0).sum() < plain.var(0).sum() / 5, \
        f"both estimators are unbiased; the baseline cuts the variance {plain.var(0).sum() / based.var(0).sum():.0f}x"


# ====================================================================== 6. LoRA and quantization
@check("6.1")
def lora_gradients_and_merge():
    m = GPT.load(paths.ALIGNED_MODEL); x, y = np.array([[1, 2, 3, 4, 5]]), np.array([[2, 3, 4, 5, 6]])
    p, g = attach_lora(m)
    _, d = cross_entropy(m.forward(x), y); m.backward(d)
    a_zero = all(np.abs(g[k]).max() == 0 for k in g if k.endswith(".A"))
    b_moves = all(np.abs(g[k]).max() > 0 for k in g if k.endswith(".B"))
    rng = np.random.default_rng(15)
    for k in p:
        p[k] += rng.normal(0, 0.05, p[k].shape).astype(np.float32)
    _, d = cross_entropy(m.forward(x), y); m.backward(d)
    k = "block1.mlp.down.A"; i = np.unravel_index(np.argmax(np.abs(g[k])), g[k].shape); old = p[k][i]
    p[k][i] = old + 1e-3; a = cross_entropy(m.forward(x), y)[0]; p[k][i] = old - 1e-3; b = cross_entropy(m.forward(x), y)[0]; p[k][i] = old
    e = rel_err((a - b) / 2e-3, g[k][i])
    before = m.forward(x).copy(); merge_lora(m, p)
    n = sum(v.size for v in p.values())
    return a_zero and b_moves and e < 1e-2 and close(m.forward(x), before, 1e-4) and n == 8192, \
        f"first step: every A gradient is 0, every B gradient is not; dA matches finite differences ({e:.0e}); merging changes nothing; {n:,} numbers"


@check("6.2")
def quantization_error():
    m, out = GPT.load(paths.ALIGNED_MODEL), []
    for bits in (8, 4):
        L, worst, sq, pred, n = 2 ** (bits - 1) - 1, 0.0, 0.0, 0.0, 0
        q, _ = quantize(m, bits, None)
        for k, w in m.parameters().items():
            if w.ndim != 2:
                continue
            s = np.abs(w).max(axis=0, keepdims=True) / L
            e = q.parameters()[k] - w
            worst = max(worst, float((np.abs(e) / s).max())); sq += float((e.astype(np.float64) ** 2).sum())
            pred += float(((s.astype(np.float64) ** 2 / 12) * np.ones_like(w)).sum()); n += w.size
        out.append((bits, worst, math.sqrt(sq / n), math.sqrt(pred / n)))
    ok = all(wst <= 0.5 + 1e-4 for _, wst, _, _ in out) and abs(out[0][2] / out[0][3] - 1) < 0.02 and abs(out[1][2] / out[1][3] - 1) < 0.05
    return ok, "; ".join(f"{b}-bit: worst {w:.3f}s, RMS {r:.6f} vs s/sqrt(12) {p:.6f}" for b, w, r, p in out)


def run_all(verbose=True) -> list[tuple[str, str, bool, str]]:
    results = []
    for chapter, fn in CHECKS:
        try:
            ok, detail = fn()
        except Exception as e:  # noqa: BLE001
            ok, detail = False, f"error: {e!r}"
        results.append((chapter, fn.__name__, bool(ok), detail))
        if verbose:
            print(f"  {'PASS' if ok else 'FAIL'}  §{chapter:<5} {fn.__name__:<34} {detail}")
    return results


if __name__ == "__main__":
    print(f"checking {len(CHECKS)} claims from math/ against the code\n")
    res = run_all()
    bad = [r for r in res if not r[2]]
    print(f"\n{len(res) - len(bad)} of {len(res)} checks passed")
    sys.exit(1 if bad else 0)
