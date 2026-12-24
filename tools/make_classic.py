"""Track B, classic machine learning: every number of the four Track B lessons, on Fisher's Iris flowers.

data/iris.csv holds the 150 flowers with the 120/30 train/test split already used by backprop_by_hand.py. This script
computes, with NumPy:

  B1 linear regression   petal width from petal length: least squares on the 120 training flowers, its test error,
                         and gradient descent reaching the same line.
  B2 perceptron rule     the OR trace (5 mistakes), then setosa against versicolor on the two petal measurements:
                         mistakes, the final line, and Novikoff's bound (R / gamma)^2 on those mistakes.
  B3 gradient descent    the bowl-shaped loss of B1: its Hessian, the largest safe learning rate 2 / lambda_max, and
                         how many steps the best fixed rate needs, before and after centring the input.
  B4 overfitting         petal length from sepal length with a polynomial of degree 0 to 9, fitted on 15 training
                         flowers; error on the fitting flowers, on the other 105 (validation), and on the test 30.

and writes artifacts/classic_ml.json. web/public/js/classic.js does the same in the browser, and
tests/test_track_b_lessons.py checks the two agree.

    python tools/make_classic.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TOL = 1e-6                    # gradient descent has converged when it is this close to the least-squares answer
FIT_N, FIT_SEED, MAX_DEG = 15, 0, 9


def iris():
    rows = [l.split(",") for l in (ROOT / "data" / "iris.csv").read_text().splitlines()[1:]]
    X = np.array([[float(v) for v in r[:4]] for r in rows])
    return X, np.array([int(r[4]) for r in rows]), np.array([r[5] == "test" for r in rows])


# ------------------------------------------------------------------------------------------- B1 and B3
def least_squares(x, y):
    """Slope and intercept that minimise the mean squared error, from the normal equations."""
    xm, ym = x.mean(), y.mean()
    w = ((x - xm) * (y - ym)).sum() / ((x - xm) ** 2).sum()
    return w, ym - w * xm


def mse(w, b, x, y):
    return float(np.mean((w * x + b - y) ** 2))


def descend(x, y, lr, steps=100000, target=None):
    """Plain gradient descent on the mean squared error from (w, b) = (0, 0). Returns the steps until (w, b) is within
    TOL of target (or None), and the path every step (for the first 200)."""
    w = b = 0.0
    path = [[w, b]]
    for t in range(1, steps + 1):
        r = w * x + b - y
        w, b = w - lr * 2 * np.mean(r * x), b - lr * 2 * np.mean(r)
        if t <= 200:
            path.append([w, b])
        if not np.isfinite(w) or abs(w) > 1e6:
            return None, path
        if target is not None and np.hypot(w - target[0], b - target[1]) < TOL:
            return t, path
    return None, path


def bowl(x):
    """The Hessian of the mean squared error in (w, b), and its eigenvalues (smallest first)."""
    H = 2 * np.array([[np.mean(x * x), np.mean(x)], [np.mean(x), 1.0]])
    return H, np.linalg.eigvalsh(H)


# ------------------------------------------------------------------------------------------- B2
def perceptron(X, y, eta=1.0, epochs=100):
    """Rosenblatt's rule, in order, until an epoch has no mistakes. Every mistake is recorded."""
    w, b, log = np.zeros(X.shape[1]), 0.0, []
    for ep in range(epochs):
        errs = 0
        for i in range(len(X)):
            yhat = int(w @ X[i] + b >= 0)
            e = y[i] - yhat
            if e:
                w, b = w + eta * e * X[i], b + eta * e
                errs += 1
                log.append({"epoch": ep, "i": i, "e": int(e), "w": w.tolist(), "b": b})
        if errs == 0:
            return w, b, log, ep + 1
    return w, b, log, None


def novikoff(X, y, w, b):
    """Novikoff's bound (R / gamma)^2 with the separating direction u = (w, b) / |(w, b)| of the final line."""
    Xa, s = np.c_[X, np.ones(len(X))], 2 * y - 1
    u = np.r_[w, b]; u = u / np.linalg.norm(u)
    gamma, R = float((s * (Xa @ u)).min()), float(np.linalg.norm(Xa, axis=1).max())
    return gamma, R, (R / gamma) ** 2


# ------------------------------------------------------------------------------------------- B4
def polyfit(x, y, d):
    """Least-squares polynomial of degree d by Householder QR (the same steps as classic.js)."""
    A = np.vander(x, d + 1, increasing=True)
    Q, Rm = np.linalg.qr(A)
    return np.linalg.solve(Rm, Q.T @ y)


def polyval(c, x):
    return np.vander(x, len(c), increasing=True) @ c


def build() -> dict:
    X, sp, test = iris()
    tr, te = ~test, test
    out: dict = {"n": len(X), "n_train": int(tr.sum()), "n_test": int(te.sum())}

    # B1: petal width from petal length
    x, y = X[tr, 2], X[tr, 3]
    w, b = least_squares(x, y)
    ss = ((y - y.mean()) ** 2).sum()
    out["linreg"] = {"w": w, "b": b, "mse_train": mse(w, b, x, y), "mse_test": mse(w, b, X[te, 2], X[te, 3]),
                     "r2": 1 - mse(w, b, x, y) * len(x) / ss, "mean_y": float(y.mean()), "mse_mean_test": float(np.mean((X[te, 3] - y.mean()) ** 2)),
                     "xbar": float(x.mean()), "ybar": float(y.mean()), "sxy": float(((x - x.mean()) * (y - y.mean())).sum()), "sxx": float(((x - x.mean()) ** 2).sum())}

    # B3: the bowl, raw and centred
    desc = {}
    for key, xx in (("raw", x), ("centred", x - x.mean())):
        H, lam = bowl(xx)
        tw, tb = least_squares(xx, y)
        best = 2 / (lam[0] + lam[1])
        steps, path = descend(xx, y, best, target=(tw, tb))
        unsafe, _ = descend(xx, y, 1.02 * 2 / lam[1], steps=400)
        desc[key] = {"H": H.tolist(), "lam": lam.tolist(), "kappa": lam[1] / lam[0], "lr_max": 2 / lam[1], "lr_best": best,
                     "rate": (lam[1] - lam[0]) / (lam[1] + lam[0]), "steps": steps, "target": [tw, tb], "diverges_above": unsafe is None}
    out["descent"] = desc

    # B2: OR, then setosa against versicolor on the petals
    OR_X, OR_Y = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], float), np.array([0, 1, 1, 1])
    w2, b2, log, ep = perceptron(OR_X, OR_Y)
    g, R, bound = novikoff(OR_X, OR_Y, np.array([2.0, 2.0]), -1.0)
    out["or"] = {"w": w2.tolist(), "b": b2, "log": log, "epochs": ep, "gamma": g, "R": R, "bound": bound}
    keep = tr & (sp < 2)
    Xp, yp = X[keep][:, 2:4], sp[keep]
    w3, b3, log3, ep3 = perceptron(Xp, yp)
    g3, R3, bound3 = novikoff(Xp, yp, w3, b3)
    tk = te & (sp < 2)
    acc = float(np.mean((X[tk][:, 2:4] @ w3 + b3 >= 0).astype(int) == sp[tk]))
    out["iris_perceptron"] = {"n": int(keep.sum()), "w": w3.tolist(), "b": b3, "mistakes": len(log3), "epochs": ep3,
                              "gamma": g3, "R": R3, "bound": bound3, "test_n": int(tk.sum()), "test_acc": acc, "first": log3[:6]}
    xor_w, xor_b, xor_log, xor_ep = perceptron(OR_X, np.array([0, 1, 1, 0]))
    out["xor"] = {"epochs": xor_ep, "mistakes": len(xor_log)}

    # B4: petal length from sepal length, polynomial degrees 0..MAX_DEG on FIT_N training flowers
    idx = np.flatnonzero(tr)
    perm = np.random.default_rng(FIT_SEED).permutation(idx)
    fit, val = perm[:FIT_N], perm[FIT_N:]
    xs, ys = X[:, 0], X[:, 2]
    mu, sd = xs[fit].mean(), xs[fit].std()
    z = (xs - mu) / sd
    rows = []
    for d in range(MAX_DEG + 1):
        c = polyfit(z[fit], ys[fit], d)
        err = {k: float(np.mean((polyval(c, z[s]) - ys[s]) ** 2)) for k, s in (("fit", fit), ("val", val), ("test", np.flatnonzero(te)))}
        rows.append({"degree": d, "coef": c.tolist(), **err})
    best = min(rows, key=lambda r: r["val"])
    out["overfit"] = {"perm": perm.tolist(), "fit_idx": fit.tolist(), "val_n": len(val), "mu": mu, "sd": sd, "rows": rows, "best_degree": best["degree"]}
    return out


def main() -> None:
    data = build()
    path = ROOT / "artifacts" / "classic_ml.json"
    path.write_text(json.dumps(data, indent=1, default=float) + "\n", encoding="utf-8")
    L, D, P, O = data["linreg"], data["descent"], data["iris_perceptron"], data["overfit"]
    print(f"B1 width = {L['w']:.4f} length + {L['b']:.4f}; MSE train {L['mse_train']:.4f} test {L['mse_test']:.4f}; R2 {L['r2']:.3f}")
    for k, v in D.items():
        print(f"B3 {k}: lam {v['lam']}, kappa {v['kappa']:.1f}, lr_max {v['lr_max']:.4f}, best {v['lr_best']:.4f}: {v['steps']} steps; diverges above: {v['diverges_above']}")
    print(f"B2 OR {data['or']['w']} {data['or']['b']} in {len(data['or']['log'])} mistakes; bound {data['or']['bound']:.1f}")
    print(f"B2 iris: {P['n']} flowers, {P['mistakes']} mistakes, {P['epochs']} epochs, w {P['w']} b {P['b']}, gamma {P['gamma']:.4f} R {P['R']:.3f} bound {P['bound']:.0f}; test {P['test_acc']} on {P['test_n']}")
    print(f"B2 xor: epochs {data['xor']}")
    for r in O["rows"]:
        print(f"B4 degree {r['degree']}: fit {r['fit']:.4f} val {r['val']:.4g} test {r['test']:.4g}")
    print("best degree", O["best_degree"], "wrote", path.relative_to(ROOT))


if __name__ == "__main__":
    main()
