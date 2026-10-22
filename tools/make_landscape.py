"""
MEASURE THE REAL LOSS LANDSCAPE, FOR THE 3D LAB
===============================================
Run:  python tools/make_landscape.py        (about 6 minutes on one laptop core; writes docs/landscape.js)

A loss "landscape" has 153,344 directions, one per parameter, so nobody can draw it. What we CAN draw is a 2-D
slice through it, with loss as height. This script makes three real ones from this repository's model:

1. THE TRAINING PATH.  Replay pretraining exactly as pretrain.py does it (same seed, data order, AdamW, clipping and
   schedule) and save the weights every 25 steps. Principal component analysis (PCA) of those 61 snapshots finds the
   two directions in which the weights moved most; the surface is the loss on the plane through the final weights
   spanned by those two directions, and the path is every snapshot projected onto it (Li et al. 2018, "Visualizing
   the Loss Landscape of Neural Nets"). The replay must end on the shipped model, artifacts/base.npz.

2. AROUND THE FINAL MODEL.  Two random directions, each rescaled row by row to the size of the weights they perturb
   ("filter normalisation", Li et al. 2018), so the picture shows how sharp or flat the minimum really is.

3. THE EMBEDDING CLOUD.  The three principal directions of the 768 x 64 token-embedding table, for a 3-D scatter plot.

It also writes assets/3d/loss_landscape.stl, the training-path surface as a closed, 3D-printable solid that GitHub
shows in its built-in 3D viewer.
"""
from __future__ import annotations

import json
import struct
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from transparent_transformer import GPT, paths  # noqa: E402
from transparent_transformer.config import PRESETS, Config  # noqa: E402
from transparent_transformer.loss import cross_entropy  # noqa: E402
from transparent_transformer.optimizer import AdamW, clip_gradients, cosine_schedule  # noqa: E402
from transparent_transformer.pretrain import get_batch  # noqa: E402
from transparent_transformer.tokenizer import BPETokenizer  # noqa: E402

OUT_JS = ROOT / "docs" / "landscape.js"
OUT_JSON = ROOT / "artifacts" / "landscape.json"
OUT_STL = ROOT / "assets" / "3d" / "loss_landscape.stl"
EVERY, GRID_PATH, GRID_RAND = 25, 33, 25


def flat(model) -> np.ndarray:
    return np.concatenate([v.ravel() for v in model.parameters().values()]).astype(np.float64)


def unflat(model, vec: np.ndarray) -> dict:
    out, i = {}, 0
    for k, v in model.parameters().items():
        out[k] = vec[i:i + v.size].reshape(v.shape).astype(np.float32)
        i += v.size
    return out


def replay(train, cfg, steps, batch, lr):
    """pretrain.py's loop, line for line, keeping a snapshot every EVERY steps."""
    model = GPT(cfg)
    opt = AdamW(model.parameters(), lr=lr)
    rng = np.random.default_rng(cfg.seed)
    snaps, at = [flat(model)], [0]
    for step in range(steps):
        x, y = get_batch(train, batch, cfg.context_length, rng)
        loss, dlogits = cross_entropy(model.forward(x), y)
        model.backward(dlogits)
        grads = model.gradients()
        clip_gradients(grads, 1.0)
        opt.step(grads, lr=cosine_schedule(step, steps, lr))
        if (step + 1) % EVERY == 0:
            snaps.append(flat(model)); at.append(step + 1)
        if (step + 1) % 250 == 0:
            print(f"   replay step {step + 1}/{steps}  loss {loss:.3f}", flush=True)
    return model, np.array(snaps), at


def grid_loss(model, centre, d1, d2, A, B, xb, yb):
    Z = np.zeros((len(B), len(A)))
    for j, b in enumerate(B):
        for i, a in enumerate(A):
            model.set_parameters(unflat(model, centre + a * d1 + b * d2))
            Z[j, i], _ = cross_entropy(model.forward(xb), yb)
    return Z


def filter_normalised(model, rng):
    d, w = [], []
    for k, v in model.parameters().items():
        r = rng.standard_normal(v.shape)
        if v.ndim == 2:                                   # each row scaled to the norm of the matching weight row
            r *= np.linalg.norm(v, axis=1, keepdims=True) / (np.linalg.norm(r, axis=1, keepdims=True) + 1e-12)
        else:
            r[:] = 0.0                                    # biases and LayerNorm gains stay put (as in Li et al.)
        d.append(r.ravel())
    return np.concatenate(d)


def write_stl(path, A, B, Z, size=100.0, base=3.0, relief=36.0):
    """A closed solid: the surface on top, four walls, a flat bottom. Units: millimetres."""
    nx, ny = len(A), len(B)
    zc = np.clip(Z, None, np.percentile(Z, 98))
    H = base + relief * (zc - zc.min()) / (zc.max() - zc.min())
    X = np.linspace(0, size, nx); Y = np.linspace(0, size, ny)
    tris = []

    def quad(p, q, r, s):
        tris.append((p, q, r)); tris.append((p, r, s))

    P = lambda i, j: (X[i], Y[j], H[j, i])
    for j in range(ny - 1):
        for i in range(nx - 1):
            quad(P(i, j), P(i + 1, j), P(i + 1, j + 1), P(i, j + 1))
    for i in range(nx - 1):                               # walls
        quad((X[i], 0, 0), (X[i + 1], 0, 0), P(i + 1, 0), P(i, 0))
        quad((X[i + 1], size, 0), (X[i], size, 0), P(i, ny - 1), P(i + 1, ny - 1))
    for j in range(ny - 1):
        quad((size, Y[j], 0), (size, Y[j + 1], 0), P(nx - 1, j + 1), P(nx - 1, j))
        quad((0, Y[j + 1], 0), (0, Y[j], 0), P(0, j), P(0, j + 1))
    for j in range(ny - 1):                               # bottom, on the same grid as the walls so every edge is shared
        for i in range(nx - 1):
            quad((X[i], Y[j], 0), (X[i], Y[j + 1], 0), (X[i + 1], Y[j + 1], 0), (X[i + 1], Y[j], 0))
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(b"transparent-transformer-llm: real loss landscape, training-path plane"[:80].ljust(80, b" "))
        f.write(struct.pack("<I", len(tris)))
        for a, b, c in tris:
            a, b, c = map(np.array, (a, b, c))
            n = np.cross(b - a, c - a); n = n / (np.linalg.norm(n) + 1e-12)
            f.write(struct.pack("<12fH", *n, *a, *b, *c, 0))
    return len(tris)


def embedding_cloud(tok, model):
    E = model.embed.params["tok"].astype(np.float64)
    text = (paths.DATA / "pretrain.txt").read_text()
    used = sorted(set(tok.encode(text)))
    Eu = E[used] - E[used].mean(0)
    U, S, Vt = np.linalg.svd(Eu, full_matrices=False)
    P = Eu @ Vt[:3].T
    P /= np.abs(P).max()
    var = (S[:3] ** 2) / (S ** 2).sum()
    weather = {"hot", "cold", "warm", "mild", "cool", "sunny", "rainy", "snowy", "windy", "dry", "humid", "cloudy",
               "stormy", "foggy", "clear", "breezy", "wet"}
    pts = []
    for (i, p) in zip(used, P):
        s = tok.token_str(i)
        w = s.strip()
        kind = ("number" if w.isdigit() else "weather" if w.lower() in weather else
                "season" if w.lower() in {"summer", "winter", "spring", "autumn", "fall"} else
                "name" if s.startswith(" ") and w[:1].isupper() and w.isalpha() and len(w) > 2 else
                "punct" if w and not any(ch.isalnum() for ch in w) else "other")
        pts.append([round(float(p[0]), 4), round(float(p[1]), 4), round(float(p[2]), 4), s, kind])
    return {"points": pts, "var": [round(float(v), 4) for v in var]}


def main():
    t0 = time.time()
    preset, steps, batch, _, _ = PRESETS["tiny"]
    cfg = Config(**preset)
    tok = BPETokenizer.load(paths.TOKENIZER)
    ids = np.array(tok.encode((paths.DATA / "pretrain.txt").read_text()), dtype=np.int64)
    split = int(len(ids) * 0.95)
    train, val = ids[:split], ids[split:]
    print(f"1/4 replaying pretraining ({steps} steps, snapshot every {EVERY})", flush=True)
    model, snaps, at = replay(train, cfg, steps, batch, 3e-3)
    base = flat(GPT.load(paths.BASE_MODEL))
    final = snaps[-1]
    replay_err = float(np.max(np.abs(final - base)))
    print(f"   replay vs shipped base.npz: max |difference| = {replay_err:.2e}")

    xb, yb = get_batch(val, 16, cfg.context_length, np.random.default_rng(0))
    print("2/4 the plane of the training path (PCA of the snapshots)", flush=True)
    D = snaps - final
    U, S, Vt = np.linalg.svd(D, full_matrices=False)
    d1, d2 = Vt[0], Vt[1]
    explained = (S[:2] ** 2) / (S ** 2).sum()
    cx, cy = D @ d1, D @ d2
    off_plane = np.linalg.norm(D - np.outer(cx, d1) - np.outer(cy, d2), axis=1) / (np.linalg.norm(D, axis=1) + 1e-12)
    path_loss = []
    for s in snaps:
        model.set_parameters(unflat(model, s))
        path_loss.append(cross_entropy(model.forward(xb), yb)[0])
    pad = 0.12
    A = np.linspace(cx.min() - pad * np.ptp(cx), cx.max() + pad * np.ptp(cx), GRID_PATH)
    B = np.linspace(cy.min() - pad * np.ptp(cy), cy.max() + pad * np.ptp(cy), GRID_PATH)
    Zp = grid_loss(model, final, d1, d2, A, B, xb, yb)
    print(f"   explained variance {explained[0]:.1%} + {explained[1]:.1%}; grid min {Zp.min():.3f}, max {Zp.max():.3f}", flush=True)

    print("3/4 around the final model (filter-normalised random directions)", flush=True)
    rng = np.random.default_rng(7)
    model.set_parameters(unflat(model, final))
    r1, r2 = filter_normalised(model, rng), filter_normalised(model, rng)
    R = np.linspace(-1, 1, GRID_RAND)
    Zr = grid_loss(model, final, r1, r2, R, R, xb, yb)
    model.set_parameters(unflat(model, final))
    print(f"   centre {Zr[GRID_RAND // 2, GRID_RAND // 2]:.3f}, corners {Zr[0, 0]:.2f} {Zr[0, -1]:.2f} {Zr[-1, 0]:.2f} {Zr[-1, -1]:.2f}", flush=True)

    print("4/4 embedding cloud and the printable model", flush=True)
    cloud = embedding_cloud(tok, GPT.load(paths.BASE_MODEL))
    n_tri = write_stl(OUT_STL, A, B, Zp)

    data = {
        "path": {"A": A.round(5).tolist(), "B": B.round(5).tolist(), "Z": Zp.round(4).tolist(),
                 "x": cx.round(5).tolist(), "y": cy.round(5).tolist(), "loss": [round(float(v), 4) for v in path_loss],
                 "steps": at, "explained": [round(float(e), 4) for e in explained],
                 "off_plane": [round(float(o), 4) for o in off_plane]},
        "random": {"R": R.round(4).tolist(), "Z": Zr.round(4).tolist()},
        "cloud": cloud,
        "replay_max_diff": replay_err, "batch": "16 held-out windows of 64 tokens", "stl_triangles": n_tri,
        "seconds": round(time.time() - t0),
    }
    OUT_JSON.write_text(json.dumps(data))
    OUT_JS.write_text("// generated by tools/make_landscape.py: the real loss landscape of this repository's model\n"
                      "window.LANDSCAPE = " + json.dumps(data, separators=(",", ":")) + ";\n")
    print(f"done in {time.time() - t0:.0f} s -> {OUT_JS.relative_to(ROOT)}, {OUT_JSON.relative_to(ROOT)}, "
          f"{OUT_STL.relative_to(ROOT)} ({n_tri} triangles)")


if __name__ == "__main__":
    main()
