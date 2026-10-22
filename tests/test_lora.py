"""LoRA (transparent_transformer/lora.py): its gradients match finite differences, it starts as the base model,
and saving and loading gives the same model."""
import numpy as np

from transparent_transformer.hybrid import make
from transparent_transformer.lora import LoRA
from transparent_transformer.loss import cross_entropy


def tiny():
    m = make("ra", d_model=16, n_heads=2, n_kv_heads=1, d_ff=24, context_length=8)
    m.set_parameters({k: v.astype(np.float64) for k, v in m.parameters().items()})   # 64-bit, for finite differences
    rng = np.random.default_rng(0)
    x, y = rng.integers(0, 768, (2, 8)), rng.integers(0, 768, (2, 8))
    return m, x, y


def loss_of(m, x, y):
    return cross_entropy(m.forward(x), y)[0]


def test_starts_as_the_base_model():
    m, x, y = tiny()
    before = loss_of(m, x, y)
    LoRA(m, rank=4).apply()
    assert abs(loss_of(m, x, y) - before) < 1e-12          # B starts at zero, so A @ B = 0


def test_gradients_match_finite_differences():
    m, x, y = tiny()
    lo = LoRA(m, rank=4, scale=2.0, train_rows=[765, 766])
    rng = np.random.default_rng(1)
    for k in lo.params:                                      # move off the starting point, so both A and B matter
        lo.params[k] += rng.normal(0, 0.05, lo.params[k].shape)
    lo.apply()
    _, dl = cross_entropy(m.forward(x), y)
    m.backward(dl)
    g = lo.gradients()
    for k in ("block0.mix.wv.W.A", "block0.mix.wv.W.B", "block1.attn.wq.W.B", "block1.mlp.down.W.A", "embed.rows"):
        for _ in range(3):
            idx = tuple(rng.integers(0, s) for s in lo.params[k].shape)
            old, h = lo.params[k][idx], 1e-5
            lo.params[k][idx] = old + h; lo.apply(); up = loss_of(m, x, y)
            lo.params[k][idx] = old - h; lo.apply(); down = loss_of(m, x, y)
            lo.params[k][idx] = old; lo.apply()
            assert abs((up - down) / (2 * h) - g[k][idx]) < 1e-6 * max(1, abs(g[k][idx])), k


def test_save_and_load(tmp_path):
    m, x, y = tiny()
    lo = LoRA(m, rank=4, train_rows=[767])
    for k in lo.params:
        lo.params[k] += 0.1
    lo.apply()
    want = loss_of(m, x, y)
    lo.save(tmp_path / "a.npz")
    m2, _, _ = tiny()
    LoRA.load_into(m2, tmp_path / "a.npz")
    assert abs(loss_of(m2, x, y) - want) < 1e-12
    assert lo.num_parameters() == sum(4 * (w.shape[0] + w.shape[1]) for w in lo.W.values()) + 16
