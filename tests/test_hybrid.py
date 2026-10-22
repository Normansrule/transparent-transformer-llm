"""Advanced 9: hybrids of attention and recurrence blocks. Gradients by hand match numerical ones, the model is causal
and reads past its training length, the study designs match the lesson model's size, and the flagship and its rival
have the same size."""
import numpy as np
import pytest

from transparent_transformer.hybrid import FLAGSHIPS, STUDY, HybridConfig, HybridLM, make
from transparent_transformer.loss import cross_entropy


@pytest.mark.parametrize("pattern", ["ra", "ar", "rar"])
def test_hybrid_backward_matches_numerical_gradient(pattern):
    model = HybridLM(HybridConfig(vocab_size=17, context_length=8, d_model=8, n_heads=2, n_kv_heads=1, d_ff=12,
                                  norm="rms", pos="rope", mlp="swiglu", bias=False, pattern=pattern, seed=0))
    rng = np.random.default_rng(1)
    model.set_parameters({k: v.astype(np.float64) + rng.standard_normal(v.shape) * 0.2 for k, v in model.parameters().items()})
    ids, y = rng.integers(0, 17, (2, 7)), rng.integers(0, 17, (2, 7))
    _, d = cross_entropy(model.forward(ids), y)
    model.backward(d)
    analytic = model.gradients()
    assert set(analytic) == set(model.parameters())
    for name, p in model.parameters().items():
        for _ in range(3):
            idx = tuple(rng.integers(0, s) for s in p.shape)
            old = p[idx]
            p[idx] = old + 1e-5; lp, _ = cross_entropy(model.forward(ids), y)
            p[idx] = old - 1e-5; lm, _ = cross_entropy(model.forward(ids), y)
            p[idx] = old
            num = (lp - lm) / 2e-5
            err = abs(num - analytic[name][idx]) / max(1e-12, abs(num) + abs(analytic[name][idx]))
            assert err < 1e-3 or abs(num - analytic[name][idx]) < 1e-7, (pattern, name, num, analytic[name][idx])


def test_hybrid_is_causal_and_reads_past_its_window():
    model = make("ra", d_ff=196)
    ids = np.arange(100)[None] % 768
    a = model.forward(ids).copy(); ids2 = ids.copy(); ids2[0, 70] += 1
    b = model.forward(ids2)
    assert np.allclose(a[0, :70], b[0, :70], atol=1e-5) and not np.allclose(a[0, 70:], b[0, 70:])


def test_sizes_match():
    for _, pattern, d_ff in STUDY:
        assert abs(make(pattern, d_ff=d_ff).num_parameters() - 153_344) < 1_000
    h, a = (make(**FLAGSHIPS[k]).num_parameters() for k in ("hybrid", "attention"))
    assert abs(h - a) / h < 0.005 and h > 4_000_000


def test_save_load_and_memory(tmp_path):
    m = make("ra", d_ff=196)
    m.save(tmp_path / "h.npz")
    m2 = HybridLM.load(tmp_path / "h.npz")
    ids = np.arange(20)[None]
    assert m2.cfg.pattern == "ra" and np.allclose(m.forward(ids), m2.forward(ids))
    # one attention block: K and V for 2 heads of 16 numbers per token; one recurrence block: 64 numbers; 2 bytes each
    assert m.memory_bytes(1000) == 2 * (2 * 2 * 16 * 1000 + 64)


def test_sliding_window_reach():
    """With a 64-token window, 2 attention layers reach back 2 x 63 tokens and no further; a recurrence block
    carries information from any distance."""
    ids = np.arange(200)[None] % 768
    ids2 = ids.copy(); ids2[0, 10] += 1
    att = make("aa")
    for b in att.blocks:
        b.attn.window = 64
    a, b = att.forward(ids).copy(), att.forward(ids2)
    assert np.abs(a[0, 136] - b[0, 136]).max() > 0 and np.array_equal(a[0, 137:], b[0, 137:])
    hyb = make("ra", d_ff=196)
    for blk in hyb.blocks:
        if hasattr(blk, "attn"):
            blk.attn.window = 64
    a, b = hyb.forward(ids).copy(), hyb.forward(ids2)
    assert np.abs(a[0, 199] - b[0, 199]).max() > 0                     # it fades with distance, but is never cut off
