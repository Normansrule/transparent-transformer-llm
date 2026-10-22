"""Advanced 8: backpropagation through time for the RNN, the LSTM and the gated linear recurrence, written by hand,
checked against numerical gradients; and the sizes match the lesson transformer."""
import numpy as np
import pytest

from transparent_transformer.loss import cross_entropy
from transparent_transformer.recurrent import FAMILIES, RecConfig, RecurrentLM


@pytest.mark.parametrize("kind,layers", [("rnn", 2), ("lstm", 2), ("ssm", 2)])
def test_backprop_through_time_matches_numerical_gradient(kind, layers):
    model = RecurrentLM(RecConfig(kind=kind, vocab_size=17, d_model=8, n_layers=layers, d_ff=12, seed=0))
    rng = np.random.default_rng(1)
    model.set_parameters({k: v.astype(np.float64) + rng.standard_normal(v.shape) * 0.2 for k, v in model.parameters().items()})
    ids, y = rng.integers(0, 17, (2, 7)), rng.integers(0, 17, (2, 7))
    _, d = cross_entropy(model.forward(ids), y)
    model.backward(d)
    analytic = model.gradients()
    for name, p in model.parameters().items():
        for _ in range(3):
            idx = tuple(rng.integers(0, s) for s in p.shape)
            old = p[idx]
            p[idx] = old + 1e-6; lp, _ = cross_entropy(model.forward(ids), y)
            p[idx] = old - 1e-6; lm, _ = cross_entropy(model.forward(ids), y)
            p[idx] = old
            num = (lp - lm) / 2e-6
            err = abs(num - analytic[name][idx]) / max(1e-12, abs(num) + abs(analytic[name][idx]))
            assert err < 1e-4 or abs(num - analytic[name][idx]) < 1e-9, (kind, name, num, analytic[name][idx])


def test_recurrent_models_are_causal_and_read_any_length():
    model = RecurrentLM(RecConfig(kind="ssm", d_model=16, n_layers=1, d_ff=24))
    ids = np.arange(100)[None] % 768                                    # longer than the 64-token training window
    a = model.forward(ids).copy(); ids2 = ids.copy(); ids2[0, 70] += 1
    b = model.forward(ids2)
    assert np.allclose(a[0, :70], b[0, :70]) and not np.allclose(a[0, 70:], b[0, 70:])


def test_every_family_is_about_the_size_of_the_lesson_transformer():
    for _, flags in FAMILIES:
        assert abs(RecurrentLM(RecConfig(**flags)).num_parameters() - 153_344) < 7_000


def test_parallel_scan_matches_the_loop():
    """The parallel scan computes exactly what the step-by-step loop computes, forward and backward."""
    from transparent_transformer.recurrent import GatedRecurrence, blelloch_scan, linear_scan
    rng = np.random.default_rng(0)
    a, b = rng.uniform(0, 1, (3, 37, 5)), rng.standard_normal((3, 37, 5))
    h, ref = np.zeros((3, 5)), []
    for t in range(37):
        h = a[:, t] * h + b[:, t]
        ref.append(h)
    assert np.allclose(linear_scan(a, b), np.stack(ref, 1)) and np.allclose(blelloch_scan(a, b), np.stack(ref, 1))
    model = RecurrentLM(RecConfig(kind="ssm", vocab_size=17, d_model=8, n_layers=2, d_ff=12, seed=0))
    ids, y = rng.integers(0, 17, (2, 50)), rng.integers(0, 17, (2, 50))
    out, default = {}, GatedRecurrence.parallel
    for par in ("blelloch", True, False):
        GatedRecurrence.parallel = par
        loss, d = cross_entropy(model.forward(ids), y)
        model.backward(d)
        out[par] = (loss, {k: g.copy() for k, g in model.gradients().items()})
    GatedRecurrence.parallel = default
    for par in ("blelloch", True):
        assert abs(out[par][0] - out[False][0]) < 1e-5
        assert all(np.allclose(out[par][1][k], out[False][1][k], atol=1e-6) for k in out[par][1])
