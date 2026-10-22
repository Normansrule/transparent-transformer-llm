"""Advanced 2: every new piece (RMSNorm, RoPE, SwiGLU, grouped-query attention) has a hand-written backward pass,
checked here against numerical gradients; and with the GPT-2 flags the modern class computes exactly what GPT does."""
import numpy as np
import pytest

from transparent_transformer import GPT, paths
from transparent_transformer.loss import cross_entropy
from transparent_transformer.modern import GPT2_FLAGS, ModernConfig, ModernGPT, rope, rope_tables


def numeric_check(model, ids, y, rng, per_param=3):
    _, d = cross_entropy(model.forward(ids), y)
    model.backward(d)
    analytic, params = model.gradients(), model.parameters()
    for name, p in params.items():
        for _ in range(per_param):
            idx = tuple(rng.integers(0, s) for s in p.shape)
            old = p[idx]
            p[idx] = old + 1e-5; lp, _ = cross_entropy(model.forward(ids), y)
            p[idx] = old - 1e-5; lm, _ = cross_entropy(model.forward(ids), y)
            p[idx] = old
            num = (lp - lm) / 2e-5
            err = abs(num - analytic[name][idx]) / max(1e-12, abs(num) + abs(analytic[name][idx]))
            assert err < 1e-4 or abs(num - analytic[name][idx]) < 1e-9, (name, num, analytic[name][idx])


@pytest.mark.parametrize("flags", [dict(), dict(n_kv_heads=2), dict(n_kv_heads=1, mlp="gelu", norm="layer"), dict(GPT2_FLAGS, pos="rope")])
def test_hand_written_backward_matches_numerical_gradient(flags):
    cfg = ModernConfig(vocab_size=19, context_length=8, d_model=16, n_heads=4, n_layers=2, d_ff=24, seed=0, **flags)
    model, rng = ModernGPT(cfg), np.random.default_rng(1)
    model.set_parameters({k: v.astype(np.float64) + rng.standard_normal(v.shape) * 0.1 for k, v in model.parameters().items()})
    numeric_check(model, rng.integers(0, 19, (3, 8)), rng.integers(0, 19, (3, 8)), rng)


def test_with_gpt2_flags_it_is_exactly_our_gpt():
    gpt = GPT.load(paths.BASE_MODEL)
    ids = np.array([[5, 77, 300, 12, 9, 401, 66]])
    assert np.allclose(ModernGPT.from_gpt(gpt).forward(ids), gpt.forward(ids), atol=1e-5)
    assert ModernGPT.from_gpt(gpt).num_parameters() == gpt.num_parameters() == 153_344


def test_rope_makes_attention_depend_on_relative_position_only():
    """Rotate q at position m and k at position n: their dot product depends only on m - n."""
    rng = np.random.default_rng(0)
    q, k = rng.standard_normal(16), rng.standard_normal(16)
    cos, sin = rope_tables(40, 16, 10000.0)
    dot = lambda m, n: float(rope(q, cos[m], sin[m]) @ rope(k, cos[n], sin[n]))   # noqa: E731
    assert abs(dot(5, 2) - dot(30, 27)) < 1e-5 and abs(dot(5, 2) - dot(6, 2)) > 1e-3


def test_grouped_query_attention_shrinks_k_and_v():
    full = ModernGPT(ModernConfig(n_kv_heads=0, d_ff=64))
    gqa = ModernGPT(ModernConfig(n_kv_heads=1, d_ff=64))
    D = full.cfg.d_model
    assert full.parameters()["block0.attn.wk.W"].shape == (D, D)
    assert gqa.parameters()["block0.attn.wk.W"].shape == (D, D // full.cfg.n_heads)   # one shared K for 4 heads


@pytest.mark.parametrize("top_k,gate", [(1, "auto"), (1, "renorm"), (2, "auto")])
def test_mixture_of_experts_backward_matches_numerical_gradient(top_k, gate):
    """The router, the top-k weights, every expert and the load-balancing loss, against numerical gradients."""
    cfg = ModernConfig(vocab_size=19, context_length=8, d_model=16, n_heads=4, n_layers=1, d_ff=12, seed=0,
                       mlp="moe", n_experts=3, top_k=top_k, aux_coef=0.5, moe_gate=gate)
    model, rng = ModernGPT(cfg), np.random.default_rng(2)
    model.set_parameters({k: v.astype(np.float64) + rng.standard_normal(v.shape) * 0.3 for k, v in model.parameters().items()})
    ids, y = rng.integers(0, 19, (3, 8)), rng.integers(0, 19, (3, 8))
    total = lambda: cross_entropy(model.forward(ids), y)[0] + model.aux_loss          # noqa: E731
    _, d = cross_entropy(model.forward(ids), y)
    model.backward(d)
    analytic, worst = model.gradients(), 0.0
    for name, p in model.parameters().items():
        for _ in range(3):
            idx = tuple(rng.integers(0, s) for s in p.shape)
            old = p[idx]
            p[idx] = old + 1e-6; lp = total()
            p[idx] = old - 1e-6; lm = total()
            p[idx] = old
            num = (lp - lm) / 2e-6
            err = abs(num - analytic[name][idx]) / max(1e-12, abs(num) + abs(analytic[name][idx]))
            assert err < 1e-4 or abs(num - analytic[name][idx]) < 1e-8, (name, num, analytic[name][idx])


def test_experts_add_parameters_but_not_work_per_token():
    dense = ModernGPT(ModernConfig(d_ff=206, n_kv_heads=2))
    moe = ModernGPT(ModernConfig(d_ff=206, n_kv_heads=2, mlp="moe", n_experts=4, top_k=1))
    mlp = 3 * 64 * 206 * 2                                    # one SwiGLU per block, 2 blocks
    assert moe.num_parameters() == dense.num_parameters() + 3 * mlp + 2 * 64 * 4    # 3 more experts + 2 routers


def test_top1_router_gets_a_signal_only_with_switch_style_weights():
    """With weights renormalised over one chosen expert, the main loss gives the router zero gradient."""
    from transparent_transformer.loss import cross_entropy as ce
    grads = {}
    for gate in ("renorm", "auto"):
        cfg = ModernConfig(vocab_size=19, context_length=8, d_model=16, n_heads=4, n_layers=1, d_ff=12, seed=0,
                           mlp="moe", n_experts=3, top_k=1, aux_coef=0.0, moe_gate=gate)
        m, rng = ModernGPT(cfg), np.random.default_rng(4)
        ids, y = rng.integers(0, 19, (2, 8)), rng.integers(0, 19, (2, 8))
        m.backward(ce(m.forward(ids), y)[1])
        grads[gate] = np.abs(m.gradients()["block0.mlp.router.W"]).max()
    assert grads["renorm"] == 0 and grads["auto"] > 0
