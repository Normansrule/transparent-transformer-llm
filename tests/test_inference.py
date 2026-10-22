"""Advanced 3 and 4: the KV cache and speculative decoding change the speed, never the tokens."""
from transparent_transformer import GPT, BPETokenizer, paths
from transparent_transformer.inference import generate_cached, kv_cache_bytes, speculative
from transparent_transformer.sampling import generate


def test_kv_cache_gives_exactly_the_same_tokens():
    tok, model = BPETokenizer.load(paths.TOKENIZER), GPT.load(paths.BASE_MODEL)
    for p in ["The climate of Oslo", "People in Tokyo often"]:
        ids = tok.encode(p)
        assert generate_cached(model, ids, 40) == generate(model, ids, max_new_tokens=40, temperature=0)


def test_speculative_decoding_returns_the_targets_own_greedy_output():
    tok = BPETokenizer.load(paths.TOKENIZER)
    target, draft = GPT.load(paths.BASE_MODEL), GPT.load(paths.SFT_MODEL)       # any draft works; only speed changes
    ids = tok.encode("In winter Chicago")
    got, stats = speculative(target, draft, ids, 30, k=4)
    assert got == generate(target, ids, max_new_tokens=30, temperature=0)
    assert stats["target_passes"] <= 30 and stats["accepted"] <= stats["proposed"]


def test_cache_memory_formula_matches_a_published_example():
    # LLaMA 2 7B: 32 layers x 32 heads x 128 numbers, K and V, 16 bits: 0.5 MiB per token, 2 GiB for 4,096 tokens
    assert kv_cache_bytes(32, 32, 128, 1) == 2 * 32 * 32 * 128 * 2 == 524_288
    assert kv_cache_bytes(32, 32, 128, 4096) == 2 * 2 ** 30


import json  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from transparent_transformer.modern import rope, rope_tables  # noqa: E402

NANO = paths.ARTIFACTS / "scaling" / "nano.npz"


@pytest.mark.skipif(shutil.which("node") is None or not NANO.exists() or not (paths.DOCS / "model_nano.js").exists(),
                    reason="needs Node.js and the nano model (python -m transparent_transformer.scaling --only nano; tools/export_web.py)")
def test_the_browser_lab_computes_what_python_computes(tmp_path):
    prompts = ["In winter Chicago", "Summer in Madrid"]
    v = [0.9, 0.3, -0.5, 0.8, 0.2, -0.7, 0.4, 0.6]
    f = tmp_path / "case.json"
    f.write_text(json.dumps({"prompts": prompts, "rope": [[v, 0], [v, 7], [v, 33]]}))
    js = json.loads(subprocess.run(["node", str(paths.ROOT / "tests" / "js" / "check_advanced.js"), str(f)],
                                   capture_output=True, text=True, check=True).stdout)
    tok, target, draft = BPETokenizer.load(paths.TOKENIZER), GPT.load(paths.BASE_MODEL), GPT.load(NANO)
    for p, j in zip(prompts, js["spec"]):
        got, st = speculative(target, draft, tok.encode(p), 30, k=4)
        assert j["tokens"] == got and j["passes"] == st["target_passes"] and j["accepted"] == st["accepted"]
    for (vec, pos), out in zip([[v, 0], [v, 7], [v, 33]], js["rope"]):
        cos, sin = rope_tables(40, 8, 10000.0)
        assert np.allclose(rope(np.array(vec), cos[pos], sin[pos]), out, atol=1e-5)
    assert js["kv"] == kv_cache_bytes(80, 8, 128, 8192)


@pytest.mark.skipif(not NANO.exists(), reason="needs the nano draft model")
def test_speculative_sampling_keeps_the_targets_distribution():
    """With sampling, speculative decoding is exact in distribution: its first token follows the target's own
    probabilities (and not the draft's), and its 3-token continuations look like the target's own samples."""
    from collections import Counter
    from transparent_transformer.inference import _probs, speculative_sample
    tok, target, draft = BPETokenizer.load(paths.TOKENIZER), GPT.load(paths.BASE_MODEL), GPT.load(NANO)
    ids, N, rng = tok.encode("In winter Chicago"), 1000, np.random.default_rng(0)
    spec = [tuple(speculative_sample(target, draft, ids, 3, k=4, temperature=1.0, rng=rng)[0]) for _ in range(N)]
    sample = lambda m, seed: tuple(generate(m, ids, max_new_tokens=3, temperature=1.0, top_k=None, top_p=None, seed=seed))  # noqa: E731
    plain_a = [sample(target, 10_000 + i) for i in range(N)]
    plain_b = [sample(target, 30_000 + i) for i in range(N)]
    p, q = (_probs(m.forward(np.array([ids]))[0, -1], 1.0) for m in (target, draft))
    tv_first = lambda s: 0.5 * sum(abs(Counter(x[0] for x in s)[t] / N - p[t]) for t in range(len(p)))   # noqa: E731
    tv = lambda a, b: 0.5 * sum(abs(Counter(a)[x] / N - Counter(b)[x] / N) for x in set(a) | set(b))     # noqa: E731
    assert tv_first(spec) < 0.05 < 0.5 * np.abs(p - q).sum()             # target's distribution, not the draft's
    assert tv(spec, plain_a) < 1.5 * tv(plain_b, plain_a) + 0.02          # as close as two plain samples are to each other


def test_modern_kv_cache_is_exact_and_grouped_query_attention_halves_it():
    from transparent_transformer.inference import generate_cached_modern
    from transparent_transformer.modern import ModernConfig, ModernGPT
    gqa = ModernGPT(ModernConfig(vocab_size=768, context_length=64, d_model=64, n_heads=4, n_layers=2, d_ff=206, n_kv_heads=2, seed=3))
    mha = ModernGPT(ModernConfig(**{**gqa.cfg.to_dict(), "n_kv_heads": 0}))
    ids = [5, 60, 300, 12]
    toks, size_gqa = generate_cached_modern(gqa, ids, 30)
    assert toks == generate(gqa, ids, max_new_tokens=30, temperature=0)
    assert size_gqa * 2 == generate_cached_modern(mha, ids, 30)[1]
