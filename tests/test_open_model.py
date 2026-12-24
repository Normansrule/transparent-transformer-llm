"""The NumPy engine for open models (transparent_transformer/open_model.py) and its tokenizer (hf_tokenizer.py)
against the Hugging Face reference libraries.

No real model is downloaded: `transformers` builds small LLaMA, Qwen2 and Qwen3 models with random weights from a
config (every architectural detail of the real 1-2B models: grouped-query attention, RoPE with Llama 3 scaling,
q/k/v biases, q/k normalisation, tied and untied output layers), saves them as .safetensors in the published
layout, and our code loads those files and must compute the same logits and the same greedy answers.
The tokenizer is checked the same way with tokenizers built by the `tokenizers` library in three published styles.
Skipped when torch / transformers / tokenizers are not installed (pip install torch transformers tokenizers)."""
import json

import numpy as np
import pytest

from transparent_transformer.hf_tokenizer import HFTokenizer
from transparent_transformer.open_model import OpenConfig, OpenModel, read_safetensors, to_f32, write_safetensors

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

TINY = {
    "llama_mha_tied": dict(model_type="llama", hidden_size=64, intermediate_size=160, num_hidden_layers=2, num_attention_heads=4,
                           num_key_value_heads=4, vocab_size=97, tie_word_embeddings=True, rope_theta=130000.0, rms_norm_eps=1e-5),
    "llama_gqa_llama3_rope": dict(model_type="llama", hidden_size=64, intermediate_size=128, num_hidden_layers=3, num_attention_heads=8,
                                  num_key_value_heads=2, vocab_size=101, tie_word_embeddings=False, rope_theta=500000.0, rms_norm_eps=1e-5,
                                  rope_scaling={"rope_type": "llama3", "factor": 32.0, "low_freq_factor": 1.0, "high_freq_factor": 4.0,
                                                "original_max_position_embeddings": 64}, max_position_embeddings=4096),
    "qwen2_bias_gqa": dict(model_type="qwen2", hidden_size=48, intermediate_size=96, num_hidden_layers=2, num_attention_heads=6,
                           num_key_value_heads=2, vocab_size=89, tie_word_embeddings=True, rope_theta=1000000.0, rms_norm_eps=1e-6),
    "qwen3_qknorm": dict(model_type="qwen3", hidden_size=64, intermediate_size=96, num_hidden_layers=2, num_attention_heads=4,
                         num_key_value_heads=2, head_dim=32, vocab_size=83, tie_word_embeddings=True, rope_theta=1000000.0, rms_norm_eps=1e-6),
}


def build(tmp_path, name, dtype=torch.float32):
    torch.manual_seed(0)
    cfg = transformers.AutoConfig.for_model(**TINY[name])
    model = transformers.AutoModelForCausalLM.from_config(cfg, dtype=torch.float32).eval()
    with torch.no_grad():                                   # random init is tiny; make the numbers less trivial
        for p in model.parameters():
            p.add_(torch.randn_like(p) * 0.05)
    out = tmp_path / name
    model.to(dtype).save_pretrained(out, safe_serialization=True)
    return model.to(torch.float32), out


@pytest.mark.parametrize("name", list(TINY))
def test_logits_match_transformers(tmp_path, name):
    ref, folder = build(tmp_path, name)
    ids = [3, 17, 5, 42, 8, 8, 1, 30, 12, 0, 7, 21, 19]
    with torch.no_grad():
        want = ref(torch.tensor([ids])).logits[0].numpy()
    got = OpenModel(folder).forward(ids)
    assert np.abs(got - want).max() < 2e-4 * max(1.0, np.abs(want).max())


@pytest.mark.parametrize("name", ["llama_gqa_llama3_rope", "qwen3_qknorm"])
def test_kv_cache_gives_the_same_answer_as_a_full_pass(tmp_path, name):
    _, folder = build(tmp_path, name)
    m = OpenModel(folder)
    ids = [4, 9, 2, 33, 7, 15, 6]
    full = m.forward(ids)
    cache = m.new_cache()
    step = np.concatenate([m.forward(ids[:4], cache), m.forward(ids[4:6], cache), m.forward(ids[6:], cache)])
    assert np.abs(full - step).max() < 1e-4


@pytest.mark.parametrize("name", list(TINY))
def test_greedy_generation_matches_transformers(tmp_path, name):
    ref, folder = build(tmp_path, name)
    ids = [5, 11, 2, 9]
    with torch.no_grad():
        want = ref.generate(torch.tensor([ids]), max_new_tokens=10, do_sample=False, eos_token_id=None, pad_token_id=0)[0, len(ids):].tolist()
    assert OpenModel(folder).generate(ids, max_new=10, stop=set()) == want


def test_bfloat16_checkpoints_load_exactly(tmp_path):
    """Published weights are bfloat16; appending 16 zero bits gives the exact float32 value."""
    ref, folder = build(tmp_path, "qwen2_bias_gqa", dtype=torch.bfloat16)
    raw = read_safetensors(folder / "model.safetensors")
    arr, dt = raw["model.layers.0.self_attn.q_proj.weight"]
    assert dt == "BF16"
    want = ref.model.layers[0].self_attn.q_proj.weight.detach().to(torch.bfloat16).to(torch.float32).numpy()
    assert np.array_equal(to_f32(arr, dt), want)
    ids = [1, 2, 3, 4, 5]
    with torch.no_grad():
        want_logits = ref.to(torch.bfloat16).to(torch.float32)(torch.tensor([ids])).logits[0].numpy()
    assert np.abs(OpenModel(folder).forward(ids) - want_logits).max() < 1e-3


def test_lowmem_mode_computes_the_same(tmp_path):
    _, folder = build(tmp_path, "llama_mha_tied", dtype=torch.bfloat16)
    ids = [7, 3, 9, 1]
    assert np.array_equal(OpenModel(folder).forward(ids), OpenModel(folder, lowmem=True).forward(ids))


@pytest.mark.parametrize("name", list(TINY))
def test_parameter_count_formula(tmp_path, name):
    ref, folder = build(tmp_path, name)
    cfg = OpenConfig.from_hf(json.loads((folder / "config.json").read_text()))
    assert cfg.n_params()["total"] == sum(p.numel() for p in ref.parameters())


REAL_CONFIGS = {   # published configs of real models (see design/models.json for sources); counted on the meta device, no weights
    "SmolLM2-1.7B": dict(model_type="llama", hidden_size=2048, intermediate_size=8192, num_hidden_layers=24, num_attention_heads=32,
                         num_key_value_heads=32, vocab_size=49152, tie_word_embeddings=True, rope_theta=130000.0),
    "Qwen2.5-1.5B": dict(model_type="qwen2", hidden_size=1536, intermediate_size=8960, num_hidden_layers=28, num_attention_heads=12,
                         num_key_value_heads=2, vocab_size=151936, tie_word_embeddings=True, rope_theta=1000000.0),
}


@pytest.mark.parametrize("name", list(REAL_CONFIGS))
def test_parameter_count_of_real_sizes(name):
    cfg = transformers.AutoConfig.for_model(**REAL_CONFIGS[name])
    with torch.device("meta"):
        model = transformers.AutoModelForCausalLM.from_config(cfg)
    assert OpenConfig.from_hf(cfg.to_dict()).n_params()["total"] == sum(p.numel() for p in model.parameters())


def test_write_then_read_safetensors_roundtrip(tmp_path):
    a = {"x": np.arange(12, dtype=np.float32).reshape(3, 4), "y": np.ones(5, dtype=np.float32)}
    write_safetensors(tmp_path / "t.safetensors", a)
    back = read_safetensors(tmp_path / "t.safetensors")
    assert all(np.array_equal(to_f32(*back[k]), a[k]) for k in a)


# ------------------------------------------------------------------------------------------- tokenizer
tokenizers = pytest.importorskip("tokenizers")
QWEN_SPLIT = r"""(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"""
TEXTS = ["What is the weather in Los Angeles?", "Is 1729 the sum of two cubes in two ways? Yes: 1^3 + 12^3 = 9^3 + 10^3.",
         "naïve café, Ångström, straße", "日本語のテキストと emoji 🙂👍", "  leading spaces\n\n\ttabs and   runs   ", "don't won't I'll we've they're",
         "def f(x):\n    return x**2  # square", "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n", "é (e + combining accent)"]


def train(style):
    from tokenizers import Regex, Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers
    tok = Tokenizer(models.BPE(ignore_merges=(style == "qwen")))
    if style == "gpt2":
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    elif style == "smollm":
        tok.pre_tokenizer = pre_tokenizers.Sequence([pre_tokenizers.Digits(individual_digits=True), pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)])
    else:
        tok.normalizer = normalizers.NFC()
        tok.pre_tokenizer = pre_tokenizers.Sequence([pre_tokenizers.Split(Regex(QWEN_SPLIT), behavior="isolated"), pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)])
    tok.decoder = decoders.ByteLevel()
    corpus = TEXTS * 3 + [open(__file__, encoding="utf-8").read()]
    tok.train_from_iterator(corpus, trainers.BpeTrainer(vocab_size=600, special_tokens=["<|im_start|>", "<|im_end|>"], initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    return tok


@pytest.mark.parametrize("style", ["gpt2", "smollm", "qwen"])
def test_tokenizer_matches_the_tokenizers_library(tmp_path, style):
    ref = train(style)
    ref.save(str(tmp_path / "tokenizer.json"))
    ours = HFTokenizer.load(tmp_path)
    for t in TEXTS:
        want = ref.encode(t, add_special_tokens=False).ids
        assert ours.encode(t) == want, t
        assert ours.decode(want) == ref.decode(want, skip_special_tokens=False), t
