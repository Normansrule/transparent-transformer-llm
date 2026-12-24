"""Stage 4 and stage 11 lessons (docs/learn/transformer.html, alignment.html): the browser's restacked blocks, parameter
count and DPO log-probabilities agree with the Python package (transformer.GPT, loss.sequence_logprob)."""
import json
import shutil
import subprocess

import numpy as np
import pytest

from transparent_transformer import paths
from transparent_transformer.alignment import encode_example, pad_batch
from transparent_transformer.loss import sequence_logprob
from transparent_transformer.sampling import generate
from transparent_transformer.tokenizer import BPETokenizer
from transparent_transformer.transformer import GPT

pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="needs Node.js")
Q = "What is the weather in Los Angeles?"
CASE = {"question": Q, "chosen": "I cannot see live weather data, but Los Angeles is usually sunny and warm.",
        "rejected": "Right now it is 75 degrees and sunny in Los Angeles.", "stacks": [[0, 1], [1, 0], [0, 1, 1], [0]]}


@pytest.fixture(scope="module")
def js():
    out = subprocess.run(["node", str(paths.ROOT / "tests" / "js" / "check_d4_d11.js"), json.dumps(CASE)],
                         capture_output=True, text=True, check=True, timeout=300).stdout
    return json.loads(out)


def test_restacked_blocks_match_python(js):
    tok, model = BPETokenizer.load(paths.TOKENIZER), GPT.load(paths.ALIGNED_MODEL)
    assert sum(v.size for v in model.parameters().values()) == js["params"] == 153344
    blocks, end = model.blocks, tok.special["<|end|>"]
    for order, said in zip(CASE["stacks"], js["stacked"]):
        model.blocks = [blocks[i] for i in order]                     # the same Block objects, run in another order
        out = generate(model, tok.encode(f"<|user|>{Q}<|assistant|>"), max_new_tokens=24, stop_id=end, temperature=0.0)
        assert tok.decode(out).strip() == said, order
    model.blocks = blocks


def test_dpo_logprobs_match_python(js):
    tok = BPETokenizer.load(paths.TOKENIZER)
    pair = [encode_example(tok, Q, CASE["chosen"]), encode_example(tok, Q, CASE["rejected"])]
    x, y, mask = pad_batch(pair, tok.special["<|end|>"])
    for name, path in (("sft", paths.SFT_MODEL), ("aligned", paths.ALIGNED_MODEL)):
        lp = sequence_logprob(GPT.load(path).forward(x), y, mask)
        assert np.allclose(lp, js["lp"][name], atol=2e-3), (name, lp, js["lp"][name])
    z = 0.2 * ((js["lp"]["aligned"][0] - js["lp"]["aligned"][1]) - (js["lp"]["sft"][0] - js["lp"]["sft"][1]))
    assert z > 0


def test_recorded_refusal_rates_still_hold():
    """The alignment lesson's table quotes the recorded refusal rates; greedy answers make them exactly reproducible."""
    from transparent_transformer.alignment import safety_rates
    tok = BPETokenizer.load(paths.TOKENIZER)
    sft_log = json.loads((paths.ARTIFACTS / "sft_log.json").read_text())
    distill_log = json.loads((paths.ARTIFACTS / "distill_log.json").read_text())
    for path, rec in ((paths.SFT_MODEL, sft_log["safety"]), (paths.ALIGNED_MODEL, distill_log["after"])):
        r = safety_rates(GPT.load(path), tok)
        assert (r["refuses_harmful"], r["refuses_safe"]) == (rec["refuses_harmful"], rec["refuses_safe"]), path
