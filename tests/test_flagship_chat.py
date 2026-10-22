"""Advanced 9's question-answering data: every attribution in the novels gives a question whose answer is in the
passage, the passage always contains the answer, and nothing is taken from held-out paragraphs."""
from transparent_transformer.flagship_chat import ATTRIBUTION, NOT_NAMES, examples
from transparent_transformer.tokenizer import BPETokenizer


def names(text):
    return [(m.group(1) or "") + m.group(2) for m in ATTRIBUTION.finditer(text) if m.group(2).split()[0] not in NOT_NAMES]


def test_attributions():
    assert names('"Yes," said Elinor, smiling.') == ["Elinor"]
    assert names('"Look out!" cried Flambeau; "why') == ["Flambeau"]
    assert names('"Indeed," said Mrs. Jennings.') == ["Mrs. Jennings"]
    assert names('"No," answered MacIan, "but') == ["MacIan"]
    assert names('"Well," said Monte Cristo') == ["Monte Cristo"]
    assert names('"Well," said he.') == [] and names('"Oh," said She') == []


def test_examples_contain_their_answer():
    tok = BPETokenizer()
    tok.train('"Yes," said Elinor, smiling. "No," cried Marianne at once. ' * 20, 300)
    ex = examples(['"Yes, of course," said Elinor, smiling at her sister.', '"No," cried Marianne at once.'], tok)
    assert [n for _, _, n in ex] == ["Elinor", "Marianne"]
    for prompt, answer, name in ex:
        assert prompt[0] == tok.special["<|user|>"] and prompt[-1] == tok.special["<|assistant|>"]
        assert answer[-1] == tok.special["<|end|>"] and tok.decode(answer[:-1]).strip() == name
        assert name in tok.decode(prompt)


def test_renamed_speakers_are_renamed_everywhere():
    import numpy as np
    tok = BPETokenizer()
    tok.train('"Yes," said Elinor, smiling. Elinor and Marianne. "No," cried Marianne at once. ' * 20, 300)
    paras = ['Elinor sat. "Yes," said Elinor, smiling.']
    made = examples(paras, tok, madeup=np.random.default_rng(0), real={"Elinor"})
    (prompt, _, name), = made
    assert name != "Elinor" and "Elinor" not in tok.decode(prompt) and tok.decode(prompt).count(name) == 2
    swapped = examples(paras, tok, madeup=np.random.default_rng(0), swap_from=["Elinor", "Kutuzov"])
    assert swapped[0][2] == "Kutuzov" and "Elinor" not in tok.decode(swapped[0][0])


def test_copy_drill_only_scores_the_repeat():
    import numpy as np
    from transparent_transformer.flagship_chat import copy_batch
    tok = BPETokenizer()
    tok.train("Dukofa, Zerimuta, Elinor. " * 30, 300)
    x, y, mask = copy_batch(np.random.default_rng(0), tok, batch=4, pool=["Elinor"])
    for r in range(4):
        n = int(np.argmax(mask[r]))                                                   # where the scored part starts
        first, repeat = tok.decode([int(t) for t in x[r, :n]]), tok.decode([int(t) for t in y[r][mask[r] > 0]])
        assert repeat.rstrip(".") in first                                           # the repeat copies the first list


def test_shipped_chat_addon_rebuilds_in_python():
    """docs/flagship_chat.bin (the lab's LoRA add-on) rebuilds into the model whose answers export_chat.py recorded."""
    import json
    from pathlib import Path
    import pytest
    meta = Path(__file__).resolve().parent.parent / "docs" / "flagship_chat_meta.js"
    if not meta.exists():
        pytest.skip("needs the exported chat add-on")
    from transparent_transformer import flagship_chat as fc
    tok = fc.shipped_tokenizer()
    m = fc.shipped_chat_model()
    for c in json.loads(meta.read_text().split("=", 1)[1].rstrip().rstrip(";"))["checks"]:
        assert fc.ask_model(m, tok, c["passage"]) == c["answer"], c["passage"]


def test_story_drill_scores_only_later_appearances():
    import numpy as np
    from transparent_transformer.flagship_chat import story_batch, story_pool
    tok = BPETokenizer()
    text = "Then Elinor came in. Marianne smiled, and Elinor sat down by the fire."
    tok.train(text * 30, 300)
    pool = story_pool([text], {"Elinor", "Marianne"})
    assert pool and pool[0][1] == ["Elinor"]
    x, y, mask = story_batch(np.random.default_rng(0), tok, pool, batch=3)
    for r in range(3):
        whole = tok.decode([int(v) for v in y[r] if v])
        scored = tok.decode([int(v) for v, k in zip(y[r], mask[r]) if k]).strip()
        assert "Elinor" not in whole and whole.count(scored) == 2       # the made-up name twice; only the second scored
