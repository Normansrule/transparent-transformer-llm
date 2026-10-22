"""
Advanced 9 - a first step towards chat with the flagship: answering a question about the passage in front of it.

Stage 8 taught the lesson model a chat format with hand-written weather conversations. The flagship read novels, so
its questions come from the novels themselves. In a passage like

    "I am sure you will be happy," said Elinor, smiling.

the speaker is written right there. So every attribution ("..." said X, cried X, replied X, ...) gives a checkable
question and answer:

    <|user|> {passage} Who is speaking? <|assistant|> Elinor<|end|>

The base model has never seen <|user|> or <|assistant|>, so it cannot answer. Supervised fine-tuning (SFT, stage 8)
on examples from TRAINING paragraphs teaches the format; the test uses only HELD-OUT paragraphs (the same split as
every other flagship number). The loss counts only the answer and <|end|> (stage 8's loss mask).

Reading, not recalling: a model can also "answer" by recalling a famous name. So the training questions can rename
the speaker (another book's speaker, or random letters), and a copying drill can be mixed in (copy_batch). The tests
score real, swapped and made-up names separately, plus a copy probe in plain text.

Run:  python -m transparent_transformer.flagship_chat     (LoRA rank 32, mixed names, replay and copying drill: 4,800
                                                            steps, about 1.5 hours; this is the model in the lab)
      python -m transparent_transformer.flagship_chat --method full --names swapped --no-copy --question-steps 800
                                                           (one row of the table: see --help)
      python -m transparent_transformer.flagship_chat --ask "\"No, indeed,\" said Marianne, laughing."
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import numpy as np

from . import paths

ATTRIBUTION = re.compile(r'[,!?]["”] (?:said|cried|replied|asked|answered|exclaimed|returned) '
                         r'((?:Mr\.|Mrs\.|Miss|Lady|Sir|Captain|Dr\.) )?([A-Z][a-zA-Z]{2,}(?: [A-Z][a-zA-Z]+)?)\b')
NOT_NAMES = {"The", "This", "That", "There", "Then", "And", "But", "She", "He", "They", "It", "His", "Her", "What",
             "When", "Yes", "No", "Well", "Oh"}
QUESTION, PASSAGE_TOKENS = " Who is speaking?", 38
OUT = paths.ARTIFACTS / "flagship_chat.json"
CHAT_FILE = paths.ARTIFACTS / "scaling" / "flagship_chat.npz"


def split_paragraphs():
    """(training paragraphs, held-out paragraphs), exactly as load_prose_data splits the novels and the library."""
    from .scaling import books_corpus
    out = ([], [])
    for paras in (books_corpus().splitlines(),
                  [p for p in (" ".join(q.split()) for f in sorted((paths.ROOT / "data_library").glob("*.txt"))
                               for q in f.read_text(errors="ignore").split("\n\n")) if len(p.split()) >= 4]):
        paras = list(paras)
        np.random.default_rng(0).shuffle(paras)
        cut = int(len(paras) * 0.99)
        out[0].extend(paras[:cut]); out[1].extend(paras[cut:])
    return out


CONSONANTS, VOWELS = "bcdfghjklmnprstvwz", "aeiou"


def real_words(paras) -> set:
    """Every capitalised word in the text, so a made-up name never collides with a real one."""
    return {w for p in paras for w in re.findall(r"\b[A-Z][a-z]+\b", p)}


def made_up_name(rng, real: set | None = None) -> str:
    """Random letters, consonant then vowel, 2 to 4 times (Dukofa, Zerimuta): about 4 million names, none in the
    books. Nothing about the rest of the name can be guessed from its start, so the only way to get it right is to
    copy it from the passage."""
    while True:
        n = "".join(str(rng.choice(list(CONSONANTS))) + str(rng.choice(list(VOWELS))) for _ in range(int(rng.integers(2, 5))))
        n = n.capitalize() + (str(rng.choice(list(CONSONANTS))) if rng.random() < 0.5 else "")
        if not real or n not in real:
            return n


def copy_batch(rng, tok, batch: int = 16, pool=()):
    """A drill in copying: a list of 3 to 6 names, then the same list again. Only the repeat counts in the loss. The
    names are made up, or (with a pool) half of them real names in a random order, so nothing but copying can predict
    the repeat (this is what induction heads do: find the earlier copy of the current token and predict whatever
    followed it)."""
    rows = []
    for _ in range(batch):
        names = [pool[int(rng.integers(len(pool)))] if len(pool) and rng.random() < 0.5 else made_up_name(rng)
                 for _ in range(int(rng.integers(3, 7)))]
        a, b = tok.encode(", ".join(names) + "."), tok.encode(" " + ", ".join(names) + ".")
        rows.append((a + b, len(a)))
    T = max(len(s) for s, _ in rows) - 1
    x = np.zeros((batch, T), np.int64); y = np.zeros((batch, T), np.int64); mask = np.zeros((batch, T), np.float32)
    for r, (s, n) in enumerate(rows):
        x[r, :len(s) - 1], y[r, :len(s) - 1] = s[:-1], s[1:]
        mask[r, n:len(s) - 1] = 1          # the repeat, after its first token (nothing says where the repeat starts)
    return x, y, mask


def story_pool(paras, known: set, max_span: int = 220) -> list[tuple[str, list[str]]]:
    """Short pieces of the books where a character's name comes back within a few lines: (text, [those names]).
    These are the raw material of the story drill."""
    out = []
    for p in paras:
        found = {}
        for m in re.finditer(r"\b[A-Z][a-z]{2,}\b", p):
            if m.group(0) in known and m.group(0) not in NOT_NAMES:
                found.setdefault(m.group(0), []).append(m.start())
        for name, starts in found.items():
            if len(starts) >= 2 and starts[1] - starts[0] <= max_span:
                a, b = max(0, starts[0] - 80), starts[1] + len(name) + 1
                a = p.rfind(" ", 0, a) + 1 if a else 0                  # start at a word boundary
                piece = p[a:b]
                out.append((piece, [n for n in found if n in piece and piece.count(n) >= 1 and len(found[n]) >= 2]))
                break
    return out


def story_batch(rng, tok, pool, batch: int = 16):
    """The story drill: a piece of a book where a name comes back, with that name (and any other repeated name)
    replaced by a made-up one. The loss counts only the name's LATER appearances, which nothing but copying can
    predict: the copy probe's question, practised in ordinary prose instead of in lists or answers."""
    rows = []
    while len(rows) < batch:
        piece, names = pool[int(rng.integers(len(pool)))]
        swap = {n: made_up_name(rng) for n in names}
        parts = re.split(r" ?\b(" + "|".join(map(re.escape, swap)) + r")\b", piece)
        ids, mask, seen = [], [], set()
        for i, part in enumerate(parts):
            if i % 2 == 0:
                if part:
                    e = tok.encode(part); ids += e; mask += [0] * len(e)
            else:
                e = tok.encode(" " + swap[part]); ids += e
                mask += [1 if part in seen else 0] * len(e)          # later appearances only
                seen.add(part)
        if 2 < len(ids) <= 65 and sum(mask):
            rows.append((ids, mask))
    T = max(len(s) for s, _ in rows) - 1
    x = np.zeros((batch, T), np.int64); y = np.zeros((batch, T), np.int64); mk = np.zeros((batch, T), np.float32)
    for r, (s, m) in enumerate(rows):
        x[r, :len(s) - 1], y[r, :len(s) - 1], mk[r, :len(s) - 1] = s[:-1], s[1:], m[1:]
    return x, y, mk


def speaker_names(paras) -> list[str]:
    """Every speaker's name (without its title) in these paragraphs, once each, in a fixed order."""
    found = {m.group(2) for p in paras for m in ATTRIBUTION.finditer(p) if m.group(2).split()[0] not in NOT_NAMES}
    return sorted(found)


def examples(paras, tok, limit=None, madeup=None, real=None, swap_from=None):
    """(prompt ids, answer ids, answer) for every attribution: the passage is the text up to a few words after the
    name, trimmed from the left to PASSAGE_TOKENS tokens, so the answer is always inside it.
    madeup=a random generator: every word of the speaker's name is replaced, everywhere in the passage, by a made-up
    one (Elinor -> Velmira), so the model must READ the name; recalling one from the books cannot help.
    swap_from=a list of real speakers' names: the speaker gets another book's name instead (Elinor -> Kutuzov), with
    the same number of words. Real names, but in the wrong story, so memory of the story cannot help either."""
    by_len = {}
    for n in swap_from or []:
        by_len.setdefault(len(n.split()), []).append(n)
    user, assistant, end = (tok.special[s] for s in ("<|user|>", "<|assistant|>", "<|end|>"))
    q = tok.encode(QUESTION)
    out = []
    for p in paras:
        for m in ATTRIBUTION.finditer(p):
            name = (m.group(1) or "") + m.group(2)
            if m.group(2).split()[0] in NOT_NAMES:
                continue
            tail = re.match(r"(?:\S*\s*){0,4}", p[m.end():]).group(0).rstrip()      # a few more words, spacing kept
            text = p[:m.end()] + tail
            words = m.group(2).split()
            if madeup is not None and swap_from:
                pool = [n for n in by_len.get(len(words), []) if n != m.group(2)]
                other = pool[int(madeup.integers(len(pool)))].split()
                swap = dict(zip(words, other))
            elif madeup is not None:
                swap = {w: made_up_name(madeup, real) for w in words}
            if madeup is not None:
                text = re.sub(r"\b(" + "|".join(map(re.escape, swap)) + r")\b", lambda x: swap[x.group(1)], text)
                name = (m.group(1) or "") + " ".join(swap[w] for w in m.group(2).split())
            passage = tok.encode(text)[-PASSAGE_TOKENS:]
            out.append(([user] + passage + q + [assistant], tok.encode(" " + name) + [end], name))
            if limit and len(out) >= limit:
                return out
    return out


def answer(model, tok, prompt_ids, max_new=16):
    from .sampling import generate
    end = tok.special["<|end|>"]
    return tok.decode(generate(model, prompt_ids, max_new_tokens=max_new, temperature=0, stop_id=end)).strip()


def evaluate(model, tok, tests: dict) -> dict:
    """For each test set: the share of exact answers, and the share whose first token is right. Plus copy_probe."""
    out = {}
    for k, data in tests.items():
        got = [answer(model, tok, p) for p, _, _ in data]
        out[f"accuracy_{k}"] = float(np.mean([g == n for g, (_, _, n) in zip(got, data)]))
        out[f"first_token_{k}"] = float(np.mean([tok.encode(" " + g)[:1] == a[:1] for g, (_, a, _) in zip(got, data)]))
    out["copy_probe"] = copy_probe(model, tok)
    return out


def copy_probe(model, tok, n: int = 200) -> float:
    """Can the model copy a name it has never seen, in plain text? A made-up name appears once, then starts again:
        "Indeed?" said Dukofa. "I had been away a long time." Then Duk...
    Score: the share of the name's later tokens (after the first) that the model predicts exactly, each given the
    ones before it. Copying a whole new name needs an induction head; recalling names cannot help."""
    rng, right, total = np.random.default_rng(7), 0, 0
    for _ in range(n):
        name = made_up_name(rng)
        head = tok.encode(f'"Indeed?" said {name}. "I had been away a long time." Then')
        ids = head + tok.encode(" " + name)
        logits = model.forward(np.array([ids]))[0]
        for i in range(len(head) + 1, len(ids)):
            right += int(np.argmax(logits[i - 1]) == ids[i]); total += 1
    return right / total


def accuracy(model, tok, data, first_token: bool = False):
    """Share of exact answers; with first_token=True, the share whose first token is right (often the copied one)."""
    if first_token:
        return float(np.mean([tok.encode(" " + answer(model, tok, p))[:1] == a[:1] for p, a, _ in data]))
    return float(np.mean([answer(model, tok, p) == name for p, _, name in data]))


def test_sets(tok, tr_p, va_p, real) -> dict:
    """The held-out passages three ways, in one fixed order: the books' own names; another book's names (swapped);
    and made-up names nobody has written."""
    order = np.random.default_rng(0).permutation(len(examples(va_p, tok)))
    sets = {"real": examples(va_p, tok),
            "swapped": examples(va_p, tok, madeup=np.random.default_rng(3), real=real, swap_from=speaker_names(tr_p)),
            "madeup": examples(va_p, tok, madeup=np.random.default_rng(1), real=real)}
    return {k: [d[i] for i in order] for k, d in sets.items()}


def base_model(drilled: str | None = None):
    """The flagship to start from: its 32-bit weights if trained here, otherwise the 8-bit copy the lab ships.
    drilled="flagship_drilled...": the flagship after pretrain_with_drill (copying drilled into pretraining)."""
    from .hybrid import HybridLM, load_flagship, trained_flagship_file
    if drilled:
        return HybridLM.load(paths.ARTIFACTS / "scaling" / f"{drilled}.npz"), drilled
    try:
        name = trained_flagship_file().name
    except FileNotFoundError:
        name = "docs/flagship.bin (8-bit)"
    return load_flagship(), name


def train(steps: int = 1600, batch: int = 16, lr: float | None = None, replay: bool = True, method: str = "full",
          names: str = "real", rank: int = 8, stem: str | None = None, copy: bool = False, drilled: str | None = None, story: bool = False) -> dict:
    """replay=True: every other step trains on ordinary text from the library instead (stage 8's fix for forgetting).
    method: "full" (every weight learns) or "lora" (a rank-`rank` add-on, transparent_transformer/lora.py).
    names: "real" (the books' own names), "swapped" (another book's speaker), "madeup" (invented names), or "mixed"
    (a third of each).
    copy=True: a share of the steps is a copying drill (copy_batch); story=True: a share is the story drill (story_batch).
    The steps take turns: a question step, then a replay step, a copying step and a story step (those switched on).
    drilled: start from a flagship with copying drilled into pretraining (the stem pretrain_with_drill saved)."""
    from .loss import cross_entropy
    from .lora import LoRA
    from .optimizer import AdamW, clip_gradients, cosine_schedule
    from .scaling import full_loss, load_prose_data
    tok, text, val = load_prose_data("library")                           # the same held-out text as every flagship number
    tr_p, va_p = split_paragraphs()
    real = real_words(tr_p + va_p)
    pool = speaker_names(tr_p)
    kinds = ["real", "swapped", "madeup"] if names == "mixed" else [names]   # mixed: a third of each kind
    train_ex = [e for kind in kinds for e in examples(tr_p, tok, madeup=None if kind == "real" else np.random.default_rng(2),
                                                       real=real, swap_from=pool if kind == "swapped" else None)]
    tests = test_sets(tok, tr_p, va_p, real)
    rng = np.random.default_rng(0)
    m, base = base_model(drilled)
    lr = lr or (4e-3 if method == "lora" else 1e-3)
    lo = LoRA(m, rank=rank, train_rows=[tok.special[s] for s in ("<|user|>", "<|assistant|>", "<|end|>")]) if method == "lora" else None
    trainable = lo.num_parameters() if lo else m.num_parameters()
    score = lambda: {**evaluate(m, tok, tests), "heldout_loss": full_loss(m, val)}                               # noqa: E731
    res = {"base": base, "method": method, "names": names, "rank": rank if lo else None, "trainable": int(trainable),
           "lr": lr, "train_examples": len(train_ex), "test_examples": len(tests["real"]), "steps": steps, "replay": replay, "copy": copy, "story": story,
           "before": score()}
    res["samples_before"] = [{"passage": tok.decode(p[1:-len(tok.encode(QUESTION)) - 1]), "name": n, "answer": answer(m, tok, p)}
                             for p, _, n in tests["real"][:4]]
    print(f"base flagship: {res['before']}  | {trainable:,} trainable numbers", flush=True)
    params = lo.params if lo else m.parameters()
    opt, t0, end = AdamW(params, lr=lr, weight_decay=0.0 if lo else 0.01), time.time(), tok.special["<|end|>"]

    def update():
        g = lo.gradients() if lo else m.gradients()
        clip_gradients(g, 1.0)
        opt.step(g, lr=cosine_schedule(step, steps, lr))
        if lo:
            lo.apply()

    turns = ["question"] + ["replay"] * replay + ["copy"] * copy + ["story"] * story
    stories = story_pool(tr_p, {w for n in pool for w in n.split()}) if story else []
    for step in range(steps):
        kind = turns[step % len(turns)]
        if kind in ("copy", "story"):                                       # the copying drill, in lists or in prose
            x, y, mask = copy_batch(rng, tok, batch, pool) if kind == "copy" else story_batch(rng, tok, stories, batch)
            _, dl = cross_entropy(m.forward(x), y, mask)
            m.backward(dl)
            update()
            continue
        if kind == "replay":                                                # replay: an ordinary next-token step
            starts = rng.integers(0, len(text) - 65, size=batch)
            x = np.stack([text[s:s + 64] for s in starts]); y = np.stack([text[s + 1:s + 65] for s in starts])
            _, dl = cross_entropy(m.forward(x), y)
            m.backward(dl)
            update()
            continue
        idx = rng.integers(0, len(train_ex), size=batch)
        seqs = [train_ex[i][0] + train_ex[i][1] for i in idx]
        T = max(len(s) for s in seqs) - 1
        x = np.full((batch, T), end); y = np.full((batch, T), end); mask = np.zeros((batch, T), np.float32)
        for b, i in enumerate(idx):
            s, n_ans = seqs[b], len(train_ex[i][1])
            x[b, :len(s) - 1], y[b, :len(s) - 1] = s[:-1], s[1:]
            mask[b, len(s) - 1 - n_ans:len(s) - 1] = 1                    # only the answer and <|end|> count
        loss, dl = cross_entropy(m.forward(x), y, mask)
        m.backward(dl)
        update()
        if step % 100 == 0:
            print(f"  sft step {step:>4} | answer loss {loss:.3f} | {time.time() - t0:4.0f}s", flush=True)
    stem = stem or f"flagship_chat_{method}_{names}"
    if lo:
        lo.save(paths.ARTIFACTS / "scaling" / f"{stem}.npz")
    else:
        m.save(paths.ARTIFACTS / "scaling" / f"{stem}.npz")
    res["after"] = score()
    res["seconds"] = round(time.time() - t0, 1)
    res["samples_after"] = [{"passage": s["passage"], "name": s["name"], "answer": answer(m, tok, p)}
                            for s, (p, _, _) in zip(res["samples_before"], tests["real"][:4])]
    for k, d in tests.items():
        wrong = [(tok.decode(p[1:-len(tok.encode(QUESTION)) - 1]), n, a) for p, _, n in d for a in [answer(m, tok, p)] if a != n]
        res[f"mistakes_{k}"] = [{"passage": a, "name": b, "answer": c} for a, b, c in wrong[:6]]
    res["demo"] = {q: ask_model(m, tok, q) for q in DEMO}
    (paths.ARTIFACTS / f"{stem}.json").write_text(json.dumps(res, indent=1))
    print(f"after fine-tuning: {res['after']}")
    return res


DEMO = ('"Come here at once!" cried Aleksander, and the dog ran to him.',
        '"I am sure you will be happy," said Elinor, smiling.',
        '"We shall see," said Captain Mirabel Quost, and he turned to the window.')


def prompt_ids(tok, passage: str) -> list[int]:
    return [tok.special["<|user|>"]] + tok.encode(passage)[-PASSAGE_TOKENS:] + tok.encode(QUESTION) + [tok.special["<|assistant|>"]]


def ask_model(m, tok, passage: str) -> str:
    return answer(m, tok, prompt_ids(tok, passage))


def shipped_tokenizer():
    """The flagship's tokenizer, rebuilt from the merges in docs/flagship_meta.js: works without the novels."""
    from .tokenizer import BPETokenizer
    meta = json.loads((paths.ROOT / "docs" / "flagship_meta.js").read_text().split("=", 1)[1].rstrip().rstrip(";"))
    tok = BPETokenizer()
    tok.merges = [tuple(m) for m in meta["merges"]]
    for i, (a, b) in enumerate(tok.merges):
        tok.vocab[256 + i] = tok.vocab[a] + tok.vocab[b]
    tok._finish()
    return tok


def shipped_chat_model():
    """The chat model the lab runs, rebuilt from docs/flagship_chat.bin (shipped with the repository): no training
    needed. The same steps as the browser: the 8-bit flagship plus the LoRA add-on, rounded to 8 bits again."""
    import sys
    sys.path.insert(0, str(paths.ROOT / "tools"))
    from export_chat import base_meta, browser_model
    L = json.loads((paths.ROOT / "docs" / "flagship_chat_meta.js").read_text().split("=", 1)[1].rstrip().rstrip(";"))
    buf, r = (paths.ROOT / "docs" / L["file"]).read_bytes(), L["rank"]
    lora = {"__scale__": np.array(L["scale"]), "__rows__": np.array(L["rows"]["ids"]), "__rank__": np.array(r)}
    for e in L["layout"]:
        lora[e["name"] + ".A"] = np.frombuffer(buf, np.float16, e["in"] * r, e["A"]).reshape(e["in"], r).astype(np.float32)
        lora[e["name"] + ".B"] = np.frombuffer(buf, np.float16, r * e["out"], e["B"]).reshape(r, e["out"]).astype(np.float32)
    n = len(L["rows"]["ids"])
    lora["embed.rows"] = np.frombuffer(buf, np.float16, n * 256, L["rows"]["at"]).reshape(n, 256).astype(np.float32)
    return browser_model(base_meta(), lora)


def ask(passage: str, stem: str = "flagship_chat_lora_mixed_copy_r32_4800") -> str:
    """Ask a fine-tuned flagship: a full copy (a model .npz), a LoRA add-on applied to the base weights, or, if
    neither was trained here, the add-on shipped in docs/."""
    from .hybrid import HybridLM
    from .lora import LoRA
    tok = shipped_tokenizer()
    f = paths.ARTIFACTS / "scaling" / f"{stem}.npz"
    if not f.exists():
        m = shipped_chat_model()
    elif "lora" in stem:
        m, _ = base_model()
        LoRA.load_into(m, f)
    else:
        m = HybridLM.load(f)
    return ask_model(m, tok, passage)


def pretrain_with_drill(steps: int = 3000, every: int = 4, peak: float = 3e-4, batch: int = 16, stem: str = "flagship_drilled",
                        kind: str = "list") -> dict:
    """Copying in PRETRAINING, not only in fine-tuning: continue training the flagship on the library, with every
    `every`-th step a copying drill instead of ordinary text. A warm restart at a low peak learning rate, so the
    model keeps what it knows. Measures held-out loss and the copy probe as it goes."""
    from .loss import cross_entropy
    from .optimizer import AdamW, clip_gradients, cosine_schedule
    from .scaling import full_loss, load_prose_data
    tok, text, val = load_prose_data("library")
    m, base = base_model()
    opt, rng, t0 = AdamW(m.parameters(), lr=peak), np.random.default_rng(5), time.time()
    log = {"base": base, "steps": steps, "every": every, "peak": peak, "curve": []}
    pool = speaker_names(split_paragraphs()[0])
    stories = story_pool(split_paragraphs()[0], {w for n in pool for w in n.split()}) if kind == "story" else []
    log["kind"] = kind
    for step in range(steps + 1):
        if step % 500 == 0:
            log["curve"].append({"step": step, "heldout_loss": full_loss(m, val), "copy_probe": copy_probe(m, tok)})
            print(f"  step {step:>5} | {log['curve'][-1]} | {time.time() - t0:5.0f}s", flush=True)
        if step == steps:
            break
        if step % every == every - 1:
            x, y, mask = copy_batch(rng, tok, batch, pool) if kind == "list" else story_batch(rng, tok, stories, batch)
            _, dl = cross_entropy(m.forward(x), y, mask)
        else:
            starts = rng.integers(0, len(text) - 65, size=batch)
            x = np.stack([text[s:s + 64] for s in starts]); y = np.stack([text[s + 1:s + 65] for s in starts])
            _, dl = cross_entropy(m.forward(x), y)
        m.backward(dl)
        g = m.gradients()
        clip_gradients(g, 1.0)
        opt.step(g, lr=cosine_schedule(step, steps, peak, warmup=100))
    m.save(paths.ARTIFACTS / "scaling" / f"{stem}.npz")
    log["seconds"] = round(time.time() - t0, 1)
    (paths.ARTIFACTS / f"{stem}.json").write_text(json.dumps(log, indent=1))
    return log


def main() -> None:
    ap = argparse.ArgumentParser(description="Advanced 9: teach the flagship to answer 'Who is speaking?'")
    ap.add_argument("--ask", metavar="PASSAGE", help="ask a fine-tuned flagship who is speaking in a passage")
    ap.add_argument("--model", default="flagship_chat_lora_mixed_copy_r32_4800", help="with --ask: which fine-tuned model")
    ap.add_argument("--no-replay", action="store_true", help="fine-tune on the questions only (to see the forgetting)")
    ap.add_argument("--no-copy", action="store_true", help="leave out the copying drill")
    ap.add_argument("--story", action="store_true", help="add the story drill: made-up names that come back in prose")
    ap.add_argument("--drill-pretrain", choices=["list", "story"],
                    help="instead: continue PRETRAINING the flagship with every 4th step a copying drill (about 1.5 hours)")
    ap.add_argument("--method", default="lora", choices=["full", "lora"], help="every weight, or a small LoRA add-on")
    ap.add_argument("--names", default="mixed", choices=["real", "swapped", "madeup", "mixed"],
                    help="the books' own names, another book's names, made-up ones, or a third of each")
    ap.add_argument("--rank", type=int, default=32, help="with --method lora: the rank r of the add-on")
    ap.add_argument("--lr", type=float, default=None, help="peak learning rate (default 0.004 for LoRA, 0.001 for every weight)")
    ap.add_argument("--question-steps", type=int, default=1600,
                    help="question steps; as many replay steps and as many copying steps come on top (default 1600)")
    a = ap.parse_args()
    if a.ask:
        print(ask(a.ask, a.model))
        return
    if a.drill_pretrain:
        pretrain_with_drill(kind=a.drill_pretrain, stem="flagship_drilled" + ("_story" if a.drill_pretrain == "story" else ""))
        return
    copy, replay = not a.no_copy, not a.no_replay
    steps = a.question_steps * (1 + replay + copy + a.story)
    stem = (f"flagship_chat_{a.method}_{a.names}" + ("_copy" if copy else "") + ("_story" if a.story else "")
            + (f"_r{a.rank}" if a.method == "lora" and a.rank != 8 else "")
            + ("" if a.question_steps == 800 else f"_{steps}") + ("" if replay else "_no_replay") + (f"_lr{a.lr:g}" if a.lr else ""))
    train(steps=steps, replay=replay, copy=copy, story=a.story, method=a.method, names=a.names, rank=a.rank, stem=stem, lr=a.lr)


if __name__ == "__main__":
    main()
