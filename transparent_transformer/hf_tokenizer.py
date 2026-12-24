r"""
OPEN MODELS 1 - READING A REAL TOKENIZER (tokenizer.json), IN PLAIN PYTHON
=========================================================================
Open chat models (SmolLM2, Qwen2.5, Qwen3, Llama 3, GPT-2) ship their tokenizer as one JSON file. It is the same
idea as stage 2 of this course, byte-pair encoding (BPE), with four extra pieces:

    1. added tokens       special markers such as <|im_start|> are cut out first and never split
    2. normaliser         optional Unicode clean-up (Qwen uses NFC, so "e + accent" becomes one character)
    3. pre-tokeniser      a regular expression cuts the text into words, numbers, punctuation and spaces
                          before BPE runs, so merges never cross a word boundary
    4. byte level         every byte 0..255 gets a printable stand-in character (a space becomes "Ġ"), so BPE
                          works on text without ever meeting an unknown character

Then BPE does exactly what stage 2 does: start from single bytes and keep applying the earliest-learned merge.

    tok = HFTokenizer.load("models/SmolLM2-1.7B-Instruct")
    ids = tok.encode("What is the weather in Los Angeles?")
    tok.decode(ids)

Supports byte-level BPE tokenizers (GPT-2, SmolLM, Qwen, Llama 3). SentencePiece-style tokenizers (Llama 2,
TinyLlama, Mistral) use a different scheme and are refused with a clear message.
tests/test_open_model.py checks every encoding against the Hugging Face `tokenizers` library.
"""
from __future__ import annotations

import json
import unicodedata
from functools import lru_cache
from pathlib import Path

try:                                    # \p{L} and \p{N} need the `regex` package; plain `re` is the fallback
    import regex as re
    HAVE_REGEX = True
except ImportError:                     # pragma: no cover
    import re
    HAVE_REGEX = False

GPT2_SPLIT = r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""


@lru_cache(maxsize=None)
def bytes_to_unicode() -> dict[int, str]:
    """GPT-2's table: printable bytes map to themselves, the other 68 bytes to unused characters from 256 up.
    So byte 32 (space) becomes 'Ġ' (U+0120) and byte 10 (newline) becomes 'Ċ'."""
    keep = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    table, extra = {}, 0
    for b in range(256):
        if b in keep:
            table[b] = chr(b)
        else:
            table[b] = chr(256 + extra)
            extra += 1
    return table


def _compile(pattern: str):
    if not HAVE_REGEX and r"\p{" in pattern:   # pragma: no cover - approximate letters and numbers with re classes
        pattern = pattern.replace(r"\p{L}", r"[^\W\d_]").replace(r"\p{N}", r"\d")
        pattern = pattern.replace(r"[^\s[^\W\d_]\d]", r"[^\s\w]|_")
    return re.compile(pattern)


def _split_isolated(text: str, rx) -> list[str]:
    """Hugging Face 'Isolated' behaviour: every match is its own piece, and so is the text between matches."""
    out, last = [], 0
    for m in rx.finditer(text):
        if m.start() > last:
            out.append(text[last:m.start()])
        if m.end() > m.start():
            out.append(m.group())
        last = m.end()
    if last < len(text):
        out.append(text[last:])
    return out


class HFTokenizer:
    def __init__(self, spec: dict, config: dict | None = None):
        model = spec["model"]
        if model.get("type") != "BPE":
            raise ValueError(f"model type {model.get('type')!r} is not supported: only byte-level BPE")
        self.vocab: dict[str, int] = model["vocab"]
        merges = model["merges"]
        merges = [tuple(m.split(" ", 1)) if isinstance(m, str) else tuple(m) for m in merges]
        self.ranks = {pair: i for i, pair in enumerate(merges)}
        self.ignore_merges = bool(model.get("ignore_merges", False))
        if model.get("byte_fallback"):
            raise ValueError("SentencePiece-style tokenizer (byte_fallback): not a byte-level BPE")
        self.added = {t["content"]: t["id"] for t in spec.get("added_tokens", [])}
        for content, i in self.added.items():
            self.vocab.setdefault(content, i)
        self.id_to_token = {i: t for t, i in self.vocab.items()}
        self.special = {t["content"] for t in spec.get("added_tokens", []) if t.get("special")}
        self.normalizer = spec.get("normalizer")
        self.pre = spec.get("pre_tokenizer")
        self._check_pre(self.pre)
        self.post = spec.get("post_processor")
        self.b2u = bytes_to_unicode()
        self.u2b = {c: b for b, c in self.b2u.items()}
        self.config = config or {}
        self._cache: dict[str, list[int]] = {}
        added_sorted = sorted(self.added, key=len, reverse=True)
        self._added_rx = re.compile("(" + "|".join(re.escape(a) for a in added_sorted) + ")") if added_sorted else None

    # ------------------------------------------------------------------ loading
    @classmethod
    def load(cls, folder: str | Path) -> "HFTokenizer":
        folder = Path(folder)
        spec = json.loads((folder / "tokenizer.json").read_text(encoding="utf-8"))
        cfg_path = folder / "tokenizer_config.json"
        cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
        return cls(spec, cfg)

    def _check_pre(self, p):
        if p is None:
            return
        kinds = {"ByteLevel", "Split", "Digits", "Sequence"}
        if p["type"] not in kinds:
            raise ValueError(f"pre-tokenizer {p['type']!r} is not supported (byte-level BPE models only)")
        for q in p.get("pretokenizers", []):
            self._check_pre(q)

    # ------------------------------------------------------------------ the four stages
    def normalize(self, text: str) -> str:
        def apply(n, s):
            if n is None:
                return s
            t = n["type"]
            if t in ("NFC", "NFD", "NFKC", "NFKD"):
                return unicodedata.normalize(t, s)
            if t == "Sequence":
                for m in n["normalizers"]:
                    s = apply(m, s)
                return s
            raise ValueError(f"normalizer {t!r} is not supported")
        return apply(self.normalizer, text)

    def pre_tokenize(self, text: str) -> list[str]:
        """Cut one stretch of ordinary text into the pieces BPE will see (already in byte-level characters)."""
        def apply(p, pieces: list[str], first: bool) -> list[str]:
            t = p["type"]
            if t == "Sequence":
                for q in p["pretokenizers"]:
                    pieces = apply(q, pieces, first)
                return pieces
            if t == "Split":
                pat = p["pattern"]
                rx = _compile(pat["Regex"]) if "Regex" in pat else re.compile(re.escape(pat["String"]))
                if p.get("behavior", "Isolated") != "Isolated" or p.get("invert"):
                    raise ValueError("only Split with behaviour Isolated is supported")
                return [s for piece in pieces for s in _split_isolated(piece, rx)]
            if t == "Digits":
                rx = re.compile(r"\d" if p.get("individual_digits") else r"\d+")
                return [s for piece in pieces for s in _split_isolated(piece, rx)]
            if t == "ByteLevel":
                if p.get("add_prefix_space") and first and pieces and not pieces[0].startswith(" "):
                    pieces = [" " + pieces[0]] + pieces[1:]
                if p.get("use_regex", True):
                    rx = _compile(GPT2_SPLIT)
                    pieces = [m.group() for piece in pieces for m in rx.finditer(piece)]
                return ["".join(self.b2u[b] for b in piece.encode("utf-8")) for piece in pieces]
            raise ValueError(t)
        pieces = apply(self.pre, [text], True) if self.pre else [text]
        if not self.pre or not self._has_bytelevel(self.pre):
            pieces = ["".join(self.b2u[b] for b in s.encode("utf-8")) for s in pieces]
        return pieces

    def _has_bytelevel(self, p) -> bool:
        return p["type"] == "ByteLevel" or any(self._has_bytelevel(q) for q in p.get("pretokenizers", []))

    def bpe(self, word: str) -> list[int]:
        """Stage 2 of the course, unchanged: keep merging the adjacent pair with the lowest merge rank."""
        if word in self._cache:
            return self._cache[word]
        if self.ignore_merges and word in self.vocab:
            return [self.vocab[word]]
        parts = list(word)
        while len(parts) > 1:
            best, at = None, -1
            for i in range(len(parts) - 1):
                r = self.ranks.get((parts[i], parts[i + 1]))
                if r is not None and (best is None or r < best):
                    best, at = r, i
            if best is None:
                break
            parts[at:at + 2] = [parts[at] + parts[at + 1]]
        ids = [self.vocab[p] for p in parts]
        self._cache[word] = ids
        return ids

    def bpe_steps(self, word: str) -> list[list[str]]:
        """Every intermediate state while one pre-tokenised word is merged (for the step-by-step page)."""
        parts, out = list(word), [list(word)]
        while len(parts) > 1:
            best, at = None, -1
            for i in range(len(parts) - 1):
                r = self.ranks.get((parts[i], parts[i + 1]))
                if r is not None and (best is None or r < best):
                    best, at = r, i
            if best is None:
                break
            parts[at:at + 2] = [parts[at] + parts[at + 1]]
            out.append(list(parts))
        return out

    def readable(self, piece: str) -> str:
        """A byte-level piece back to text ('Ġweather' -> ' weather')."""
        return bytes(self.u2b[c] for c in piece if c in self.u2b).decode("utf-8", errors="replace") if piece not in self.added else piece

    # ------------------------------------------------------------------ public API
    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        ids: list[int] = []
        chunks = self._added_rx.split(text) if self._added_rx else [text]
        for chunk in chunks:
            if not chunk:
                continue
            if chunk in self.added:
                ids.append(self.added[chunk])
                continue
            for piece in self.pre_tokenize(self.normalize(chunk)):
                ids.extend(self.bpe(piece))
        tp = self._template()
        if add_special_tokens and tp:
            before, after, seen = [], [], False
            for item in tp["single"]:
                if "Sequence" in item:
                    seen = True
                    continue
                (after if seen else before).extend(tp["special_tokens"][item["SpecialToken"]["id"]]["ids"])
            ids = before + ids + after
        return ids

    def _template(self):
        """The TemplateProcessing post-processor (adds e.g. a beginning-of-text token), if there is one."""
        p = self.post
        if p and p.get("type") == "Sequence":
            p = next((q for q in p["processors"] if q.get("type") == "TemplateProcessing"), None)
        return p if p and p.get("type") == "TemplateProcessing" else None

    def pieces(self, ids: list[int]) -> list[str]:
        """Each token as readable text (special tokens as written, others decoded from bytes)."""
        return [self.decode([i]) if self.id_to_token.get(i) not in self.added else self.id_to_token[i] for i in ids]

    def decode(self, ids: list[int], skip_special: bool = False) -> str:
        out, buf = [], bytearray()
        for i in ids:
            tok = self.id_to_token.get(i, "")
            if tok in self.added:
                if buf:
                    out.append(buf.decode("utf-8", errors="replace"))
                    buf = bytearray()
                if not (skip_special and tok in self.special):
                    out.append(tok)
            else:
                buf.extend(self.u2b[c] for c in tok if c in self.u2b)
        if buf:
            out.append(buf.decode("utf-8", errors="replace"))
        return "".join(out)

    def token_id(self, text: str) -> int | None:
        return self.vocab.get(text)

    # ------------------------------------------------------------------ chat
    def chat_prompt(self, messages: list[dict], add_generation_prompt: bool = True) -> str:
        """The model's own chat template (tokenizer_config.json) when jinja2 is installed, else ChatML."""
        tpl = self.config.get("chat_template")
        if isinstance(tpl, list):
            tpl = next((t["template"] for t in tpl if t.get("name") == "default"), tpl[0]["template"])
        if tpl:
            try:
                import jinja2
                env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True)
                def raise_exception(msg):
                    raise ValueError(msg)
                env.globals["raise_exception"] = raise_exception
                return env.from_string(tpl).render(messages=messages, add_generation_prompt=add_generation_prompt,
                                                   bos_token=self._tok_str("bos_token"), eos_token=self._tok_str("eos_token"))
            except ImportError:
                pass
        text = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages)
        return text + ("<|im_start|>assistant\n" if add_generation_prompt else "")

    def _tok_str(self, key: str) -> str:
        v = self.config.get(key) or ""
        return v.get("content", "") if isinstance(v, dict) else v
