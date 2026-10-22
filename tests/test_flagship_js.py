"""The browser's flagship engine (docs/flagship.js) computes the same numbers as Python with the same 8-bit and 4-bit
weights: same top-5 next tokens and logits within 1e-3. And Python can rebuild the flagship from those files.
Needs Node.js and an exported flagship (tools/export_flagship.py)."""
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

DOCS = Path(__file__).resolve().parent.parent / "docs"
SCRIPT = """
const fs = require('fs'), vm = require('vm');
const ctx = {}; vm.createContext(ctx);
vm.runInContext(fs.readFileSync(process.argv[1] + '/flagship_meta.js', 'utf8').replace('window.', 'globalThis.'), ctx);
const { createFlagship } = require(process.argv[1] + '/flagship.js');
const M = ctx.FLAGSHIP_META, out = {};
for (const v of Object.keys(M.variants)) {
  const b = fs.readFileSync(process.argv[1] + '/' + M.variants[v].file);
  const F = createFlagship(M, b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength), v);
  out[v] = { ...F.check(), enc: F.encode(M.prompt) };
}
console.log(JSON.stringify(out));
"""
HAVE = (DOCS / "flagship_meta.js").exists() and (DOCS / "flagship.bin").exists()


def meta():
    return json.loads((DOCS / "flagship_meta.js").read_text().split("=", 1)[1].rstrip().rstrip(";"))


@pytest.mark.skipif(shutil.which("node") is None or not HAVE, reason="needs Node.js and docs/flagship.bin")
def test_browser_engine_matches_python():
    M = meta()
    out = json.loads(subprocess.run(["node", "-e", SCRIPT, str(DOCS)], capture_output=True, text=True, check=True).stdout)
    assert set(out) == {"8", "4"}
    for v, o in out.items():
        c = M["variants"][v]["check"]
        assert o["enc"] == M["ids"], "the tokenizer must match Python's"
        assert o["top"] == c["top"], v
        assert max(abs(a - b) for a, b in zip(o["top_logits"], c["top_logits"])) < 1e-3, v
        assert max(abs(a - b) for a, b in zip(o["first_logits"], c["first_logits"])) < 1e-3, v


@pytest.mark.skipif(not HAVE, reason="needs docs/flagship.bin")
@pytest.mark.parametrize("variant", ["8", "4"])
def test_python_rebuilds_the_browser_weights(variant):
    """Python decodes the browser's files back into a model that gives the same numbers."""
    from transparent_transformer.hybrid import HybridConfig, HybridLM, dequantize
    M = meta()
    m = HybridLM(HybridConfig(**M["config"]))
    m.set_parameters(dequantize(M, variant))
    c = M["variants"][variant]["check"]
    logits = m.forward(np.array([M["ids"]]))[0, -1]
    assert np.argsort(-logits)[:5].tolist() == c["top"]
    assert np.allclose(logits[c["top"]], c["top_logits"], atol=1e-4)


@pytest.mark.skipif(not HAVE, reason="needs docs/flagship.bin")
def test_writing_works_without_the_32bit_weights(monkeypatch):
    from transparent_transformer import hybrid

    def missing():
        raise FileNotFoundError
    monkeypatch.setattr(hybrid, "trained_flagship_file", missing)
    assert hybrid.load_flagship().num_parameters() == meta()["params"]


def test_4bit_packing_round_trip():
    """Two 4-bit numbers per byte, low half first, groups of 32 down each column (the last group may be shorter)."""
    import sys
    sys.path.insert(0, str(DOCS.parent / "tools"))
    from export_flagship import quantize
    W = np.random.default_rng(0).standard_normal((70, 5)).astype(np.float32)
    q, s, deq = quantize(W, 4, 0, 32)
    assert q.min() >= -7 and q.max() <= 7 and s.shape == (3, 5)
    assert np.allclose(deq, q * np.repeat(s, 32, axis=0)[:70])
    assert np.abs(deq - W).max() <= np.repeat(s, 32, axis=0)[:70].max() / 2 + 1e-6


SPEC = """
const fs = require('fs'), vm = require('vm'), D = process.argv[1];
const ctx = {}; vm.createContext(ctx);
vm.runInContext(fs.readFileSync(D + '/flagship_meta.js', 'utf8').replace('window.', 'globalThis.'), ctx);
const { createFlagship, writeFast } = require(D + '/flagship.js');
const M = ctx.FLAGSHIP_META, buf = f => { const b = fs.readFileSync(D + '/' + f); return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength); };
(async () => {
  const T = createFlagship(M, buf(M.variants['8'].file), '8'), Dr = createFlagship({ ...M, ...M.draft }, buf(M.draft.variants['8'].file), '8');
  const plain = await T.write('The house', { tokens: 30, temperature: 0 });
  const fast = await writeFast(T, Dr, 'The house', { tokens: 30, temperature: 0, k: 3 });
  console.log(JSON.stringify({ plain, fast: fast.text, proposed: fast.proposed }));
})();
"""


@pytest.mark.skipif(shutil.which("node") is None or not (DOCS / "flagship_draft.bin").exists(), reason="needs Node.js and the draft model")
def test_speculative_greedy_text_is_identical():
    """Draft-and-check with rollback of the KV cache and the recurrent states writes exactly the flagship's own text."""
    out = json.loads(subprocess.run(["node", "-e", SPEC, str(DOCS)], capture_output=True, text=True, check=True).stdout)
    assert out["fast"] == out["plain"] and out["proposed"] > 0


SIMD = """
const fs = require('fs'), vm = require('vm'), D = process.argv[1];
const ctx = {}; vm.createContext(ctx);
vm.runInContext(fs.readFileSync(D + '/flagship_meta.js', 'utf8').replace('window.', 'globalThis.'), ctx);
globalThis.FLAGSHIP_KERNEL = fs.readFileSync(D + '/flagship_kernel.js', 'utf8').match(/"(.*)"/)[1];
const { createFlagship } = require(D + '/flagship.js');
const M = ctx.FLAGSHIP_META, out = {};
for (const v of Object.keys(M.variants)) {
  const b = fs.readFileSync(D + '/' + M.variants[v].file);
  const F = createFlagship(M, b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength), v, { simd: true });
  out[v] = { simd: F.simd, ...F.check() };
}
console.log(JSON.stringify(out));
"""


@pytest.mark.skipif(shutil.which("node") is None or not HAVE, reason="needs Node.js and docs/flagship.bin")
def test_webassembly_simd_matches_python():
    """The WebAssembly SIMD kernel (tools/flagship_kernel.c) gives the same numbers as Python, for 8-bit and 4-bit weights."""
    M = meta()
    out = json.loads(subprocess.run(["node", "-e", SIMD, str(DOCS)], capture_output=True, text=True, check=True).stdout)
    for v, o in out.items():
        c = M["variants"][v]["check"]
        assert o["simd"], "WebAssembly SIMD should be available in Node.js"
        assert o["top"] == c["top"] and max(abs(a - b) for a, b in zip(o["top_logits"], c["top_logits"])) < 1e-3, v


@pytest.mark.skipif(shutil.which("clang") is None, reason="needs clang with the wasm32 target")
def test_shipped_webassembly_matches_its_source(tmp_path):
    """docs/flagship_kernel.js was built from the current tools/flagship_kernel.c."""
    import shutil as sh
    root = DOCS.parent
    sh.copytree(root / "tools", tmp_path / "tools")
    (tmp_path / "docs").mkdir()
    r = subprocess.run(["bash", str(tmp_path / "tools" / "build_kernel.sh")], capture_output=True, text=True)
    if r.returncode:
        pytest.skip("clang cannot build for wasm32 here: " + r.stderr[-200:])
    assert (tmp_path / "docs" / "flagship_kernel.js").read_text() == (DOCS / "flagship_kernel.js").read_text(), \
        "rebuild with: bash tools/build_kernel.sh"


CHAT = """
const fs = require('fs'), vm = require('vm'), D = process.argv[1];
const ctx = {}; vm.createContext(ctx);
for (const f of ['flagship_meta.js', 'flagship_chat_meta.js']) vm.runInContext(fs.readFileSync(D + '/' + f, 'utf8').replace('window.', 'globalThis.'), ctx);
globalThis.FLAGSHIP_KERNEL = fs.readFileSync(D + '/flagship_kernel.js', 'utf8').match(/"(.*)"/)[1];
const { askWith, chatModel } = require(D + '/flagship.js');
const M = ctx.FLAGSHIP_META, L = ctx.FLAGSHIP_CHAT, buf = f => { const b = fs.readFileSync(D + '/' + f); return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength); };
(async () => {
  const out = {};
  for (const simd of [false, true]) {
    const F = chatModel(M, L, buf(L.file), buf(M.variants['8'].file), { simd }), rows = [];
    for (const c of L.checks) {
      const sp = M.special, ids = [sp['<|user|>'], ...F.encode(c.passage).slice(-L.passage_tokens), ...F.encode(L.question), sp['<|assistant|>']];
      const logits = F.stepMany(F.newState(), ids).pop();
      rows.push({ ids, answer: await askWith(F, L, M, c.passage), top_logits: c.top.map(i => logits[i]),
                  top: Array.from(logits.keys()).sort((a, b) => logits[b] - logits[a]).slice(0, 5) });
    }
    out[simd ? 'simd' : 'js'] = rows;
  }
  console.log(JSON.stringify(out));
})();
"""


@pytest.mark.skipif(shutil.which("node") is None or not (DOCS / "flagship_chat_meta.js").exists(), reason="needs Node.js and the chat add-on")
def test_chat_addon_matches_python():
    """The browser builds the chat model (a 4-bit fine-tuned flagship, or the 8-bit one plus a LoRA add-on) and answers
    exactly as Python does, with plain JavaScript and with WebAssembly SIMD."""
    L = json.loads((DOCS / "flagship_chat_meta.js").read_text().split("=", 1)[1].rstrip().rstrip(";"))
    out = json.loads(subprocess.run(["node", "-e", CHAT, str(DOCS)], capture_output=True, text=True, check=True).stdout)
    for engine, rows in out.items():
        for c, o in zip(L["checks"], rows):
            assert o["answer"] == c["answer"], (engine, c["passage"])
            assert o["top"][:3] == c["top"][:3], (engine, c["passage"])
            assert max(abs(a - b) for a, b in zip(o["top_logits"], c["top_logits"])) < 5e-3, engine


LONG = """
const fs = require('fs'), vm = require('vm'), D = process.argv[1];
const ctx = {}; vm.createContext(ctx);
vm.runInContext(fs.readFileSync(D + '/flagship_meta.js', 'utf8').replace('window.', 'globalThis.'), ctx);
globalThis.FLAGSHIP_KERNEL = fs.readFileSync(D + '/flagship_kernel.js', 'utf8').match(/"(.*)"/)[1];
const { createFlagship } = require(D + '/flagship.js');
const M = ctx.FLAGSHIP_META, b = fs.readFileSync(D + '/flagship.bin'), buf = () => b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength);
const J = createFlagship(M, buf(), '8', { simd: false }), S = createFlagship(M, buf(), '8', { simd: true });
const ids = J.encode('It was a dark night, and the rain fell on the old house where the family had lived for many years. '.repeat(3));
const sj = J.newState(), ss = S.newState(), all = [[...J.stepMany(sj, ids)], [...S.stepMany(ss, ids)]];
for (let k = 0; k < 120; k++) { all[0].push(J.step(sj, 100 + k % 200)); all[1].push(S.step(ss, 100 + k % 200)); }
const arg = l => l.reduce((bi, v, i) => v > l[bi] ? i : bi, 0);
let diff = 0, same = 0;
all[0].forEach((l, r) => { for (let i = 0; i < l.length; i++) diff = Math.max(diff, Math.abs(l[i] - all[1][r][i])); same += arg(l) === arg(all[1][r]); });
console.log(JSON.stringify({ simd: S.simd, n: all[0].length, diff, same }));
"""


@pytest.mark.skipif(shutil.which("node") is None or not HAVE, reason="needs Node.js and docs/flagship.bin")
def test_webassembly_attention_and_gates_over_a_long_text():
    """Attention, SwiGLU and the recurrence's gates in WebAssembly give the plain-JavaScript numbers, also after the
    64-token window starts sliding (224 positions, in one batch and then one token at a time)."""
    out = json.loads(subprocess.run(["node", "-e", LONG, str(DOCS)], capture_output=True, text=True, check=True).stdout)
    assert out["simd"] and out["n"] == 224
    assert out["diff"] < 0.02 and out["same"] >= 0.97 * out["n"], out
