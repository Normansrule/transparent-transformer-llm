/* Encode and decode, every decision measured: the browser twin of transparent_transformer/codec.py. window.CODEC.
   raw(text)                    each character, its code point and its UTF-8 bytes
   sweep(E, text, levels, d, c) the lesson tokenizer after k merges: vocabulary, tokens, bytes per token, costs
   beam(E, w, ids, width, ...)  beam search, the same algorithm as sampling.py's beam_search
   sample(E, w, ids, o, seed)   one seeded draw (Engine.sampleNext), with the model's own log-probability of it
   bytesOf(E, id)               the bytes a token id stands for (ids below 256 are single bytes)
   Loaded by the codec lesson in the page and by its build (Node); it never touches the page. */
(function (root) {
  "use strict";
  const enc = new TextEncoder();
  const hex = b => b.toString(16).toUpperCase().padStart(2, "0");

  function raw(text) {
    return Array.from(text).map(ch => {
      const b = Array.from(enc.encode(ch)), cp = ch.codePointAt(0);
      return { ch, cp, u: "U+" + cp.toString(16).toUpperCase().padStart(4, "0"), bytes: b, hex: b.map(hex).join(" "),
               bits: b.map(x => x.toString(2).padStart(8, "0")).join(" ") };
    });
  }

  // the WORD pattern of tokenizer.py: merges never cross a word
  const WORD = / ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+/g;
  function sweep(E, text, levels, d, ctx, question) {
    const nbytes = enc.encode(text).length, words = text.match(WORD) || [];
    return levels.map(k => {
      const q = E.encodeUpTo(question, k);
      let n = 0; for (const w of words) n += E.encodeUpTo(w, k).length;
      const V = 256 + k + 3;
      return { merges: k, vocab: V, q_tokens: q.length, q_ids: q, corpus_tokens: n, bytes_per_token: nbytes / n,
               embed_numbers: V * d, q_scores: q.length * (q.length + 1) / 2, window_bytes: ctx * nbytes / n };
    });
  }

  function logSoftmax(l) {
    let m = -Infinity; for (const v of l) if (v > m) m = v;
    let z = 0; for (const v of l) z += Math.exp(v - m);
    const lse = m + Math.log(z); return Array.from(l, v => v - lse);
  }
  const lastLogp = (E, w, ids) => logSoftmax(E.forward(w, ids.slice(-E.config.context_length), false).logits);

  /* Beam search: keep the `width` most likely partial answers. Each live beam proposes its `width` best next tokens,
     finished beams wait unchanged, and only the best `width` survive. Scores are total log-probabilities. o.trace
     collects every step's candidates for the picture. */
  function beam(E, w, ids, width, maxNew, stop, o = {}) {
    let beams = [{ score: 0, ids: [], done: false }];
    const trace = [];
    for (let s = 0; s < maxNew; s++) {
      if (beams.every(b => b.done)) break;
      const grown = beams.filter(b => b.done), cand = [];
      for (const b of beams) {
        if (b.done) continue;
        const lp = lastLogp(E, w, ids.concat(b.ids)), order = lp.map((_, i) => i).sort((x, y) => lp[y] - lp[x]).slice(0, width);
        for (const t of order) {
          const nb = { score: b.score + lp[t], ids: t === stop ? b.ids : b.ids.concat([t]), done: t === stop, from: b, tok: t, lp: lp[t] };
          grown.push(nb); cand.push(nb);
        }
      }
      grown.sort((x, y) => y.score - x.score);                         // stable, like Python's sorted
      beams = grown.slice(0, width);
      if (o.trace) trace.push({ cand: cand.map(c => ({ parent: c.from.ids.slice(), tok: c.tok, lp: c.lp, score: c.score, kept: beams.includes(c) })) });
    }
    return { beams: beams.map(b => ({ score: b.score, ids: b.ids, done: b.done })), trace };
  }

  function rng(seed) { let a = seed >>> 0; return () => { a = (a + 0x6D2B79F5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; }
  /* One answer drawn with Engine.sampleNext (the same seeded generator as Engine.generate), plus the model's own
     log-probability of every token it drew (temperature 1, nothing cut): how likely the model itself finds it. */
  function sample(E, w, ids, o, seed, maxNew, stop) {
    const rand = rng(seed), a = ids.slice(), out = []; let lp = 0, kept = 0;
    for (let n = 0; n < maxNew; n++) {
      const logits = E.forward(w, a.slice(-E.config.context_length), false).logits, s = E.sampleNext(logits, o, rand);
      lp += logSoftmax(logits)[s.id]; kept += s.final.filter(p => p > 0).length;
      out.push(s.id); if (s.id === stop) break; a.push(s.id);
    }
    return { ids: out, logp: lp, perToken: lp / out.length, kept: kept / out.length };
  }

  function bytesOf(E, id) { return id < 256 ? [id] : Array.from(enc.encode(E.piece(id))); }

  root.CODEC = { raw, sweep, beam, sample, bytesOf, logSoftmax, hex, WORD };
})(typeof window !== "undefined" ? window : globalThis);
