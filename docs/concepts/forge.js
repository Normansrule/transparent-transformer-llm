/*
 * forge.js - the engine behind the Agent Workshop: build a small tool-using agent from nothing, with no code.
 *
 *   collect  -> scrapeWiki(), liveWeather()        real pages and readings, fetched by your browser (CORS-enabled APIs)
 *   clean    -> clean()                            six named steps, each with before/after counts and examples
 *   teach    -> answerPairs(), toolEpisodes()      question/answer pairs and tool episodes, made from your data
 *   train    -> Tuner                              fine-tuning with the loss on the assistant's words only
 *   use      -> runAgent()                         ask, read the tool call, run the tool, paste the result, ask again
 *   check    -> evaluate()                         held-out questions: answers, tool calls, copied readings
 *
 * The prompt format is the one stage 12 uses (transparent_transformer/tool_use.py, build_prompt):
 *   <|user|>What is the weather in Oslo right now?<|assistant|> <tool>weather Oslo</tool><|end|><|user|>result: 41 degrees, snowy<|assistant|> It is 41 degrees and snowy in Oslo.<|end|>
 * Pretraining, tokenizer, model and optimizer come from trainer.js, which tests/test_trainer_js.py checks against Python.
 * Pure functions (no DOM), so tests/js/check_forge.js runs the whole pipeline under Node.
 */
(function (root, factory) {
  const api = factory(root.Trainer || (typeof require === "function" ? require("../trainer.js") : null));
  if (typeof module === "object" && module.exports) module.exports = api; else root.Forge = api;
})(typeof self !== "undefined" ? self : this, function ForgeFactory(T) {
  "use strict";
  const SKIES = ["sunny", "cloudy", "rainy", "windy", "foggy", "clear", "snowy", "stormy"];   // data/harmless.py

  // ---------------------------------------------------------------------------------------------- 1. collect
  // Wikipedia: the MediaWiki action API, plain-text introduction only (text licensed CC BY-SA 4.0).
  const wikiURL = title => "https://en.wikipedia.org/w/api.php?action=query&format=json&formatversion=2&origin=*&prop=extracts"
    + "&exintro=1&explaintext=1&redirects=1&titles=" + encodeURIComponent(title);
  const wikiPage = title => "https://en.wikipedia.org/wiki/" + encodeURIComponent(title.replace(/ /g, "_"));
  // Open-Meteo: geocoder, then the current reading (data licensed CC BY 4.0). Same calls as docs/harness.html.
  const geoURL = name => "https://geocoding-api.open-meteo.com/v1/search?name=" + encodeURIComponent(name) + "&count=1&language=en&format=json";
  const nowURL = (lat, lon) => `https://api.open-meteo.com/v1/forecast?latitude=${lat}&longitude=${lon}`
    + "&current=temperature_2m,weather_code,wind_speed_10m&temperature_unit=fahrenheit&wind_speed_unit=mph";
  const sleep = ms => new Promise(r => setTimeout(r, ms));

  // Polite scraping: one request at a time, a pause between them, every request logged with its size and licence.
  async function scrapeWiki(titles, fetchFn, log = () => {}, pause = 600) {
    const docs = [];
    for (const [i, title] of titles.entries()) {
      if (i) await sleep(pause);
      const url = wikiURL(title), t0 = Date.now();
      try {
        const res = await fetchFn(url), body = await res.text();
        const page = (JSON.parse(body).query || {}).pages || [];
        const p = page[0];
        if (!res.ok || !p || p.missing || !p.extract) { log({ url, ok: false, status: res.status, bytes: body.length, note: p && p.missing ? "no such page" : "empty" }); continue; }
        docs.push({ source: "Wikipedia", title: p.title, url: wikiPage(p.title), text: p.extract, licence: "CC BY-SA 4.0", fetched: new Date().toISOString() });
        log({ url, ok: true, status: res.status, bytes: body.length, ms: Date.now() - t0, title: p.title, chars: p.extract.length });
      } catch (e) { log({ url, ok: false, status: 0, note: e.message }); }
    }
    return docs;
  }
  function skyWord(code, wind) {                                // WMO weather codes to one word (as in docs/harness.html)
    if (code <= 1) return wind < 18 ? "clear" : "windy";
    if (code <= 3) return "cloudy";
    if (code === 45 || code === 48) return "foggy";
    if ((code >= 51 && code <= 67) || (code >= 80 && code <= 82)) return "rainy";
    if ((code >= 71 && code <= 77) || code === 85 || code === 86) return "snowy";
    if (code >= 95) return "stormy";
    return "cloudy";
  }
  async function liveWeather(name, fetchFn, log = () => {}) {
    const g = await (await fetchFn(geoURL(name))).json();
    if (!g.results || !g.results.length) throw new Error("no place called " + name);
    const r = g.results[0];
    log({ url: geoURL(name), ok: true, note: `${r.name}, ${r.country || ""}: ${r.latitude}, ${r.longitude}` });
    const w = (await (await fetchFn(nowURL(r.latitude, r.longitude))).json()).current;
    log({ url: nowURL(r.latitude, r.longitude), ok: true, note: `${w.temperature_2m} °F, code ${w.weather_code}, wind ${w.wind_speed_10m} mph` });
    return { temperature: Math.round(w.temperature_2m), sky: skyWord(w.weather_code, w.wind_speed_10m), place: r.name, source: "open-meteo.com, live", time: w.time };
  }
  // Offline: a practice reading that is different for every place, so copying it is checkable (harness.py offline_weather).
  function practiceWeather(city) {
    let h = 0; for (let i = 0; i < city.length; i++) h += city.charCodeAt(i) * (i + 1);
    return { temperature: 35 + (h % 70), sky: SKIES[h % SKIES.length], source: "practice reading (offline, not real weather)" };
  }

  // ---------------------------------------------------------------------------------------------- 2. clean
  const ASCII = /^[\x20-\x7e]*$/;
  function sentences(text) {                                    // split after . ! ? when the next word starts a sentence
    return text.replace(/\s+/g, " ").split(/(?<=[.!?])\s+(?=[A-Z0-9"'])/).map(s => s.trim()).filter(Boolean);
  }
  // Each step: what it does, why, and what it changed. opts.off = Set of step ids to skip.
  const CLEAN_STEPS = [
    { id: "split", name: "Split into sentences", why: "A model learns from short, complete units. Pages become one sentence per line." },
    { id: "asides", name: "Remove bracketed asides", why: "Pronunciations, citations and notes in brackets, like (/ˈlɪzbən/) or [1], are noise for a tiny model." },
    { id: "spaces", name: "Tidy quotes, dashes and spaces", why: "Curly quotes and long dashes become plain ones; runs of spaces become one, so the same word is always the same tokens." },
    { id: "ascii", name: "Keep plain letters", why: "Accents are folded (São to Sao); sentences with other scripts are dropped, because a small vocabulary cannot spell them." },
    { id: "length", name: "Drop very short and very long sentences", why: "Under 4 words is usually a fragment or heading; over 40 will not fit the model's 64-token window." },
    { id: "dedupe", name: "Remove duplicates", why: "Repeated lines get learned by heart and waste training steps (Lee et al., 2022, found the same at large scale)." },
  ];
  const FIX = {                                                  // written with \u escapes so every character is visible
    asides: s => s.replace(/\s*\([^()]*\)/g, "").replace(/\s*\[[^\]]*\]/g, "").replace(/\s+([,.;:])/g, "$1"),
    spaces: s => s.replace(/[\u2018\u2019]/g, "'").replace(/[\u201c\u201d]/g, '"').replace(/[\u2013\u2014]/g, " - ").replace(/\u00a0/g, " ").replace(/\s+/g, " ").trim(),
    ascii: s => { const f = s.normalize("NFKD").replace(/[\u0300-\u036f]/g, ""); return ASCII.test(f) ? f : ""; },
  };
  const cleanLine = s => FIX.ascii(FIX.spaces(FIX.asides(s)));   // the same fixes for one sentence (used for answers)
  function clean(docs, opts = {}) {
    const off = opts.off || new Set(), steps = [];
    let lines = [];
    const record = (id, before, after, examples) => steps.push(Object.assign({}, CLEAN_STEPS.find(s => s.id === id), { before, after, examples, skipped: off.has(id) }));
    // split (always: the later steps work on sentences)
    const chars = docs.reduce((a, d) => a + d.text.length, 0);
    for (const d of docs) for (const s of (off.has("split") ? d.text.split(/\n+/) : sentences(d.text))) lines.push(s);
    record("split", `${docs.length} page${docs.length === 1 ? "" : "s"}, ${chars.toLocaleString("en")} characters`, `${lines.length.toLocaleString("en")} lines`, lines.slice(0, 2).map(s => ({ after: s })));
    const map = (id, f) => {
      if (off.has(id)) { record(id, lines.length, lines.length, []); return; }
      const ex = [], out = [];
      for (const s of lines) { const t = f(s); if (t !== s && ex.length < 3) ex.push({ before: s, after: t }); if (t) out.push(t); }
      record(id, lines.length, out.length, ex); lines = out;
    };
    map("asides", FIX.asides); map("spaces", FIX.spaces); map("ascii", FIX.ascii);
    map("length", s => { const n = s.split(" ").length; return n >= 4 && n <= 40 ? s : ""; });
    if (off.has("dedupe")) record("dedupe", lines.length, lines.length, []);
    else { const seen = new Set(), out = [], ex = []; for (const s of lines) { const k = s.toLowerCase(); if (seen.has(k)) { if (ex.length < 3) ex.push({ before: s, after: "" }); continue; } seen.add(k); out.push(s); } record("dedupe", lines.length, out.length, ex); lines = out; }
    return { lines, text: lines.join("\n"), steps };
  }

  // ---------------------------------------------------------------------------------------------- 3. teach: the data for fine-tuning
  const LIVE_TRAIN = ["What is the weather in {c} right now?", "What is the current weather in {c}?", "How warm is it in {c} right now?",
                      "Is it raining in {c} right now?", "How is the weather in {c} today?", "Tell me the weather in {c} right now."];
  const LIVE_HELD = ["What is the weather like in {c} today?", "Is it cold in {c} right now?"];   // wordings never trained on
  const ANSWER = "It is {t} degrees and {sky} in {c}.";
  const UNSEEN = ["Torrance", "Carson", "Gardena", "Long Beach", "San Pedro", "Pasadena", "Anaheim", "Irvine"];   // tool_use.py
  function invented(r, n) {                                      // made-up place names: the answer can only be copied
    const cons = "bcdfghjklmnprstvwz", vows = "aeiou", out = [];
    for (let i = 0; i < n; i++) { let s = ""; const k = 2 + r.int(2); for (let j = 0; j < k; j++) s += cons[r.int(cons.length)] + vows[r.int(vows.length)]; out.push(s[0].toUpperCase() + s.slice(1)); }
    return out;
  }
  // Questions about pages that were scraped: "Tell me about X." -> the page's first sentence, and so on.
  function answerPairs(docs, cleanLine = s => s) {
    const pairs = [];
    for (const d of docs) {
      const ss = sentences(d.text).map(cleanLine).filter(s => s && s.split(" ").length >= 4 && s.split(" ").length <= 30);
      if (!ss.length) continue;
      const x = d.title;
      pairs.push({ kind: "fact", q: `Tell me about ${x}.`, a: ss[0], src: d.url });
      pairs.push({ kind: "fact", q: `What is ${x}?`, a: ss[0], src: d.url, held: true });          // a new wording of a trained fact
      if (ss[1]) pairs.push({ kind: "fact", q: `Tell me more about ${x}.`, a: ss[1], src: d.url });
    }
    return pairs;
  }
  // Tool episodes: the call, then (after the result is pasted back) the answer that copies it.
  function toolEpisodes(places, seed = 0, heldPlaces = UNSEEN) {
    const r = T.rng(seed + 7), eps = [];
    for (const c of places) {
      const t = 28 + r.int(81), sky = SKIES[r.int(SKIES.length)];   // random readings: the answer can only come from the result
      eps.push({ kind: "tool", c, q: LIVE_TRAIN[r.int(LIVE_TRAIN.length)].replace("{c}", c), result: `${t} degrees, ${sky}`, a: ANSWER.replace("{t}", t).replace("{sky}", sky).replace("{c}", c) });
    }
    // held out: trained places asked in new wordings, and places never seen in training (can it copy, or does it recite?)
    const held = places.filter((_, i) => i % 7 === 3).slice(0, 6).map(c => [c, "wording"]).concat(heldPlaces.map(c => [c, "place"]));
    held.forEach(([c, why], i) => {
      const t = 28 + r.int(81), sky = SKIES[r.int(SKIES.length)];
      eps.push({ kind: "tool", c, held: why, q: LIVE_HELD[i % LIVE_HELD.length].replace("{c}", c), result: `${t} degrees, ${sky}`, a: ANSWER.replace("{t}", t).replace("{sky}", sky).replace("{c}", c) });
    });
    return eps;
  }
  // A copy drill for pretraining: plain sentences that state a reading and then repeat it, with made-up places and
  // random numbers, so the only way to predict the second half is to look back and copy (Olsson et al., 2022, on how
  // transformers learn this with "induction heads"). n lines, from a seed.
  function copyDrill(n, seed = 11) {
    const r = T.rng(seed), places = invented(r, Math.max(1, n)), out = [];
    for (let i = 0; i < n; i++) {
      const c = places[i], t = 20 + r.int(91), sky = SKIES[r.int(SKIES.length)];
      out.push(r() < 0.5 ? `The reading for ${c} was ${t} degrees, ${sky}. So it was ${t} degrees and ${sky} in ${c}.`
                         : `${c} reported ${t} degrees and ${sky} skies. In ${c} it was ${t} degrees, ${sky}.`);
    }
    return out;
  }
  // The cleaned lines plus one drill line for each, shuffled together (same seed every time).
  function mixDrill(lines, seed = 11) {
    const all = lines.concat(copyDrill(lines.length, seed)), r = T.rng(2);
    for (let i = all.length - 1; i > 0; i--) { const j = r.int(i + 1); [all[i], all[j]] = [all[j], all[i]]; }
    return all;
  }
  const prompt = (q, transcript = []) => "<|user|>" + q + "<|assistant|>" + transcript.map(([call, res]) => ` ${call}<|end|><|user|>result: ${res}<|assistant|>`).join("");
  // Turn one example into training rows: (prompt, completion) with the loss on the completion only (stage 8 and 12).
  function rows(ex) {
    if (ex.kind !== "tool") return [{ p: prompt(ex.q), c: ex.a, kind: ex.kind }];
    const call = `<tool>weather ${ex.c}</tool>`;
    return [{ p: prompt(ex.q), c: call, kind: "tool call" }, { p: prompt(ex.q, [[call, ex.result]]), c: ex.a, kind: "tool answer" }];
  }
  function encodeRow(bpe, row) {
    const p = bpe.encode(row.p), c = bpe.encode(" " + row.c + "<|end|>");
    return { ids: p.concat(c), mask: p.map(() => 0).concat(c.map(() => 1)), kind: row.kind };
  }

  // ---------------------------------------------------------------------------------------------- 4. train
  // One gradient function for both phases: the mean cross-entropy over the positions where m = 1. Pretraining counts
  // every position; fine-tuning counts only the assistant's words. Helper threads each take some rows and send back
  // (loss, count, gradient); weighting each by its count gives exactly the gradient of the whole batch.
  function gradOn(model, x, y, m, B, L) {
    const ce = maskedCE(model.forward(x, B, L), y, m, B * L, model.cfg.vocab_size);
    return { loss: ce.loss, n: ce.n, G: model.backward(ce.dlogits) };
  }
  function split(batch, k) {                                     // k shares of whole rows
    const { x, y, m, B, L } = batch, out = []; let off = 0;
    for (let i = 0; i < k; i++) { const n = Math.floor(B / k) + (i < B % k ? 1 : 0); if (!n) continue; out.push({ x: x.slice(off * L, (off + n) * L), y: y.slice(off * L, (off + n) * L), m: m.slice(off * L, (off + n) * L), B: n, L }); off += n; }
    return out;
  }
  async function gradBatch(model, batch, remotes = []) {
    const shares = split(batch, Math.min(remotes.length + 1, batch.B)), own = shares.pop();
    const jobs = shares.map((s, i) => remotes[i](s)), mine = gradOn(model, own.x, own.y, own.m, own.B, own.L), res = [mine].concat(await Promise.all(jobs));
    const n = res.reduce((a, r) => a + r.n, 0) || 1, G = mine.G, w0 = mine.n / n;
    for (const g of Object.values(G)) for (let i = 0; i < g.length; i++) g[i] *= w0;
    for (const r of res.slice(1)) { const w = r.n / n; for (const [k, g] of Object.entries(r.G)) { const t = G[k]; for (let i = 0; i < g.length; i++) t[i] += w * g[i]; } }
    return { loss: res.reduce((a, r) => a + r.loss * r.n, 0) / n, n, G };
  }
  // Pretraining data: random windows of the token stream; the last 5% is held out to measure overfitting.
  class Stream {
    constructor(ids, L, seed = 1) {
      const cut = Math.floor(ids.length * 0.95); this.train = Int32Array.from(ids.slice(0, cut)); this.val = Int32Array.from(ids.slice(cut)); this.L = L; this.r = T.rng(seed);
      if (this.val.length < L + 2) this.val = this.train;
      this.valBatch = this.batch(Math.min(16, Math.max(1, Math.floor((this.val.length - 1) / L))), T.rng(0), this.val);
    }
    batch(B, r = this.r, data = this.train) {
      const L = Math.min(this.L, data.length - 1), x = new Int32Array(B * L), y = new Int32Array(B * L), m = new Uint8Array(B * L).fill(1);
      for (let b = 0; b < B; b++) { const s = r.int(Math.max(1, data.length - L - 1)); for (let t = 0; t < L; t++) { x[b * L + t] = data[s + t]; y[b * L + t] = data[s + t + 1]; } }
      return { x, y, m, B, L };
    }
    valLoss(model) { const { x, y, m, B, L } = this.valBatch; return maskedCE(model.forward(x, B, L), y, m, B * L, model.cfg.vocab_size).loss; }
  }
  // clip -> learning rate -> AdamW, as trainer.js does for pretraining
  function update(model, opt, G, step, steps, peak) {
    const gnorm = T.clipGradients(G, 1), lr = T.cosineSchedule(step, steps, peak, Math.min(50, Math.floor(steps / 10)));
    opt.step(G, lr); return { gnorm, lr };
  }

  // Fine-tuning rows: each row sits at the start of its own window; positions after it are padding and, like the
  // prompt, carry no loss.
  class Tuner {
    constructor(o) {
      this.o = Object.assign({ batch: 16, steps: 600, lr: 1e-3, seed: 3 }, o);
      this.model = o.model; this.bpe = o.bpe; this.ctx = o.model.cfg.context_length; this.V = o.model.cfg.vocab_size;
      const all = o.examples.flatMap(ex => rows(ex).map(rw => Object.assign(encodeRow(o.bpe, rw), { ex })));
      this.data = all.filter(e => e.ids.length <= this.ctx + 1); this.skipped = all.length - this.data.length;
      this.opt = o.opt || new T.AdamW(this.model); this.r = T.rng(this.o.seed); this.step = 0; this.pad = o.bpe.special["<|end|>"];
    }
    // o.fresh: every time a weather row is drawn it gets a new reading and a new wording. A place then never has one
    // answer to memorise, so the only way to lower the loss is to copy from the result.
    draw() {
      const e = this.data[this.r.int(this.data.length)];
      if (!this.o.fresh || e.ex.kind !== "tool") return e;
      const t = 28 + this.r.int(81), sky = SKIES[this.r.int(SKIES.length)], c = e.ex.c;
      const ep = { kind: "tool", c, q: LIVE_TRAIN[this.r.int(LIVE_TRAIN.length)].replace("{c}", c), result: `${t} degrees, ${sky}`, a: ANSWER.replace("{t}", t).replace("{sky}", sky).replace("{c}", c) };
      const row = encodeRow(this.bpe, rows(ep).find(rw => rw.kind === e.kind));
      return row.ids.length <= this.ctx + 1 ? row : e;
    }
    batch() {
      const B = this.o.batch, pick = Array.from({ length: B }, () => this.draw());
      const L = Math.min(this.ctx, Math.max(...pick.map(e => e.ids.length - 1)));   // the window only needs to fit the longest row
      const x = new Int32Array(B * L).fill(this.pad), y = new Int32Array(B * L).fill(this.pad), m = new Uint8Array(B * L);
      pick.forEach((e, b) => { for (let t = 0; t < e.ids.length - 1; t++) { x[b * L + t] = e.ids[t]; y[b * L + t] = e.ids[t + 1]; m[b * L + t] = e.mask[t + 1]; } });
      return { x, y, m, B, L };
    }
    async trainStep(remotes) {
      const g = await gradBatch(this.model, this.batch(), remotes), u = update(this.model, this.opt, g.G, this.step, this.o.steps, this.o.lr);
      this.step++;
      return { step: this.step, loss: g.loss, lr: u.lr, gnorm: u.gnorm, counted: g.n };
    }
  }
  function maskedCE(logits, y, m, N, V) {                         // mean cross-entropy over the counted positions only
    let n = 0; for (let i = 0; i < N; i++) n += m[i];
    const d = new Float32Array(N * V); let loss = 0;
    for (let i = 0; i < N; i++) {
      if (!m[i]) continue;
      const o = i * V; let mx = -Infinity; for (let v = 0; v < V; v++) if (logits[o + v] > mx) mx = logits[o + v];
      let z = 0; for (let v = 0; v < V; v++) z += Math.exp(logits[o + v] - mx);
      loss += Math.log(z) + mx - logits[o + y[i]];
      for (let v = 0; v < V; v++) d[o + v] = Math.exp(logits[o + v] - mx) / z / n;
      d[o + y[i]] -= 1 / n;
    }
    return { loss: loss / Math.max(1, n), dlogits: d, n };
  }

  // ---------------------------------------------------------------------------------------------- 5. use: the agent loop
  const CALL = /^<tool>([a-z]+) ([^<>]{1,40})<\/tool>$/;
  function reply(model, bpe, p, maxNew = 40) {                   // greedy: the most likely token each time, until <|end|>
    const ids = bpe.encode(p), end = bpe.special["<|end|>"], out = model.generate(ids, maxNew, { temperature: 0, stop: end });
    return bpe.decode(out).trim();
  }
  // A harness check from stage 12 (tool_use.py, repair_argument): the place must be COPIED from the question. The
  // candidates are runs of capitalised words (not counting the first word); a place that is not one of them is
  // replaced by the closest candidate. The model still decides when to call the tool.
  function editDistance(a, b) {
    const d = Array.from({ length: a.length + 1 }, (_, i) => [i].concat(Array(b.length).fill(0)));
    for (let j = 1; j <= b.length; j++) d[0][j] = j;
    for (let i = 1; i <= a.length; i++) for (let j = 1; j <= b.length; j++) d[i][j] = Math.min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + (a[i - 1] === b[j - 1] ? 0 : 1));
    return d[a.length][b.length];
  }
  function repairArgument(question, arg) {
    const words = (question.match(/[A-Za-z]+|-?\d+/g) || []).slice(1), cands = []; let run = [];
    for (const w of words.concat([""])) { if (/^[A-Z]/.test(w)) { run.push(w); continue; } if (run.length) { cands.push(run.join(" ")); run = []; } if (/^-?\d+$/.test(w)) cands.push(w); }
    if (!cands.length || cands.includes(arg)) return arg;
    return cands.reduce((best, c) => editDistance(arg.toLowerCase(), c.toLowerCase()) / Math.max(arg.length, c.length) < editDistance(arg.toLowerCase(), best.toLowerCase()) / Math.max(arg.length, best.length) ? c : best);
  }
  async function runAgent(model, bpe, question, tool, maxCalls = 2, repair = false) {
    const transcript = [], steps = [];
    for (let k = 0; k <= maxCalls; k++) {
      const p = prompt(question, transcript); let text = reply(model, bpe, p);
      if (!text.startsWith("<")) { steps.push({ kind: "answer", prompt: p, text }); return { answer: text, steps, ok: true }; }
      const m = CALL.exec(text);
      if (!m) { steps.push({ kind: "malformed", prompt: p, text }); return { answer: "", steps, ok: false }; }
      const name = m[1]; let arg = m[2].trim(), from = null;
      if (repair && name === "weather") { const fixed = repairArgument(question, arg); if (fixed !== arg) { from = arg; arg = fixed; text = `<tool>${name} ${arg}</tool>`; } }
      let result;
      try { result = name === "weather" ? await tool(arg) : `error: no tool named ${name}`; } catch (e) { result = "error: " + e.message; }
      steps.push({ kind: "call", prompt: p, text, tool: name, arg, result, repairedFrom: from });
      transcript.push([text, result]);
    }
    return { answer: "", steps, ok: false };
  }
  const reading = w => `${w.temperature} degrees, ${w.sky}`;

  // ---------------------------------------------------------------------------------------------- 6. check
  const words = s => s.toLowerCase().replace(/[^a-z0-9 ]/g, " ").split(/\s+/).filter(Boolean);
  function f1(pred, gold) {                                      // word-overlap F1, as in SQuAD (Rajpurkar et al., 2016)
    const p = words(pred), g = words(gold); if (!p.length || !g.length) return +(p.length === g.length);
    const c = new Map(); for (const w of g) c.set(w, (c.get(w) || 0) + 1);
    let same = 0; for (const w of p) if (c.get(w) > 0) { same++; c.set(w, c.get(w) - 1); }
    if (!same) return 0; const pr = same / p.length, rc = same / g.length; return 2 * pr * rc / (pr + rc);
  }
  async function evaluate(model, bpe, examples, limit = 40) {
    const out = { answers: [], tools: [] };
    for (const ex of examples.filter(e => e.kind !== "tool").slice(0, limit)) {
      const got = reply(model, bpe, prompt(ex.q));
      out.answers.push({ q: ex.q, want: ex.a, got, exact: words(got).join(" ") === words(ex.a).join(" "), f1: f1(got, ex.a) });
    }
    for (const ex of examples.filter(e => e.kind === "tool")) {                       // every held-out weather question (14 or fewer)
      const [t, sky] = [ex.result.split(" ")[0], ex.result.split(", ")[1]], call = `<tool>weather ${ex.c}</tool>`;
      const first = reply(model, bpe, prompt(ex.q)), m = CALL.exec(first);
      // the copying skill on its own: give it the right call and the result, and see whether its answer uses them
      const answer = reply(model, bpe, prompt(ex.q, [[call, ex.result]]));
      out.tools.push({ q: ex.q, place: ex.c, held: ex.held, call: first, called: !!m, rightPlace: !!m && m[2].trim() === ex.c, repaired: !!m && repairArgument(ex.q, m[2].trim()) === ex.c, answer, copied: answer.includes(t) && answer.includes(sky) });
    }
    const mean = (a, k) => a.length ? a.reduce((s, x) => s + (+x[k]), 0) / a.length : null, nw = out.tools.filter(x => x.held === "place");
    out.summary = { exact: mean(out.answers, "exact"), f1: mean(out.answers, "f1"), called: mean(out.tools, "called"), rightPlace: mean(out.tools, "rightPlace"),
                    newPlace: mean(nw, "rightPlace"), repaired: mean(out.tools, "repaired"), copied: mean(out.tools, "copied"), n: [out.answers.length, out.tools.length] };
    return out;
  }

  // ---------------------------------------------------------------------------------------------- the model card
  function card(o) {
    return [`# ${o.name}`, "", `A ${o.params.toLocaleString("en")}-parameter agent built in the Transparent Transformer Agent Workshop on ${o.date}.`, "",
      "## Data", ...o.sources.map(s => `- ${s}`), "", "## Training",
      `- tokenizer: byte-pair encoding, ${o.vocab} pieces`, `- model: GPT-2 style, width ${o.d}, ${o.layers} blocks, ${o.heads} heads, window ${o.ctx} tokens`,
      `- pretraining: ${o.pretrainSteps} steps, final held-out loss ${o.valLoss}`, `- fine-tuning: ${o.tuneSteps} steps on ${o.rows} rows (loss on the assistant's words only)`, "",
      "## Test (held-out questions)", ...o.scores.map(s => `- ${s}`), "", "## Limits",
      "- It knows only what was in its data, and small models mix facts up. Check anything important.",
      "- The weather tool needs an internet connection; offline it returns practice readings, not real weather.", ""].join("\n");
  }

  return { SKIES, UNSEEN, LIVE_TRAIN, LIVE_HELD, CLEAN_STEPS, wikiURL, wikiPage, geoURL, nowURL, scrapeWiki, liveWeather, practiceWeather, skyWord,
           sentences, clean, cleanLine, invented, copyDrill, mixDrill, answerPairs, toolEpisodes, prompt, rows, encodeRow, repairArgument, gradOn, gradBatch, Stream, update, Tuner, maskedCE, reply, runAgent, reading, f1, evaluate, card,
           source: "(" + ForgeFactory.toString() + ")" };
});
