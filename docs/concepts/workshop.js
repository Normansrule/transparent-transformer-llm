/* Agent Workshop page: eight benches, one background worker that owns the tokenizer and the model.
   forge.js does the work; this file wires the benches, draws the charts and runs "build the starter agent for me". */
(function () {
  "use strict";
  const $ = s => document.querySelector(s), $$ = s => [...document.querySelectorAll(s)];
  const esc = s => String(s).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  const T = window.Trainer, F = window.Forge, W = window.WORKSHOP_DATA, CORPUS = window.CORPUS || "";
  const BENCHES = [["choose", "Choose"], ["collect", "Collect"], ["clean", "Clean"], ["tokenize", "Tokenize"], ["pretrain", "Pretrain"], ["teach", "Teach"], ["test", "Test"], ["talk", "Talk"]];
  const SIZES = [{ key: "tiny", name: "Tiny", d: 32, ff: 128 }, { key: "small", name: "Small", d: 48, ff: 192 }, { key: "lesson", name: "Lesson size", d: 64, ff: 256 }];
  const CTX = 64, LAYERS = 2, HEADS = 4, THREADS = Math.max(1, Math.min(4, (navigator.hardwareConcurrency || 2) - 1));
  const S = { mode: "starter", docs: [], cleaned: null, tok: null, model: null, stage: "", tuned: false, pretrainSteps: 0, tuneSteps: 0, valLoss: null, history: [], busy: false, sources: [] };

  // ---------------------------------------------------------------------------------------------- rail and kiln strip
  $("#rail").innerHTML = BENCHES.map(([k, n], i) => `<li><a href="#b-${k}" style="--c: var(--g-${k})"><b>${i + 1}</b>${n}<i data-state="" id="dot-${k}"></i></a></li>`).join("");
  $("#strip").innerHTML = BENCHES.map(([k]) => `<span style="--c: var(--g-${k})" id="strip-${k}"></span>`).join("");
  function mark(k, state) { const d = $("#dot-" + k), s = $("#strip-" + k); if (d) d.dataset.state = state; if (s) s.dataset.state = state; }
  mark("choose", "done");
  const say = (id, text, bad) => { const el = $(id); el.textContent = text; el.classList.toggle("bad", !!bad); };
  const fmt = n => n.toLocaleString("en");
  const secs = s => s < 90 ? `${Math.round(s)} s` : `${(s / 60).toFixed(1)} min`;

  // ---------------------------------------------------------------------------------------------- the worker
  function workerMain() {
    const T = self.Trainer, F = self.Forge;
    let bpe = null, model = null, stop = false, helpers = [], remotes = [], waiting = null;
    const post = (type, o) => self.postMessage(Object.assign({ type }, o || {}));
    function helperMain() {
      let model = null;
      self.onmessage = e => {
        const m = e.data;
        if (m.cfg) model = new self.Trainer.Model(m.cfg);
        for (const k in m.params) model.p[k].set(m.params[k]);
        const r = self.Forge.gradOn(model, m.x, m.y, m.m, m.B, m.L);
        self.postMessage({ loss: r.loss, n: r.n, G: r.G }, Object.values(r.G).map(g => g.buffer));
      };
    }
    function makeHelpers(n) {
      helpers.forEach(h => h.terminate()); helpers = []; remotes = [];
      const src = "self.Trainer = " + T.source + ";\nself.Forge = " + F.source + "(self.Trainer);\n(" + helperMain.toString() + ")();";
      for (let i = 0; i < n; i++) {
        let h; try { h = new Worker(URL.createObjectURL(new Blob([src], { type: "text/javascript" }))); } catch (err) { break; }
        let first = true, resolve = null;
        h.onmessage = e => resolve(e.data);
        helpers.push(h);
        remotes.push(share => new Promise(res => { resolve = res; h.postMessage(Object.assign({ cfg: first ? model.cfg : null, params: model.p }, share)); first = false; }));
      }
      return helpers.length + 1;
    }
    async function loop(total, step, extra) {                  // run steps in ~150 ms slices, reporting after each slice
      stop = false; const t0 = performance.now(); let done = 0;
      while (!stop && done < total) {
        const s0 = performance.now(), out = { loss: [], val: [] };
        while (performance.now() - s0 < 150 && done < total && !stop) { const r = await step(done); out.loss.push(r.loss); done++; Object.assign(out, extra(done, r) || {}); }
        post("progress", Object.assign(out, { done, total, ms: (performance.now() - t0) / done }));
        await new Promise(r => setTimeout(r, 0));
      }
      return done;
    }
    self.onmessage = async e => {
      const m = e.data;
      try {
        if (m.cmd === "stop") { stop = true; return; }
        if (m.cmd === "reading") { if (waiting) { waiting(m.text); waiting = null; } return; }
        if (m.cmd === "tokenize") {
          const t0 = performance.now(), recent = [];
          bpe = T.BPE.train(m.text + "\n" + m.extra, m.vocab, (i, x) => { if (i < 18) recent.push([x.left, x.right, x.count]); });
          model = null;
          const ids = bpe.encode(m.text), sample = bpe.encode(m.sample).map(i => bpe.tokenStr(i));
          post("tokenized", { vocab: bpe.vocabSize, merges: recent, sample, tokens: ids.length, chars: m.text.length, ms: performance.now() - t0 });
        } else if (m.cmd === "base") {
          const r = T.importJSON(m.json); bpe = r.bpe; model = r.model;
          post("model", { params: model.nParams, cfg: model.cfg, vocab: bpe.vocabSize });
        } else if (m.cmd === "pretrain") {
          model = new T.Model(Object.assign({ seed: 1337 }, m.cfg, { vocab_size: bpe.vocabSize }));
          const opt = new T.AdamW(model), stream = new F.Stream(bpe.encode(m.text), m.cfg.context_length), threads = makeHelpers(Math.min(m.threads, m.batch) - 1);
          post("started", { params: model.nParams, threads, tokens: stream.train.length + stream.val.length });
          const sample = () => m.prompt + bpe.decode(model.generate(bpe.encode(m.prompt), 22, { temperature: 0.7, top_k: 20, seed: 3 }));
          const n = await loop(m.steps, async s => { const g = await F.gradBatch(model, stream.batch(m.batch), remotes); F.update(model, opt, g.G, s, m.steps, m.lr); return g; },
            (d) => { const o = {}; if (d % 25 === 0 || d === m.steps) o.val = [[d, stream.valLoss(model)]]; if (d % 100 === 0 || d === m.steps) o.sample = [d, sample()]; return o; });
          post("pretrained", { steps: n, val: stream.valLoss(model), sample: sample() });
        } else if (m.cmd === "tune") {
          const tuner = new F.Tuner({ model, bpe, examples: m.examples, steps: m.steps, batch: m.batch, lr: m.lr, fresh: m.fresh }), threads = makeHelpers(Math.min(m.threads, m.batch) - 1);
          post("started", { rows: tuner.data.length, skipped: tuner.skipped, threads });
          const n = await loop(m.steps, () => tuner.trainStep(remotes), () => null);
          post("tuned", { steps: n });
        } else if (m.cmd === "eval") {
          const t0 = performance.now(), r = await F.evaluate(model, bpe, m.examples, m.limit);
          post("evaluated", Object.assign(r, { label: m.label, ms: performance.now() - t0 }));
        } else if (m.cmd === "ask") {
          const tool = async place => {
            if (m.mode === "live") { const w = await F.liveWeather(place, fetch); return F.reading(w); }
            if (m.mode === "practice") return F.reading(F.practiceWeather(place));
            post("need-reading", { place }); return await new Promise(r => (waiting = r));
          };
          post("answer", Object.assign(await F.runAgent(model, bpe, m.question, tool, 2, m.repair), { question: m.question }));
        } else if (m.cmd === "export") {
          post("exported", { json: T.exportModel(model, bpe, { workshop: m.meta }) });
        }
      } catch (err) { post("error", { message: err.message, cmd: m.cmd }); }
    };
  }
  const worker = new Worker(URL.createObjectURL(new Blob(["self.Trainer = " + T.source + ";\nself.Forge = " + F.source + "(self.Trainer);\n(" + workerMain.toString() + ")();"], { type: "text/javascript" })));
  let onMsg = {};
  worker.onmessage = e => { const m = e.data, f = onMsg[m.type]; if (m.type === "error") { onError(m); return; } if (f) f(m); };
  function call(cmd, o, handlers) {                               // send a command; resolve on the handler that returns true
    return new Promise((res, rej) => {
      onMsg = Object.assign({}, handlers);
      const wrap = Object.fromEntries(Object.entries(handlers).map(([k, f]) => [k, m => { const r = f(m); if (r) res(m); }]));
      onMsg = wrap; errHandler = rej; worker.postMessage(Object.assign({ cmd }, o));
    });
  }
  let errHandler = null;
  function onError(m) { S.busy = false; lock(false); if (errHandler) errHandler(new Error(m.message)); }

  // ---------------------------------------------------------------------------------------------- 1 choose / 2 collect
  function setMode(mode) {
    S.mode = mode; S.docs = []; S.tok = null; S.model = null; S.tuned = false; S.history = [];
    $("#collect-starter").hidden = mode !== "starter"; $("#collect-scrape").hidden = mode !== "scrape"; $("#collect-own").hidden = mode !== "own";
    $("#base-row").hidden = mode !== "starter";
    $("#collect-sub").textContent = { starter: "The starter kit is ready: the course's own text and chat pairs.", scrape: "Your browser fetches pages through Wikipedia's API.", own: "Paste or open your own text." }[mode];
    if (mode === "starter") useStarter();
    ["collect", "clean", "tokenize", "pretrain", "teach", "test", "talk"].forEach(k => mark(k, ""));
    if (mode === "starter") mark("collect", "done");
    runClean(); showRows(); renderHistory();
  }
  $$('input[name="mode"]').forEach(r => r.addEventListener("change", () => setMode(r.value)));
  function useStarter() {
    S.docs = [{ source: "course", title: "data/pretrain.txt", text: CORPUS }];
    S.sources = ["`data/pretrain.txt` and `data/sft.jsonl`, written for the Transparent Transformer course (MIT licence)"];
    $("#starter-lines").innerHTML = CORPUS.split("\n").slice(0, 14).map(l => `<li>${esc(l)}</li>`).join("");
    $("#starter-pairs").innerHTML = W.chat.slice(0, 8).map(p => `<li><b style="color: var(--g-collect)">Q</b> ${esc(p.q)}<br><b style="color: var(--g-talk)">A</b> ${esc(p.a)}</li>`).join("");
    say("#collect-status", `Ready: ${fmt(CORPUS.length)} characters of text and ${W.chat.length} chat pairs.`);
  }
  let scraping = false;
  $("#scrape").addEventListener("click", async () => {
    const titles = $("#titles").value.split("\n").map(s => s.trim()).filter(Boolean).slice(0, 40);
    if (!titles.length) return say("#collect-status", "Name at least one page.", true);
    scraping = true; $("#scrape").disabled = true; $("#scrape-stop").disabled = false; mark("collect", "busy");
    const log = $("#scrape-log"); log.innerHTML = ""; S.docs = [];
    const fetchStop = (u) => { if (!scraping) throw new Error("stopped"); return fetch(u); };
    const docs = await F.scrapeWiki(titles, fetchStop, r => {
      log.insertAdjacentHTML("beforeend", `<tr><td class="url">${esc(r.url)}</td><td class="${r.ok ? "ok" : "badv"}">${r.ok ? r.status : esc(r.note || r.status || "failed")}</td><td class="n">${r.bytes ? fmt(r.bytes) : ""}</td><td class="n">${r.ms ? r.ms + " ms" : ""}</td><td>${r.ok ? `${esc(r.title)}: ${fmt(r.chars)} characters` : ""}</td></tr>`);
      say("#collect-status", `Fetched ${log.children.length} of ${titles.length}…`);
    });
    scraping = false; $("#scrape").disabled = false; $("#scrape-stop").disabled = true;
    S.docs = docs; S.sources = docs.map(d => `${d.title}, ${d.url} (Wikipedia, ${d.licence}, fetched ${d.fetched.slice(0, 10)})`);
    if (!docs.length) { mark("collect", ""); return say("#collect-status", "Nothing arrived. Are you online? Some networks block Wikipedia; try the starter or your own text.", true); }
    mark("collect", "done"); say("#collect-status", `Collected ${docs.length} pages, ${fmt(docs.reduce((a, d) => a + d.text.length, 0))} characters.`);
    runClean(); showRows();
  });
  $("#scrape-stop").addEventListener("click", () => { scraping = false; });
  const ownChanged = () => {
    const t = $("#own").value; S.docs = t.trim() ? [{ source: "you", title: "your text", text: t }] : []; S.sources = ["Text supplied by the person who built it"];
    $("#own-count").textContent = t ? `${fmt(t.length)} characters, about ${fmt(t.split(/\s+/).filter(Boolean).length)} words` : "";
    mark("collect", t.length > 2000 ? "done" : ""); runClean();
  };
  let ownT = 0; $("#own").addEventListener("input", () => { clearTimeout(ownT); ownT = setTimeout(ownChanged, 400); });
  $("#own-file").addEventListener("change", async e => { const f = e.target.files[0]; if (f) { $("#own").value = await f.text(); ownChanged(); } });

  // ---------------------------------------------------------------------------------------------- 3 clean
  const off = new Set();
  function runClean() {
    if (!S.docs.length) { $("#clean-steps").innerHTML = ""; S.cleaned = null; say("#clean-status", "Collect some data first."); return; }
    const c = S.cleaned = F.clean(S.docs, { off });
    const first = typeof c.steps[0].before === "string" ? null : c.steps[0];
    $("#clean-steps").innerHTML = c.steps.map(st => {
      const b = typeof st.before === "number" ? st.before : null, a = typeof st.after === "number" ? st.after : parseInt(st.after, 10);
      const ex = st.examples.filter(x => x.before !== undefined).map(x => `<p class="ex"><del>${esc(x.before.slice(0, 160))}</del><br>${x.after ? `<ins>${esc(x.after.slice(0, 160))}</ins>` : "<ins>(removed)</ins>"}</p>`).join("");
      const meter = b ? `${fmt(b)} → ${fmt(a)} lines<div class="track"><div class="fill" style="transform: scaleX(${b ? a / b : 1})"></div></div>` : `${esc(st.before)} → ${esc(st.after)}`;
      return `<div class="cstep"><input type="checkbox" data-step="${st.id}" ${st.skipped ? "" : "checked"} ${st.id === "split" ? "disabled" : ""} aria-label="${esc(st.name)}">
        <div><strong>${esc(st.name)}</strong><p>${esc(st.why)}</p>${ex ? `<details><summary>What it changed</summary>${ex}</details>` : ""}</div><div class="meter">${meter}</div></div>`;
    }).join("");
    $$("[data-step]").forEach(x => x.addEventListener("change", () => { x.checked ? off.delete(x.dataset.step) : off.add(x.dataset.step); runClean(); S.tok = null; mark("tokenize", ""); }));
    say("#clean-status", `${fmt(c.lines.length)} clean lines, ${fmt(c.text.length)} characters, ready for the tokenizer.`);
    mark("clean", c.lines.length ? "done" : "");
  }

  // ---------------------------------------------------------------------------------------------- 6 teach: the examples (made early: the tokenizer reads them too)
  function userPairs() {
    const out = [], L = $("#pairs").value.split("\n"); let q = null;
    for (const l of L) { const m = /^\s*([QA]):\s*(.+)$/.exec(l); if (!m) continue; if (m[1] === "Q") q = m[2].trim(); else if (q) { out.push({ kind: "chat", q, a: m[2].trim(), own: true }); q = null; } }
    return out;
  }
  function examples() {
    const chat = !$("#use-chat").checked ? [] : S.mode === "starter" ? W.chat.map(p => ({ kind: "chat", q: p.q, a: p.a, held: !!p.held }))
      : S.mode === "scrape" ? F.answerPairs(S.docs, F.cleanLine) : [];
    const places = (S.mode === "scrape" ? S.docs.map(d => d.title).filter(t => t.length <= 16) : W.cities).concat(F.invented(T.rng(5), +$("#invent").value));
    const tool = $("#use-tool").checked ? F.toolEpisodes(places, 0) : [];
    const all = chat.concat(userPairs(), tool);
    return { train: all.filter(e => !e.held), held: all.filter(e => e.held) };
  }
  function showRows() {
    const ex = examples(), rows = ex.train.flatMap(F.rows);
    $("#rows-n").textContent = fmt(rows.length);
    const pick = [rows.find(r => r.kind === "chat" || r.kind === "fact"), rows.find(r => r.kind === "tool call"), rows.find(r => r.kind === "tool answer")].filter(Boolean);
    $("#rows").innerHTML = pick.map(r => `<li><small>${esc(r.kind === "fact" ? "answer" : r.kind === "chat" ? "answer" : r.kind)}</small><span class="p">${esc(r.p)}</span> <span class="c">${esc(r.c)}&lt;|end|&gt;</span></li>`).join("") || "<li>No training rows: tick at least one kind above, or add pairs.</li>";
    $("#held").innerHTML = ex.held.slice(0, 16).map(e => `<li>${esc(e.q)}${e.held === "place" ? " <em>(new place)</em>" : e.held === "wording" ? " <em>(new wording)</em>" : ""}</li>`).join("") + (ex.held.length > 16 ? `<li>… and ${ex.held.length - 16} more</li>` : "");
    return ex;
  }
  ["#use-chat", "#use-tool"].forEach(id => $(id).addEventListener("change", showRows));
  $("#invent").addEventListener("input", () => { $("#invent-o").textContent = $("#invent").value; showRows(); });
  $("#pairs").addEventListener("input", () => { clearTimeout(ownT); ownT = setTimeout(showRows, 300); });

  // the pretraining text: the cleaned lines, plus the copy drill when it is ticked
  const pretrainText = () => $("#drill").checked ? F.mixDrill(S.cleaned.lines).join("\n") : S.cleaned.text;
  $("#drill").addEventListener("change", () => { if (S.tok && S.tok.kind === "yours") { S.tok = null; mark("tokenize", ""); say("#tok-status", "The text changed: train the tokenizer again."); } });

  // ---------------------------------------------------------------------------------------------- 4 tokenize
  $("#vocab").addEventListener("input", () => ($("#vocab-o").textContent = $("#vocab").value));
  const CHIP = ["var(--g-choose)", "var(--g-collect)", "var(--g-clean)", "var(--g-tokenize)", "var(--g-teach)", "var(--g-test)", "var(--g-talk)"];
  async function tokenize() {
    if (!S.cleaned || !S.cleaned.lines.length) return say("#tok-status", "Clean some data first.", true);
    lock(true); mark("tokenize", "busy"); say("#tok-status", "Learning merges…");
    const ex = examples(), extra = ex.train.flatMap(F.rows).map(r => r.p + " " + r.c + "<|end|>").join("\n");
    const sample = S.mode === "starter" ? "What is the weather in Reykjavik right now?" : S.cleaned.lines[0].slice(0, 90);
    const m = await call("tokenize", { text: pretrainText(), extra, vocab: +$("#vocab").value, sample }, { tokenized: () => true });
    S.tok = { vocab: m.vocab, kind: "yours" }; S.model = null; S.tuned = false;
    $("#merges").innerHTML = m.merges.map(([a, b, c]) => `<span title="seen ${fmt(c)} times">${esc(JSON.stringify(a + b))}</span>`).join("");
    $("#tok-sample").innerHTML = m.sample.map((t, i) => `<span style="background: ${CHIP[i % CHIP.length]}">${esc(t.replace(/ /g, "␣"))}</span>`).join("");
    $("#tok-stats").textContent = `${m.sample.length} tokens. The cleaned text becomes ${fmt(m.tokens)} tokens: ${(m.chars / m.tokens).toFixed(2)} characters per token, learned in ${Math.round(m.ms)} ms.`;
    say("#tok-status", `A ${fmt(m.vocab)}-piece vocabulary: 256 bytes, ${m.vocab - 259} merges and 3 special markers.`);
    mark("tokenize", "done"); lock(false); sizeNote();
  }
  $("#tokenize").addEventListener("click", () => tokenize().catch(err => say("#tok-status", err.message, true)));

  // ---------------------------------------------------------------------------------------------- 5 pretrain
  let size = "lesson";
  $("#sizes").innerHTML = SIZES.map(z => `<label><input type="radio" name="size" value="${z.key}" ${z.key === size ? "checked" : ""}>${z.name}</label>`).join("");
  $$('input[name="size"]').forEach(r => r.addEventListener("change", () => { size = r.value; sizeNote(); }));
  function cfgFor(z) { return { context_length: CTX, d_model: z.d, n_layers: LAYERS, n_heads: HEADS, d_ff: z.ff }; }
  function sizeNote() {
    const z = SIZES.find(s => s.key === size), V = S.tok ? S.tok.vocab : +$("#vocab").value, n = T.paramCount(Object.assign(cfgFor(z), { vocab_size: V }));
    $("#size-note").textContent = `${z.name}: width ${z.d}, ${LAYERS} blocks, ${HEADS} attention heads, a ${CTX}-token window: ${fmt(n)} parameters. ${THREADS > 1 ? `Trains on ${THREADS} threads.` : ""}`;
  }
  sizeNote();
  $("#pre-steps").addEventListener("input", () => ($("#pre-steps-o").textContent = $("#pre-steps").value));
  $("#tune-steps").addEventListener("input", () => ($("#tune-steps-o").textContent = $("#tune-steps").value));

  function chart(canvas, series, yLabel) {                        // series: [{c, pts: [[x, y]], dots}]
    const dpr = devicePixelRatio || 1, w = canvas.clientWidth, h = canvas.clientHeight; canvas.width = w * dpr; canvas.height = h * dpr;
    const g = canvas.getContext("2d"); g.scale(dpr, dpr); g.clearRect(0, 0, w, h);
    const all = series.flatMap(s => s.pts);
    if (!all.length) { g.fillStyle = getComputedStyle(document.documentElement).getPropertyValue("--ink-2"); g.font = "13px " + getComputedStyle(document.documentElement).getPropertyValue("--sans"); g.fillText("The curve appears here while it trains.", 16, h / 2); return; }
    const css = getComputedStyle(document.documentElement), col = v => v.startsWith("--") ? css.getPropertyValue(v).trim() : v;
    const X = Math.max(...all.map(p => p[0]), 1), Y = Math.max(...all.map(p => p[1])) * 1.05, Y0 = 0, L = 40, R = 10, Tp = 10, B = 22;
    const px = x => L + (w - L - R) * x / X, py = y => Tp + (h - Tp - B) * (1 - (y - Y0) / (Y - Y0));
    g.strokeStyle = col("--line"); g.fillStyle = col("--ink-2"); g.font = "11px " + col("--mono"); g.lineWidth = 1;
    for (let k = 0; k <= 4; k++) { const y = Y0 + (Y - Y0) * k / 4; g.beginPath(); g.moveTo(L, py(y)); g.lineTo(w - R, py(y)); g.stroke(); g.fillText(y.toFixed(1), 4, py(y) + 4); }
    g.fillText("step " + fmt(Math.round(X)), w - R - 70, h - 6);
    for (const s of series) {
      g.strokeStyle = col(s.c); g.fillStyle = col(s.c); g.lineWidth = 2;
      if (s.dots) for (const [x, y] of s.pts) { g.beginPath(); g.arc(px(x), py(y), 3, 0, 7); g.fill(); }
      else { g.beginPath(); s.pts.forEach(([x, y], i) => (i ? g.lineTo(px(x), py(y)) : g.moveTo(px(x), py(y)))); g.stroke(); }
    }
  }
  const smooth = (arr, k = 0.9) => { let a = null; return arr.map(([x, y]) => [x, (a = a === null ? y : k * a + (1 - k) * y)]); };

  async function pretrain(steps) {
    if (!S.tok || S.tok.kind !== "yours") await tokenize();
    lock(true, "#pre-stop"); mark("pretrain", "busy"); S.tuned = false;
    const z = SIZES.find(s => s.key === size), loss = [], val = [];
    const prompt = S.mode === "starter" ? "The climate of" : S.mode === "scrape" && S.docs[0] ? S.docs[0].title + " is" : S.cleaned.lines[0].split(" ").slice(0, 3).join(" ");
    document.querySelector("#b-pretrain h3 q").textContent = prompt;
    $("#pre-samples").innerHTML = "";
    const m = await call("pretrain", { text: pretrainText(), cfg: cfgFor(z), steps, batch: 8, lr: 3e-3, threads: THREADS, prompt }, {
      started: m => { S.params = m.params; say("#pre-status", `${fmt(m.params)} parameters, ${fmt(m.tokens)} tokens of text, ${m.threads} thread${m.threads > 1 ? "s" : ""}. Starting…`); },
      progress: m => {
        const s0 = m.done - m.loss.length; m.loss.forEach((l, i) => loss.push([s0 + i + 1, l])); if (m.val && m.val.length) val.push(...m.val);
        if (m.sample) $("#pre-samples").insertAdjacentHTML("afterbegin", `<li style="--c: var(--g-pretrain)"><b>step ${m.sample[0]}</b>${esc(m.sample[1])}</li>`);
        chart($("#pre-chart"), [{ c: "--g-pretrain", pts: smooth(loss) }, { c: "--ink", pts: val, dots: true }]);
        say("#pre-status", `Step ${fmt(m.done)} of ${fmt(m.total)} · loss ${loss[loss.length - 1][1].toFixed(3)} · ${Math.round(m.ms)} ms a step · about ${secs((m.total - m.done) * m.ms / 1000)} left`);
      },
      pretrained: () => true,
    });
    S.model = { kind: "scratch", params: S.params, cfg: Object.assign(cfgFor(z), { vocab_size: S.tok.vocab }) }; S.pretrainSteps = m.steps; S.valLoss = m.val.toFixed(3); S.stage = `after pretraining (${fmt(m.steps)} steps)`;
    say("#pre-status", `Done: ${fmt(m.steps)} steps, held-out loss ${m.val.toFixed(3)}. A loss of ${m.val.toFixed(2)} means it gives the right next token, on average, a probability of about ${(Math.exp(-m.val) * 100).toFixed(0)}%.`);
    mark("pretrain", "done"); lock(false);
  }
  $("#pretrain").addEventListener("click", () => pretrain(+$("#pre-steps").value).catch(err => say("#pre-status", err.message, true)));
  $("#pre-stop").addEventListener("click", () => worker.postMessage({ cmd: "stop" }));
  async function loadBase() {
    lock(true); say("#pre-status", "Loading the course's base model (3 MB)…");
    try {
      if (!window.MODEL) await new Promise((res, rej) => { const s = document.createElement("script"); s.src = "../model.js"; s.onload = res; s.onerror = () => rej(new Error("could not load ../model.js")); document.head.appendChild(s); });
      const M = window.MODEL, m = await call("base", { json: { config: M.config, merges: M.merges, params: M.models.base } }, { model: () => true });
      S.tok = { vocab: m.vocab, kind: "course" }; S.model = { kind: "base", params: m.params, cfg: m.cfg }; S.params = m.params; S.pretrainSteps = "the course's"; S.valLoss = "see stage 6"; S.stage = "course base model"; S.tuned = false;
      $("#merges").innerHTML = "<span>the course's 768-piece tokenizer is now in use</span>"; $("#tok-sample").innerHTML = ""; $("#tok-stats").textContent = "";
      say("#tok-status", "Replaced by the course's tokenizer (768 pieces), which the base model was trained with.");
      say("#pre-status", `Loaded: ${fmt(m.params)} parameters, pretrained in Python (stage 6 of the course). Go on to Teach.`);
      mark("tokenize", "done"); mark("pretrain", "done");
      $("#tune-steps").value = 800; $("#tune-steps-o").textContent = "800";
    } catch (err) { say("#pre-status", err.message, true); lock(false); throw err; }
    lock(false);
  }
  $("#base").addEventListener("click", () => loadBase().catch(() => {}));

  // ---------------------------------------------------------------------------------------------- 6 teach
  async function tune(steps) {
    if (!S.model) return say("#tune-status", "Pretrain first (bench 5), or load the course's base model.", true);
    const ex = showRows(); if (!ex.train.length) return say("#tune-status", "No training rows.", true);
    lock(true, "#tune-stop"); mark("teach", "busy"); const loss = [];
    const lr = S.model.kind === "base" ? 1e-3 : 2e-3;                // a pretrained-longer model needs gentler steps
    const m = await call("tune", { examples: ex.train, steps, batch: 8, lr, threads: THREADS, fresh: $("#fresh").checked }, {
      started: m => say("#tune-status", `${fmt(m.rows)} rows fit the ${CTX}-token window${m.skipped ? ` (${m.skipped} longer ones skipped)` : ""}. Starting…`),
      progress: m => {
        const s0 = m.done - m.loss.length; m.loss.forEach((l, i) => loss.push([s0 + i + 1, l]));
        chart($("#tune-chart"), [{ c: "--g-teach", pts: smooth(loss) }]);
        say("#tune-status", `Step ${fmt(m.done)} of ${fmt(m.total)} · loss ${loss[loss.length - 1][1].toFixed(3)} · ${Math.round(m.ms)} ms a step · about ${secs((m.total - m.done) * m.ms / 1000)} left`);
      },
      tuned: () => true,
    });
    S.tuned = true; S.tuneSteps = m.steps; S.tuneRows = ex.train.flatMap(F.rows).length; S.stage = `after fine-tuning (${fmt(m.steps)} steps)`;
    say("#tune-status", `Done: ${fmt(m.steps)} steps. Now run the test.`); mark("teach", "done"); lock(false);
  }
  $("#tune").addEventListener("click", () => tune(+$("#tune-steps").value).catch(err => say("#tune-status", err.message, true)));
  $("#tune-stop").addEventListener("click", () => worker.postMessage({ cmd: "stop" }));

  // ---------------------------------------------------------------------------------------------- 7 test
  const pct = v => v === null || v === undefined ? "–" : `${Math.round(v * 100)}%`;
  function renderHistory() {
    $("#history").innerHTML = S.history.length ? S.history.map(h => `<tr><td>${esc(h.label)}</td><td class="n">${pct(h.f1)}</td><td class="n">${pct(h.exact)}</td><td class="n">${pct(h.called)}</td><td class="n">${pct(h.rightPlace)} <small>(new places ${pct(h.newPlace)}; checked ${pct(h.repaired)})</small></td><td class="n">${pct(h.copied)}</td></tr>`).join("") : `<tr><td colspan="6">No test run yet.</td></tr>`;
  }
  async function test(limit = 40) {
    if (!S.model) return say("#test-status", "Train or load a model first.", true);
    lock(true); mark("test", "busy"); say("#test-status", "Asking every held-out question…");
    const ex = examples(), m = await call("eval", { examples: ex.held, limit, label: S.stage }, { evaluated: () => true }), s = m.summary;
    S.history.push(Object.assign({ label: S.stage }, s)); S.lastScores = s; renderHistory();
    const tiles = [["Answers: word overlap", s.f1, `${s.n[0]} questions`], ["Answers: exactly right", s.exact, "word for word"], ["Writes a tool call", s.called, `${s.n[1]} weather questions`],
      ["Right place in the call", s.rightPlace, `new places ${pct(s.newPlace)}; with the harness check ${pct(s.repaired)}`], ["Copies the reading", s.copied, "given the right call and result"]];
    $("#score").innerHTML = tiles.filter(t => t[1] !== null).map(([k, v, sub]) => `<div><dt>${k}</dt><dd>${pct(v)} <small>${esc(sub)}</small></dd></div>`).join("");
    $("#cases").innerHTML = m.answers.slice(0, 14).map(a => `<tr><td>${esc(a.q)}</td><td class="${a.f1 > 0.8 ? "ok" : a.f1 < 0.4 ? "badv" : ""}">${esc(a.got)}</td><td>${esc(a.want)}</td></tr>`).join("")
      + m.tools.map(t => `<tr><td>${esc(t.q)}</td><td class="${t.rightPlace ? "ok" : "badv"}">${esc(t.call)}<br>${esc(t.answer)}</td><td>&lt;tool&gt;weather ${esc(t.place)}&lt;/tool&gt;</td></tr>`).join("");
    say("#test-status", `Tested in ${secs(m.ms / 1000)}. ${S.tuned ? "" : "Before fine-tuning it has never seen the chat format, so expect low scores: that is the point of bench 6."}`);
    mark("test", "done"); lock(false);
  }
  $("#test").addEventListener("click", () => test().catch(err => say("#test-status", err.message, true)));

  // the measured recipes (tools/workshop_recipe.js -> artifacts/workshop -> workshop_data.js)
  { const E = Object.fromEntries((W.experiments || []).map(e => [e.name, e])), a = E.lesson_fresh_drill, b = E.base_fresh;
    if (a && b) $("#expect").textContent = `What to expect, measured with this page's code on one processor core of the course's build machine (on this computer the page splits each batch over ${THREADS} thread${THREADS > 1 ? "s" : ""}, and most laptops are faster): from scratch, ${a.minutes} minutes, answers ${pct(a.f1)} word overlap on new questions, a tool call ${pct(a.called)} of the time, the reading copied ${pct(a.copied)}; on the course's base, ${b.minutes} minutes, ${pct(b.f1)}, ${pct(b.called)} and ${pct(b.copied)}.`; }
  $("#ladder").innerHTML = (W.experiments || []).map(e => `<tr><td>${esc(e.label)}</td><td class="n">${fmt(e.params)}</td><td class="n">${e.minutes}</td><td class="n">${pct(e.f1)}</td><td class="n">${pct(e.exact)}</td><td class="n">${pct(e.called)}</td><td class="n">${pct(e.rightPlace)}</td><td class="n"><b>${pct(e.copied)}</b></td></tr>`).join("");

  // ---------------------------------------------------------------------------------------------- 8 talk
  let pendingReading = null;
  $("#ask").addEventListener("submit", async e => {
    e.preventDefault();
    const q = $("#q").value.trim(); if (!q) return;
    if (!S.model) return say("#talk-status", "Train or load a model first.", true);
    if (pendingReading) { worker.postMessage({ cmd: "reading", text: q }); $("#chat").insertAdjacentHTML("beforeend", `<div class="msg you">${esc(q)}</div>`); pendingReading = null; $("#q").value = ""; $("#q").placeholder = "Ask another question"; return; }
    $("#chat").insertAdjacentHTML("beforeend", `<div class="msg you">${esc(q)}</div>`); $("#q").value = "";
    const mode = $('input[name="toolmode"]:checked').value; say("#talk-status", "Thinking…");
    try {
      const m = await call("ask", { question: q, mode, repair: $("#repair").checked }, {
        "need-reading": m => { pendingReading = m.place; $("#chat").insertAdjacentHTML("beforeend", `<div class="msg bot">It called <code>weather ${esc(m.place)}</code>. You are the weather station: type a reading like <code>64 degrees, sunny</code>.</div>`); $("#q").placeholder = "64 degrees, sunny"; $("#q").focus(); },
        answer: () => true,
      });
      const trail = m.steps.map(s => s.kind === "call" ? `${s.repairedFrom ? `<li><b>harness</b> it wrote "${esc(s.repairedFrom)}"; the check made it "${esc(s.arg)}"</li>` : ""}<li><b>call</b> ${esc(s.text)}</li><li><b>result</b> ${esc(s.result)}</li>` : s.kind === "malformed" ? `<li><b>broken call</b> ${esc(s.text)}</li>` : "").join("");
      $("#chat").insertAdjacentHTML("beforeend", `<div class="msg bot" style="--c: var(--g-talk)">${esc(m.answer || "(no answer: it wrote a broken tool call)")}${trail ? `<ul class="trail">${trail}</ul>` : ""}</div>`);
      $("#chat").scrollTop = 1e9; say("#talk-status", ""); mark("talk", "done");
    } catch (err) { say("#talk-status", err.message, true); }
  });
  function download(name, text, type) { const a = document.createElement("a"); a.href = URL.createObjectURL(new Blob([text], { type })); a.download = name; a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 2000); }
  const meta = () => ({ built: new Date().toISOString(), mode: S.mode, sources: S.sources, pretrainSteps: S.pretrainSteps, tuneSteps: S.tuneSteps, scores: S.lastScores || null });
  $("#save-model").addEventListener("click", async () => {
    if (!S.model) return say("#talk-status", "Nothing to save yet.", true);
    const m = await call("export", { meta: meta() }, { exported: () => true }); download("workshop-agent.json", JSON.stringify(m.json), "application/json");
  });
  $("#save-card").addEventListener("click", () => {
    if (!S.model) return say("#talk-status", "Nothing to describe yet.", true);
    const c = S.model.cfg, s = S.lastScores;
    download("MODEL_CARD.md", F.card({ name: "Workshop agent", params: S.params, date: new Date().toISOString().slice(0, 10), sources: S.sources, vocab: c.vocab_size, d: c.d_model, layers: c.n_layers, heads: c.n_heads, ctx: c.context_length,
      pretrainSteps: S.pretrainSteps, valLoss: S.valLoss, tuneSteps: S.tuneSteps, rows: S.tuneRows || 0,
      scores: s ? [`answers, word overlap: ${pct(s.f1)}; exactly right: ${pct(s.exact)}`, `writes a tool call: ${pct(s.called)}; right place: ${pct(s.rightPlace)} (new places ${pct(s.newPlace)})`, `copies the reading: ${pct(s.copied)}`] : ["not tested yet"] }), "text/markdown");
  });

  // ---------------------------------------------------------------------------------------------- locking and the one-button build
  function lock(on, stopId) {
    S.busy = on; ["#tokenize", "#pretrain", "#base", "#tune", "#test", "#auto", "#auto-base", "#scrape"].forEach(id => ($(id).disabled = on));
    ["#pre-stop", "#tune-stop"].forEach(id => ($(id).disabled = !(on && id === stopId)));
  }
  const glide = id => $(id).scrollIntoView({ behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth", block: "start" });
  async function auto(fromBase) {
    const st = t => say("#auto-status", t);
    try {
      $('input[name="mode"][value="starter"]').checked = true; setMode("starter");
      if (fromBase) {
        st("Loading the course's base model…"); glide("#b-pretrain"); await loadBase();
        st("Testing the base model…"); await test(16);
        st("Fine-tuning…"); glide("#b-teach"); await tune(800);
      } else {
        $("#vocab").value = 640; $("#vocab-o").textContent = "640"; size = "lesson"; $('input[name="size"][value="lesson"]').checked = true; $("#drill").checked = true; $("#fresh").checked = true; sizeNote();
        st("Cleaning and teaching the tokenizer…"); glide("#b-tokenize"); await tokenize();
        st("Pretraining…"); glide("#b-pretrain"); await pretrain(400);
        st("Testing the pretrained model…"); await test(16);
        st("Fine-tuning…"); glide("#b-teach"); await tune(1600);
      }
      st("Testing again…"); glide("#b-test"); await test();
      st("Done. Talk to it on bench 8."); glide("#b-talk"); $("#q").focus({ preventScroll: true });
    } catch (err) { st("Stopped: " + err.message); lock(false); }
  }
  $("#auto").addEventListener("click", () => auto(false));
  $("#auto-base").addEventListener("click", () => auto(true));

  setMode("starter");
  chart($("#pre-chart"), []); chart($("#tune-chart"), []);
  window.__workshop = { S, examples, call, tokenize, pretrain, tune, test };
})();
