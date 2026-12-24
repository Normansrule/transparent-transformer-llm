/* Track E: multi-token prediction. Two lamp models from mtp.py (mtp_models.js): an ordinary one, and one whose second
   head guesses the token after next. The ordinary one writes one token per pass (reason.js's greedy loop); the other
   checks its last guess and makes a new one every pass (mtp.js's speculate), and writes exactly the same text. */
(function () {
  "use strict";
  const $ = s => document.querySelector(s), $$ = s => Array.from(document.querySelectorAll(s));
  const TB = window.TB, R = window.REASON, D = window.MTPDATA, X = JSON.parse($("#mt-data").textContent);
  const css = k => getComputedStyle(document.documentElement).getPropertyValue(k).trim();
  const N = Trainer.importJSON(D.models.next).model, M = window.MTP.load(D.models.mtp);
  const pct = v => Math.round(100 * v) + "%", ch = id => (R.VOCAB[id] === "." ? "■" : R.VOCAB[id]);

  // ------------------------------------------------------------ picture: the same text, fewer passes
  let presses = "1101101", G = null, S = null;
  function run() { G = R.think(N, presses, "working"); S = window.MTP.speculate(M, presses); }
  function pic(k) {
    if (!G) run();
    const P = S.passes, n = Math.max(G.length, P.length), u = Math.min(k, n);
    const plain = G.slice(0, u).map(s => `<span class="rs-tok">${s.ch === "." ? "■" : s.ch}</span>`).join("");
    let two = "";
    P.slice(0, u).forEach((p, i) => {
      const toks = p.wrote.map((id, j) => `<span class="rs-tok${p.kept && j === 0 ? " mt-kept" : ""}" title="${p.kept && j === 0 ? "the second head's guess, checked and kept" : "the main head's token"}">${ch(id)}</span>`).join("");
      const miss = p.kept === false ? `<span class="mt-miss" title="the second head guessed ${ch(p.rejected)}; the check threw it away">${ch(p.rejected)}</span>` : "";
      two += `<span class="mt-pass${i === u - 1 && u < n ? " now" : ""}">${miss}${toks}</span>`;
    });
    const draft = u >= 1 && u <= P.length && P[u - 1].draft !== null && u < P.length ? `<span class="mt-draft" title="the next guess, checked on the next pass">${ch(P[u - 1].draft)}?</span>` : "";
    $("#mt-lanes").innerHTML =
      `<div class="rs-lane"><span class="rs-who">ordinary model</span><span class="rs-text"><span class="rs-q">${R.prompt(presses, "working")}</span>${plain}</span><span class="rs-res">${Math.min(u, G.length)} of ${G.length} passes</span></div>` +
      `<div class="rs-lane"><span class="rs-who">with a second head</span><span class="rs-text"><span class="rs-q">${R.prompt(presses, "working")}</span>${two}${draft}</span><span class="rs-res">${Math.min(u, P.length)} of ${P.length} passes</span></div>`;
    const kept = P.filter(p => p.kept).length, checked = P.filter(p => p.kept !== null).length;
    $("#mt-cap").textContent = u < n ? `Pass ${u}. Each pass of the second model checks the last guess (pink if kept) and makes a new one (with a question mark).`
      : `Both wrote ${S.text}: the same text. The ordinary model took ${G.length} passes, one per token; the second-head model took ${P.length}, keeping ${kept} of its ${checked} guesses (${(G.length / P.length).toFixed(2)} tokens per pass).`;
  }
  PLAY.bind($("#mt-play"), { get n() { if (!G) run(); return Math.max(G.length, S.passes.length) + 1; }, ms: 520, step: k => pic(k), end: () => pic(1e9) });
  function setPresses(v) { presses = v; $("#mt-in").value = v; run(); pic(1e9); }
  $("#mt-pick").addEventListener("click", e => { const b = e.target.closest("button[data-v]"); if (b) { setPresses(b.dataset.v); $("#mt-note").textContent = ""; } });
  $("#mt-in").addEventListener("input", () => {
    const v = $("#mt-in").value.replace(/[^01]/g, "").slice(0, D.test_k[1]);
    if (v.length < 1) { $("#mt-note").textContent = "Type at least one press, 0 or 1."; return; }
    $("#mt-note").textContent = v.length > D.train_k[1] ? "Longer than any list in training." : ""; presses = v; run(); pic(1e9);
  });

  // ------------------------------------------------------------ recorded: right answers against training steps
  function chart() {
    const cv = $("#mt-acc"), r = devicePixelRatio || 1, W = cv.clientWidth || 720, Hh = 260, pl = 44, pr = 26, pt = 12, pb = 30;
    cv.width = W * r; cv.height = Hh * r; cv.style.height = Hh + "px";
    const g = cv.getContext("2d"); g.setTransform(r, 0, 0, r, 0, 0);
    const last = D.steps, Xs = s => pl + (s / last) * (W - pl - pr), Y = v => Hh - pb - ((v - 0.4) / 0.6) * (Hh - pt - pb);
    g.font = `11px ${css("--mono")}`; g.fillStyle = css("--ink-2"); g.strokeStyle = css("--line"); g.lineWidth = 1;
    [0.4, 0.6, 0.8, 1].forEach(v => { g.beginPath(); g.moveTo(pl, Y(v)); g.lineTo(W - pr, Y(v)); g.stroke(); g.textAlign = "right"; g.textBaseline = "middle"; g.fillText(pct(v), pl - 6, Y(v)); });
    g.textAlign = "center"; g.textBaseline = "top"; [0, 1000, 2000, 3000].filter(s => s <= last).forEach(s => g.fillText(s.toLocaleString("en"), Xs(s), Hh - pb + 7));
    X.curves.forEach(c => {
      g.strokeStyle = css(c.kind === "mtp" ? "--pos" : "--neg"); g.lineWidth = c.seed ? 1.4 : 2.4; g.setLineDash(c.kind === "mtp" ? [] : [6, 4]); g.beginPath();
      c.pts.forEach(([s, v], i) => (i ? g.lineTo(Xs(s), Y(Math.max(0.4, v))) : g.moveTo(Xs(s), Y(Math.max(0.4, v))))); g.stroke(); g.setLineDash([]);
    });
  }

  // ------------------------------------------------------------ try it: many lists, passes counted
  let run2 = 0;
  function sweep(k) {
    const me = ++run2, r = Trainer.rng(900 + +k), lists = Array.from({ length: 20 }, () => Array.from({ length: +k }, () => (r() < 0.5 ? "0" : "1")).join(""));
    let i = 0, tok = 0, pas = 0, same = 0, right = 0;
    const go = () => {
      if (me !== run2) return;
      const p = lists[i], s = window.MTP.speculate(M, p);
      tok += s.text.length; pas += s.passes.length; same += s.text === R.wrote(R.think(M, p, "working")); right += R.right(p, "working", s.text); i++;
      TB.bars($("#ty-bars"), [{ label: "passes, ordinary", v: tok, text: String(tok) }, { label: "passes, second head", v: pas, text: String(pas) }], { max: tok });
      $("#ty-note").textContent = i < lists.length ? `List ${i} of ${lists.length}…` : `${lists.length} random lists of ${k} presses, written in your browser just now: ${tok} tokens. One per pass would take ${tok} passes; the second head took ${pas} (${(tok / pas).toFixed(2)} tokens per pass). The text matched plain greedy writing on ${same} of ${lists.length} lists, and ${right} answers were right.`;
      if (i < lists.length) setTimeout(go, 0);
    };
    setTimeout(go, 0);
  }
  $("#ty-k").insertAdjacentHTML("beforeend", Array.from({ length: D.test_k[1] - D.test_k[0] + 1 }, (_, j) => String(D.test_k[0] + j)).map(k => `<button type="button" data-k="${k}" aria-pressed="${k === "8"}">${k}</button>`).join(""));
  $("#ty-k").addEventListener("click", e => { const b = e.target.closest("button[data-k]"); if (!b) return; $$("#ty-k button").forEach(x => x.setAttribute("aria-pressed", String(x === b))); sweep(b.dataset.k); });

  if (TB.onTheme) TB.onTheme(chart);
  addEventListener("resize", chart);
  pic(1e9); chart(); setTimeout(() => sweep("8"), 300);
})();
