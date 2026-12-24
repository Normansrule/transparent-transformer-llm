/* Track D, stage 2: tokenization. Replays the lesson model's 509 merges on the sentence (Engine.encodeUpTo) and
   on one word (Engine.mergeSteps), and shows the worked BPE step from steps.js. */
(function () {
  "use strict";
  const $ = s => document.querySelector(s), TB = window.TB, E = window.Engine, N = E.nMerges;
  TB.load();
  const plain = () => TB.tr.prompt;

  function picture() {
    const k = +$("#k").value, ids = E.encodeUpTo(plain(), k), bytes = new TextEncoder().encode(plain()).length;
    $("#k-v").textContent = k;
    const rule = k > 0 ? E.mergeRule(k - 1) : null, newest = k > 0 ? 255 + k : -1;
    $("#k-rule").innerHTML = rule ? `Merge ${k}: ${TB.show(rule[0])} + ${TB.show(rule[1])} → ${TB.show(rule[2])}, seen ${rule[3].toLocaleString("en")} times in the training text.` : "No merges yet: every byte is its own token.";
    $("#toks").innerHTML = ids.map(id => `<span class="tile${id === newest ? " new" : ""}"><b>${TB.show(E.piece(id))}</b><span>${id}</span></span>`).join("");
    $("#k-count").textContent = `${bytes} bytes → ${ids.length} tokens${ids.length < bytes ? `, ${(bytes / ids.length).toFixed(1)} bytes per token` : ""}.`;
  }
  // ------------------------------------------------------------ the merges that fire on this sentence, replayed
  // encodeUpTo(text, k) for every k: the token count can only fall, and it falls exactly at the merges this sentence uses.
  let F = null;
  function fired() {
    const text = plain(), counts = [];
    for (let k = 0; k <= N; k++) counts.push(E.encodeUpTo(text, k).length);
    const ks = []; for (let k = 1; k <= N; k++) if (counts[k] < counts[k - 1]) ks.push(k);
    F = { text, counts, ks };
  }
  function curve() {
    if (!F || F.text !== plain()) fired();
    const cv = $("#k-curve"), r = devicePixelRatio || 1, W = cv.clientWidth || 720, Hh = 120, k = +$("#k").value;
    cv.width = W * r; cv.height = Hh * r; cv.style.height = Hh + "px";
    const g = cv.getContext("2d"); g.setTransform(r, 0, 0, r, 0, 0); g.clearRect(0, 0, W, Hh);
    const css = v => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
    const L = 34, B = 18, top = 8, mx = F.counts[0], mn = F.counts[N], X = v => L + (W - L - 6) * v / N, Y = c => top + (Hh - top - B) * (mx - c) / Math.max(1, mx - mn);
    g.font = `10.5px ${css("--mono")}`; g.fillStyle = css("--ink-2"); g.strokeStyle = css("--line"); g.lineWidth = 1;
    [mx, mn].forEach(c => { g.beginPath(); g.moveTo(L, Y(c)); g.lineTo(W - 6, Y(c)); g.stroke(); g.fillText(String(c), 2, Y(c) + 4); });
    g.fillText("0", L, Hh - 4); g.textAlign = "right"; g.fillText(`${N} merges`, W - 6, Hh - 4); g.textAlign = "left";
    g.strokeStyle = css("--a-picture"); g.lineWidth = 2; g.beginPath();
    for (let v = 0; v <= N; v++) { const x = X(v), y = Y(F.counts[v]); v ? (g.lineTo(x, Y(F.counts[v - 1])), g.lineTo(x, y)) : g.moveTo(x, y); }
    g.stroke();
    g.fillStyle = css("--pos"); F.ks.forEach(v => { if (v <= k) { g.beginPath(); g.arc(X(v), Y(F.counts[v]), 3, 0, 7); g.fill(); } });
    g.strokeStyle = css("--ink"); g.lineWidth = 1.5; g.beginPath(); g.moveTo(X(k), top); g.lineTo(X(k), Hh - B); g.stroke();
    $("#k-fired").textContent = `${F.ks.length} of the ${N} merges change this sentence (pink dots): ${F.counts[0]} bytes down to ${F.counts[N]} tokens. The rest never apply to its words.`;
  }
  const setK = k => { $("#k").value = k; picture(); curve(); };
  PLAY.bind($("#k-play"), { get n() { if (!F || F.text !== plain()) fired(); return F.ks.length + 1; }, ms: 420,
    step: i => setK(i === 0 ? 0 : F.ks[i - 1]), end: () => setK(N) });
  $("#k").max = N; $("#k").value = N;
  $("#k").addEventListener("input", () => { picture(); curve(); });
  addEventListener("resize", curve);
  $("#k-jump").innerHTML = [0, 1, 10, 50, 200, N].map(v => `<button type="button" class="chip" data-k="${v}">${v === N ? "all " + N : v}</button>`).join("");
  $("#k-jump").addEventListener("click", e => { const b = e.target.closest("button"); if (b) setK(+b.dataset.k); });

  function hand() {
    const r = TB.hand($("#hand"), ["bpe"]);
    $("#hand-ok").innerHTML = `${TB.tick}<span>The token ids match the model's own tokenizer (largest gap ${r.worst.toExponential(1)}).</span>`;
  }

  // ------------------------------------------------------------ try: one word's merges
  const EX = [" Angeles", " weather", "What", " Reykjavik", " tokenization", " 🙂"];
  function word(w) {
    const states = E.mergeSteps(w), out = [];
    states.forEach((s, i) => {
      let note = "bytes";
      if (i > 0) {                                                    // which merge made this line: the new id
        const before = new Set(states[i - 1]), made = s.find(id => !before.has(id) && id >= 256);
        note = made !== undefined ? `merge ${made - 255}` : "merge";
      }
      out.push(`<li><span class="n">${note}</span><span class="tiles">${s.map(id => `<span class="tile"><b>${TB.show(E.piece(id))}</b></span>`).join("")}</span></li>`);
    });
    const last = states[states.length - 1];
    out.push(`<li class="end"><span class="n">result</span><span>${last.length} token${last.length === 1 ? "" : "s"}: ${last.join(", ")}</span></li>`);
    $("#w-out").innerHTML = out.join("");
  }
  $("#w-pick").innerHTML = EX.map(w => `<button type="button" class="chip" data-w="${w}" aria-pressed="${w === " Angeles"}">${TB.show(w)}</button>`).join("");
  $("#w-pick").addEventListener("click", e => {
    const b = e.target.closest("button"); if (!b) return;
    $("#w-pick").querySelectorAll("button").forEach(x => x.setAttribute("aria-pressed", String(x === b)));
    $("#w-in").value = b.dataset.w; word(b.dataset.w);
  });
  $("#w-in").addEventListener("input", e => { if (e.target.value) word(e.target.value); });

  TB.own(() => { F = null; picture(); hand(); curve(); });
  TB.onTheme(() => { hand(); curve(); });
  picture(); hand(); word(" Angeles"); curve();
})();
