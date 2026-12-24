/* Track D, stage 1: input text. Characters and their UTF-8 bytes, the chat template, the worked steps and a
   bit-level try-it. All bytes come from the browser's own TextEncoder; the token ids from engine.js. */
(function () {
  "use strict";
  const $ = s => document.querySelector(s), TB = window.TB, E = window.Engine, enc = new TextEncoder();
  const chars = s => Array.from(s);                                   // by code point, so an emoji is one character
  TB.load();

  // what the model receives: the markers as single special tokens, everything else as its bytes. Each part
  // remembers the character it came from (by counting bytes), so Play can ring it.
  let P = [];
  function parts() {
    const text = TB.tr.prompt, owner = [];
    chars(text).forEach((c, i) => enc.encode(c).forEach(() => owner.push(i)));
    let at = 0;
    P = [];
    for (const id of TB.tr.ids) {
      const p = E.piece(id);
      if (/^<\|.*\|>$/.test(p)) P.push({ html: `<span class="tile sp"><b>${TB.esc(p)}</b><span>special, id ${id}</span></span>`, ch: null, p });
      else for (const b of enc.encode(p)) P.push({ html: `<span class="tile"><b>${TB.show(String.fromCharCode(b < 128 ? b : 0x2022))}</b><span>${b}</span></span>`, ch: owner[at++] ?? null, b });
    }
  }
  function picture() {
    const text = TB.tr.prompt;
    $("#chars").innerHTML = chars(text).map(c => {
      const b = enc.encode(c);
      return `<span class="tile${b.length > 1 ? " b" + b.length : ""}" title="U+${c.codePointAt(0).toString(16).toUpperCase().padStart(4, "0")}"><b>${TB.show(c)}</b><span>${Array.from(b).join(" ")}</span></span>`;
    }).join("");
    parts(); show(Infinity);
  }
  function show(k) {
    const text = TB.tr.prompt, nBytes = enc.encode(text).length, n = Math.min(k, P.length), last = P[n - 1];
    $("#templ").innerHTML = P.slice(0, n).map((q, i) => (i === n - 1 && k < P.length ? q.html.replace('class="tile', 'class="tile new') : q.html)).join("");
    const tiles = $("#chars").children;
    for (let i = 0; i < tiles.length; i++) tiles[i].classList.toggle("new", k < P.length && last && last.ch === i);
    if (k >= P.length) { $("#templ-cap").textContent = `${chars(text).length} characters → ${nBytes} bytes, plus the two template markers. Stage 2 groups these ${nBytes} bytes into tokens.`; return; }
    if (!last) { $("#templ-cap").textContent = "The model receives nothing yet."; return; }
    if (last.ch === null) { $("#templ-cap").textContent = `${last.p}: one special token, not bytes. ${n} of ${P.length} parts written.`; return; }
    const c = chars(text)[last.ch], bs = Array.from(enc.encode(c));
    $("#templ-cap").textContent = `"${c === " " ? "space" : c}" is code point U+${c.codePointAt(0).toString(16).toUpperCase().padStart(4, "0")}, written as ${bs.length === 1 ? "1 byte" : bs.length + " bytes"} (${bs.join(" ")})${bs.length > 1 ? `; this tile is its byte ${last.b}` : ""}. ${n} of ${P.length} parts written.`;
  }
  PLAY.bind($("#in-play"), { get n() { return P.length + 1; }, ms: 130, step: k => show(k), end: () => show(Infinity) });

  function hand() {
    const r = TB.hand($("#hand"), ["bytes", "template"]);
    $("#hand-ok").innerHTML = `${TB.tick}<span>Every worked value matches the model's own tensor (largest gap ${r.worst.toExponential(1)}).</span>`;
  }

  // ------------------------------------------------------------ try: one character's bits
  const EX = ["W", "é", "ñ", "東", "語", "🙂", "🌧", "?"];
  function bits(c) {
    const b = Array.from(enc.encode(c)), n = b.length, cp = c.codePointAt(0);
    const head = n === 1 ? 1 : n + 1;                                   // prefix bits of the first byte
    const rows = b.map((v, k) => {
      const s = v.toString(2).padStart(8, "0"), lead = k === 0 ? head : 2;
      return `<span class="byte"><span class="pre">${s.slice(0, lead)}</span>${s.slice(lead)}<small>${v}</small></span>`;
    }).join("");
    $("#try-out").innerHTML = `<p class="big"><b>${TB.show(c)}</b> is code point U+${cp.toString(16).toUpperCase().padStart(4, "0")} = ${cp}, written in ${n} byte${n > 1 ? "s" : ""}.</p>
      <div class="bytes">${rows}</div>
      <p class="note">Read only the black bits, left to right: ${cp.toString(2)} in binary is ${cp}. The grey bits are the length markers from the table in the Math angle.</p>`;
  }
  $("#try-pick").innerHTML = EX.map(c => `<button type="button" class="chip" data-c="${c}" aria-pressed="${c === "東"}">${c}</button>`).join("");
  $("#try-pick").addEventListener("click", e => {
    const b = e.target.closest("button"); if (!b) return;
    $("#try-pick").querySelectorAll("button").forEach(x => x.setAttribute("aria-pressed", String(x === b)));
    $("#try-in").value = b.dataset.c; bits(b.dataset.c);
  });
  $("#try-in").addEventListener("input", e => { const c = chars(e.target.value)[0]; if (c) bits(c); });

  TB.own(() => { picture(); hand(); });
  TB.onTheme(hand);
  picture(); hand(); bits("東");
})();
