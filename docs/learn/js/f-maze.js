/* Track F, lesson 1: search. Replays a search from js/search.js cell by cell on the robot world (js/robotworld.js),
   then walks the robot along the path; Try it lets the reader edit the maze and reruns all four searches. */
(function () {
  "use strict";
  const $ = s => document.querySelector(s), $$ = s => Array.from(document.querySelectorAll(s));
  const X = JSON.parse($("#mz-data").textContent), S = window.SEARCH, RW = window.RW, key = RW.key;
  let kind = "astar", run = null;
  const look = (a, b) => (b ? [Math.sign(b[0] - a[0]), Math.sign(b[1] - a[1])] : [0, 1]);
  function draw(k) {      // k: steps shown; past the last step, the robot walks the path
    if (!run) run = S.search(X.maze, kind);
    const n = run.steps.length, u = Math.min(k, n), shade = new Map();
    run.steps.slice(0, u).forEach((st, i) => shade.set(key(...st.cell), 1 - i / Math.max(1, n)));
    const ring = new Set(u > 0 && u < n ? run.steps[u - 1].frontier.map(c => key(...c)) : []);
    const walked = Math.max(0, k - n), last = run.path.length - 1, full = u === n && walked >= last;
    const path = u === n ? run.path.slice(0, Math.min(walked, last) + 1) : [];
    const { g, s } = RW.grid($("#mz-cv"), X.maze, { shade, ring, path });
    const i = u === n && last >= 0 ? Math.min(walked, last) : -1, at = i >= 0 ? run.path[i] : run.start, nxt = i >= 0 ? run.path[i + 1] : null;
    RW.robot(g, at[1] * s + s / 2, at[0] * s + s / 2, s, look(at, nxt));
    const now = u > 0 && u <= n ? run.steps[u - 1].cell : run.start;
    $("#mz-cap").textContent = u < n
      ? `${X.names[kind]}: ${u} of ${n} cells looked at, ${ring.size} on the frontier. Now looking at row ${now[0]}, column ${now[1]}.`
      : `${X.names[kind]}: looked at ${n} cells. Path: ${last} moves, cost ${run.cost}.${full ? "" : ` The robot is walking it: move ${Math.min(walked, last)} of ${last}.`}`;
  }
  const N = () => { if (!run) run = S.search(X.maze, kind); return run.steps.length + run.path.length; };
  PLAY.bind($("#mz-play"), { get n() { return N(); }, ms: 70, step: k => draw(k + 1), end: () => draw(1e9) });
  $("#mz-kind").addEventListener("click", ev => {
    const b = ev.target.closest("button[data-k]"); if (!b) return;
    $$("#mz-kind button").forEach(x => x.setAttribute("aria-pressed", String(x === b))); kind = b.dataset.k; run = null; draw(1e9);
  });

  // try it: an editable copy of the maze
  let mine = X.maze.slice(), cur = [1, 1];
  const CYCLE = { ".": "~", "~": "#", "#": "." };
  function rerun() {
    const { g, s } = RW.grid($("#ty-cv"), mine, { ring: new Set([RW.key(...cur)]) });
    const st = S.find(mine, "S"); RW.robot(g, st[1] * s + s / 2, st[0] * s + s / 2, s);
    const rows = X.kinds.map(k => ({ k, r: S.search(mine, k) })), reach = rows[0].r.path.length > 0;
    const most = Math.max(...rows.map(x => x.r.steps.length));
    TB.bars($("#ty-bars"), rows.map(({ k, r }) => ({ label: X.names[k], v: r.steps.length / most, text: String(r.steps.length) })), { max: 1 });
    $("#ty-note").textContent = reach
      ? `Bars: cells looked at. Moves and cost: ${rows.map(({ k, r }) => `${X.names[k]} ${r.path.length - 1} (${r.cost})`).join(", ")}. Cheapest path: ${Math.min(...rows.map(x => x.r.cost))}.`
      : "The goal cannot be reached: every search looks at every cell it can reach, then gives up.";
  }
  function flip(r, c) {
    if (r <= 0 || c <= 0 || r >= mine.length - 1 || c >= mine[0].length - 1) return;
    cur = [r, c]; const ch = mine[r][c];
    if (CYCLE[ch]) mine[r] = mine[r].slice(0, c) + CYCLE[ch] + mine[r].slice(c + 1);
    rerun();
  }
  $("#ty-cv").addEventListener("click", ev => {
    const b = $("#ty-cv").getBoundingClientRect(), s = b.width / mine[0].length;
    flip(Math.floor((ev.clientY - b.top) / s), Math.floor((ev.clientX - b.left) / s));
  });
  $("#ty-cv").addEventListener("keydown", ev => {
    const d = { ArrowUp: [-1, 0], ArrowDown: [1, 0], ArrowLeft: [0, -1], ArrowRight: [0, 1] }[ev.key];
    if (d) { ev.preventDefault(); cur = [Math.min(mine.length - 2, Math.max(1, cur[0] + d[0])), Math.min(mine[0].length - 2, Math.max(1, cur[1] + d[1]))]; rerun(); }
    else if (ev.key === "Enter" || ev.key === " ") { ev.preventDefault(); flip(cur[0], cur[1]); }
  });
  $("#ty-reset").addEventListener("click", () => { mine = X.maze.slice(); rerun(); });

  const redraw = () => { draw(1e9); rerun(); };
  if (window.TB && TB.onTheme) TB.onTheme(redraw);
  addEventListener("resize", redraw);
  redraw();
})();
