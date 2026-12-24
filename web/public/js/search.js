/* Classic search on a grid maze (window.SEARCH), the browser twin of transparent_transformer/classic_search.py:
   depth-first, breadth-first, uniform-cost and A* search share one graph-search loop and differ only in the frontier.
   Maze text: '#' wall, '.' floor (cost 1), '~' mud (cost 4), 'S' start, 'G' goal. Moves north, east, south, west;
   a move costs what the cell it enters costs. Ties in the priority queues go to the cell pushed first.
   search(maze, kind) returns every expansion in order, with the frontier after it, so a page can replay the search. */
(function (root) {
  "use strict";
  const COST = { ".": 1, S: 1, G: 1, "~": 4 }, MOVES = [[-1, 0], [0, 1], [1, 0], [0, -1]];
  const find = (maze, ch) => { for (let r = 0; r < maze.length; r++) { const c = maze[r].indexOf(ch); if (c >= 0) return [r, c]; } return null; };
  const key = ([r, c]) => r + "," + c, manhattan = (a, b) => Math.abs(a[0] - b[0]) + Math.abs(a[1] - b[1]);
  function neighbours(maze, [r, c]) {
    const out = [];
    for (const [dr, dc] of MOVES) { const x = maze[r + dr][c + dc]; if (x !== "#") out.push([[r + dr, c + dc], COST[x]]); }
    return out;
  }
  // a binary heap ordered by (priority, tick), like Python's heapq on tuples
  function Heap() {
    const a = [], less = (i, j) => a[i][0] < a[j][0] || (a[i][0] === a[j][0] && a[i][1] < a[j][1]);
    const swap = (i, j) => { const t = a[i]; a[i] = a[j]; a[j] = t; };
    return {
      get length() { return a.length; }, items: () => a.slice(),
      push(x) { a.push(x); let i = a.length - 1; while (i > 0) { const p = (i - 1) >> 1; if (!less(i, p)) break; swap(i, p); i = p; } },
      pop() { const top = a[0], last = a.pop(); if (a.length) { a[0] = last; let i = 0; for (;;) { const l = 2 * i + 1, r = l + 1; let m = i; if (l < a.length && less(l, m)) m = l; if (r < a.length && less(r, m)) m = r; if (m === i) break; swap(i, m); i = m; } } return top; },
    };
  }
  function search(maze, kind) {
    const start = find(maze, "S"), goal = find(maze, "G"), h = kind === "astar" ? cell => manhattan(cell, goal) : () => 0;
    const pq = kind === "ucs" || kind === "astar", heap = pq ? Heap() : null, list = [];
    let tick = 0;
    const push = (cell, g, path) => { const e = [pq ? g + h(cell) : 0, tick++, cell, g, path]; pq ? heap.push(e) : list.push(e); };
    const pop = () => (kind === "dfs" ? list.pop() : kind === "bfs" ? list.shift() : heap.pop());
    const size = () => (pq ? heap.length : list.length), frontierCells = () => (pq ? heap.items() : list).map(e => e[2]);
    const done = new Set(), steps = [];
    push(start, 0, [start]);
    while (size()) {
      const [, , cell, g, path] = pop();
      if (done.has(key(cell))) continue;
      done.add(key(cell));
      if (cell[0] === goal[0] && cell[1] === goal[1]) { steps.push({ cell, g, frontier: frontierCells() }); return { steps, expanded: steps.map(s => s.cell), path, cost: g, start, goal }; }
      for (const [nxt, step] of neighbours(maze, cell)) if (!done.has(key(nxt))) push(nxt, g + step, path.concat([nxt]));
      steps.push({ cell, g, frontier: frontierCells() });
    }
    return { steps, expanded: steps.map(s => s.cell), path: [], cost: 0, start, goal };
  }
  root.SEARCH = { search, COST, MOVES, manhattan, find };
})(typeof window !== "undefined" ? window : globalThis);
