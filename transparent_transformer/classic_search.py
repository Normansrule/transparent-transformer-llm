"""Classic search on a grid maze (Track F, lesson 1): depth-first, breadth-first, uniform-cost and A* search.

One graph-search loop serves all four; only the frontier changes (Russell and Norvig, Artificial Intelligence: A Modern
Approach, 4th ed., ch. 3). Every run records the order cells were expanded in, so the browser twin
(web/public/js/search.js) can be checked against this file step by step.

Maze text: '#' wall, '.' floor (cost 1), '~' mud (cost 4), 'S' start, 'G' goal. Moves: north, east, south, west, in
that order; a move costs what the cell it enters costs. Ties in the priority queues go to the cell pushed first.
"""
from __future__ import annotations

import heapq
from dataclasses import dataclass, field

COST = {".": 1, "S": 1, "G": 1, "~": 4}
MOVES = [(-1, 0), (0, 1), (1, 0), (0, -1)]       # north, east, south, west

MAZE = [
    "#####################",
    "#.......#...........#",
    "#.#####.#.#########.#",
    "#.#...#...#.......#.#",
    "#.#.#.#####.#####.#.#",
    "#...#...S...#...#...#",
    "#####.#####.#.#.#####",
    "#.....#~~~~~#.#.....#",
    "#.###.#~~~~~#.#.###.#",
    "#.#...#~~~~~..#...#.#",
    "#.#.###~~~~~###.#.#.#",
    "#.#.....~~~~....#..G#",
    "#####################",
]


@dataclass
class Result:
    expanded: list = field(default_factory=list)   # cells in the order they were taken off the frontier
    path: list = field(default_factory=list)       # start ... goal, or [] when the goal cannot be reached
    cost: int = 0


def parse(maze):
    find = lambda ch: next((r, c) for r, row in enumerate(maze) for c, x in enumerate(row) if x == ch)
    return find("S"), find("G")


def neighbours(maze, cell):
    r, c = cell
    for dr, dc in MOVES:
        x = maze[r + dr][c + dc]
        if x != "#":
            yield (r + dr, c + dc), COST[x]


def manhattan(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def search(maze, kind):
    """kind: 'dfs' (stack), 'bfs' (queue), 'ucs' (lowest path cost g), 'astar' (lowest g + Manhattan distance h)."""
    start, goal = parse(maze)
    h = (lambda cell: manhattan(cell, goal)) if kind == "astar" else (lambda cell: 0)
    frontier, tick = [], 0                          # entries (priority, tick, cell, g, path)

    def push(cell, g, path):
        nonlocal tick
        pri = g + h(cell) if kind in ("ucs", "astar") else 0
        frontier.append((pri, tick, cell, g, path)) if kind in ("dfs", "bfs") else heapq.heappush(frontier, (pri, tick, cell, g, path))
        tick += 1

    def pop():
        if kind == "dfs":
            return frontier.pop()
        if kind == "bfs":
            return frontier.pop(0)
        return heapq.heappop(frontier)

    out, done = Result(), set()
    push(start, 0, [start])
    while frontier:
        _, _, cell, g, path = pop()
        if cell in done:
            continue
        done.add(cell)
        out.expanded.append(cell)
        if cell == goal:
            out.path, out.cost = path, g
            return out
        for nxt, step in neighbours(maze, cell):
            if nxt not in done:
                push(nxt, g + step, path + [nxt])
    return out


if __name__ == "__main__":
    for k in ("dfs", "bfs", "ucs", "astar"):
        r = search(MAZE, k)
        print(f"{k:6s} expanded {len(r.expanded):3d}  path {len(r.path) - 1:3d} moves  cost {r.cost}")
