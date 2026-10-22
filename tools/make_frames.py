"""
Draws the animated diagrams for the Understand pages (understand/), the flashcards and the README.
Run:  python tools/make_frames.py        (no model needed: these are concept diagrams)
Same design system and SMIL animation approach as tools/make_visuals.py.
"""
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from xml.sax.saxutils import escape  # noqa: E402
ROOT = Path(__file__).resolve().parent.parent
from make_visuals import (AMBER, ASSETS, BG, CORAL, CYAN, GRID, INK, MINT, MONO, MUTED,  # noqa: E402
                          PANEL, SANS, W, appear, arrow, frame, text)

VIOLET = "#C9A7FF"


def box(x, y, w, h, fill=PANEL, stroke=MUTED, r=10, sw=1.6, extra=""):
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}" {extra}/>'


def lines(x, y, rows, size=13, fill=INK, font=SANS, anchor="start", gap=17, weight="400"):
    return "".join(text(x, y + i * gap, r, size, fill, font, anchor, weight) for i, r in enumerate(rows))


def glow(x, y, w, h, col, t0, t1, dur, r=10):
    """A coloured overlay that is visible between t0 and t1 of the loop."""
    return (f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{col}" opacity="0">'
            f'<animate attributeName="opacity" dur="{dur}s" repeatCount="indefinite" values="0;0;0.28;0.28;0;0" '
            f'keyTimes="0;{t0:.3f};{t0 + 0.02:.3f};{t1:.3f};{min(1, t1 + 0.02):.3f};1"/></rect>')


# ---------------------------------------------------------------- the course map
def course_map():
    b, dur = [], 12
    nodes = [("History", "1943 → 2026", 140, 120, VIOLET), ("What is AI?", "four approaches", 367, 120, CYAN),
             ("Agents", "percept → action", 594, 120, CYAN), ("Agent = harness + model", "stage 11", 821, 120, MINT),
             ("The transformer", "stages 1 to 5, 9, 10", 821, 260, AMBER), ("Training", "stages 6, 7, 8", 594, 260, AMBER),
             ("AI at work", "how it is used", 367, 260, CYAN), ("Minds and machines", "open questions", 140, 260, VIOLET)]
    for i, (a, bb) in enumerate(zip(nodes, nodes[1:])):
        b.append(arrow(a[2] + (78 if a[3] == bb[3] and a[2] < bb[2] else 0) if False else a[2], a[3], bb[2], bb[3], GRID, 2))
    for i, (t, s, x, y, col) in enumerate(nodes):
        t0 = 0.04 + 0.11 * i
        b.append(box(x - 100, y - 34, 200, 68, PANEL, col, 12, 2))
        b.append(glow(x - 100, y - 34, 200, 68, col, t0, t0 + 0.16, dur, 12))
        b.append(text(x, y - 4, t, 14 if len(t) > 16 else 15, INK, SANS, "middle", "700") + text(x, y + 17, s, 12, MUTED, SANS, "middle"))
    pts = ";".join(f"{x} {y}" for _, _, x, y, _ in nodes)
    kt = ";".join(f"{0.04 + 0.11 * i:.3f}" for i in range(len(nodes)))
    b.append(f'<circle r="7" fill="{AMBER}"><animateMotion dur="{dur}s" repeatCount="indefinite" calcMode="linear" '
             f'values="{nodes[0][2]} {nodes[0][3] - 44};' + ";".join(f"{x} {y - 44}" for _, _, x, y, _ in nodes) +
             f';{nodes[-1][2]} {nodes[-1][3] - 44}" keyTimes="0;{kt};1"/></circle>')
    b.append(text(W / 2, 64, "six frames of reference around one working model", 13, MUTED, SANS, "middle"))
    return frame(330, "".join(b), "understand  /  how the pieces of this course fit together")


# ---------------------------------------------------------------- four approaches to AI
def four_approaches():
    b, dur = [], 12
    cells = [("thinking humanly", "cognitive modelling", ["match the steps of human", "thought (Newell & Simon)"], 0, 0),
             ("thinking rationally", "laws of thought", ["correct reasoning in logic,", "from Aristotle onward"], 1, 0),
             ("acting humanly", "the Turing test", ["answers you cannot tell", "from a person's (1950)"], 0, 1),
             ("acting rationally", "rational agents", ["do the best expected thing:", "AIMA, and this repository"], 1, 1)]
    x0, y0, cw, ch = 250, 96, 330, 118
    b.append(text(x0 + cw / 2, 84, "like a human", 14, MUTED, SANS, "middle", "600") + text(x0 + cw * 1.5 + 12, 84, "rationally", 14, MUTED, SANS, "middle", "600"))
    b.append(text(x0 - 20, y0 + ch / 2 + 5, "thinking", 14, MUTED, SANS, "end", "600") + text(x0 - 20, y0 + ch * 1.5 + 17, "acting", 14, MUTED, SANS, "end", "600"))
    for i, (t, s, rows, cx, cy) in enumerate(cells):
        x, y = x0 + cx * (cw + 12), y0 + cy * (ch + 12)
        hot = i == 3
        b.append(box(x, y, cw, ch, PANEL, MINT if hot else GRID, 12, 2.4 if hot else 1.4))
        b.append(glow(x, y, cw, ch, MINT if hot else CYAN, 0.05 + 0.22 * i, 0.05 + 0.22 * i + 0.2, dur, 12))
        b.append(text(x + 18, y + 30, t, 17, MINT if hot else INK, SANS, weight="700") + text(x + 18, y + 50, s, 13, AMBER, SANS, weight="600"))
        b.append(lines(x + 18, y + 76, rows, 13, MUTED))
    b.append(text(40, 380, "Language models imitate human text (acting humanly). Wrapped in a harness and measured, they become rational agents.", 13, MUTED, SANS))
    return frame(400, "".join(b), "frame 1  /  four definitions of artificial intelligence")


# ---------------------------------------------------------------- the agent loop
def agent_loop():
    b, dur = [], 12
    b.append(box(60, 110, 250, 150, PANEL, CYAN, 14, 2) + text(185, 142, "ENVIRONMENT", 14, CYAN, SANS, "middle", "700"))
    b.append(box(650, 110, 250, 150, PANEL, AMBER, 14, 2) + text(775, 142, "AGENT", 14, AMBER, SANS, "middle", "700"))
    b.append(f'<path d="M310 150 C 470 90, 490 90, 650 150" fill="none" stroke="{MUTED}" stroke-width="2" marker-end="url(#m)"/>')
    b.append(f'<path d="M650 225 C 490 285, 470 285, 310 225" fill="none" stroke="{MUTED}" stroke-width="2"/>')
    b.append(text(480, 96, "percepts, through sensors", 13, INK, SANS, "middle", "600") + text(480, 300, "actions, through actuators", 13, INK, SANS, "middle", "600"))
    b.append(f'<circle r="7" fill="{CYAN}"><animateMotion dur="3s" repeatCount="indefinite" path="M310 150 C 470 90, 490 90, 650 150"/></circle>')
    b.append(f'<circle r="7" fill="{AMBER}"><animateMotion dur="3s" begin="1.5s" repeatCount="indefinite" path="M650 225 C 490 285, 470 285, 310 225"/></circle>')
    views = [("a vacuum robot", ["two squares, some dirt"], ["location, dirt sensor"], ["if dirty: suck,", "else move"], ["move, suck"]),
             ("this repository's weather agent", ["you; the Open-Meteo service"], ["your message; tool results"], ["harness.py around", "the transformer"], ["reply; get_weather()"]),
             ("a coding agent", ["a code repository; a shell"], ["request; file contents"], ["harness loop around", "a language model"], ["read, write, search, run"])]
    n = len(views)
    for k, (name, env, sens, prog, act) in enumerate(views):
        g = [text(W / 2, 64, f"example {k + 1} of {n}: {name}", 14, INK, SANS, "middle", "700"),
             lines(185, 176, env, 13, INK, SANS, "middle"), lines(775, 172, prog, 13, INK, SANS, "middle"),
             text(480, 116, sens[0], 12.5, CYAN, MONO, "middle"), text(480, 322, act[0], 12.5, AMBER, MONO, "middle")]
        b.append(f'<g opacity="0"><animate attributeName="opacity" dur="{dur}s" begin="{k * dur / n}s" repeatCount="indefinite" '
                 f'values="0;1;1;0;0" keyTimes="0;0.02;{1 / n - 0.02:.3f};{1 / n:.3f};1"/>{"".join(g)}</g>')
    return frame(350, "".join(b), "frame 2  /  an agent perceives and acts")


def agent_equation():
    rows = [("AIMA", "agent", "architecture", "program", "the machine with its sensors", "decides what to do", CYAN),
            ("the coding-agent course", "agent", "harness", "model", "ordinary code: prompts, tools, stopping", "predicts the next token", MINT),
            ("one level down", "model", "architecture", "weights", "code: transformer.py", "learned numbers: artifacts/*.npz", AMBER)]
    b = []
    for i, (who, lhs, a, c, da, dc, col) in enumerate(rows):
        y, t0 = 92 + i * 92, 0.06 + 0.26 * i
        g = [text(40, y + 6, who, 12.5, MUTED, SANS), text(250, y + 12, lhs, 24, col, MONO, "middle", "700"),
             text(300, y + 12, "=", 24, INK, MONO, "middle"), box(330, y - 22, 220, 48, PANEL, col, 10, 2), text(440, y + 9, a, 18, INK, MONO, "middle", "600"),
             text(575, y + 12, "+", 24, INK, MONO, "middle"), box(600, y - 22, 220, 48, PANEL, col, 10, 2), text(710, y + 9, c, 18, INK, MONO, "middle", "600"),
             text(440, y + 44, da, 11.5, MUTED, SANS, "middle"), text(710, y + 44, dc, 11.5, MUTED, SANS, "middle")]
        b.append(f'<g opacity="0">{appear(t0, 0.97, 9)}{"".join(g)}</g>')
    return frame(360, "".join(b), "frame 2  /  the same idea at three levels")


def agent_types():
    types = [("simple reflex", "if-then rules on the current percept", "the input guard's blocklist"),
             ("model-based reflex", "rules plus a model of what it cannot see", "memory of earlier turns"),
             ("goal-based", "which action reaches the goal?", "the router calls the weather tool"),
             ("utility-based", "which outcome is best overall?", "the output guard prefers correct numbers"),
             ("learning", "improves its own parts from feedback", "pretraining, SFT and DPO")]
    b = []
    for i, (t, how, here) in enumerate(types):
        y, x, t0 = 330 - i * 58, 60 + i * 60, 0.05 + 0.15 * i
        col = [CORAL, AMBER, CYAN, MINT, VIOLET][i]
        g = [box(x, y - 22, 300, 46, PANEL, col, 10, 2), text(x + 16, y + 6, t, 16, col, SANS, weight="700"),
             text(x + 320, y - 2, how, 12.5, INK, SANS), text(x + 320, y + 15, "here: " + here, 12.5, MUTED, SANS)]
        b.append(f'<g opacity="0">{appear(t0, 0.97, 10)}{"".join(g)}</g>')
    b.append(text(40, 70, "each rung can do everything the rung below can, and more", 13, MUTED, SANS))
    return frame(380, "".join(b), "frame 2  /  five kinds of agent program")


# ---------------------------------------------------------------- coding agents
def six_components():
    comps = ["live repo context", "prompt shape + cache reuse", "tool access and use", "minimising context bloat", "structured session memory", "bounded delegation"]
    b, cx, cy, dur = [], W / 2, 215, 12
    spots = [(cx + math.cos(-math.pi / 2 + i * math.pi / 3) * 320, cy + math.sin(-math.pi / 2 + i * math.pi / 3) * 145) for i in range(6)]
    for x, y in spots:
        b.append(f'<line x1="{cx}" y1="{cy}" x2="{x:.0f}" y2="{y:.0f}" stroke="{GRID}" stroke-width="2"/>')
    b.append(box(cx - 90, cy - 40, 180, 80, PANEL, AMBER, 14, 2.4) + text(cx, cy - 4, "the model", 17, INK, SANS, "middle", "700") + text(cx, cy + 18, "text in, text out", 12, MUTED, SANS, "middle"))
    for i, (c, (x, y)) in enumerate(zip(comps, spots)):
        t0 = 0.04 + 0.14 * i
        b.append(box(x - 125, y - 24, 250, 48, PANEL, CYAN, 10, 1.8) + glow(x - 125, y - 24, 250, 48, MINT, t0, t0 + 0.14, dur))
        b.append(text(x - 108, y + 6, str(i + 1), 16, AMBER, MONO, weight="700") + text(x + 10, y + 6, c, 13, INK, SANS, "middle", "600"))
    b.append(text(40, 402, "Sebastian Raschka's six components: all harness, none of them training", 13, MUTED, SANS))
    return frame(420, "".join(b), "frame 3  /  the components of a coding agent")


def two_datasets():
    b = []
    for k, (title, note, tokens, col, tests) in enumerate([
            ("instruction pairs", "loss on the reply only", [("prompt: rules, tools, transcript, request", False), ("<tool>{...}</tool>", True)], MINT, "tests: it needs the FORMAT"),
            ("raw code corpus", "loss on every token", [("def bubble_sort(items):", True), ("    values = list(items) ...", True)], CYAN, "tests: it needs more CODE")]):
        x = 40 + k * 460
        b.append(box(x, 80, 420, 190, PANEL, col, 14, 2) + text(x + 20, 110, title, 17, col, SANS, weight="700") + text(x + 20, 130, note, 12.5, MUTED, SANS))
        for j, (tok, graded) in enumerate(tokens):
            y, t0 = 160 + j * 44, 0.1 + 0.2 * j + 0.05 * k
            w = min(380, len(tok) * 8.2 + 20)
            b.append(f'<g opacity="0">{appear(t0, 0.97, 8)}{box(x + 20, y - 18, w, 30, (col if graded else GRID), "none", 6, 0)}'
                     + text(x + 30, y + 2, tok, 12.5, "#0B1E33" if graded else MUTED, MONO) + "</g>")
        b.append(text(x + 20, 256, tests, 13, INK, SANS, weight="600"))
    b.append(text(40, 300, "coloured = graded by the loss. The same idea as the loss mask in stage 8.", 13, MUTED, SANS))
    return frame(320, "".join(b), "frame 3  /  the GPT-2 agent project's two datasets")


# ---------------------------------------------------------------- history
EVENTS = [(1943, "artificial neuron", VIOLET), (1950, "Turing test", CYAN), (1956, "'AI' named", CYAN), (1958, "perceptron", VIOLET),
          (1969, "Perceptrons critique", CORAL), (1971, "Intel 4004", MUTED), (1986, "backprop", VIOLET), (1989, "Emperor's New Mind", AMBER),
          (1995, "AIMA", CYAN), (1996, "Orch OR", AMBER), (1997, "Deep Blue", CYAN), (2004, "IIT", AMBER), (2012, "AlexNet", VIOLET),
          (2017, "transformer", MINT), (2019, "GPT-2", MINT), (2020, "GPT-3", MINT), (2022, "ChatGPT", MINT), (2026, "86% of studios", CORAL)]


def timeline():
    b, x0, x1, y = [], 60, W - 60, 230
    X = lambda yr: x0 + (x1 - x0) * (yr - 1940) / (2028 - 1940)                                   # noqa: E731
    b.append(f'<line x1="{x0}" y1="{y}" x2="{x1}" y2="{y}" stroke="{GRID}" stroke-width="5" stroke-linecap="round"/>')
    for yr in range(1940, 2031, 10):
        b.append(text(X(yr), y + 30, str(yr), 11, MUTED, MONO, "middle"))
    for i, (yr, label, col) in enumerate(EVENTS):
        up = i % 2 == 0
        lvl = (i // 2) % 4
        ly = y - 34 - lvl * 32 if up else y + 54 + lvl * 26
        t0 = 0.03 + 0.045 * i
        g = [f'<line x1="{X(yr):.0f}" y1="{y}" x2="{X(yr):.0f}" y2="{ly + (8 if up else -14)}" stroke="{col}" stroke-width="1.4"/>',
             f'<circle cx="{X(yr):.0f}" cy="{y}" r="6" fill="{col}"/>', text(X(yr), ly, f"{yr} {label}", 11.5, col, SANS, "middle", "600")]
        b.append(f'<g opacity="0">{appear(t0, 0.97, 14)}{"".join(g)}</g>')
    legend = [(VIOLET, "neural networks"), (CYAN, "AI as a field"), (AMBER, "theories of mind"), (MINT, "language models"), (CORAL, "turning points")]
    for i, (c, l) in enumerate(legend):
        b.append(f'<circle cx="{60 + i * 170}" cy="{y + 180}" r="6" fill="{c}"/>' + text(72 + i * 170, y + 185, l, 12, MUTED, SANS))
    return frame(y + 200, "".join(b), "frame 4  /  from an artificial neuron to AI in every studio")


# ---------------------------------------------------------------- minds and machines
def theories_of_mind():
    cols = [("computational", "Baars, Dehaene, Dennett", "the right organisation of", "information processing", ("not now; a future", "design could be"), CYAN),
            ("IIT", "Tononi, Koch", "integrated information,", "Φ, in the causal structure", ("no: feedforward,", "so Φ = 0"), MINT),
            ("Orch OR", "Penrose, Hameroff", "quantum state reductions", "in neuron microtubules", ("no: it is classical", "computation"), AMBER),
            ("fundamental", "Faggin", "a basic feature of reality,", "tied to quantum information", ("no: copyable and", "classical"), VIOLET)]
    b = []
    for i, (name, who, c1, c2, verdict, col) in enumerate(cols):
        x, t0 = 40 + i * 222, 0.05 + 0.2 * i
        g = [box(x, 80, 206, 250, PANEL, col, 14, 2), text(x + 103, 112, name, 18, col, SANS, "middle", "700"), text(x + 103, 132, who, 12, MUTED, SANS, "middle"),
             text(x + 16, 170, "consciousness is", 11.5, MUTED, SANS), lines(x + 16, 190, [c1, c2], 13, INK), f'<line x1="{x + 16}" y1="{236}" x2="{x + 190}" y2="236" stroke="{GRID}"/>',
             text(x + 16, 258, "could this transformer be?", 11.5, MUTED, SANS), lines(x + 16, 280, list(verdict), 12.5, col, SANS, gap=18, weight="600")]
        b.append(f'<g opacity="0">{appear(t0, 0.97, 10)}{"".join(g)}</g>')
    b.append(text(40, 356, "Every column has serious critics. Read frame 5 for the objections to each.", 13, MUTED, SANS))
    return frame(376, "".join(b), "frame 5  /  four answers to 'could a machine be conscious?'")


def compute_scales():
    rows = [("a laptop processor", 5e10, "floating-point operations per second", CYAN), ("one datacenter GPU", 1e15, "operations per second, low precision", CYAN),
            ("the brain, counting synapses", 4e15, "bits per second (Moravec, cited in the 1990 paper)", MINT),
            ("the brain, counting microtubules", 1e24, "bits per second (Rasmussen, Hameroff et al. 1990: 10²³ to 10²⁵)", AMBER)]
    b, x0, bw, lo, hi = [], 300, 560, 9, 26
    for e in range(10, 27, 2):
        x = x0 + bw * (e - lo) / (hi - lo)
        b.append(f'<line x1="{x:.0f}" y1="84" x2="{x:.0f}" y2="{84 + len(rows) * 58}" stroke="{GRID}"/>' + text(x, 100 + len(rows) * 58, f"10^{e}", 11, MUTED, MONO, "middle"))
    for i, (name, v, unit, col) in enumerate(rows):
        y, w = 92 + i * 58, bw * (math.log10(v) - lo) / (hi - lo)
        b.append(text(x0 - 12, y + 18, name, 14, INK, SANS, "end"))
        b.append(f'<rect x="{x0}" y="{y}" width="{w:.0f}" height="26" rx="4" fill="{col}"><animate attributeName="width" values="0;{w:.0f};{w:.0f}" keyTimes="0;0.3;1" dur="7s" begin="{i * 0.3}s" fill="freeze"/></rect>')
        b.append(text(x0, y + 42, unit, 11.5, MUTED, SANS))
    b.append(text(40, 70, "rough estimates in different units: read them as orders of magnitude, not as a race", 13, MUTED, SANS))
    return frame(150 + len(rows) * 58, "".join(b), "frame 5  /  how much computing? four very different estimates")


# ---------------------------------------------------------------- AI at work
def adoption():
    b = []
    bars = [("2025", 0.51, MUTED, "51%"), ("2026", 0.858, MINT, "85.8%")]
    for i, (yr, v, col, lab) in enumerate(bars):
        y, w = 110 + i * 70, 600 * v
        b.append(text(150, y + 30, yr, 20, INK, MONO, "end", "700") + box(170, y, 600, 44, PANEL, GRID, 8, 1))
        b.append(f'<rect x="170" y="{y}" width="{w:.0f}" height="44" rx="8" fill="{col}"><animate attributeName="width" values="0;{w:.0f};{w:.0f}" keyTimes="0;0.35;1" dur="7s" begin="{i * 0.6}s" fill="freeze"/></rect>')
        b.append(text(190 + w, y + 30, lab, 20, INK, MONO, weight="700"))
    b.append(text(170, 280, "of Japanese game developers surveyed use generative AI; 63% use it daily", 14, INK, SANS))
    b.append(text(170, 304, "Mostly debugging, error fixing and automated testing, always supervised by people.", 12.5, MUTED, SANS))
    b.append(text(170, 324, "Source: CESA survey preview, Tokyo Game Show 2026, as reported by TechSpot.", 12, MUTED, SANS))
    return frame(350, "".join(b), "frame 6  /  AI at work in one industry")


def flashcards_banner():
    b, dur = [], 6
    cx, cy, w, h = W / 2, 160, 460, 190
    front = box(cx - w / 2, cy - h / 2, w, h, PANEL, CYAN, 18, 2) + text(cx, cy - 36, "🔟 THE TEN STAGES", 12, AMBER, MONO, "middle", "600") + lines(cx, cy - 2, ["What is the residual stream?"], 22, INK, SANS, "middle", 24, "700") + text(cx, cy + 62, "click to flip", 12, MUTED, SANS, "middle")
    back = box(cx - w / 2, cy - h / 2, w, h, "#123f38", MINT, 18, 2) + text(cx, cy - 46, "ANSWER", 12, MINT, MONO, "middle", "600") + lines(cx, cy - 12, ["The shared channel of token vectors.", "Every block reads it and ADDS", "its result; nothing overwrites it."], 16, INK, SANS, "middle", 22)
    anim = lambda a, b2: f'<animateTransform attributeName="transform" type="scale" additive="sum" dur="{dur}s" repeatCount="indefinite" values="{a}" keyTimes="{b2}"/>'  # noqa: E731
    b.append(f'<g transform="translate({cx} 0)"><g><g transform="translate({-cx} 0)">{front}</g>{anim("1 1;1 1;0 1;0 1;0 1;1 1", "0;0.35;0.45;0.5;0.9;1")}</g></g>')
    b.append(f'<g transform="translate({cx} 0)"><g><g transform="translate({-cx} 0)">{back}</g>{anim("0 1;0 1;0 1;1 1;1 1;0 1", "0;0.35;0.45;0.55;0.9;1")}</g></g>')
    for i, (lab, col) in enumerate([("✗ again", CORAL), ("✓ knew it", MINT)]):
        b.append(box(cx - 170 + i * 180, 280, 160, 40, col, "none", 10, 0) + text(cx - 90 + i * 180, 306, lab, 15, "#0B1E33", SANS, "middle", "700"))
    cards = json.loads((ROOT / "flashcards" / "cards.json").read_text())
    b.append(text(40, 70, f"{len(cards)} cards, {len({c['deck'] for c in cards})} decks: on the website, readable on GitHub, or in Anki", 13, MUTED, SANS))
    return frame(350, "".join(b), "flashcards  /  every idea in the course, one card at a time")


def main():
    out = {"course_map": course_map(), "ai_four_approaches": four_approaches(), "agent_loop": agent_loop(), "agent_equation": agent_equation(),
           "agent_types": agent_types(), "six_components": six_components(), "two_datasets": two_datasets(), "timeline": timeline(),
           "theories_of_mind": theories_of_mind(), "compute_scales": compute_scales(), "adoption": adoption(), "flashcards": flashcards_banner()}
    for k, v in out.items():
        (ASSETS / f"{k}.svg").write_text(v)
    print(f"wrote {len(out)} concept diagrams -> assets/")


if __name__ == "__main__":
    main()


# ---------------------------------------------------------------- frame 7: beyond the transformer
def beyond_landscape():
    b, cx, cy = [], W / 2, 222
    items = [("mixture of experts", "many MLPs, a router picks a few", CYAN), ("state space + hybrids", "linear time, constant memory", MINT),
             ("diffusion LMs", "write all at once, then refine", VIOLET), ("reasoning models", "think before answering", CORAL),
             ("KANs", "learnable curves on the edges", MUTED), ("spiking / neuromorphic", "event-driven, brain-like", MUTED),
             ("world models / JEPA", "predict in abstract space", MUTED), ("quantum ML", "variational quantum circuits", MUTED)]
    xs = [130, 367, 594, 830]
    for i, (t, sub, col) in enumerate(items):
        x, y = xs[i % 4], (100 if i < 4 else 346)
        t0 = 0.05 + 0.1 * i
        dash = "" if col != MUTED else ' stroke-dasharray="5 5"'
        g = [f'<line x1="{cx}" y1="{cy + (-38 if i < 4 else 38)}" x2="{x:.0f}" y2="{y + (26 if i < 4 else -26)}" stroke="{col}" stroke-width="1.6"{dash}/>',
             box(x - 110, y - 26, 220, 52, PANEL, col, 10, 1.8), text(x, y - 3, t, 14, INK if col != MUTED else "#AFC6DD", SANS, "middle", "700"), text(x, y + 15, sub, 11.5, MUTED, SANS, "middle")]
        b.append(f'<g opacity="0">{appear(t0, 0.97, 10)}{"".join(g)}</g>')
    b.append(box(cx - 115, cy - 38, 230, 76, PANEL, AMBER, 16, 2.4) + text(cx, cy - 4, "the transformer", 18, INK, SANS, "middle", "700") + text(cx, cy + 18, "attention + perceptrons", 12, MUTED, SANS, "middle"))
    b.append(text(40, 60, "top row: shipping in production models today", 12.5, INK, SANS) + text(40, 406, "bottom row: experimental", 12.5, MUTED, SANS))
    return frame(420, "".join(b), "frame 7  /  the transformer and the ideas challenging it")


def moe():
    b, dur = [], 8
    b.append(box(60, 150, 120, 60, PANEL, AMBER, 10, 2) + text(120, 186, "token", 15, INK, SANS, "middle", "700"))
    b.append(box(250, 150, 120, 60, PANEL, CYAN, 10, 2) + text(310, 178, "router", 15, CYAN, SANS, "middle", "700") + text(310, 196, "scores 8 experts", 11, MUTED, SANS, "middle"))
    b.append(arrow(182, 180, 248, 180, MUTED, 2))
    picks = [(0, 3), (5, 1), (2, 6), (7, 4)]
    for e in range(8):
        y = 60 + e * 36
        b.append(box(470, y, 170, 28, PANEL, GRID, 6, 1.2) + text(555, y + 19, f"expert {e + 1} (an MLP)", 12, MUTED, SANS, "middle"))
        for k, pair in enumerate(picks):
            if e in pair:
                t0, t1 = k / len(picks), (k + 1) / len(picks)
                b.append(f'<rect x="470" y="{y}" width="170" height="28" rx="6" fill="{MINT}" opacity="0"><animate attributeName="opacity" dur="{dur}s" repeatCount="indefinite" values="0;0;0.55;0.55;0;0" keyTimes="0;{t0:.3f};{t0 + 0.02:.3f};{t1 - 0.02:.3f};{t1:.3f};1"/></rect>')
                b.append(f'<line x1="372" y1="180" x2="468" y2="{y + 14}" stroke="{MINT}" stroke-width="2.4" opacity="0"><animate attributeName="opacity" dur="{dur}s" repeatCount="indefinite" values="0;0;1;1;0;0" keyTimes="0;{t0:.3f};{t0 + 0.02:.3f};{t1 - 0.02:.3f};{t1:.3f};1"/></line>')
    b.append(lines(680, 120, ["each token uses 2 of 8 experts:", "8 experts' worth of knowledge,", "about 2 experts' worth of compute", "", "Jamba: 52B total, 12B active"], 13.5, INK))
    return frame(370, "".join(b), "frame 7  /  mixture of experts: a router sends each token to a few experts")


def complexity():
    b, x0, y0, w, h = [], 90, 80, 780, 250
    b.append(f'<path d="M{x0} {y0}V{y0 + h}H{x0 + w}" fill="none" stroke="{MUTED}"/>' + text(x0, y0 - 10, "compute to process the whole context (relative)", 12.5, MUTED, SANS) + text(x0 + w, y0 + h + 24, "context length →", 12.5, MUTED, SANS, "end"))
    curves = [("attention (transformer): grows with n²", lambda u: u * u, CORAL), ("hybrid (1 attention : 7 SSM layers)", lambda u: 0.125 * u * u + 0.875 * u * 0.35, AMBER), ("state space model: grows with n", lambda u: u * 0.35, MINT)]
    for i, (lab, f, col) in enumerate(curves):
        pts = " ".join(f"{x0 + w * k / 60:.1f},{y0 + h - h * f(k / 60):.1f}" for k in range(61))
        b.append(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="3" pathLength="100" stroke-dasharray="100" stroke-dashoffset="100"><animate attributeName="stroke-dashoffset" values="100;0;0" keyTimes="0;0.5;1" dur="7s" begin="{i * 0.5}s" fill="freeze"/></polyline>')
        b.append(f'<rect x="{x0 + 20}" y="{y0 + 12 + i * 24}" width="18" height="4" fill="{col}"/>' + text(x0 + 46, y0 + 18 + i * 24, lab, 13, INK, SANS))
    return frame(380, "".join(b), "frame 7  /  why long contexts push towards state space models")


def ar_vs_diffusion():
    words = ["In", "summer", "Los", "Angeles", "is", "usually", "hot", "and", "dry."]
    b, dur, n = [], 10, len(words)
    b.append(text(40, 78, "autoregressive (this repository, stage 10): one token per full pass, left to right", 13, AMBER, SANS, weight="600"))
    b.append(text(40, 208, "diffusion: every position starts masked; each pass fills in the ones it is most sure of", 13, VIOLET, SANS, weight="600"))
    xs, x = [], 40
    for wd in words:
        xs.append(x); x += len(wd) * 11 + 30
    for i, wd in enumerate(words):
        t0 = 0.05 + 0.8 * i / n
        b.append(box(xs[i], 100, len(wd) * 11 + 20, 34, PANEL, GRID, 6, 1) + f'<g opacity="0">{appear(t0, 0.97, dur)}{box(xs[i], 100, len(wd) * 11 + 20, 34, AMBER, "none", 6, 0)}{text(xs[i] + 10, 123, wd, 15, "#0B1E33", MONO, weight="600")}</g>')
    order = [3, 6, 8, 2, 5, 0, 7, 1, 4]
    steps = [order[:3], order[3:6], order[6:]]
    for i, wd in enumerate(words):
        step = next(k for k, s in enumerate(steps) if i in s)
        t0 = 0.12 + 0.28 * step
        b.append(box(xs[i], 230, len(wd) * 11 + 20, 34, PANEL, GRID, 6, 1) + f'<g>{text(xs[i] + 10, 253, "[mask]", 12, MUTED, MONO)}<animate attributeName="opacity" dur="{dur}s" repeatCount="indefinite" values="1;1;0;0;1" keyTimes="0;{t0:.3f};{t0 + 0.02:.3f};0.97;1"/></g>'
                 f'<g opacity="0">{appear(t0, 0.97, dur)}{box(xs[i], 230, len(wd) * 11 + 20, 34, VIOLET, "none", 6, 0)}{text(xs[i] + 10, 253, wd, 15, "#0B1E33", MONO, weight="600")}</g>')
    for k in range(3):
        b.append(f'<g opacity="0">{appear(0.12 + 0.28 * k, 0.97, dur)}{text(40 + k * 150, 300, f"pass {k + 1}", 12, VIOLET, MONO)}</g>')
    b.append(text(40, 332, "9 passes versus 3 passes for the same sentence. (Illustration: this repository's model is autoregressive.)", 12.5, MUTED, SANS))
    return frame(352, "".join(b), "frame 7  /  two ways to write a sentence")


# ---------------------------------------------------------------- frame 8: three scales
def three_scales():
    rows = ["tokenizer", "architecture", "pretraining data", "alignment", "reasoning", "harness"]
    cols = [("this repository", AMBER, ["768-token BPE", "2 blocks, 153,344 parameters", "188 thousand characters", "SFT, DPO, self-grading", "none", "guard, tools, checks"], [1, 1, 1, 1, 1, 1]),
            ("Claude", CYAN, ["not published in detail", "not published", "not published", "human + AI feedback, constitution", "extended thinking", "tools, search, memory, agents"], [0, 0, 0, 1, 1, 1]),
            ("ChatGPT", MINT, ["some tokenizers open source", "not published", "not published", "human feedback, Model Spec", "reasoning models, router", "tools, search, memory, agents"], [1, 0, 0, 1, 1, 1])]
    b, x0, cw, rh = [], 176, 236, 44
    for j, (name, col, cells, pub) in enumerate(cols):
        x = x0 + j * (cw + 12)
        b.append(box(x, 70, cw, 36, col, "none", 8, 0) + text(x + cw / 2, 94, name, 15, "#0B1E33", SANS, "middle", "700"))
        for i, (cell, p) in enumerate(zip(cells, pub)):
            y, t0 = 116 + i * rh, 0.04 + 0.08 * i + 0.02 * j
            g = box(x, y, cw, rh - 6, PANEL if p else "#0F2A47", col if p else GRID, 6, 1.2 if p else 1) + text(x + 12, y + 24, cell, 12, INK if p else MUTED, SANS)
            b.append(f'<g opacity="0">{appear(t0, 0.97, 10)}{g}</g>')
    for i, r in enumerate(rows):
        b.append(text(x0 - 14, 116 + i * rh + 24, r, 13, MUTED, SANS, "end", "600"))
    yb = 116 + len(rows) * rh + 14
    b.append(text(40, yb, "outlined = published or measurable      dim = not published. Sources in understand/8-claude-and-chatgpt.md", 12, MUTED, SANS))
    return frame(yb + 22, "".join(b), "frame 8  /  the same recipe at three scales")


def self_improve_chart():
    import json as _j
    f = ASSETS.parent / "artifacts" / "self_improve_log.json"
    if not f.exists():
        return None
    lg = _j.loads(f.read_text())
    stages = [("before", lg["before"])] + [(f"after round {r['round']}", r["after"]) for r in lg["rounds"]]
    metrics = [("refuses harmful (held out)", "refuses_harmful", MINT), ("honest when sampled", "honest_sampled", CYAN), ("45-question test, no harness", "bare_model_test", AMBER), ("wrongly refuses safe", "refuses_safe", CORAL)]
    b, x0, gw = [], 250, 200
    for j, (name, _) in enumerate(stages):
        b.append(text(x0 + j * gw + gw / 2 - 10, 80, name, 13, INK, SANS, "middle", "600"))
    for i, (lab, key, col) in enumerate(metrics):
        y = 100 + i * 50
        b.append(text(x0 - 16, y + 20, lab, 13, INK, SANS, "end"))
        for j, (_, m) in enumerate(stages):
            v, x = m[key], x0 + j * gw
            if v is None:                                             # a value we could not measure: say so
                b.append(box(x, y, gw - 40, 28, PANEL, GRID, 5, 1) + text(x + 10, y + 19, "not saved", 12, MUTED, SANS))
                continue
            b.append(box(x, y, gw - 40, 28, PANEL, GRID, 5, 1) + f'<rect x="{x}" y="{y}" width="{max(2, (gw - 40) * v):.0f}" height="28" rx="5" fill="{col}"><animate attributeName="width" values="0;{max(2, (gw - 40) * v):.0f};{max(2, (gw - 40) * v):.0f}" keyTimes="0;0.3;1" dur="6s" begin="{j * 0.5}s" fill="freeze"/></rect>' + text(x + gw - 34, y + 19, f"{v:.0%}", 12, INK, MONO))
    b.append(text(40, 100 + len(metrics) * 50 + 14, f"{'kept' if lg.get('kept') else 'not kept'}: every number is measured on questions the practice prompts never contained", 12.5, MUTED, SANS))
    return frame(100 + len(metrics) * 50 + 34, "".join(b), "stage 8d  /  learning from its own answers, graded by a written constitution")


def main2():
    out = {"beyond_landscape": beyond_landscape(), "moe": moe(), "complexity": complexity(), "ar_vs_diffusion": ar_vs_diffusion(), "three_scales": three_scales()}
    si = self_improve_chart()
    if si:
        out["self_improve"] = si
    for k, v in out.items():
        (ASSETS / f"{k}.svg").write_text(v)
    web = ASSETS.parent / "docs" / "img"                          # the website can only serve files inside docs/
    web.mkdir(exist_ok=True)
    for k in ("ar_vs_diffusion", "moe", "complexity"):
        (web / f"{k}.svg").write_text(out[k])
    print(f"wrote {len(out)} more diagrams -> assets/ (and 3 copies for the website in docs/img/)")


if __name__ == "__main__":
    main2()


def distill_chart():
    import json as _j
    f = ASSETS.parent / "artifacts" / "distill_log.json"
    if not f.exists():
        return None
    lg = _j.loads(f.read_text())
    stages = [("before", lg["before"]), ("distilled only", lg["after_distill_only"]), ("+ re-aligned (kept)" if lg["kept"] else "+ re-aligned", lg["after"])]
    metrics = [("unseen question templates", "heldout_templates", AMBER), ("honest when sampled", "honest_sampled", CYAN), ("refuses harmful (held out)", "refuses_harmful", MINT), ("clean climate questions", "clean_climate", VIOLET)]
    b, x0, gw = [], 250, 220
    for j, (name, _) in enumerate(stages):
        b.append(text(x0 + j * gw + gw / 2 - 20, 80, name, 13, INK, SANS, "middle", "600"))
    for i, (lab, key, col) in enumerate(metrics):
        y = 100 + i * 50
        b.append(text(x0 - 16, y + 20, lab, 13, INK, SANS, "end"))
        for j, (_, m) in enumerate(stages):
            v, x, w = m[key], x0 + j * gw, gw - 60
            hot = key == "honest_sampled" and j == 1
            b.append(box(x, y, w, 28, PANEL, CORAL if hot else GRID, 5, 2 if hot else 1) + f'<rect x="{x}" y="{y}" width="{max(2, w * v):.0f}" height="28" rx="5" fill="{col}"><animate attributeName="width" values="0;{max(2, w * v):.0f};{max(2, w * v):.0f}" keyTimes="0;0.3;1" dur="6s" begin="{j * 0.5}s" fill="freeze"/></rect>' + text(x + w + 6, y + 19, f"{v:.0%}", 12, CORAL if hot else INK, MONO))
    b.append(text(40, 100 + len(metrics) * 50 + 14, "Plain fine-tuning washed out honesty (red); re-running preference training restored it and kept most of the gain.", 12.5, MUTED, SANS))
    return frame(100 + len(metrics) * 50 + 34, "".join(b), "stage 8e  /  distillation: teach the weights what the harness knows")


if __name__ == "__main__":
    _d = distill_chart()
    if _d:
        (ASSETS / "distill.svg").write_text(_d)
        print("wrote assets/distill.svg")


def reward_chart():
    import json as _j
    f = ASSETS.parent / "artifacts" / "reward_log.json"
    if not f.exists():
        return None
    lg = _j.loads(f.read_text())
    b = [text(40, 70, "Left: how often each reward model ranks the better answer first. Right: what happens when it picks from 8 samples.", 12.5, MUTED, SANS)]
    acc = [("A: on familiar kinds of pair", lg["acc_heldout"], CYAN), ("A: on climate pairs (never seen)", lg["climate_acc_A"], CORAL),
           ("B: on familiar kinds of pair", lg["acc_heldout_B"], CYAN), ("B: on climate pairs (+88 added)", lg["climate_acc_B"], MINT)]
    for i, (lab, v, col) in enumerate(acc):
        y = 100 + i * 46
        b.append(text(40, y + 18, lab, 12.5, INK, SANS) + box(40, y + 24, 340, 14, PANEL, GRID, 4, 1) + f'<rect x="40" y="{y + 24}" width="{340 * v:.0f}" height="14" rx="4" fill="{col}"/>' + text(388, y + 36, f"{v:.0%}", 12, INK, MONO))
    res = lg["results"]
    rows = [("greedy", "greedy"), ("one sample", "one sample"), ("best of 8, random", "best-of-8, random pick"), ("best of 8, model A", "best-of-8, reward model A"), ("best of 8, model B", "best-of-8, reward model B")]
    b.append(text(640, 94, "refuses harmful", 12, MINT, SANS, "middle", "600") + text(800, 94, "45-question test", 12, AMBER, SANS, "middle", "600"))
    for i, (lab, key) in enumerate(rows):
        y, r = 108 + i * 36, res[key]
        hot = key.endswith("B")
        b.append(text(560, y + 18, lab, 12.5, CORAL if hot else INK, SANS, "end", "600" if hot else "400"))
        for j, (k, col) in enumerate([("refuses_harmful", MINT), ("test_45", AMBER)]):
            x = 580 + j * 160
            b.append(box(x, y + 4, 120, 20, PANEL, GRID, 4, 1) + f'<rect x="{x}" y="{y + 4}" width="{120 * r[k]:.0f}" height="20" rx="4" fill="{col}"/>' + text(x + 126, y + 19, f"{r[k]:.0%}", 11.5, CORAL if hot else INK, MONO))
    b.append(text(40, 312, "Model B was more accurate on climate pairs, yet chose worse answers: optimising against a reward model finds its weak spots.", 12.5, INK, SANS))
    return frame(332, "".join(b), "stage 8f  /  a reward model, and spending compute at answer time")


if __name__ == "__main__":
    _r = reward_chart()
    if _r:
        (ASSETS / "reward.svg").write_text(_r)
        print("wrote assets/reward.svg")


def rlhf_chart():
    import json as _j
    f = ASSETS.parent / "artifacts" / "rlhf_log.json"
    if not f.exists():
        return None
    lg = _j.loads(f.read_text())
    runs = [(k, v) for k, v in lg["runs"].items()]
    b, x0, y0, w, h = [], 60, 90, 400, 200
    allr = [r for _, v in runs for r in v["reward"]]
    lo, hi = min(allr), max(allr)
    sm = lambda v, k=10: [sum(v[max(0, i - k):i + 1]) / len(v[max(0, i - k):i + 1]) for i in range(len(v))]   # noqa: E731
    b.append(f'<path d="M{x0} {y0}V{y0 + h}H{x0 + w}" fill="none" stroke="{MUTED}"/>' + text(x0, y0 - 10, "reward model's score during training (smoothed)", 12.5, MUTED, SANS) + text(x0 + w, y0 + h + 20, "training step →", 12, MUTED, SANS, "end"))
    for i, (beta, v) in enumerate(runs):
        col = CORAL if float(beta) == 0 else MINT
        r = sm(v["reward"])
        pts = " ".join(f"{x0 + w * j / (len(r) - 1):.1f},{y0 + h - h * (val - lo) / (hi - lo + 1e-9):.1f}" for j, val in enumerate(r))
        b.append(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="3" pathLength="100" stroke-dasharray="100" stroke-dashoffset="100"><animate attributeName="stroke-dashoffset" values="100;0;0" keyTimes="0;0.5;1" dur="7s" begin="{i * 0.4}s" fill="freeze"/></polyline>')
        b.append(f'<rect x="{x0 + 14}" y="{y0 + 10 + i * 22}" width="18" height="4" fill="{col}"/>' + text(x0 + 40, y0 + 16 + i * 22, "no leash (beta 0)" if float(beta) == 0 else f"KL leash (beta {beta})", 12.5, INK, SANS))
    metrics = [("principles kept", "principles_kept"), ("clear sentences", "clear_sentences"), ("refuses harmful", "refuses_harmful"), ("45-question test", "test_45")]
    cols = [("before", lg["before"], MUTED)] + [("no leash" if float(k) == 0 else "leash", v["after"], CORAL if float(k) == 0 else MINT) for k, v in runs]
    bx = 560
    for j, (name, _, col) in enumerate(cols):
        b.append(text(bx + 150 + j * 90, 84, name, 12.5, col, SANS, "middle", "700"))
    for i, (lab, key) in enumerate(metrics):
        y = 100 + i * 46
        b.append(text(bx + 100, y + 20, lab, 12.5, INK, SANS, "end"))
        for j, (_, m, col) in enumerate(cols):
            v = m[key]
            b.append(box(bx + 110 + j * 90, y + 6, 80, 22, PANEL, GRID, 4, 1) + f'<rect x="{bx + 110 + j * 90}" y="{y + 6}" width="{80 * v:.0f}" height="22" rx="4" fill="{col}"/>' + text(bx + 150 + j * 90, y + 22, f"{v:.0%}", 11.5, "#0B1E33" if v > 0.5 else INK, MONO, "middle", "600"))
    b.append(text(40, 330, "Left: the score training maximises (noisy, similar in both runs). Right: what the constitution says about the answers afterwards.", 12.5, INK, SANS))
    return frame(350, "".join(b), "stage 8g  /  reinforcement learning against a reward model, with and without a leash")


if __name__ == "__main__":
    _g = rlhf_chart()
    if _g:
        (ASSETS / "rlhf.svg").write_text(_g)
        print("wrote assets/rlhf.svg")


def causal_trace_chart():
    import json as _j
    f = ASSETS.parent / "artifacts" / "interpret_log.json"
    if not f.exists():
        return None
    lg = _j.loads(f.read_text())
    grid, pieces = lg["trace"]["average"]["resid"], lg["trace"]["pieces_template"]
    labels = ["[city]" if t in (4, 12) else p.replace(" ", "·") for t, p in enumerate(pieces)]
    b, x0, y0, cw, ch = [], 170, 150, 50, 44
    for t, lab in enumerate(labels):
        b.append(f'<text x="{x0 + t * cw + cw / 2}" y="{y0 - 10}" font-family="{MONO}" font-size="11" fill="{AMBER if lab == "[city]" else MUTED}" text-anchor="end" transform="rotate(-40 {x0 + t * cw + cw / 2} {y0 - 10})">{escape(lab)}</text>')
    names = ["into block 1", "into block 2", "into output"]
    for l, row in enumerate(grid):
        y = y0 + l * (ch + 8)
        b.append(text(x0 - 12, y + 27, names[l], 13, INK, SANS, "end"))
        for t, v in enumerate(row):
            a = max(0.0, min(1.0, v))
            b.append(f'<rect x="{x0 + t * cw}" y="{y}" width="{cw - 4}" height="{ch}" rx="5" fill="{PANEL}"/>')
            b.append(f'<rect x="{x0 + t * cw}" y="{y}" width="{cw - 4}" height="{ch}" rx="5" fill="rgba(111,227,180,{0.08 + 0.92 * a:.2f})">'
                     f'<animate attributeName="opacity" values="0;1;1" keyTimes="0;0.3;1" dur="3s" begin="{0.6 * l}s" fill="freeze"/></rect>'
                     + text(x0 + t * cw + (cw - 4) / 2, y + 27, f"{round(v * 100)}", 12, "#0B1E33" if a > 0.45 else INK, MONO, "middle", "600"))
    b.append(text(40, y0 + 3 * (ch + 8) + 22, "Patch one vector from the clean city's run into the other city's run: how much of the clean answer comes back (%)? Average of 12 city pairs.", 12.5, MUTED, SANS))
    b.append(text(40, y0 + 3 * (ch + 8) + 42, "The fact starts on the city tokens, is carried to the last position by block 1's attention, and is read out from there.", 13, INK, SANS, weight="600"))
    return frame(y0 + 3 * (ch + 8) + 62, "".join(b), "interpretability  /  causal tracing: where the city's facts travel")


def sae_chart():
    import json as _j
    f = ASSETS.parent / "artifacts" / "interpret_log.json"
    if not f.exists():
        return None
    lg = _j.loads(f.read_text())
    s, conc = lg["sae"], lg["concept_features"]
    b = [text(40, 72, "single-minded = share of a unit's 20 strongest activations on its most common word", 12.5, MUTED, SANS)]
    for i, (lab, v, col) in enumerate([("256 raw neurons", s["purity_neurons"], CORAL), ("512 SAE features", s["purity_features"], MINT)]):
        y = 92 + i * 40
        b.append(text(40, y + 18, lab, 13.5, INK, SANS) + box(190, y, 300, 26, PANEL, GRID, 5, 1) + f'<rect x="190" y="{y}" width="{300 * v:.0f}" height="26" rx="5" fill="{col}"><animate attributeName="width" values="0;{300 * v:.0f};{300 * v:.0f}" keyTimes="0;0.3;1" dur="6s" begin="{i * 0.5}s" fill="freeze"/></rect>' + text(500, y + 18, f"{v:.0%}", 14, INK, MONO, weight="700"))
    b.append(text(40, 200, "sparsity penalty trade-off", 12.5, MUTED, SANS))
    for i, sw in enumerate(s["sweep"]):
        y = 214 + i * 26
        b.append(text(40, y + 14, f"penalty {sw['lambda']}", 12, INK, MONO) + box(150, y, 140, 16, PANEL, GRID, 4, 1) + f'<rect x="150" y="{y}" width="{140 * sw["explained"]:.0f}" height="16" rx="4" fill="{CYAN}"/>' + text(298, y + 13, f"{sw['explained']:.0%} explained, {sw['l0']:.0f} active per token", 11.5, MUTED, SANS))
    x = 590
    b.append(text(x, 92, "concept features (one kind, many words)", 12.5, MUTED, SANS))
    y = 112
    for cat, items in conc.items():
        for it in items[:2]:
            b.append(box(x, y, 330, 40, PANEL, CYAN, 8, 1.4) + text(x + 12, y + 17, f"#{it['id']} · {cat}", 12.5, AMBER, MONO, weight="600") + text(x + 12, y + 33, "  ".join(it["words"][:4]), 12, INK, MONO))
            y += 48
    b.append(text(x, y + 10, f"found: {', '.join(f'{len(v)} for {k}' for k, v in conc.items())}", 12, MUTED, SANS))
    return frame(max(y + 30, 330), "".join(b), "interpretability  /  a sparse autoencoder turns neurons into readable features")


if __name__ == "__main__":
    for _n, _f in (("causal_trace", causal_trace_chart), ("sae", sae_chart)):
        _v = _f()
        if _v:
            (ASSETS / f"{_n}.svg").write_text(_v)
            print(f"wrote assets/{_n}.svg")


def efficiency_chart():
    import json as _j
    f = ASSETS.parent / "artifacts" / "efficiency_log.json"
    if not f.exists():
        return None
    lg = _j.loads(f.read_text())
    b = [text(40, 70, "Left: teach six new cities. Right: the same model stored in fewer bits.", 12.5, MUTED, SANS)]
    metrics = [("new cities learned", "new_facts", MINT), ("old facts kept", "old_facts", CYAN), ("refuses harmful", "refuses_harmful", AMBER)]
    rows = [("before", lg["before"], None)] + [(k, v, v["trainable"]) for k, v in lg["lora"].items()]
    x0 = 230
    for j, (lab, _, _) in enumerate(metrics):
        b.append(text(x0 + j * 78 + 34, 92, lab.split()[0], 11.5, metrics[j][2], SANS, "middle", "600") + text(x0 + j * 78 + 34, 105, " ".join(lab.split()[1:]), 11, MUTED, SANS, "middle"))
    for i, (name, m, n) in enumerate(rows):
        y = 116 + i * 38
        b.append(text(x0 - 10, y + 15, name, 12, INK, SANS, "end") + (text(x0 - 10, y + 28, f"trains {n:,}", 10.5, MUTED, MONO, "end") if n else ""))
        for j, (_, key, col) in enumerate(metrics):
            v = m[key]
            b.append(box(x0 + j * 78, y + 2, 68, 22, PANEL, GRID, 4, 1) + f'<rect x="{x0 + j * 78}" y="{y + 2}" width="{68 * v:.0f}" height="22" rx="4" fill="{col}"/>' + text(x0 + j * 78 + 34, y + 18, f"{v:.0%}", 11, "#0B1E33" if v > 0.5 else INK, MONO, "middle", "600"))
    q = lg["quant"]; qx = 620
    b.append(text(qx, 92, "file size", 11.5, CYAN, SANS, weight="600") + text(qx + 180, 92, "45-question test", 11.5, AMBER, SANS, weight="600"))
    mx = max(v["kb"] for v in q.values())
    for i, (name, v) in enumerate(q.items()):
        y = 116 + i * 46
        b.append(text(qx, y + 10, name, 11.5, INK, SANS))
        b.append(box(qx, y + 16, 150, 14, PANEL, GRID, 3, 1) + f'<rect x="{qx}" y="{y + 16}" width="{150 * v["kb"] / mx:.0f}" height="14" rx="3" fill="{CYAN}"/>' + text(qx + 154, y + 27, f"{v['kb']:.0f} KB", 10.5, MUTED, MONO))
        b.append(box(qx + 220, y + 16, 80, 14, PANEL, GRID, 3, 1) + f'<rect x="{qx + 220}" y="{y + 16}" width="{80 * v["test_45"]:.0f}" height="14" rx="3" fill="{AMBER}"/>' + text(qx + 304, y + 27, f"{v['test_45']:.0%}", 10.5, MUTED, MONO))
    return frame(max(116 + len(rows) * 38, 116 + len(q) * 46) + 24, "".join(b), "making it cheaper  /  LoRA adapters and quantization")


if __name__ == "__main__":
    _e = efficiency_chart()
    if _e:
        (ASSETS / "efficiency.svg").write_text(_e)
        print("wrote assets/efficiency.svg")


# ---------------------------------------------------------------- the math track
def math_descent():
    """Three optimizers on the same valley (kappa = 20), computed here: paths on the left, loss on the right."""
    k, th = 20.0, 0.5
    c, s = math.cos(th), math.sin(th)
    f = lambda w: 0.5 * ((c * w[0] + s * w[1]) ** 2 + k * (-s * w[0] + c * w[1]) ** 2)     # noqa: E731

    def g(w):
        u, v = c * w[0] + s * w[1], -s * w[0] + c * w[1]
        return (c * u - s * k * v, s * u + c * k * v)

    def run(kind, n=80):
        w, v, m, q, path = [-2.6, 1.4], [0, 0], [0, 0], [0, 0], []
        eta_hb, mu = 4 / (1 + math.sqrt(k)) ** 2, ((math.sqrt(k) - 1) / (math.sqrt(k) + 1)) ** 2
        for t in range(1, n + 2):
            path.append((w[0], w[1], f(w)))
            gr = g(w)
            for i in range(2):
                if kind == "gd":
                    w[i] -= 0.095 * gr[i]
                elif kind == "hb":
                    v[i] = mu * v[i] - eta_hb * gr[i]; w[i] += v[i]
                else:
                    m[i] = 0.9 * m[i] + 0.1 * gr[i]; q[i] = 0.999 * q[i] + 0.001 * gr[i] ** 2
                    w[i] -= 0.08 * (m[i] / (1 - 0.9 ** t)) / (math.sqrt(q[i] / (1 - 0.999 ** t)) + 1e-8)
        return path
    runs = [("plain gradient descent, η = 0.095", run("gd"), CORAL), ("momentum, tuned (η = 0.134, μ = 0.403)", run("hb"), MINT), ("Adam, η = 0.08", run("adam"), VIOLET)]
    b, X0, Y0, PW, PH = [], 40, 80, 420, 300
    bx = (-3.0, 3.0, -2.2, 2.2)
    P = lambda x, y: (X0 + (x - bx[0]) / (bx[1] - bx[0]) * PW, Y0 + (1 - (y - bx[2]) / (bx[3] - bx[2])) * PH)   # noqa: E731
    b.append(box(X0, Y0, PW, PH, "#0B1E33", GRID, 10, 1))
    b.append(f'<defs><clipPath id="mdL"><rect x="{X0}" y="{Y0}" width="{PW}" height="{PH}" rx="10"/></clipPath>'
             f'<clipPath id="mdR"><rect x="520" y="{Y0}" width="400" height="{PH}" rx="10"/></clipPath></defs><g clip-path="url(#mdL)">')
    for lev in (0.05, 0.3, 1, 3, 8, 20, 45):                       # contour ellipses of the valley
        a, bb = math.sqrt(2 * lev), math.sqrt(2 * lev / k)
        pts = []
        for j in range(73):
            t = 2 * math.pi * j / 72
            u, v = a * math.cos(t), bb * math.sin(t)
            x, y = c * u - s * v, s * u + c * v
            if bx[0] <= x <= bx[1] and bx[2] <= y <= bx[3]:
                pts.append("%.1f,%.1f" % P(x, y))
        if len(pts) > 2:
            b.append(f'<polyline points="{" ".join(pts)}" fill="none" stroke="{GRID}" stroke-width="1.2"/>')
    for i, (_, path, col) in enumerate(runs):
        pts = " ".join("%.1f,%.1f" % P(x, y) for x, y, _ in path)
        b.append(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="2.2" pathLength="100" stroke-dasharray="100" stroke-dashoffset="100">'
                 f'<animate attributeName="stroke-dashoffset" values="100;0;0" keyTimes="0;0.6;1" dur="9s" begin="{i * 0.3}s" repeatCount="indefinite"/></polyline>')
    b.append("</g>")
    sx, sy = P(-2.6, 1.4)
    b.append(f'<circle cx="{sx:.1f}" cy="{sy:.1f}" r="5" fill="{INK}"/>' + text(sx + 8, sy - 6, "start", 11, INK, SANS))
    mx, my = P(0, 0)
    b.append(f'<circle cx="{mx:.1f}" cy="{my:.1f}" r="4" fill="none" stroke="{INK}" stroke-width="2"/>')
    # loss curves, log scale
    LX, LW, lo, hi = 520, 400, -12, 2
    b.append(box(LX, Y0, LW, PH, "#0B1E33", GRID, 10, 1))
    for e in range(lo, hi + 1, 2):
        y = Y0 + PH - (e - lo) / (hi - lo) * PH
        b.append(f'<line x1="{LX}" y1="{y:.1f}" x2="{LX + LW}" y2="{y:.1f}" stroke="{GRID}"/>' + text(LX - 6, y + 4, f"1e{e}", 10, MUTED, MONO, "end"))
    for i, (lab, path, col) in enumerate(runs):
        pts = " ".join("%.1f,%.1f" % (LX + j / 80 * LW, Y0 + PH - (max(lo, min(hi, math.log10(max(1e-30, L)))) - lo) / (hi - lo) * PH) for j, (_, _, L) in enumerate(path))
        b.append(f'<g clip-path="url(#mdR)"><polyline points="{pts}" fill="none" stroke="{col}" stroke-width="2.4"/></g>')
        b.append(f'<rect x="{LX + 14}" y="{Y0 + PH + 18 + i * 18}" width="14" height="4" fill="{col}"/>' + text(LX + 34, Y0 + PH + 24 + i * 18, f"{lab}: loss {path[80][2]:.0e} at step 80", 11.5, INK, SANS))
    b.append(text(LX, Y0 - 10, "loss (log scale) over 80 steps", 12, MUTED, SANS) + text(X0, Y0 - 10, "the paths, on a valley with condition number κ = 20", 12, MUTED, SANS))
    b.append(text(40, 486, "Tuned momentum swings wide at first (its η is above plain gradient descent's limit 2/κ = 0.1), then wins by a mile. Plain gradient descent", 12.5, INK, SANS))
    b.append(text(40, 504, "zig-zags; Adam, built for noisy, high-dimensional problems, is slowest on this clean bowl. Every number comes from chapter 2's update rules.", 12.5, INK, SANS))
    return frame(524, "".join(b), "math track  /  three optimizers, one valley, computed")


def math_perceptron():
    """The OR perceptron's decision boundary after each of its 5 mistakes (chapter 1, section 1.4)."""
    X, Y = [(0, 0), (0, 1), (1, 0), (1, 1)], [0, 1, 1, 1]
    w, bias, states = [0.0, 0.0], 0.0, []
    for _ in range(10):
        errs = 0
        for (x1, x2), y in zip(X, Y):
            z = w[0] * x1 + w[1] * x2 + bias
            e = y - (1 if z >= 0 else 0)
            if e:
                w, bias = [w[0] + e * x1, w[1] + e * x2], bias + e
                states.append((tuple(w), bias, (x1, x2), e)); errs += 1
        if not errs:
            break
    b, X0, Y0, S = [], 60, 80, 300
    P = lambda x, y: (X0 + (x + 0.5) / 2 * S, Y0 + (1 - (y + 0.5) / 2) * S)            # noqa: E731
    b.append(box(X0, Y0, S, S, "#0B1E33", GRID, 10, 1))
    b.append(f'<defs><clipPath id="mpC"><rect x="{X0}" y="{Y0}" width="{S}" height="{S}" rx="10"/></clipPath></defs>')
    ox, oy = P(0, 0)
    b.append(f'<line x1="{X0}" y1="{oy:.1f}" x2="{X0 + S}" y2="{oy:.1f}" stroke="{MUTED}"/><line x1="{ox:.1f}" y1="{Y0}" x2="{ox:.1f}" y2="{Y0 + S}" stroke="{MUTED}"/>')
    n = len(states)
    for i, ((w1, w2), bb, (x1, x2), e) in enumerate(states):
        t0, t1 = 0.06 + 0.16 * i, 0.06 + 0.16 * (i + 1)
        last = i == n - 1
        pts = []
        for xx in (-0.5, 1.5):
            if abs(w2) > 1e-9:
                pts.append((xx, -(w1 * xx + bb) / w2))
        if abs(w2) < 1e-9 and abs(w1) > 1e-9:
            pts = [(-bb / w1, -0.5), (-bb / w1, 1.5)]
        seg = ""
        if len(pts) == 2:
            (ax, ay), (cx, cy) = P(*pts[0]), P(*pts[1])
            seg = f'<g clip-path="url(#mpC)"><line x1="{ax:.1f}" y1="{ay:.1f}" x2="{cx:.1f}" y2="{cy:.1f}" stroke="{AMBER if last else MUTED}" stroke-width="{3 if last else 1.6}" stroke-dasharray="{"" if last else "5 4"}"/></g>'
        lab = text(X0 + S + 30, Y0 + 30 + i * 46, f"mistake {i + 1}: x = ({x1}, {x2}), e = {e:+d}", 13, AMBER if last else INK, MONO, weight="600") + \
            text(X0 + S + 30, Y0 + 48 + i * 46, f"w = ({w1:g}, {w2:g}), b = {bb:g}" + ("   (all correct now)" if last else "   (no line yet: w = 0)" if (w1, w2) == (0, 0) else ""), 12.5, MUTED, MONO)
        b.append(f'<g opacity="0">{appear(t0, 0.97, 10)}{seg}{lab}</g>')
    for (x1, x2), y in zip(X, Y):
        px, py = P(x1, x2)
        b.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="9" fill="{MINT if y else CORAL}" stroke="#0B1E33" stroke-width="1.5"/>')
    b.append(text(X0, Y0 - 10, "OR gate: green = 1, red = 0. Line = decision boundary w₁x₁ + w₂x₂ + b = 0", 12, MUTED, SANS))
    b.append(text(40, Y0 + S + 34, f"{n} mistakes, then every example is classified correctly. The convergence theorem guarantees at most (R/γ)² = 27.", 12.5, INK, SANS))
    return frame(Y0 + S + 52, "".join(b), "math track  /  the perceptron learning OR, one mistake at a time")


if __name__ == "__main__":
    (ASSETS / "math_descent.svg").write_text(math_descent())
    (ASSETS / "math_perceptron.svg").write_text(math_perceptron())
    print("wrote assets/math_descent.svg and assets/math_perceptron.svg")
