"""
BUILD EVERYTHING DERIVED FROM THE angles/ PAGES
===============================================
Run:  python tools/make_angles.py

The twelve pages in angles/ are the single source of truth. This script reads them and writes:

    angles/README.md       the idea x lens matrix (between the MATRIX markers)
    angles/REFERENCES.md   every reference on every page, grouped by lens, de-duplicated, with the pages that cite it
    docs/angles.js         the same pages as HTML for the angles explorer (docs/angles.html), plus measured numbers
    assets/angles_prism.svg  the README figure: one equation, many fields
"""
from __future__ import annotations

import html
import json
import re
from collections import OrderedDict, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ANG = ROOT / "angles"
REPO = "https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm"
SITE = "https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/"

IDS = ["tokens", "embeddings", "prediction", "softmax", "attention", "mlp",
       "residual", "descent", "backprop", "alignment", "sampling", "scale"]

# emoji -> (short name, colour). Order = column order of the matrix.
LENSES = OrderedDict([
    ("🗣", ("plain words", "#DCE9F5")),
    ("📐", ("geometry and calculus", "#5CC8FF")),
    ("🎲", ("probability and statistics", "#6FE3B4")),
    ("📡", ("information theory", "#FFB238")),
    ("⚛", ("physics", "#FF6F61")),
    ("💹", ("economics and choice", "#F4D35E")),
    ("🎛", ("control and optimisation", "#9AD0FF")),
    ("🧠", ("brain and mind", "#FF9AC1")),
    ("🔤", ("language", "#C9A7FF")),
    ("💻", ("computing and hardware", "#7FE0E0")),
    ("🕸", ("graphs", "#B8F28B")),
    ("🌍", ("energy and society", "#8BD17C")),
    ("🏛", ("history", "#D9B38C")),
    ("⚖", ("the critics", "#FF8A65")),
    ("🔬", ("measured here", "#FFFFFF")),
    ("🧩", ("misconceptions", "#A0AEC0")),
])
SPECIAL = {"🔗": "meet", "✅": "check", "📚": "refs"}


def lens_of(text: str):
    t = text.strip().replace("️", "")
    for e in list(LENSES) + list(SPECIAL):
        if t.startswith(e):
            return e, t[len(e):].strip()
    return None, t


# ----------------------------------------------------------------------------- page parsing
def parse_page(path: Path) -> dict:
    lines = path.read_text().splitlines()
    title = next(l for l in lines if l.startswith("# "))[2:].replace("🔭", "").strip()
    num, name = [s.strip() for s in title.split("·", 1)]
    sentence = next(l for l in lines if l.startswith("> **In one sentence:**"))[len("> **In one sentence:**"):].strip()
    i = lines.index("```math")
    j = lines.index("```", i + 1)
    eq = "\n".join(lines[i + 1:j])
    glance = []
    k = j + 1
    while k < len(lines) and not lines[k].startswith("| lens"):
        k += 1
    for l in lines[k + 2:]:
        if not l.startswith("|"):
            break
        cells = [c.strip() for c in l.strip("|").split("|")]
        e, rest = lens_of(cells[0])
        glance.append({"lens": e, "label": rest, "text": cells[1]})
    sections, cur = [], None
    for l in lines:
        if l.startswith("## "):
            e, t = lens_of(l[3:])
            cur = {"lens": e, "title": t, "body": []}
            sections.append(cur)
        elif l.startswith("<sub>") and cur is not None and l.endswith("</sub>"):
            continue
        elif cur is not None:
            cur["body"].append(l)
    refs = []
    for s in sections:
        if s["lens"] == "📚":
            for l in s["body"]:
                m = re.match(r"^(\d+)\. (\S+) \*\*(\w+)\*\* · (.*)$", l)
                if m:
                    e, _ = lens_of(m.group(2))
                    refs.append({"n": int(m.group(1)), "lens": e, "kind": m.group(3), "text": m.group(4)})
    return {"file": path.name, "num": int(num), "name": name, "sentence": sentence, "eq": eq,
            "glance": glance, "sections": sections, "refs": refs}


# ----------------------------------------------------------------------------- tiny markdown -> HTML
def link_target(url: str, page_file: str) -> str:
    if url.startswith(SITE):
        rest = url[len(SITE):]
        return rest if not rest.startswith("angles.html") else rest[len("angles.html"):] or "#"
    if url.startswith(("http://", "https://", "mailto:", "#")):
        return url
    path, _, anc = url.partition("#")
    if re.fullmatch(r"\d\d-[\w-]+\.md", path):                       # another angles page -> in-app link
        return "#" + IDS[int(path[:2]) - 1]
    if path == "README.md":
        return "#"
    full = (Path("angles") / path).as_posix()
    parts = []
    for p in full.split("/"):
        if p == "..":
            parts.pop()
        elif p and p != ".":
            parts.append(p)
    full = "/".join(parts)
    kind = "tree" if url.endswith("/") or "." not in parts[-1] else "blob"
    return f"{REPO}/{kind}/main/{full}" + (f"#{anc}" if anc else "")


def inline(s: str, page_file: str) -> str:
    keep = []

    def stash(h):
        keep.append(h)
        return f"\x00{len(keep) - 1}\x00"

    s = re.sub(r"\$`(.+?)`\$", lambda m: stash(f'<span class="m">{html.escape(m.group(1))}</span>'), s)
    s = re.sub(r"`([^`]+)`", lambda m: stash(f"<code>{html.escape(m.group(1))}</code>"), s)
    raw = s.lstrip().startswith("<")
    if not raw:
        s = html.escape(s, quote=False)

    def link(m):
        text, url = m.group(1), m.group(2)
        tgt = link_target(url, page_file)
        ext = ' target="_blank" rel="noopener"' if tgt.startswith("http") else ""
        return f'<a href="{html.escape(tgt)}"{ext}>{text}</a>'

    s = re.sub(r"\[([^\]]+)\]\(((?:[^()\s]|\([^()]*\))+)\)", link, s)
    s = s.replace('src="../', 'src="https://raw.githubusercontent.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/main/')
    s = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", s)
    s = re.sub(r"(?<![\w*])\*([^*\s][^*]*?)\*(?![\w*])", r"<i>\1</i>", s)
    s = re.sub(r"\x00(\d+)\x00", lambda m: keep[int(m.group(1))], s)
    return s


def md_to_html(lines: list[str], page_file: str) -> str:
    out, i = [], 0
    while i < len(lines):
        l = lines[i]
        if not l.strip():
            i += 1
            continue
        if l.startswith("```math"):
            j = lines.index("```", i + 1)
            out.append(f'<div class="m d">{html.escape(chr(10).join(lines[i + 1:j]))}</div>')
            i = j + 1
        elif l.startswith("```"):
            j = lines.index("```", i + 1)
            out.append(f"<pre>{html.escape(chr(10).join(lines[i + 1:j]))}</pre>")
            i = j + 1
        elif l.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                rows.append([c.strip() for c in lines[i].strip().strip("|").split("|")])
                i += 1
            head, body = rows[0], [r for r in rows[1:] if not all(set(c) <= set(":- ") for c in r)]
            t = "<table><thead><tr>" + "".join(f"<th>{inline(c, page_file)}</th>" for c in head) + "</tr></thead><tbody>"
            t += "".join("<tr>" + "".join(f"<td>{inline(c, page_file)}</td>" for c in r) + "</tr>" for r in body)
            out.append(t + "</tbody></table>")
        elif re.match(r"^- ", l):
            items = []
            while i < len(lines) and re.match(r"^- ", lines[i]):
                items.append(lines[i][2:])
                i += 1
            out.append("<ul>" + "".join(f"<li>{inline(x, page_file)}</li>" for x in items) + "</ul>")
        elif re.match(r"^\d+\. ", l):
            items = []
            while i < len(lines) and re.match(r"^\d+\. ", lines[i]):
                items.append(re.sub(r"^\d+\. ", "", lines[i]))
                i += 1
            out.append("<ol>" + "".join(f"<li>{inline(x, page_file)}</li>" for x in items) + "</ol>")
        elif l.startswith("<details>") or l.startswith("</details>"):
            out.append(inline(l, page_file))
            i += 1
        else:
            para = []
            while i < len(lines) and lines[i].strip() and not re.match(r"^(\||- |\d+\. |```|<details>|</details>)", lines[i]):
                para.append(lines[i])
                i += 1
            out.append(f"<p>{inline(' '.join(para), page_file)}</p>")
    return "\n".join(out)


# ----------------------------------------------------------------------------- outputs
def matrix_md(pages) -> str:
    used = [e for e in LENSES if any(s["lens"] == e for p in pages for s in p["sections"])]
    head = "| idea | " + " | ".join(e + "️" if e in "🗣⚛🎛🕸🏛⚖" else e for e in used) + " |"
    sep = "|---|" + ":-:|" * len(used)
    rows = []
    for p in pages:
        have = {s["lens"] for s in p["sections"]}
        cells = ["●" if e in have else "" for e in used]
        rows.append(f"| [{p['num']} · {p['name']}]({p['file']}) | " + " | ".join(cells) + " |")
    legend = " · ".join(f"{e}{chr(0xFE0F) if e in '🗣⚛🎛🕸🏛⚖' else ''} {LENSES[e][0]}" for e in used)
    n = sum(1 for p in pages for s in p["sections"] if s["lens"] in LENSES)
    return "\n".join([head, sep, *rows, "", f"<sub>{legend}</sub>", "",
                      f"<sub>{len(pages)} ideas, {len(used)} lenses, {n} lens sections. Generated by `tools/make_angles.py`.</sub>"])


def references_md(pages) -> tuple[str, int]:
    seen = OrderedDict()
    for p in pages:
        for r in p["refs"]:
            m = re.search(r"\]\((https?://[^)\s]+(?:\([^)]*\)[^)\s]*)?)\)", r["text"])
            key = m.group(1) if m else re.sub(r"\W+", " ", r["text"].lower())[:80]
            if key not in seen:
                seen[key] = {**r, "pages": []}
            if p["num"] not in seen[key]["pages"]:
                seen[key]["pages"].append(p["num"])

    def year(r):
        m = re.search(r"\((\d{4})\)", r["text"])
        return int(m.group(1)) if m else 9999

    by_lens = defaultdict(list)
    for r in seen.values():
        by_lens[r["lens"]].append(r)
    kinds = defaultdict(int)
    for r in seen.values():
        kinds[r["kind"]] += 1
    out = ["# 📚 Every reference, by angle", "",
           f"<sub>[🔭 All angles](README.md) · generated from the twelve pages by `tools/make_angles.py`</sub>", "",
           f"**{len(seen)} distinct sources** cited across the [angles](README.md) pages: "
           + ", ".join(f"{v} {k}{'s' if v != 1 else ''}" for k, v in sorted(kinds.items(), key=lambda x: -x[1]))
           + ". Each is listed once, under the lens it supports, oldest first, with the pages that cite it. "
           "Everything is in English; videos and articles are marked so you can start with whichever suits you.", "",
           "| lens | sources |", "|---|--:|"]
    for e in LENSES:
        if by_lens.get(e):
            out.append(f"| [{e}{chr(0xFE0F) if e in '🗣⚛🎛🕸🏛⚖' else ''} {LENSES[e][0]}](#{slug(e)}) | {len(by_lens[e])} |")
    for e in LENSES:
        if not by_lens.get(e):
            continue
        out += ["", f'<a id="{slug(e)}"></a>', f"## {e}{chr(0xFE0F) if e in '🗣⚛🎛🕸🏛⚖' else ''} {LENSES[e][0].capitalize()}", ""]
        for r in sorted(by_lens[e], key=year):
            pages = ", ".join(f"[{n}]({pages_file[n]})" for n in sorted(r["pages"]))
            out.append(f"- **{r['kind']}** · {r['text']} <sub>pages {pages}</sub>")
    return "\n".join(out) + "\n", len(seen)


def slug(e):
    return LENSES[e][0].replace(" ", "-")


pages_file = {}


def prism_svg(path: Path):
    W, H = 1200, 540
    rays = [("physics", "Boltzmann distribution:  p ∝ e^(−E/kT)", "#FF6F61"),
            ("probability", "maximum entropy, given the average score", "#6FE3B4"),
            ("economics", "Luce's choice axiom; the multinomial logit", "#F4D35E"),
            ("geometry", "gradient of log-sum-exp: a soft argmax", "#5CC8FF"),
            ("information", "temperature dials entropy: 1.9 → 9.5 choices", "#FFB238"),
            ("brain", "divisive normalisation in neurons", "#FF9AC1"),
            ("the critics", "a probability of text, not of truth", "#FF8A65")]
    px, py = 470, 250
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" font-family="IBM Plex Sans, Helvetica, Arial, sans-serif">',
         '<defs><linearGradient id="pg" x1="0" x2="1" y1="0" y2="1"><stop offset="0" stop-color="#2A5A8A"/><stop offset="1" stop-color="#143556"/></linearGradient>'
         '<filter id="gl"><feGaussianBlur stdDeviation="3"/></filter></defs>',
         f'<rect width="{W}" height="{H}" rx="18" fill="#0F2A47"/>',
         '<text x="40" y="52" fill="#DCE9F5" font-size="27" font-weight="700">One equation, seven angles</text>',
         '<text x="40" y="80" fill="#7FA3C7" font-size="15">Softmax was found independently by physicists, statisticians, economists and neuroscientists. Every idea in the model gets this treatment.</text>',
         '<rect x="40" y="208" width="300" height="84" rx="12" fill="#0B1E33" stroke="#DCE9F5" stroke-opacity=".5"/>',
         '<text x="58" y="240" fill="#DCE9F5" font-size="15" font-weight="700">softmax with temperature</text>',
         '<text x="58" y="272" fill="#FFB238" font-size="16.5" font-family="IBM Plex Mono, monospace">p = e^(z/T) / Σ e^(z/T)</text>',
         f'<line x1="340" y1="250" x2="{px - 34}" y2="{py}" stroke="#FFFFFF" stroke-width="5" opacity=".9"/>',
         f'<line x1="340" y1="250" x2="{px - 34}" y2="{py}" stroke="#FFFFFF" stroke-width="12" opacity=".25" filter="url(#gl)"/>']
    n = len(rays)
    y0, y1 = 120, 470
    for i, (lens, text, col) in enumerate(rays):
        ty = y0 + (y1 - y0) * i / (n - 1)
        s.append(f'<line x1="{px + 30}" y1="{py}" x2="700" y2="{ty:.0f}" stroke="{col}" stroke-width="3" opacity=".9"/>')
        s.append(f'<line x1="{px + 30}" y1="{py}" x2="700" y2="{ty:.0f}" stroke="{col}" stroke-width="9" opacity=".22" filter="url(#gl)"/>')
        s.append(f'<circle cx="700" cy="{ty:.0f}" r="5" fill="{col}"/>')
        s.append(f'<text x="716" y="{ty - 3:.0f}" fill="{col}" font-size="15" font-weight="700">{html.escape(lens)}</text>')
        s.append(f'<text x="716" y="{ty + 16:.0f}" fill="#DCE9F5" font-size="14">{html.escape(text)}</text>')
    s.append(f'<polygon points="{px},{py - 78} {px + 66},{py + 50} {px - 66},{py + 50}" fill="url(#pg)" stroke="#DCE9F5" stroke-width="2" opacity=".95"/>')
    s.append(f'<text x="{px}" y="{py + 80}" fill="#7FA3C7" font-size="13" text-anchor="middle">12 ideas × 16 lenses: angles/</text>')
    s.append(f'<text x="40" y="{H - 24}" fill="#7FA3C7" font-size="13">Measured on this model: softmax obeys the thermodynamic identity S = (U − F)/T to 3 × 10⁻¹⁴; effective choices 2^H grow from 1.9 to 9.5 as T goes from 1 to 2.</text>')
    s.append("</svg>")
    path.write_text("\n".join(s) + "\n")


def main():
    files = sorted(ANG.glob("[0-9][0-9]-*.md"))
    pages = [parse_page(f) for f in files]
    assert [p["num"] for p in pages] == list(range(1, 13)), "expected pages 01..12"
    for p in pages:
        pages_file[p["num"]] = p["file"]

    # README matrix
    readme = ANG / "README.md"
    txt = readme.read_text()
    a, b = "<!-- MATRIX -->", "<!-- /MATRIX -->"
    txt = txt[:txt.index(a) + len(a)] + "\n" + matrix_md(pages) + "\n" + txt[txt.index(b):]
    readme.write_text(txt)

    refs, n_refs = references_md(pages)
    (ANG / "REFERENCES.md").write_text(refs)

    M = json.loads((ANG / "measurements.json").read_text())
    data = {"lenses": [{"e": e, "name": n, "color": c} for e, (n, c) in LENSES.items()],
            "special": SPECIAL,
            "measured": {"ladder": [["uniform", M["prediction"]["uniform_bits"]], ["unigram", M["prediction"]["unigram_bits"]],
                                    ["bigram", M["prediction"]["bigram_bits"]], ["trigram", M["prediction"]["trigram_bits"]],
                                    ["transformer", M["prediction"]["bits_per_token"]]],
                         "compress": [["zlib", M["prediction"]["compressors_bits_per_char"]["zlib"]["after_train"]],
                                      ["lzma", M["prediction"]["compressors_bits_per_char"]["lzma"]["after_train"]],
                                      ["bz2", M["prediction"]["compressors_bits_per_char"]["bz2"]["after_train"]],
                                      ["this model", M["prediction"]["bits_per_char"]]],
                         "noise": M["gradients"]["noise_by_batch"],
                         "lens": M["prediction"]["logit_lens_bits"]},
            "pages": []}
    for p, pid in zip(pages, IDS):
        data["pages"].append({
            "id": pid, "num": p["num"], "name": p["name"], "file": p["file"],
            "sentence": inline(p["sentence"][:1].upper() + p["sentence"][1:], p["file"]), "eq": p["eq"],
            "glance": [{"lens": g["lens"], "label": g["label"], "html": inline(g["text"], p["file"])} for g in p["glance"]],
            "sections": [{"lens": s["lens"], "title": s["title"], "html": md_to_html(s["body"], p["file"])}
                         for s in p["sections"]],
        })
    js = "// generated by tools/make_angles.py from angles/*.md; do not edit by hand\nwindow.ANGLES = " + \
         json.dumps(data, ensure_ascii=False, separators=(",", ":")) + ";\n"
    (ROOT / "docs" / "angles.js").write_text(js)
    prism_svg(ROOT / "assets" / "angles_prism.svg")
    n_sec = sum(1 for p in pages for s in p["sections"] if s["lens"] in LENSES)
    print(f"{len(pages)} pages, {n_sec} lens sections, {n_refs} distinct references -> "
          f"angles/README.md, angles/REFERENCES.md, docs/angles.js ({len(js) // 1024} KB), assets/angles_prism.svg")


if __name__ == "__main__":
    main()
