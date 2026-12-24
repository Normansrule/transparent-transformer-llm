"""Draw design/palettes.json as one SVG (assets/palettes.svg) for the README's Design section.
Run: python tools/make_swatches.py"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NAMES = {"blueprint": "A · Assembly line: blueprint enamel", "aurora": "B · Glass transformer: aurora", "riso": "C · Living textbook: risograph (light)",
         "riso-dark": "C · Living textbook: risograph (dark)", "forest": "Concept index: forest", "riso-angles": "C · one riso ink per teaching angle", "tracks": "Track colours A–E"}
KEYS = ["bg", "surface", "surface-2", "ink", "ink-2", "accent", "neg", "pos"]


def svg():
    pal = json.loads((ROOT / "design" / "palettes.json").read_text(encoding="utf-8"))
    rows, y = [], 16
    W = 32 + 60 * max(len([k for k in KEYS if k in p]) + len(p.get('stations', {})) for p in pal.values())
    for name, p in pal.items():
        cols = [(k, p[k]) for k in KEYS if k in p] + [(k, v) for k, v in p.get("stations", {}).items()]
        rows.append(f'<text x="16" y="{y + 14}" font-family="sans-serif" font-size="14" font-weight="700" fill="#1d0f3a">{NAMES.get(name, name)}</text>')
        x = 16
        for k, v in cols:
            rows.append(f'<rect x="{x}" y="{y + 24}" width="54" height="40" rx="8" fill="{v}" stroke="#1d0f3a" stroke-opacity="0.15"/>'
                        f'<text x="{x + 27}" y="{y + 78}" text-anchor="middle" font-family="monospace" font-size="9" fill="#1d0f3a">{k}</text>'
                        f'<text x="{x + 27}" y="{y + 89}" text-anchor="middle" font-family="monospace" font-size="9" fill="#5b4a6e">{v}</text>')
            x += 60
        y += 108
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{y}" viewBox="0 0 {W} {y}" role="img" aria-label="The colour palettes of the three concepts">'
            f'<rect width="{W}" height="{y}" rx="16" fill="#fff4ea"/>' + "".join(rows) + "</svg>\n")


if __name__ == "__main__":
    out = ROOT / "assets" / "palettes.svg"
    out.write_text(svg(), encoding="utf-8")
    print("wrote", out.relative_to(ROOT))
