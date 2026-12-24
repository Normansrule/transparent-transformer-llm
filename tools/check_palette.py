"""Contrast check for the design tokens in design/palettes.json: every text pair must reach WCAG AA (4.5:1),
large-text and non-text pairs 3:1. Run: python tools/check_palette.py"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def lum(hex_):
    h = hex_.lstrip("#")
    c = [int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    c = [v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4 for v in c]
    return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]


def ratio(a, b):
    la, lb = sorted((lum(a), lum(b)), reverse=True)
    return (la + 0.05) / (lb + 0.05)


TEXT = [("ink", "bg"), ("ink", "surface"), ("ink", "surface-2"), ("ink-2", "bg"), ("ink-2", "surface"), ("ink-2", "surface-2"),
        ("accent-ink", "bg"), ("accent-ink", "surface"), ("on-accent", "accent")]
UI = [("accent", "bg"), ("line-strong", "surface")]


def check(palettes):
    bad = []
    for name, p in palettes.items():
        for a, b in TEXT:
            if a in p and b in p and ratio(p[a], p[b]) < 4.5:
                bad.append(f"{name}: {a} on {b} = {ratio(p[a], p[b]):.2f}")
        for a, b in UI:
            if a in p and b in p and ratio(p[a], p[b]) < 3:
                bad.append(f"{name}: {a} on {b} = {ratio(p[a], p[b]):.2f} (non-text, needs 3)")
        for k, v in p.get("stations", {}).items():
            on = p.get("on-stations", {}).get(k, p["on-station"])     # per-station text colour where one dark ink does not fit
            if ratio(v, on) < 4.5:
                bad.append(f"{name}: text {on} on station {k} {v} = {ratio(v, on):.2f}")
    return bad


if __name__ == "__main__":
    pal = json.loads((ROOT / "design" / "palettes.json").read_text())
    bad = check(pal)
    for name, p in pal.items():
        print(f"{name:16s}", "  ".join(f"{a}/{b} {ratio(p[a], p[b]):.1f}" for a, b in TEXT if a in p and b in p))
    print("\n".join(bad) or "all pairs pass")
    sys.exit(1 if bad else 0)
