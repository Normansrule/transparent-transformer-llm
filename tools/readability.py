"""
How hard is each page to read? Prints the Flesch-Kincaid grade level of the prose in every lesson page
(code, tables, links and markup left out). Grade 8 is plain English; most newspapers are written at about 9 to 11.
Run:  python tools/readability.py            all pages, hardest first
      python tools/readability.py --check    fail if a lesson or advanced page is above the target
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PAGES = sorted([*ROOT.glob("stages/*/README.md"), *ROOT.glob("advanced/*.md"), ROOT / "README.md", ROOT / "START_HERE.md"])
TARGET = 8.0                      # grade level every lesson and advanced page must stay under


def prose(md: str) -> str:
    md = re.sub(r"```.*?```", " ", md, flags=re.S)                                   # code
    md = re.sub(r"<!-- RUN:.*?<!-- /RUN -->|<!-- QUIZ -->.*?<!-- /QUIZ -->|<details.*?</details>", " ", md, flags=re.S)
    md = re.sub(r"<[^>]+>|!\[[^\]]*\]\([^)]*\)|`[^`]*`|\$`[^`]*`\$", " ", md)          # markup, images, inline code, maths
    md = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", md)                                   # [text](link) -> text
    md = re.sub(r"&[a-z]+;|<!--.*?-->", " ", md, flags=re.S)                          # entities, comments
    lines = [l.lstrip("> ").strip() for l in md.splitlines()]
    lines = [l for l in lines if l and not l.startswith(("|", "#", "[!", "<", "←", "go deeper"))]
    return " ".join(l.lstrip("-* ").strip() for l in lines)


def syllables(word: str) -> int:
    w = word.lower().strip(".,;:!?()\"'")
    if not w:
        return 0
    groups = re.findall(r"[aeiouy]+", w)
    n = len(groups) - (1 if w.endswith("e") and len(groups) > 1 and not w.endswith(("le", "ee")) else 0)
    return max(1, n)


def grade(text: str) -> tuple[float, int, float]:
    """(Flesch-Kincaid grade, words, average words per sentence). The grade is the number of years of school a reader
    needs: 0.39 x words per sentence + 11.8 x syllables per word - 15.59. Syllables are estimated by counting vowel
    groups, so treat single numbers as approximate and compare pages with each other."""
    sentences = [s for s in re.split(r"(?<=[.!?])\s+", text) if re.search(r"[A-Za-z]", s)]
    words = re.findall(r"[A-Za-z][A-Za-z'-]*", text)
    if not words or not sentences:
        return 0.0, 0, 0.0
    wps = len(words) / len(sentences)
    spw = sum(syllables(w) for w in words) / len(words)
    return 0.39 * wps + 11.8 * spw - 15.59, len(words), wps


def report() -> list[tuple[str, float, int, float]]:
    rows = [(str(p.relative_to(ROOT)), *grade(prose(p.read_text()))) for p in PAGES if p.exists()]
    return sorted(rows, key=lambda r: -r[1])


if __name__ == "__main__":
    rows = report()
    print(f"{'page':<50}{'grade':>7}{'words':>8}{'words/sentence':>16}")
    for name, g, n, wps in rows:
        print(f"{name:<50}{g:>7.1f}{n:>8,}{wps:>16.1f}")
    print(f"\naverage grade {sum(r[1] for r in rows) / len(rows):.1f}  (target: every page under {TARGET})")
    if "--check" in sys.argv and any(g > TARGET for _, g, _, _ in rows):
        sys.exit(f"pages above grade {TARGET}: " + ", ".join(n for n, g, _, _ in rows if g > TARGET))
