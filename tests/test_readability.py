"""Every lesson and advanced page stays easy to read: Flesch-Kincaid grade 8 or below (tools/readability.py)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import readability  # noqa: E402


def test_syllables_and_grade():
    assert readability.syllables("cat") == 1 and readability.syllables("table") == 2 and readability.syllables("attention") == 3
    easy, _, _ = readability.grade("The cat sat. It was warm. We ate.")
    hard, _, _ = readability.grade("Consequently, the optimisation procedure necessitates considerable computational resources "
                                   "and sophisticated architectural modifications throughout.")
    assert easy < 3 < 12 < hard


def test_prose_drops_code_and_tables():
    md = "Text here.\n\n```python\nx = 1\n```\n\n| a | b |\n|---|---|\n\n# Title\n\nMore text."
    assert readability.prose(md) == "Text here. More text."


def test_every_page_under_target():
    rows = readability.report()
    assert len(rows) >= 20
    too_hard = [(n, round(g, 1)) for n, g, _, _ in rows if g > readability.TARGET]
    assert not too_hard, f"simplify these pages (grade above {readability.TARGET}): {too_hard}"
