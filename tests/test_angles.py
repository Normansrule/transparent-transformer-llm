"""Every number printed on the angles/ pages, re-measured on the real model (angles/measure.py)."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "angles"))
import measure  # noqa: E402


@pytest.fixture(scope="module")
def M():
    return measure.measure_all()


@pytest.mark.parametrize("page,fn", measure.CLAIMS, ids=[f"{p}-{f.__name__}" for p, f in measure.CLAIMS])
def test_claim(M, page, fn):
    ok, msg = fn(M)
    assert ok, msg


ANG = Path(__file__).resolve().parent.parent / "angles"
PAGES = sorted(ANG.glob("[0-9][0-9]-*.md"))


def test_twelve_pages_each_seen_from_many_angles():
    sys.path.insert(0, str(ANG.parent / "tools"))
    import make_angles
    assert len(PAGES) == 12
    for f in PAGES:
        p = make_angles.parse_page(f)
        lenses = {s["lens"] for s in p["sections"] if s["lens"] in make_angles.LENSES}
        assert len(lenses) >= 9, (f.name, lenses)
        for must in ("🗣", "🏛", "⚖", "🔬", "🧩"):
            assert must in lenses, (f.name, must)
        assert len(p["refs"]) >= 10, f.name
        linked = sum("](http" in r["text"] for r in p["refs"])
        assert linked >= len(p["refs"]) - 1, f.name                  # every reference links to its source (one exception allowed)


def test_explorer_data_is_up_to_date():
    js = (ANG.parent / "docs" / "angles.js").read_text()
    for f in PAGES:
        assert f.name in js, f"{f.name} missing: run python tools/make_angles.py"
