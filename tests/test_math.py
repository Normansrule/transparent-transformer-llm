"""Every equation in math/ is re-checked against the code (see math/verify.py)."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "math"))
import verify  # noqa: E402


@pytest.mark.parametrize("chapter,fn", verify.CHECKS, ids=[f"{c}-{f.__name__}" for c, f in verify.CHECKS])
def test_equation(chapter, fn):
    ok, detail = fn()
    assert ok, f"§{chapter}: {detail}"
