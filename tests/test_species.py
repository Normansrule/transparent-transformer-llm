"""The Field Guide (docs/concepts/species.html): every backward pass of grad.js against finite differences in double
precision, and the recorded recall race in docs/concepts/race_record.js. Needs Node.js."""
import json
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
node = pytest.mark.skipif(shutil.which("node") is None, reason="needs Node.js")


@node
def test_every_gradient_matches_finite_differences():
    out = json.loads(subprocess.run(["node", str(ROOT / "tests" / "js" / "check_grad.js")], capture_output=True, text=True, check=True, timeout=300).stdout)
    assert len(out) >= 15
    bad = {k: v for k, v in out.items() if v > 1e-6}
    assert not bad, bad


def test_recorded_race_is_complete():
    src = (ROOT / "docs" / "concepts" / "race_record.js").read_text(encoding="utf-8")
    rec = json.loads(src.split("= ", 1)[1].rstrip(";\n"))
    assert set(rec["species"]) == {"attention", "linear", "ssm", "hybrid", "window"}
    for s in rec["species"].values():
        assert len(s["final"]) == len(rec["test_pairs"]) and all(0 <= v <= 1 for v in s["final"])
        assert s["curve"][-1][0] == rec["steps"] and len(s["weights"]) > 0
    # attention can look back at any pair, so it should beat the fixed-state models on the longest lists
    att, ssm = rec["species"]["attention"]["final"][-1], rec["species"]["ssm"]["final"][-1]
    assert att > ssm
