"""docs/concepts/steps.html shows every step of a forward pass with real numbers. Those numbers are built twice,
independently: in the browser (docs/concepts/steps.js, from engine.js) and in Python (open_trace.lesson_steps, from
the stored weights in float64). Here both must agree for several sentences, positions, blocks and heads, and every
worked result must equal the model's own tensor. Needs Node.js."""
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from transparent_transformer.open_trace import f, lesson_steps

ROOT = Path(__file__).resolve().parent.parent
CASES = [{}, {"pos": 4, "layer": 1, "head": 2}, {"pos": 7, "layer": 0, "head": 3}]


@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node.js")
@pytest.mark.parametrize("prompt", ["What is the weather in Los Angeles?", "Is it raining in Seattle today?"])
def test_browser_and_python_steps_agree(prompt):
    out = subprocess.run(["node", str(ROOT / "tests/js/check_steps.js"), str(ROOT / "docs"), prompt, json.dumps(CASES)],
                         capture_output=True, text=True, check=True, timeout=120).stdout
    for case in json.loads(out):
        js = {s["id"]: s for s in case["steps"]}
        py = {s["id"]: s for s in lesson_steps(prompt, **case["opts"])}
        assert js.keys() == py.keys()
        for k, s in py.items():
            assert abs(s["value"] - js[k]["value"]) <= 1e-4 * max(1, abs(s["value"])), (k, s["value"], js[k]["value"])
            if s["model"] is not None:          # the worked arithmetic reproduces the model's own tensor
                assert abs(s["value"] - s["model"]) <= 1e-4 * max(1, abs(s["value"])), (k, s)


def test_number_format_matches_the_page():
    assert [f(0.12345), f(-0.0004), f(123.45), f(25000), f(float("-inf")), f(-0.0001 * 0)] == ["0.123", "-4.00\\times 10^{-4}", "123.5", "2.50\\times 10^{4}", "-\\infty", "0.000"]
