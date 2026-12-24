"""The Agent Workshop (docs/concepts/workshop.html) and its engine, docs/concepts/forge.js.

Checked: the cleaning steps, the training rows and their loss mask, the masked loss's gradient, that splitting a batch
across helper threads gives the same gradient, that fine-tuning lowers the loss, the agent loop (call, tool, answer)
with the exact prompt format of stage 12, the offline practice readings (same as harness.py), and that the starter
kit is generated from the course's data. Needs Node.js."""
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
node = pytest.mark.skipif(shutil.which("node") is None, reason="needs Node.js")


@pytest.fixture(scope="module")
def forge():
    out = subprocess.run(["node", str(ROOT / "tests" / "js" / "check_forge.js")], capture_output=True, text=True, check=True, timeout=300).stdout
    return json.loads(out)


@node
def test_cleaning_steps(forge):
    assert forge["clean"] == ["Lisbon is the capital of Portugal.", 'It is "old" - very old.', "Sao Paulo is far away from here."]
    steps = dict((s[0], s[1:]) for s in forge["cleanSteps"])
    assert steps["length"] == [5, 4] and steps["dedupe"] == [4, 3]


@node
def test_rows_mask_and_prompt_format(forge):
    sys.path.insert(0, str(ROOT))
    from transparent_transformer.tool_use import build_prompt
    call, answer = forge["toolRows"]
    assert call[0] == "tool call" and call[2] == "<tool>weather Oslo</tool>"
    q = call[1][len("<|user|>"):-len("<|assistant|>")]
    assert answer[1] == build_prompt(q, [("<tool>weather Oslo</tool>", forge["toolResult"])])
    assert forge["maskTail"] == " " + answer[2] + "<|end|>"                    # the loss covers the answer, nothing before it
    assert forge["agent"]["secondPrompt"] == build_prompt("What is the weather in Oslo right now?", [("<tool>weather Oslo</tool>", "40 degrees, snowy (for Oslo)")])


@node
def test_masked_loss_and_parallel_gradient(forge):
    assert forge["maskedGradErr"] < 1e-4 and forge["maskedRowZero"]
    assert forge["splitGradErr"] < 1e-6 and forge["splitLossErr"] < 1e-6


@node
def test_training_and_agent_loop(forge):
    first, last = forge["tuneLoss"]
    assert last < 0.7 * first
    kinds = [s[0] for s in forge["agent"]["steps"]]
    assert kinds == ["call", "answer"] and forge["agent"]["steps"][0][2] == "Oslo" and forge["agent"]["answer"].startswith("It is 40 degrees")
    assert forge["f1"] == [1, 0, 0.8571]


@node
def test_harness_check_copies_the_place(forge):
    assert forge["repair"] == ["Long Beach", "Pasadena", "Oslo"]                 # the same rule as tool_use.repair_argument
    assert forge["repaired"] == ["Olso", "Oslo", "Oslo"]


@node
def test_practice_readings_match_python(forge):
    sys.path.insert(0, str(ROOT))
    from transparent_transformer.harness import offline_weather
    w = offline_weather("Torrance")
    assert (forge["practice"]["temperature"], forge["practice"]["sky"]) == (w["temperature"], w["sky"])


def test_starter_kit_is_fresh():
    sys.path.insert(0, str(ROOT / "tools"))
    from make_workshop import OUT, render
    assert OUT.read_text(encoding="utf-8") == render(), "run python tools/make_workshop.py"
    data = json.loads(render().split("= ", 1)[1].rstrip(";\n"))
    assert not any(re.search(r"weather|right now|today|current|live", p["q"], re.I) for p in data["chat"])
    assert len(data["cities"]) == 32


@node
def test_copy_drill_and_fresh_readings(forge):
    assert forge["drill"] == [True, True, True] and forge["mixDrill"] == 4
    assert forge["freshVariety"] > 10                                           # new readings and wordings each draw
