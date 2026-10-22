"""Stage 12: the tool-call format, the agent loop, the training data and the Ollama-style model server."""
import json
import shutil
import subprocess
import threading
import urllib.error
import urllib.request

import pytest

from transparent_transformer import paths
from transparent_transformer.tokenizer import BPETokenizer
from transparent_transformer.tool_use import (TOOLS, HTTPClient, LocalClient, build_prompt, celsius, encode_pair,
                                              eval_cases, make_examples, parse, repair_argument, run_agent, weather)


def test_parser_tells_calls_answers_and_broken_calls_apart():
    assert parse(" <tool>weather Long Beach</tool>") == ("tool", "weather", "Long Beach")
    assert parse("It is 64 degrees and sunny in Tokyo.") == ("final", "It is 64 degrees and sunny in Tokyo.")
    assert parse("<tool>weather Tokyo")[0] == "malformed"                 # never closed
    assert parse("<tool>weather Tokyo</tool> and more")[0] == "malformed"   # one call, nothing else


def test_tools_are_ordinary_functions():
    assert celsius("212") == "100 C" and celsius("32") == "0 C"
    assert celsius("hot").startswith("error")
    assert weather("Torrance") != weather("Carson")                        # different per city, so copying is checkable


def test_training_data_is_made_by_the_agents_own_prompt_builder():
    rows = make_examples()
    call = next(r for r in rows if r["kind"] == "weather call")
    answer = next(r for r in rows if r["kind"] == "weather answer")
    assert call["prompt"].startswith("<|user|>") and call["prompt"].endswith("<|assistant|>")
    q = call["prompt"][len("<|user|>"):-len("<|assistant|>")]
    assert call["prompt"] == build_prompt(q)
    assert "result: " in answer["prompt"] and parse(call["completion"])[0] == "tool"
    held = {c["arg"] for c in eval_cases() if c["cat"] == "weather, unseen city"}
    assert not any(f"weather {c}<" in r["completion"] for r in rows for c in held)   # test cities never trained on


def test_loss_mask_covers_only_the_completion():
    tok = BPETokenizer.load(paths.TOKENIZER)
    ids, mask = encode_pair(tok, build_prompt("Is it cold in Oslo right now?"), "<tool>weather Oslo</tool>")
    n_prompt = len(tok.encode(build_prompt("Is it cold in Oslo right now?")))
    assert mask[:n_prompt] == [0] * n_prompt and all(mask[n_prompt:])
    assert ids[-1] == tok.special["<|end|>"]


class Scripted:
    """A fake model: replies from a script, so the agent loop can be tested without any weights."""

    def __init__(self, replies):
        self.replies, self.prompts = list(replies), []

    def generate(self, model, prompt, **kw):
        self.prompts.append(prompt)
        return self.replies.pop(0)


def test_agent_runs_the_tool_and_pastes_the_result_back():
    fake = Scripted([" <tool>weather Oslo</tool>", " It is 50 degrees in Oslo."])
    run = run_agent(fake, "any", "Is it cold in Oslo right now?")
    assert run["ok"] and run["answer"] == "It is 50 degrees in Oslo."
    assert fake.prompts[1].endswith(f"<|user|>result: {weather('Oslo')}<|assistant|>")
    assert fake.prompts[1] == build_prompt("Is it cold in Oslo right now?", [("<tool>weather Oslo</tool>", weather("Oslo"))])


def test_argument_check_copies_from_the_question():
    assert repair_argument("What is the weather like in Pasadena today?", "Pasa") == "Pasadena"
    assert repair_argument("How many Celsius is 5 F?", "50") == "5"
    assert repair_argument("Is it cold in Tokyo right now?", "Tokyo") == "Tokyo"            # a right argument is untouched
    fake = Scripted([" <tool>weather Pasa</tool>", " fine"])
    run = run_agent(fake, "any", "What is the weather like in Pasadena today?", repair=True)
    assert run["steps"][0]["repaired_from"] == "Pasa" and run["steps"][0]["result"] == weather("Pasadena")
    assert "<tool>weather Pasadena</tool>" in fake.prompts[1]                                 # the transcript shows the fix


def test_agent_reports_unknown_tools_and_stops_after_max_steps():
    fake = Scripted([" <tool>stocks ACME</tool>"] * 5)
    run = run_agent(fake, "any", "?", max_steps=2)
    assert not run["ok"] and len(run["steps"]) == 3
    assert run["steps"][0]["result"].startswith("error: no tool named stocks")


@pytest.mark.skipif(not paths.TOOLS_MODEL.exists(), reason="run: python -m transparent_transformer.tool_use train")
def test_fine_tuned_model_calls_the_tool_and_copies_the_result():
    run = run_agent(LocalClient(), "tools", "Is it cold in Tokyo right now?")
    assert run["steps"][0]["kind"] == "tool" and run["steps"][0]["tool"] == "weather"
    assert weather("Tokyo").split()[0] in run["answer"]                      # the temperature, copied
    base = run_agent(LocalClient(), "aligned", "Is it cold in Tokyo right now?")
    assert base["steps"][0]["kind"] == "final"                              # chat training never taught the format


@pytest.fixture(scope="module")
def server():
    from transparent_transformer.serve import make_server
    srv = make_server(0, {"base": paths.BASE_MODEL, "aligned": paths.ALIGNED_MODEL})
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


def post(url, body):
    req = urllib.request.Request(url + "/api/generate", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read().decode()


def test_server_speaks_ollamas_generate(server):
    prompt = "<|user|>What is Tokyo like in summer?<|assistant|>"
    r = json.loads(post(server, {"model": "aligned", "prompt": prompt, "stream": False}))
    assert r["done"] and "Tokyo" in r["response"] and r["prompt_eval_count"] == 10
    assert HTTPClient(server).generate("aligned", prompt).strip() == r["response"].strip()
    assert LocalClient().generate("aligned", prompt) == r["response"]       # same answer as running it in-process


def test_server_streams_and_picks_the_first_model_by_default(server):
    lines = [json.loads(l) for l in post(server, {"prompt": "<|user|>Hi<|assistant|>", "options": {"num_predict": 4}}).splitlines()]
    assert lines[-1]["done"] and lines[-1]["model"] == "base"
    assert "".join(l["response"] for l in lines[:-1]) == lines[-1]["response"]


def test_server_names_the_loaded_models_when_asked_for_another(server):
    with pytest.raises(urllib.error.HTTPError) as e:
        post(server, {"model": "gpt-5", "prompt": "x", "stream": False})
    assert e.value.code == 404 and "have: base, aligned" in json.loads(e.value.read())["error"]
    tags = json.loads(urllib.request.urlopen(server + "/api/tags").read())
    assert [m["name"] for m in tags["models"]] == ["base", "aligned"]


def test_every_tool_named_in_the_data_exists():
    names = {parse(r["completion"])[1] for r in make_examples() if r["kind"].endswith("call")}
    assert names == set(TOOLS)


@pytest.mark.skipif(shutil.which("node") is None or not paths.TOOLS_MODEL.exists(), reason="needs Node.js and tools.npz")
def test_the_browser_agent_does_exactly_what_python_does(tmp_path):
    """docs/agent.html runs docs/agent.js on docs/engine.js. Same prompts, same calls, same answers as tool_use.py."""
    model_js = (paths.DOCS / "model.js").read_text()
    if '"tools"' not in model_js[-3_000_000:]:
        pytest.skip("docs/model.js has no tools checkpoint yet: python tools/export_web.py")
    qs = ["Is it cold in Tokyo right now?", "How many Celsius is 68 F?", "What is Tokyo like in summer?",
          "What is the weather like in Pasadena today?"]
    f = tmp_path / "case.json"
    f.write_text(json.dumps({"questions": qs, "model": "tools"}))
    js = json.loads(subprocess.run(["node", str(paths.ROOT / "tests" / "js" / "check_agent.js"), str(f)],
                                   capture_output=True, text=True, check=True).stdout)
    client = LocalClient()
    for k, j in enumerate(js[:-1]):
        q, repair = qs[k // 2], k % 2 == 1
        py = run_agent(client, "tools", q, repair=repair)
        assert j["answer"] == py["answer"], (q, repair)
        assert [s["prompt"] for s in j["steps"]] == [s["prompt"] for s in py["steps"]]
    tools = js[-1]
    assert tools["repair"] == [repair_argument(q, a) for q, a in [("What is the weather like in Pasadena today?", "Pasa"),
                                                                ("How many Celsius is 5 F?", "50"), ("Is it cold in Long Beach right now?", "B Phoenix")]]
    assert tools["weather"] == [weather(c) for c in ["Torrance", "Long Beach", "Zürich"]]
    assert tools["celsius"] == [celsius(f) for f in ["212", "-40", "77", "x"]]
