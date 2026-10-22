"""Stage 12 - tool use: the model writes the tool call, a small loop runs it, the model reads the result.
Run:  python stages/12_tool_use/run.py          (needs artifacts/tools.npz: python -m transparent_transformer.tool_use train)"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # so `import transparent_transformer` works from anywhere

from transparent_transformer import paths
from transparent_transformer.tool_use import LocalClient, make_examples, run_agent

print("TRAINING DATA, made by the agent's own prompt builder. [prompt: loss masked]  ->  completion: loss counted\n")
rows = make_examples()
for kind in ("weather call", "weather answer", "no tool needed"):
    r = next(r for r in rows if r["kind"] == kind)
    print(f"   {kind:<15} [{r['prompt']}]\n   {'':<15}  -> {r['completion']}<|end|>\n")

client = LocalClient()
q = "Is it cold in Tokyo right now?"
print(f"THE SAME QUESTION, THREE CHECKPOINTS (same 153,344 parameters, different values):  {q!r}\n")
for name in ("base", "aligned", "tools"):
    first = run_agent(client, name, q)["steps"][0]
    print(f"   {name:<8} first reply: {first['reply'][:70]!r}   -> parser: {first['kind']}")

print("\nTHE AGENT LOOP, tools model:\n")
for q in ["Is it cold in Tokyo right now?", "How many Celsius is 68 F?", "What is Tokyo like in summer?"]:
    run = run_agent(client, "tools", q)
    print(f"   you   > {q}")
    for s in run["steps"]:
        print(f"   model > {s['reply']}")
        if s["kind"] == "tool":
            print(f"   agent > ran {s['tool']}({s['arg']!r}) -> {s['result']!r}, pasted it into the next prompt")
    print()

ev = paths.ARTIFACTS / "tool_eval.json"
if ev.exists():
    r = json.loads(ev.read_text())
    print(f"MEASURED on {r['n_cases']} held-out questions (python -m transparent_transformer.tool_use eval):\n")
    print(f"   {'':<23}{'well-formed call':>18}{'right tool':>12}{'right argument':>16}{'task done':>11}")
    for name, m in r["models"].items():
        print(f"   {name:<23}{m['well_formed_call']:>18.0%}{m['right_tool']:>12.0%}{m['right_argument']:>16.0%}{m['task_success']:>11.0%}")
    print("\n   task done, by kind of question (tools model):")
    for cat, v in r["models"]["tools"]["by_category"].items():
        print(f"      {cat:<24}{v:>5.0%}")
print("\n->  python -m transparent_transformer.serve       (the same models behind Ollama's API)")
