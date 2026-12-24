"""
Keeps the stage pages honest: runs every stages/*/run.py and pastes its REAL output into the page,
and rebuilds the navigation header. Run after retraining:  python tools/refresh_docs.py
"""
import re
import subprocess
import sys
from pathlib import Path

import json

ROOT = Path(__file__).resolve().parent.parent
USER, REPO = "YOUR_GITHUB_USERNAME", "transparent-transformer-llm"
QUIZ = json.loads((ROOT / "classroom" / "quiz.json").read_text())
SUMMARY = json.loads((ROOT / "stages" / "summaries.json").read_text())        # the 30-second card on every page
(ROOT / "docs" / "summaries.js").write_text("window.SUMMARY = " + json.dumps(SUMMARY, ensure_ascii=False) + ";\n")   # and in the classroom


def MATH_OF(n):
    return {1: "03-softmax-and-cross-entropy", 2: "03-softmax-and-cross-entropy", 3: "04-backprop-through-the-transformer", 4: "04-backprop-through-the-transformer",
            5: "04-backprop-through-the-transformer", 6: "02-gradient-descent", 7: "04-backprop-through-the-transformer", 8: "05-alignment-math",
            9: "03-softmax-and-cross-entropy", 10: "03-softmax-and-cross-entropy", 11: "02-gradient-descent", 12: "05-alignment-math"}.get(n, "01-perceptron")


def ANGLES_OF(n):
    return {1: "01-tokens", 2: "01-tokens", 3: "02-embeddings", 4: "07-residual-stream", 5: "05-attention", 6: "03-next-token-prediction",
            7: "09-backpropagation", 8: "10-alignment", 9: "04-softmax-and-temperature", 10: "11-sampling", 11: "11-sampling", 12: "10-alignment"}.get(n, "06-mlp")


def THREE_D_OF(n):
    return {3: "cloud", 4: "sphere", 6: "landscape", 7: "descent", 9: "simplex"}.get(n)


def DECK_OF(n):
    return "training" if n in (6, 7, 8) else "harness" if n == 11 else "tool use" if n == 12 else "the ten stages"


def badge(label, msg, colour, url):
    img = f"https://img.shields.io/badge/{label}-{msg}-{colour}?style=for-the-badge".replace(" ", "%20")
    return f'<a href="{url}"><img src="{img}" alt="{label}: {msg}"></a>'

ANSI = re.compile(r"\x1b\[[0-9;]*m")
dirs = sorted(p for p in (ROOT / "stages").iterdir() if p.is_dir())


def pretty(d: Path) -> str:
    return d.name.split("_", 1)[1].replace("_", " ")


for i, d in enumerate(dirs):
    readme = d / "README.md"
    text = readme.read_text()

    back = f'<a href="../{dirs[i-1].name}/">&larr; {pretty(dirs[i-1])}</a>' if i else '<a href="../../README.md">&larr; overview</a>'
    fwd = f'<a href="../{dirs[i+1].name}/"><b>next: {pretty(dirs[i+1])} &rarr;</b></a>' if i < len(dirs) - 1 \
        else '<a href="../../README.md"><b>finish: overview &rarr;</b></a>'
    pipe = f'<img src="../../assets/pipeline_{i+1:02d}.svg" width="100%" ' if i < 10 else '<img src="../../assets/hero.svg" width="100%" '
    nav = (f'<!-- NAV -->\n' + pipe +
           (f'alt="Map of the ten stages. You are at stage {i+1}: {pretty(d)}. A carriage carries the data in from the previous stage.">\n\n' if i < 10 else 'alt="The whole journey">\n\n') +
           f'<p align="center">{back} &nbsp;&nbsp;&middot;&nbsp;&nbsp; stage {i+1} of {len(dirs)} &nbsp;&nbsp;&middot;&nbsp;&nbsp; {fwd}</p>\n<!-- /NAV -->')
    n = i + 1
    site = f"https://{USER}.github.io/{REPO}"
    deeper = [f'<a href="https://github.com/{USER}/{REPO}/blob/main/math/{MATH_OF(n)}.md">📐 the math</a>',
              f'<a href="https://github.com/{USER}/{REPO}/blob/main/angles/{ANGLES_OF(n)}.md">🔭 other angles</a>']
    if THREE_D_OF(n):
        deeper.append(f'<a href="{site}/3d.html#{THREE_D_OF(n)}">🧊 in 3D</a>')
    if n in (6, 7):
        deeper.append(f'<a href="{site}/train.html">🏋️ train your own</a>')
    deeper += [f'<a href="{site}/flashcards.html#{DECK_OF(n).replace(" ", "-")}">📇 flashcards</a>']
    if n != 11:
        deeper.append(f'<a href="https://colab.research.google.com/github/{USER}/{REPO}/blob/main/notebooks/{d.name}.ipynb">▶ Colab</a>')
    do = ("<!-- DO -->\n<p align=\"center\">\n"
          + badge("🧪 try it live" if n <= 10 else "🔌 live harness" if n == 11 else "🔧 live agent", "in your browser", "FFB238",
                  f"{site}/#{n}" if n <= 10 else f"{site}/harness.html" if n == 11 else f"{site}/agent.html") + "\n"
          + (badge("✍️ build it", f"exercise {n:02d}", "6FE3B4", f"../../classroom/exercises/ex{n:02d}.py") + "\n"
             + badge("📓 the code, run", "notebook", "5CC8FF", f"../../notebooks/{d.name}.ipynb") + "\n" if n <= 10 else "")
          + "<br><sub>go deeper: " + " &middot; ".join(deeper) + "</sub>\n</p>\n<!-- /DO -->")
    q = QUIZ[d.name]
    predict = (f"<!-- PREDICT -->\n> [!IMPORTANT]\n> **🎯 Predict before you read.** {q['predict']}\n>\n> Hold your answer in your head. You will check it at the bottom of the page.\n<!-- /PREDICT -->")
    if "<!-- PREDICT -->" not in text:
        text = text.replace("<!-- /DO -->", "<!-- /DO -->\n\n<!-- PREDICT -->\n<!-- /PREDICT -->", 1)
    text = re.sub(r"<!-- PREDICT -->.*?<!-- /PREDICT -->", lambda _: predict, text, flags=re.S)
    opts = "\n\n".join(
        f"<details><summary>{'ABC'[k]}. {o}</summary>\n\n"
        + (f"> ✅ **Yes.** {q['why']}" if k == q["answer"] else "> ❌ Not quite. Close this and try another one.") + "\n\n</details>"
        for k, o in enumerate(q["options"]))
    turn = (f"**Your turn:** open [`classroom/exercises/ex{n:02d}.py`](../../classroom/exercises/ex{n:02d}.py), press the pencil icon to edit it "
            f"right on GitHub (in your fork), fill in the function and commit; or run `python classroom/check.py` locally. [How the exercises work.](../../START_HERE.md#the-exercises-three-ways)"
            if n <= 10 else
            "**Your turn:** add a third tool to [`transparent_transformer/tool_use.py`](../../transparent_transformer/tool_use.py) (say `fahrenheit`), "
            "add training pairs for it in `make_examples()`, retrain and re-run `eval`. Does the new tool cost the old ones anything?"
            if n == 12 else
            "**Your turn:** change something in [`transparent_transformer/harness.py`](../../transparent_transformer/harness.py): add a word to the blocklist, a second tool, or a stricter output guard, then run it.")
    quiz = (f"<!-- QUIZ -->\n## Check yourself\n\n*Your prediction from the top of the page: was it right? Now this one.*\n\n**{q['question']}** &nbsp; Click an answer.\n\n{opts}\n\n{turn}\n<!-- /QUIZ -->")
    sm = SUMMARY[d.name]
    tldr = ("<!-- TLDR -->\n> [!TIP]\n> **In 30 seconds**\n>\n"
            f"> | goes in | comes out |\n> |---|---|\n> | {sm['in']} | {sm['out']} |\n>\n"
            f"> **The idea:** {sm['idea']}.  \n> **Think of it like** {sm['like']}.\n<!-- /TLDR -->")
    if "<!-- TLDR -->" not in text:
        text = re.sub(r"(^> \*\*The question:\*\*.*$)", lambda m: m.group(1) + "\n\n<!-- TLDR -->\n<!-- /TLDR -->", text, count=1, flags=re.M)
    text = re.sub(r"<!-- TLDR -->.*?<!-- /TLDR -->", lambda _: tldr, text, flags=re.S)
    if "<!-- DO -->" not in text:
        text = text.replace("<!-- /NAV -->", "<!-- /NAV -->\n\n<!-- DO -->\n<!-- /DO -->", 1)
    if "<!-- QUIZ -->" not in text:
        k = text.rindex("\n---\n")
        text = text[:k] + "\n<!-- QUIZ -->\n<!-- /QUIZ -->\n" + text[k:]
    text = re.sub(r"<!-- NAV -->.*?<!-- /NAV -->", lambda _: nav, text, flags=re.S)
    text = re.sub(r"<!-- DO -->.*?<!-- /DO -->", lambda _: do, text, flags=re.S)
    text = re.sub(r"<!-- QUIZ -->.*?<!-- /QUIZ -->", lambda _: quiz, text, flags=re.S)

    out = subprocess.run([sys.executable, str(d / "run.py")] + (["--offline"] if d.name.startswith("11") else []), capture_output=True, text=True, cwd=ROOT)
    if out.returncode:
        sys.exit(f"{d.name}/run.py failed:\n{out.stderr}")
    body = ANSI.sub("", out.stdout).rstrip()
    block = (f"<!-- RUN:{d.name} -->\n<details open>\n<summary><b>Real output</b> from the model saved in this repository</summary>\n\n"
             f"```text\n{body}\n```\n\n</details>\n<!-- /RUN -->")
    text = re.sub(rf"<!-- RUN:{d.name} -->(.*?<!-- /RUN -->)?", lambda _: block, text, flags=re.S)
    readme.write_text(text)
    print(f"refreshed {readme.relative_to(ROOT)}")
