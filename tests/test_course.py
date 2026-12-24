"""The course shell (web/ builds docs/learn/): the course map's links, the built pages being fresh and complete,
symbols and colour worlds defined, and progress tracking (docs/learn/js/progress.js, run in Node)."""
import hashlib
import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
DOCS, LEARN = ROOT / "docs", ROOT / "docs" / "learn"
COURSE = json.loads((ROOT / "design" / "course.json").read_text(encoding="utf-8"))
SOURCES = ["design/course.json", "design/palettes.json", "design/notation.json", "transparent_transformer/logic_gates.py",
           "web/astro.config.mjs", "web/src", "web/public",
           "docs/model.js", "docs/engine.js", "docs/concepts/trace.js", "docs/concepts/steps.js", "transparent_transformer/tokenizer.py",
           "transparent_transformer/alignment.py", "transparent_transformer/embedding.py", "transparent_transformer/attention.py",
           "transparent_transformer/layers.py", "transparent_transformer/transformer.py", "transparent_transformer/sampling.py",
           "docs/agent.js", "docs/agent_harness.js", "transparent_transformer/agent_harness.py", "docs/trainer.js", "docs/corpus.js", "artifacts/pretrain_log.json", "transparent_transformer/pretrain.py", "transparent_transformer/optimizer.py", "transparent_transformer/alignment.py", "data/sft.jsonl", "data/prefs.jsonl", "artifacts/sft_log.json", "artifacts/dpo_log.json", "artifacts/self_improve_log.json", "artifacts/distill_log.json", "docs/mlp.js", "docs/math.html", "perceptron/train_digits.py", "artifacts/backprop_by_hand.json", "artifacts/tensorflow_check.json", "artifacts/optimizers.json", "tools/make_optimizers.py", "data/iris.csv", "artifacts/classic_ml.json", "tools/make_classic.py", "artifacts/foundations.json", "tools/make_foundations.py", "transparent_transformer/complete.py", "artifacts/net_steps.json", "artifacts/tiny_lm.json", "artifacts/agent_math.json"]                       # same list as web/scripts/postbuild.mjs
node = pytest.mark.skipif(shutil.which("node") is None, reason="needs Node.js")


def lessons():
    return [dict(l, track=t["key"]) for t in COURSE["tracks"] for l in t["lessons"]]


def test_course_map_is_well_formed_and_every_link_exists():
    ls = lessons()
    assert [t["key"] for t in COURSE["tracks"]] == ["A", "B", "C", "D", "E", "F"]   # simple to modern, then classic AI to LLMs
    assert len({l["id"] for l in ls}) == len(ls)
    for l in ls:
        assert l["kind"] in {"lesson", "lab", "planned"}, l["id"]
        if l["kind"] == "planned":
            assert isinstance(l["phase"], int) and 2 <= l["phase"] <= 7, l["id"]
        else:
            assert (DOCS / l["href"]).is_file(), f"{l['id']} links missing docs/{l['href']}"
        if l["kind"] == "lesson":                                                  # built by web/, or an original page joined to the course
            if l["href"].startswith("learn/"):
                assert (ROOT / "web" / "src" / "pages" / (l["id"] + ".astro")).is_file(), l["id"]
            else:
                assert f'data-lesson="{l["id"]}"' in (DOCS / l["href"]).read_text(encoding="utf-8"), l["id"]
        for x in l.get("labs", []):
            assert (DOCS / x["href"]).is_file(), x["href"]


def source_hash():
    def files(p):
        full = ROOT / p
        return [p] if full.is_file() else [f for n in sorted(x.name for x in full.iterdir()) for f in files(f"{p}/{n}")]
    h = hashlib.sha256()
    for f in sorted(f for s in SOURCES for f in files(s)):
        h.update((f + "\n").encode()); h.update((ROOT / f).read_bytes())
    return h.hexdigest()[:16]


def test_built_pages_are_fresh():
    """docs/learn/ ships prebuilt so the course runs without npm; it must be rebuilt after any source change."""
    assert json.loads((LEARN / "build.json").read_text())["sources"] == source_hash(), "rebuild: cd web && npm install && npm run build"
    for f in (ROOT / "web" / "public").rglob("*"):
        if f.is_file():
            assert (LEARN / f.relative_to(ROOT / "web" / "public")).read_bytes() == f.read_bytes(), f


def test_built_pages_load_only_files_that_exist_and_use_defined_symbols():
    keys = {s["key"] for s in json.loads((ROOT / "design" / "notation.json").read_text(encoding="utf-8"))["symbols"]}
    pages = sorted(LEARN.glob("*.html"))
    assert {p.stem for p in pages} >= {"index"} | {l["id"] for l in lessons() if l["kind"] == "lesson" and l["href"].startswith("learn/")}
    for page in pages:
        html = page.read_text(encoding="utf-8")
        for ref in re.findall(r'(?:src|href)="([^"#:?]+?)"', html):
            assert (page.parent / ref).exists(), f"{page.name} loads missing {ref}"
        assert set(re.findall(r'data-sym="([^"]+)"', html)) <= keys, page.name
        assert '<html lang="en"' in html and "<title>" in html and 'name="viewport"' in html
        assert not re.search(r'(?:src|href)="/', html), f"{page.name}: absolute paths break the desktop app (file://)"


def test_every_page_has_its_colour_worlds():
    pal = json.loads((ROOT / "design" / "palettes.json").read_text(encoding="utf-8"))
    for w in ["atlas", "atlas-dark", "phosphor", "phosphor-light"]:
        assert w in pal and {"bg", "surface", "ink", "ink-2", "accent", "neg", "zero", "pos"} <= set(pal[w]), w
    for page in LEARN.glob("*.html"):
        html = page.read_text(encoding="utf-8")
        if "../concepts/riso.css" in html:                                         # Track D keeps the textbook's risograph world
            continue
        assert 'prefers-color-scheme: dark' in html and ':root[data-theme="dark"]' in html, page.name


@node
def test_progress_tracking():
    p = json.loads(subprocess.run(["node", str(ROOT / "tests" / "js" / "check_course.js")], capture_output=True, text=True, check=True, timeout=300).stdout)["progress"]
    assert p["before"]["seen"] == 6 and not p["before"]["done"]          # one angle short, no quiz yet
    assert not p["afterFail"]["passed"] and p["afterFail"]["best"] == 3
    assert p["done"]["done"] and p["best"] == 5                           # a later worse attempt keeps the best
    assert p["visited"] and p["mergedSeen"] == 7 and p["mergedPassed"] and p["mergedVisited"] and p["mergedLast"] == "x9"
    assert p["garbageIsEmpty"] and p["brokenLoad"] == 0 and p["brokenSave"] is False
