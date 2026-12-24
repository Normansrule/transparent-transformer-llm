"""v73 motion layer: anime.js is vendored with its MIT licence, every course page loads it before js/motion.js, and
motion.js leaves everything in its final state when reduced motion is asked for (checked in Node with a stub DOM)."""
import json
import re
import shutil
import subprocess

import pytest

from transparent_transformer import paths

ROOT = paths.ROOT
ANIME = ROOT / "docs" / "vendor" / "anime" / "anime.umd.min.js"


def test_anime_vendored_with_licence():
    head = ANIME.read_text()[:300]
    assert "@license MIT" in head and "Anime.js" in head
    assert "MIT" in (ROOT / "docs" / "vendor" / "anime" / "LICENSE.md").read_text()


def test_every_course_page_loads_anime_then_motion():
    pages = sorted((ROOT / "docs" / "learn").glob("*.html"))
    assert len(pages) > 40
    for page in pages:
        html = page.read_text()
        a, m = html.find("../vendor/anime/anime.umd.min.js"), html.find("js/motion.js")
        assert a != -1 and m != -1 and a < m, page.name


@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node")
def test_reduced_motion_puts_everything_in_place():
    js = r"""
    const fs = require("fs");
    const els = [0, 1, 2].map(i => ({ isConnected: true, style: { removed: [], removeProperty(k) { this.removed.push(k); } } }));
    const w = { anime: { animate() { throw new Error("animated under reduced motion"); }, stagger() {}, spring() {} },
      matchMedia: q => ({ matches: /reduce/.test(q) }) };
    global.document = { querySelectorAll: () => els, addEventListener() {}, createElement() {}, createTextNode() {} };
    global.matchMedia = w.matchMedia; global.innerHeight = 900;
    new Function("window", "matchMedia", fs.readFileSync(process.argv[1], "utf8"))(w, w.matchMedia);
    const MO = w.MO; let frames = [];
    const out = { on: MO.on(), reveal: MO.reveal(els), draw: MO.draw(els), pop: MO.pop(els) };
    MO.tween(p => frames.push(p));
    out.frames = frames; out.tidied = els.every(e => e.style.removed.includes("opacity"));
    console.log(JSON.stringify(out));
    """
    r = subprocess.run(["node", "-e", js, str(ROOT / "web" / "public" / "js" / "motion.js")], capture_output=True, text=True, check=True)
    out = json.loads(r.stdout)
    assert out == {"on": False, "reveal": None, "draw": None, "pop": None, "frames": [1], "tidied": True}


def test_motion_never_tweens_number_text():
    """Motion may move, draw or fade things, but no animation target is a number written on screen."""
    src = (ROOT / "web" / "public" / "js" / "motion.js").read_text()
    # the only text it writes is a heading's own words, split into spans; it never writes HTML or numbers
    assert re.findall(r"(\w+)\.textContent\s*=\s*(\w+)", src) == [("s", "w")]
    assert "innerHTML" not in src and "toFixed" not in src
