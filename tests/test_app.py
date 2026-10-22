"""The web app's offline cache lists every file of the site, at the current version (run tools/make_app.py if this fails)."""
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
from make_app import DOCS, precache  # noqa: E402


def test_service_worker_is_up_to_date():
    files, version = precache()
    sw = (DOCS / "sw.js").read_text()
    assert f'"tt-{version}"' in sw, "docs/ changed since the offline cache was built: run  python tools/make_app.py"
    cached = json.loads(re.search(r"const FILES = (\[.*\]);", sw).group(1))
    assert set(files) <= set(cached)


def test_manifest_makes_the_site_installable():
    m = json.loads((DOCS / "manifest.webmanifest").read_text())
    assert m["start_url"] == "app.html" and m["display"] == "standalone"
    assert all((DOCS / i["src"]).exists() for i in m["icons"])
