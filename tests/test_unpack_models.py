"""tools/unpack_models.py restores the seed-0 lamp models from the browser files the zip ships: the weights it decodes
are the ones in artifacts/, bit for bit, wherever those files exist."""
import sys

import numpy as np
import pytest

from transparent_transformer import paths

sys.path.insert(0, str(paths.ROOT / "tools"))
import unpack_models as U  # noqa: E402


@pytest.mark.parametrize("js_file", sorted(U.SOURCES))
def test_browser_weights_are_the_saved_ones(js_file):
    if not (paths.ROOT / "docs" / js_file).exists():
        pytest.skip(f"docs/{js_file} missing")
    found = U.read(js_file)
    for name, (rel, cls) in U.SOURCES[js_file].items():
        out = paths.ARTIFACTS / rel
        if not out.exists():
            continue
        saved, decoded = np.load(out), U.params_of(found[name])
        assert set(saved.files) - {"__config__"} == set(decoded)
        for k, v in decoded.items():
            assert saved[k].dtype == np.float32 and np.array_equal(saved[k], v), (rel, k)


def test_public_manifest_matches_web_public():
    """docs/learn/public.json lists every file of web/public/ with its hash, and docs/learn/ holds the same bytes, so
    the zip can leave web/public/ out and unpack_models.py can put it back."""
    import hashlib
    import json
    manifest = paths.ROOT / "docs" / "learn" / "public.json"
    pub = paths.ROOT / "web" / "public"
    if not manifest.exists() or not pub.exists():
        pytest.skip("no manifest or no web/public")
    files = json.loads(manifest.read_text())["files"]
    have = sorted(str(p.relative_to(pub)).replace("\\", "/") for p in pub.rglob("*") if p.is_file())
    assert sorted(files) == have
    for rel, sha in files.items():
        assert hashlib.sha256((pub / rel).read_bytes()).hexdigest() == sha, rel
        assert (paths.ROOT / "docs" / "learn" / rel).read_bytes() == (pub / rel).read_bytes(), rel
