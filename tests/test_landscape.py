"""The 3D lab's real loss landscape (tools/make_landscape.py) must be internally consistent and match the shipped model."""
import json
import struct
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
L = json.loads((ROOT / "artifacts" / "landscape.json").read_text())


def test_replay_ends_on_the_shipped_model():
    assert L["replay_max_diff"] == 0.0                      # same seed, data order and optimizer: bit for bit


def test_training_path_plane():
    P = L["path"]
    assert len(P["x"]) == len(P["y"]) == len(P["loss"]) == len(P["steps"]) == 61
    assert P["steps"][0] == 0 and P["steps"][-1] == 1500
    assert sum(P["explained"]) > 0.9                         # two directions capture most of the movement
    assert P["loss"][0] > 6.5 and P["loss"][-1] < 0.45       # from ln(768) to the trained loss
    assert abs(P["x"][-1]) < 1e-9 and abs(P["y"][-1]) < 1e-9 # the plane passes through the final weights
    Z = P["Z"]
    assert len(Z) == len(P["B"]) and len(Z[0]) == len(P["A"])


def test_shipped_model_is_the_bottom_of_the_random_slice():
    Z = L["random"]["Z"]
    c = len(Z) // 2
    assert Z[c][c] == min(min(r) for r in Z)
    assert min(Z[0][0], Z[0][-1], Z[-1][0], Z[-1][-1]) > 10 * Z[c][c]


def test_printable_stl_is_well_formed():
    b = (ROOT / "assets" / "3d" / "loss_landscape.stl").read_bytes()
    n = struct.unpack("<I", b[80:84])[0]
    assert n == L["stl_triangles"] and len(b) == 84 + 50 * n


def test_3d_lab_has_its_files():
    html = (ROOT / "docs" / "3d.html").read_text()
    for f in ("vendor/three/three.bundle.min.js", "landscape.js", "vendor/katex/katex.min.js"):
        assert f'src="{f}"' in html and (ROOT / "docs" / f).exists(), f
