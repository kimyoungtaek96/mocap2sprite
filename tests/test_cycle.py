import json

import numpy as np
import pytest
from PIL import Image

from make_walk import build
from mocap2sprite import skeleton
from mocap2sprite.cli import main
from mocap2sprite.cycle import JOINT_NAMES, convert, set_heads


def walker(tmp_path, **options):
    path = tmp_path / "walk.bvh"
    path.write_text(build(**options))
    return skeleton.load_bvh(path)


def points(data):
    return np.array([[[j["x"], j["y"]] for j in f["joints"]] for f in data["frames"]])


def test_one_cycle_of_known_length(tmp_path):
    data = convert(*walker(tmp_path, period=1.1, speed=1.2), frames=8)
    assert len(data["frames"]) == 8
    assert data["source"]["duration_ms"] == pytest.approx(1100, abs=20)
    assert data["stride_body_heights"] == pytest.approx(1.2 * 1.1 / 1.75, rel=.05)


def test_default_frame_count_keeps_real_speed(tmp_path):
    data = convert(*walker(tmp_path), out_fps=16)
    assert len(data["frames"]) == 16
    assert data["duration_ms"] == pytest.approx(1000)


@pytest.mark.parametrize("heading", [0, 90, 200])
def test_always_faces_right_in_any_heading(tmp_path, heading):
    base = convert(*walker(tmp_path), frames=8)
    data = convert(*walker(tmp_path, heading=heading), frames=8)
    assert points(data) == pytest.approx(points(base), abs=1e-3)
    p = points(data)
    assert (p[:, 19, 0] - p[:, 10, 0]).mean() > 0  # toes ahead of ankles
    assert all(f["joints"][8]["depth"] > 0 > f["joints"][11]["depth"] for f in data["frames"])


def test_walking_backwards_still_faces_right(tmp_path):
    p = points(convert(*walker(tmp_path, speed=-1.0), frames=8))
    assert (p[:, 19, 0] - p[:, 10, 0]).mean() > 0


def test_travel_is_removed_and_bob_is_kept(tmp_path):
    roots = np.array([f["root_offset"] for f in convert(*walker(tmp_path), frames=12)["frames"]])
    assert np.abs(roots[:, 0]).max() < .02
    assert np.ptp(roots[:, 1]) > .01


def test_height_is_one_and_feet_touch_the_floor(tmp_path):
    data = convert(*walker(tmp_path), frames=12)
    y = points(data)[..., 1] + np.array([f["root_offset"][1] for f in data["frames"]])[:, None]
    assert y.max() == pytest.approx(data["floor_y"])
    assert data["floor_y"] - y[:, 18].min() == pytest.approx(1)
    assert data["contacts"]["right"] and data["contacts"]["left"]


def test_seam_fix_removes_drift(tmp_path):
    tracks, fps = walker(tmp_path)
    drift = np.linspace(0, .6, len(tracks["root"]))
    tracks["wrist_r"] = tracks["wrist_r"] + np.stack([drift * 0, drift, drift * 0], axis=1)

    def jump(data):
        y = points(data)[:, 4, 1]
        return abs((y[0] - y[-1]) - (y[1] - y[0]))

    assert jump(convert(tracks, fps, frames=24)) < jump(convert(tracks, fps, frames=24, fix_seam=False)) / 2


def test_arm_swing_verdicts(tmp_path):
    assert convert(*walker(tmp_path))["arm_swing"]["verdict"] == "opposite"
    assert convert(*walker(tmp_path, arms=0))["arm_swing"]["verdict"] == "still"
    assert convert(*walker(tmp_path, arms=-28))["arm_swing"]["verdict"] == "same-side"


def test_in_place_clip_needs_the_flag(tmp_path):
    clip = walker(tmp_path, speed=0)
    with pytest.raises(ValueError, match="--in-place"):
        convert(*clip)
    assert convert(*clip, in_place=True)["stride_body_heights"] is None


def test_slice_reports_original_frame_numbers(tmp_path):
    start, end = convert(*walker(tmp_path, cycles=6), window=(120, 300))["source"]["frames"]
    assert 120 <= start < end <= 300


def test_heads_keep_height_and_angles(tmp_path):
    data = convert(*walker(tmp_path), frames=8)
    small = set_heads(data, 3)
    p, q = points(data), points(small)
    y = q[..., 1] + np.array([f["root_offset"][1] for f in small["frames"]])[:, None]
    assert small["floor_y"] - y[:, 18].min() == pytest.approx(1, abs=.02)
    assert np.linalg.norm(q[:, 18] - q[:, 1], axis=1) == pytest.approx(1 / 3, abs=.01)
    for a, b in ((8, 9), (9, 10), (2, 3), (3, 4)):
        old, new = p[:, b] - p[:, a], q[:, b] - q[:, a]
        assert np.arctan2(*new.T) == pytest.approx(np.arctan2(*old.T))


def test_command_line_end_to_end(tmp_path, capsys):
    source, pose, images = tmp_path / "walk.bvh", tmp_path / "walk.json", tmp_path / "png"
    source.write_text(build("mixamo"))
    args = ["convert", str(source), "-o", str(pose), "--frames", "6", "--fps", "10",
            "--size", "64", "--render", str(images), "--license", "CC0-1.0"]
    assert main(args) == 0
    data = json.loads(pose.read_text())
    assert data["joint_names"] == JOINT_NAMES
    assert data["source"]["license"] == "CC0-1.0"
    assert data["source"]["file"] == "walk.bvh"  # no local folders in the output
    assert Image.open(images / "strip.png").size == (384, 64)
    with Image.open(images / "preview.gif") as gif:
        assert gif.n_frames == 6
    assert main(args) == 1  # never overwrite silently
    assert "--overwrite" in capsys.readouterr().err
    assert main(["render", str(pose), "-o", str(tmp_path / "op"), "--style", "openpose"]) == 0
    assert main(["joints", str(source)]) == 0
    assert "mixamorig:RightUpLeg" in capsys.readouterr().out


def test_license_is_empty_unless_given(tmp_path):
    source, pose = tmp_path / "walk.bvh", tmp_path / "walk.json"
    source.write_text(build())
    assert main(["convert", str(source), "-o", str(pose)]) == 0
    assert json.loads(pose.read_text())["source"]["license"] is None
