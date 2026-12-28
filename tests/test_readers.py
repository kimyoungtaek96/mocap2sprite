"""Readers are checked against positions worked out by hand."""
import math

import numpy as np
import pytest

from make_walk import NAMES, build
from mocap2sprite import asf, bvh, skeleton

ASF = """:version 1.10
:name test
:units
  angle deg
:root
   order TX TY TZ RX RY RZ
   axis XYZ
   position 0 0 0
   orientation 0 0 0
:bonedata
  begin
     id 1
     name thigh
     direction 0 -1 0
     length 5
     axis {axis} XYZ
     dof {dof}
  end
  begin
     id 2
     name shin
     direction 0 -1 0
     length 4
     axis {axis} XYZ
     dof rx
     limits (-10.0 170.0)
  end
:hierarchy
  begin
    root thigh
    thigh shin
  end
"""


def solve(tmp_path, axis, dof, thigh, shin, root="0 10 0 0 0 0"):
    (tmp_path / "a.asf").write_text(ASF.format(axis=axis, dof=dof))
    (tmp_path / "a.amc").write_text(
        f"#!OML:ASF x\n:FULLY-SPECIFIED\n:DEGREES\n1\nroot {root}\nthigh {thigh}\nshin {shin}\n")
    return asf.world_positions(asf.parse_asf(tmp_path / "a.asf"), asf.parse_amc(tmp_path / "a.amc"))


@pytest.mark.parametrize("axis", ["0 0 0", "0 0 20", "30 40 50"])
def test_asf_rest_pose_ignores_bone_axes(tmp_path, axis):
    _, tail = solve(tmp_path, axis, "rx", "0", "0")
    assert tail["thigh"][0] == pytest.approx([0, 5, 0])
    assert tail["shin"][0] == pytest.approx([0, 1, 0])


def test_asf_bends_add_up_along_the_chain(tmp_path):
    _, tail = solve(tmp_path, "0 0 0", "rx", "-90", "90")
    assert tail["thigh"][0] == pytest.approx([0, 10, 5])  # thigh level, pointing at +Z
    assert tail["shin"][0] == pytest.approx([0, 6, 5])  # shin hangs straight down


def test_asf_axis_turns_the_hinge(tmp_path):
    # The bone's X axis turned 90 degrees around Y is -Z, so rx swings sideways.
    _, tail = solve(tmp_path, "0 90 0", "rx", "90", "0")
    assert tail["thigh"][0] == pytest.approx([-5, 10, 0])


def test_asf_and_bvh_agree_on_rotation_order(tmp_path):
    x, y, z = 20, -35, 50
    _, tail = solve(tmp_path, "0 0 0", "rx ry rz", f"{x} {y} {z}", "0")
    (tmp_path / "a.bvh").write_text(
        "HIERARCHY\nROOT a\n{\nOFFSET 0 10 0\nCHANNELS 3 Zrotation Yrotation Xrotation\n"
        f"JOINT b\n{{\nOFFSET 0 -5 0\n}}\n}}\nMOTION\nFrames: 1\nFrame Time: 0.1\n{z} {y} {x}\n")
    joints, frames, _ = bvh.parse_bvh(tmp_path / "a.bvh")
    assert tail["thigh"][0] == pytest.approx(bvh.world_positions(joints, frames)["b"][0])


def test_amc_value_count_is_checked(tmp_path):
    with pytest.raises(ValueError, match="thigh has 2 values"):
        solve(tmp_path, "0 0 0", "rx", "1 2", "0")


def test_bvh_positions(tmp_path):
    (tmp_path / "a.bvh").write_text(
        "HIERARCHY\nROOT Hips\n{\nOFFSET 0 0 0\n"
        "CHANNELS 6 Xposition Yposition Zposition Zrotation Yrotation Xrotation\n"
        "JOINT Spine\n{\nOFFSET 0 5 0\nCHANNELS 3 Zrotation Yrotation Xrotation\n"
        "End Site\n{\nOFFSET 0 3 0\n}\n}\n}\n"
        "MOTION\nFrames: 2\nFrame Time: 0.05\n0 10 0 0 0 0 0 0 0\n1 10 0 90 0 0 0 0 90\n")
    joints, frames, fps = bvh.parse_bvh(tmp_path / "a.bvh")
    world = bvh.world_positions(joints, frames)
    assert fps == pytest.approx(20)
    assert world["Spine_End"][0] == pytest.approx([0, 18, 0])
    assert world["Spine"][1] == pytest.approx([-4, 10, 0])
    assert world["Spine_End"][1] == pytest.approx([-4, 10, 3])


@pytest.mark.parametrize("damage, message", [
    (lambda t: t.replace("MOTION", ""), "not a BVH"),
    (lambda t: t.rsplit(" ", 1)[0], "motion values"),
    (lambda t: t.replace("}", "", 1), "hierarchy|duplicate"),
])
def test_broken_bvh_is_reported(tmp_path, damage, message):
    (tmp_path / "a.bvh").write_text(damage(build(cycles=1)))
    with pytest.raises(ValueError, match=message):
        bvh.parse_bvh(tmp_path / "a.bvh")


@pytest.mark.parametrize("style", NAMES)
def test_naming_styles_find_the_same_body(tmp_path, style):
    (tmp_path / "a.bvh").write_text(build("plain"))
    (tmp_path / "b.bvh").write_text(build(style))
    a, _ = skeleton.load_bvh(tmp_path / "a.bvh")
    b, _ = skeleton.load_bvh(tmp_path / "b.bvh")
    assert set(a) == set(b) == set(skeleton.LANDMARKS)
    for key in a:
        assert a[key] == pytest.approx(b[key]), key


def test_unknown_names_can_be_mapped(tmp_path):
    (tmp_path / "a.bvh").write_text(build().replace("RightHip", "Bone7"))
    with pytest.raises(ValueError, match="hip_r"):
        skeleton.load_bvh(tmp_path / "a.bvh")
    tracks, _ = skeleton.load_bvh(tmp_path / "a.bvh", {"hip_r": "Bone7"})
    assert "hip_r" in tracks


def test_cmu_landmarks(tmp_path):
    bones = [("lowerback", "root", "0 1 0", 1), ("upperneck", "lowerback", "0 1 0", 1),
             ("head", "upperneck", "0 1 0", 1)]
    for s, x in (("r", -1), ("l", 1)):
        bones += [(s + "hipjoint", "root", f"{x} 0 0", 1), (s + "femur", s + "hipjoint", "0 -1 0", 4),
                  (s + "tibia", s + "femur", "0 -1 0", 4), (s + "foot", s + "tibia", "0 0 1", 1),
                  (s + "clavicle", "lowerback", f"{x} 0 0", 1),
                  (s + "humerus", s + "clavicle", "0 -1 0", 2),
                  (s + "radius", s + "humerus", "0 -1 0", 2)]
    text = ":root\n order TX TY TZ RX RY RZ\n axis XYZ\n orientation 0 0 0\n:bonedata\n"
    for name, _, direction, length in bones:
        text += f" begin\n name {name}\n direction {direction}\n length {length}\n axis 0 0 0 XYZ\n end\n"
    text += ":hierarchy\n begin\n" + "".join(f"  {p} {n}\n" for n, p, _, _ in bones) + " end\n"
    (tmp_path / "a.asf").write_text(text)
    (tmp_path / "a.amc").write_text("1\nroot 0 8 0 0 0 0\n")
    tracks, fps = skeleton.load_asf_amc(tmp_path / "a.asf", tmp_path / "a.amc")
    assert fps == 120
    assert tracks["ankle_r"][0] == pytest.approx([-1, 0, 0])
    assert tracks["toe_l"][0] == pytest.approx([1, 0, 1])
    assert tracks["wrist_l"][0] == pytest.approx([1, 5, 0])
    assert tracks["head_top"][0] == pytest.approx([0, 11, 0])


def test_compose_multiplies_left_to_right():
    from mocap2sprite.rotation import compose
    r = compose([[math.pi / 2, math.pi / 2]], "ZX")[0]
    assert r @ np.array([0, 0, 1]) == pytest.approx([1, 0, 0])
