"""Write a synthetic walking BVH, so the tool can be tried without any dataset.

    python examples/make_walk.py walk.bvh

The motion is a few sine curves, not captured data. It is free of any license.
"""
import math
import sys

NAMES = {
    "plain": dict(root="Hips", spine="Chest", neck="Neck", head="Head", collar="Collar",
                  shoulder="Shoulder", elbow="Elbow", wrist="Wrist", hip="Hip", knee="Knee",
                  ankle="Ankle", toe="Toe", side=("Right{}", "Left{}")),
    "mixamo": dict(root="mixamorig:Hips", spine="mixamorig:Spine", neck="mixamorig:Neck",
                   head="mixamorig:Head", collar="Shoulder", shoulder="Arm", elbow="ForeArm",
                   wrist="Hand", hip="UpLeg", knee="Leg", ankle="Foot", toe="ToeBase",
                   side=("mixamorig:Right{}", "mixamorig:Left{}")),
    "biped": dict(root="Bip01", spine="Bip01 Spine", neck="Bip01 Neck", head="Bip01 Head",
                  collar="Clavicle", shoulder="UpperArm", elbow="Forearm", wrist="Hand",
                  hip="Thigh", knee="Calf", ankle="Foot", toe="Toe0",
                  side=("Bip01 R {}", "Bip01 L {}")),
    "unreal": dict(root="pelvis", spine="spine_01", neck="neck_01", head="head",
                   collar="clavicle", shoulder="upperarm", elbow="lowerarm", wrist="hand",
                   hip="thigh", knee="calf", ankle="foot", toe="ball",
                   side=("{}_r", "{}_l")),
}


def build(style="plain", cycles=4, fps=60, period=1.0, heading=0.0, speed=1.3, arms=28.0):
    """Return BVH text of a Y-up walker. heading is in degrees around Y (0 = +Z)."""
    n = NAMES[style]
    lines, order = ["HIERARCHY"], []

    def joint(name, offset, children=(), end=None, root=False):
        order.append(name)
        lines.extend([("ROOT " if root else "JOINT ") + name, "{",
                      "OFFSET {} {} {}".format(*offset),
                      "CHANNELS 6 Xposition Yposition Zposition Zrotation Yrotation Xrotation"
                      if root else "CHANNELS 3 Zrotation Yrotation Xrotation"])
        for child in children:
            child()
        if end:
            lines.extend(["End Site", "{", "OFFSET {} {} {}".format(*end), "}"])
        lines.append("}")

    def leg(k):
        name, x = n["side"][k].format, (-.1, .1)[k]
        joint(name(n["hip"]), (x, 0, 0), [lambda: joint(name(n["knee"]), (0, -.45, 0), [
            lambda: joint(name(n["ankle"]), (0, -.43, 0), [
                lambda: joint(name(n["toe"]), (0, -.06, .15), end=(0, 0, .06))])])])

    def arm(k):
        name, x = n["side"][k].format, (-1, 1)[k]
        joint(name(n["collar"]), (x * .03, .4, 0), [
            lambda: joint(name(n["shoulder"]), (x * .15, 0, 0), [
                lambda: joint(name(n["elbow"]), (0, -.28, 0), [
                    lambda: joint(name(n["wrist"]), (0, -.26, 0), end=(0, -.1, 0))])])])

    joint(n["root"], (0, 0, 0), [
        lambda: leg(0), lambda: leg(1),
        lambda: joint(n["spine"], (0, .12, 0), [
            lambda: arm(0), lambda: arm(1),
            lambda: joint(n["neck"], (0, .43, 0), [
                lambda: joint(n["head"], (0, .1, 0), end=(0, .2, 0))])])], root=True)

    count = round(cycles * period * fps) + 1
    rows, turn = [], math.radians(heading)
    for i in range(count):
        t = i / fps
        # X rotation: negative swings a hanging limb forward (+Z).
        pose, lowest = {}, 0.0
        for k in (0, 1):
            phase = 2 * math.pi * t / period + k * math.pi
            hip = 26 * math.sin(phase)
            knee = 6 + 50 * max(0.0, math.cos(phase - .35)) ** 2
            foot = -(knee - hip) * .75
            name = n["side"][k].format
            pose[name(n["hip"])], pose[name(n["knee"])] = -hip, knee
            pose[name(n["ankle"])] = foot
            pose[name(n["shoulder"])] = arms * math.sin(phase)
            pose[name(n["elbow"])] = -18
            a, b, c = (math.radians(v) for v in (-hip, knee - hip, knee - hip + foot))
            ankle = -.45 * math.cos(a) - .43 * math.cos(b)
            toe = ankle - .06 * math.cos(c) - .15 * math.sin(c)
            lowest = min(lowest, toe, ankle - .06)
        z = speed * t
        row = [z * math.sin(turn), -lowest, z * math.cos(turn), 0, heading, 0]
        for name in order[1:]:
            row += [0, 0, pose.get(name, 0)]
        rows.append(" ".join(f"{v:.5f}" for v in row))
    return "\n".join(lines + ["MOTION", f"Frames: {count}", f"Frame Time: {1 / fps:.7f}"] + rows) + "\n"


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python make_walk.py OUTPUT.bvh")
    with open(sys.argv[1], "x", encoding="utf-8") as stream:
        stream.write(build())
