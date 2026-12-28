"""BVH reader and forward kinematics."""
import re
from pathlib import Path

import numpy as np

from .rotation import compose


class Joint:
    def __init__(self, name, parent, end=False):
        self.name, self.parent, self.end = name, parent, end
        self.offset = np.zeros(3)
        self.channels = []
        self.first_channel = 0
        self.children = []


def parse_bvh(path):
    """Return (joints, frames array, fps). Joints are in file order."""
    text = Path(path).read_text(encoding="utf-8-sig", errors="replace")
    head, marker, motion = text.partition("MOTION")
    if not marker or "HIERARCHY" not in head:
        raise ValueError(f"{path}: not a BVH file (HIERARCHY/MOTION missing)")
    # Names run to the end of the line, so "Bip01 L Thigh" and
    # "mixamorig:Hips" both survive.
    pattern = re.compile(
        r"(?P<kind>ROOT|JOINT|End\s+Site)(?P<name>[^\n{]*)"
        r"|(?P<open>\{)|(?P<close>\})"
        r"|OFFSET\s+(?P<offset>\S+\s+\S+\s+\S+)"
        r"|CHANNELS\s+(?P<count>\d+)(?P<channels>(?:\s+[XYZ](?:position|rotation))*)",
        re.I)
    joints, stack, pending, used, total = [], [], None, set(), 0
    for m in pattern.finditer(head):
        if m["kind"]:
            parent = stack[-1] if stack else None
            end = m["kind"].lower().startswith("end")
            name = f"{parent.name}_End" if end and parent else m["name"].strip()
            if not name or name in used:
                raise ValueError(f"{path}: empty or duplicate joint name {name!r}")
            used.add(name)
            pending = Joint(name, parent, end)
            joints.append(pending)
            if parent:
                parent.children.append(pending)
        elif m["open"]:
            if pending is None:
                raise ValueError(f"{path}: unexpected '{{'")
            stack.append(pending)
            pending = None
        elif m["close"]:
            if not stack:
                raise ValueError(f"{path}: unexpected '}}'")
            stack.pop()
        elif not stack:
            raise ValueError(f"{path}: joint data outside a joint")
        elif m["offset"]:
            stack[-1].offset = np.array([float(v) for v in m["offset"].split()])
        else:
            joint = stack[-1]
            joint.channels = m["channels"].split()
            if len(joint.channels) != int(m["count"]):
                raise ValueError(f"{path}: channel count mismatch at {joint.name}")
            joint.first_channel = total
            total += len(joint.channels)
    if stack or not joints:
        raise ValueError(f"{path}: broken joint hierarchy")
    info = re.search(r"Frames:\s*(\d+)\s+Frame\s+Time:\s*(\S+)", motion, re.I)
    if not info:
        raise ValueError(f"{path}: frame count or frame time missing")
    count, frame_time = int(info[1]), float(info[2])
    values = np.array(motion[info.end():].split(), float)
    if frame_time <= 0 or count < 1 or values.size != count * total:
        raise ValueError(f"{path}: expected {count}x{total} motion values, got {values.size}")
    return joints, values.reshape(count, total), 1 / frame_time


def world_positions(joints, frames):
    """Return {joint name: (frames, 3)} in the file's own units."""
    position, rotation = {}, {}
    for joint in joints:
        move = np.zeros((len(frames), 3))
        axes, columns, moved = [], [], False
        for i, channel in enumerate(joint.channels):
            column = joint.first_channel + i
            if channel.lower().endswith("position"):
                move[:, "XYZ".index(channel[0].upper())] = frames[:, column]
                moved = True
            else:
                axes.append(channel[0].upper())
                columns.append(column)
        local = compose(np.radians(frames[:, columns]), axes)
        if joint.parent is None:
            position[joint.name] = joint.offset + move
            rotation[joint.name] = local
            continue
        # A non-root position channel replaces the rest offset.
        offset = move if moved else np.repeat(joint.offset[None], len(frames), axis=0)
        parent = joint.parent.name
        position[joint.name] = position[parent] + np.einsum("nij,nj->ni", rotation[parent], offset)
        rotation[joint.name] = rotation[parent] @ local
    return position
