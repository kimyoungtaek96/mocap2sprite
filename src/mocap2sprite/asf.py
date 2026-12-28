"""Acclaim ASF skeleton + AMC motion reader and forward kinematics.

Bone directions and axes are given in the global frame, so every bone uses
    W(bone) = W(parent) * C * M * C^-1
    tail(bone) = head(bone) + W(bone) * direction * length
with C from "axis" and M from the AMC angles. "axis a b c XYZ" applies X first.
"""
import re
from pathlib import Path

import numpy as np

from .rotation import compose


def _numbers(text):
    return [float(v) for v in text.split()]


def _fixed(angles, order):
    """Constant rotation. The first listed axis is applied first."""
    order = order.upper()
    return compose(np.radians([angles[::-1]]), order[::-1])[0]


def parse_asf(path):
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    text = re.sub(r"#[^\n]*", "", text)
    sections = {m[1].lower(): m[2] for m in
                re.finditer(r"^\s*:(\w+)(.*?)(?=^\s*:\w|\Z)", text, re.M | re.S)}
    for need in ("root", "bonedata", "hierarchy"):
        if need not in sections:
            raise ValueError(f"{path}: section :{need} missing")

    def field(body, name, default=None):
        m = re.search(rf"^\s*{name}\s+([^\n]+)", body, re.M | re.I)
        return m[1].strip() if m else default

    root = sections["root"]
    bones = {"root": {
        "parent": None, "direction": np.zeros(3), "length": 0.0,
        "dof": field(root, "order", "TX TY TZ RX RY RZ").lower().split(),
        "axis": _fixed(_numbers(field(root, "orientation", "0 0 0")),
                       field(root, "axis", "XYZ"))}}
    for m in re.finditer(r"^\s*begin\b(.*?)^\s*end\b", sections["bonedata"], re.M | re.S):
        body = m[1]
        name = field(body, "name")
        axis = field(body, "axis", "0 0 0 XYZ").split()
        bones[name] = {
            "parent": None, "length": float(field(body, "length", "0")),
            "direction": np.array(_numbers(field(body, "direction", "0 0 0"))),
            "dof": field(body, "dof", "").lower().split(),
            "axis": _fixed([float(v) for v in axis[:3]], axis[3] if len(axis) > 3 else "XYZ")}
    order = ["root"]
    for line in sections["hierarchy"].splitlines():
        parts = line.split()
        if len(parts) < 2:
            continue
        for child in parts[1:]:
            if parts[0] not in bones or child not in bones:
                raise ValueError(f"{path}: unknown bone in hierarchy line {line.strip()!r}")
            bones[child]["parent"] = parts[0]
            order.append(child)
    # Parents first, whatever the order of the hierarchy lines.
    done, sorted_names = set(), []
    while len(sorted_names) < len(order):
        ready = [n for n in order if n not in done and
                 (bones[n]["parent"] is None or bones[n]["parent"] in done)]
        if not ready:
            raise ValueError(f"{path}: hierarchy is not a tree under root")
        done.update(ready)
        sorted_names.extend(ready)
    return {n: bones[n] for n in sorted_names}


def parse_amc(path):
    """Return a list of {bone: values}."""
    frames = []
    for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        parts = line.split()
        if not parts or parts[0][0] in "#:!":
            continue
        if len(parts) == 1 and parts[0].isdigit():
            frames.append({})
        elif not frames:
            raise ValueError(f"{path}: motion data before the first frame number")
        else:
            frames[-1][parts[0]] = [float(v) for v in parts[1:]]
    if not frames:
        raise ValueError(f"{path}: no frames")
    return frames


def world_positions(bones, frames):
    """Return ({bone: head positions}, {bone: tail positions}) in file units."""
    head, tail, rotation = {}, {}, {}
    for name, bone in bones.items():
        values = np.zeros((len(frames), len(bone["dof"])))
        for i, frame in enumerate(frames):
            row = frame.get(name, [])
            if row and len(row) != len(bone["dof"]):
                raise ValueError(f"frame {i + 1}: {name} has {len(row)} values, "
                                 f"skeleton expects {len(bone['dof'])}")
            values[i, :len(row)] = row
        turns = [k for k, d in enumerate(bone["dof"]) if d[0] == "r"]
        # Listed first means applied first, hence the reversed product.
        motion = compose(np.radians(values[:, turns[::-1]]),
                         [bone["dof"][k][1].upper() for k in turns[::-1]])
        local = bone["axis"] @ motion @ bone["axis"].T
        if bone["parent"] is None:
            rotation[name] = local
            head[name] = np.zeros((len(frames), 3))
            for k, d in enumerate(bone["dof"]):
                if d[0] == "t":
                    head[name][:, "xyz".index(d[1])] = values[:, k]
        else:
            rotation[name] = rotation[bone["parent"]] @ local
            head[name] = tail[bone["parent"]]
        tail[name] = head[name] + rotation[name] @ (bone["direction"] * bone["length"])
    return head, tail
