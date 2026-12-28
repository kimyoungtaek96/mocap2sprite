"""Find the body landmarks we need in differently named skeletons."""
import re

import numpy as np

from . import asf, bvh

LANDMARKS = ("root", "neck", "head", "head_top") + tuple(
    f"{part}_{side}" for side in "rl"
    for part in ("shoulder", "elbow", "wrist", "hip", "knee", "ankle", "toe"))

# First match wins. "arm" comes before "shoulder" because in Mixamo and
# MotionBuilder skeletons "RightShoulder" is the collar bone.
SIDED = {
    "shoulder": ("uparm", "upperarm", "arm", "shoulder", "humerus"),
    "elbow": ("forearm", "lowerarm", "lowarm", "elbow", "radius"),
    "wrist": ("hand", "wrist"),
    "hip": ("upleg", "upperleg", "thigh", "hip", "femur"),
    "knee": ("lowleg", "lowerleg", "leg", "calf", "shin", "knee", "tibia"),
    "ankle": ("foot", "ankle"),
    "toe": ("toebase", "toe", "toes", "toe0", "ball"),
}
CENTER = {
    "root": ("hips", "pelvis", "root", "hip"),
    "neck": ("neck", "neck1", "neck01", "upperneck", "lowerneck"),
    "head": ("head",),
}


def _key(name):
    name = name.rsplit(":", 1)[-1].lower()
    name = re.sub(r"^(mixamorig\d*|bip0*\d*|bone)[ _.-]*", "", name) or name
    return re.sub(r"[^a-z0-9]", "", name)


def guess_mapping(names):
    """Return {landmark: joint name} for whatever can be recognized."""
    keys = {}
    for name in names:
        keys.setdefault(_key(name), name)
    found = {}
    for landmark, options in CENTER.items():
        match = next((keys[o] for o in options if o in keys), None)
        if match:
            found[landmark] = match
    for side, words in (("r", ("right", "r")), ("l", ("left", "l"))):
        for part, options in SIDED.items():
            match = next((keys[k] for o in options for w in words
                          for k in (w + o, o + w) if k in keys), None)
            if match:
                found[f"{part}_{side}"] = match
    return found


def _extend_head(neck, head):
    """Skull tip when the file has none: carry on along neck -> head."""
    return head + 1.6 * (head - neck)


def _require(tracks, names, path):
    missing = [k for k in LANDMARKS if k not in tracks]
    if missing:
        raise ValueError(
            f"{path}: could not identify {', '.join(missing)}.\n"
            f"Joints in this file: {', '.join(names)}\n"
            'Name them yourself with --map, e.g. {"hip_r": "MyRightThigh"}')
    return tracks


def load_bvh(path, mapping=None):
    joints, frames, fps = bvh.parse_bvh(path)
    world = bvh.world_positions(joints, frames)
    by_name = {j.name: j for j in joints}
    names = [j.name for j in joints if not j.end]
    chosen = guess_mapping(names)
    # A root called "Bip01" or similar matches nothing; the first joint is it.
    chosen.setdefault("root", joints[0].name)
    for landmark, name in (mapping or {}).items():
        if landmark not in LANDMARKS or name not in world:
            raise ValueError(f"--map: unknown landmark or joint {landmark!r}: {name!r}")
        chosen[landmark] = name
    tracks = {k: world[v] for k, v in chosen.items()}

    def end_site(name):
        """End site directly below a joint, unless it sits on the joint itself."""
        site = next((c for c in by_name[name].children if c.end), None)
        return world[site.name] if site and np.linalg.norm(site.offset) > 1e-6 else None

    for side in "rl":
        if f"toe_{side}" not in tracks and f"ankle_{side}" in chosen:
            tip = end_site(chosen[f"ankle_{side}"])
            if tip is not None:
                tracks[f"toe_{side}"] = tip
    if "head" in tracks and "neck" in tracks and "head_top" not in tracks:
        top = end_site(chosen["head"])
        if top is None:
            named = next((n for n in names if _key(n) in ("headtopend", "headend", "headtop",
                                                         "headnub")), None)
            top = world[named] if named else None
        tracks["head_top"] = _extend_head(tracks["neck"], tracks["head"]) if top is None else top
    return _require(tracks, names, path), fps


def load_asf_amc(asf_path, amc_path, fps=120.0):
    """CMU-style bone names. AMC files carry no frame rate; CMU uses 120."""
    bones = asf.parse_asf(asf_path)
    head, tail = asf.world_positions(bones, asf.parse_amc(amc_path))
    source = {"root": (head, "root"), "neck": (head, "upperneck"), "head": (head, "head"),
              "head_top": (tail, "head")}
    for side in "rl":
        source.update({
            f"shoulder_{side}": (head, side + "humerus"), f"elbow_{side}": (head, side + "radius"),
            f"wrist_{side}": (tail, side + "radius"), f"hip_{side}": (head, side + "femur"),
            f"knee_{side}": (head, side + "tibia"), f"ankle_{side}": (head, side + "foot"),
            f"toe_{side}": (tail, side + "foot")})
    tracks = {k: where[name] for k, (where, name) in source.items() if name in where}
    return _require(tracks, list(bones), asf_path), float(fps)
