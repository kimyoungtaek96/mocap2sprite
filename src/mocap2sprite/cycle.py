"""Find one clean walk/run cycle and turn it into N looping 2D poses."""
import math

import numpy as np

MIN_SECONDS, MAX_SECONDS = 0.35, 2.5

# OpenPose BODY-18 order, then head top, toes and heels.
JOINT_NAMES = [
    "nose", "neck", "right_shoulder", "right_elbow", "right_wrist",
    "left_shoulder", "left_elbow", "left_wrist", "right_hip", "right_knee",
    "right_ankle", "left_hip", "left_knee", "left_ankle", "right_eye",
    "left_eye", "right_ear", "left_ear", "head_top", "right_toe", "left_toe",
    "right_heel", "left_heel"]
ESTIMATED = {0, 14, 15, 16, 17, 21, 22}  # derived from the head and ankles
SOLES = (10, 13, 19, 20, 21, 22)


def _smooth(values, window):
    window = max(1, int(window)) | 1  # odd, so the length is preserved
    if window == 1 or len(values) <= window:
        return np.asarray(values, float)
    padded = np.pad(values, window // 2, mode="edge")
    return np.convolve(padded, np.ones(window) / window, mode="valid")


def find_strikes(height, fps):
    """Frames where a foot is lowest, one per ground contact."""
    smooth = _smooth(height, round(fps * 0.05))
    span = smooth.max() - smooth.min()
    if span <= 1e-9:
        return []
    low = smooth <= smooth.min() + 0.15 * span
    strikes, i = [], 0
    while i < len(low):
        if not low[i]:
            i += 1
            continue
        j = i
        while j + 1 < len(low) and low[j + 1]:
            j += 1
        strikes.append(i + int(np.argmin(smooth[i:j + 1])))
        i = j + 1
    return strikes


def find_cycles(right_height, left_height, fps):
    """(start, end) between strikes of one foot with one strike of the other between."""
    strikes = sorted([(i, "r") for i in find_strikes(right_height, fps)]
                     + [(i, "l") for i in find_strikes(left_height, fps)])
    cycles = []
    for (a, side), (_, other), (b, again) in zip(strikes, strikes[1:], strikes[2:]):
        if side == again != other and MIN_SECONDS <= (b - a) / fps <= MAX_SECONDS:
            cycles.append((a, b))
    return cycles


def _sample(track, times):
    source = np.arange(len(track))
    return np.stack([np.interp(times, source, track[:, k]) for k in range(3)], axis=1)


def _body_height(tracks):
    ankles = (tracks["ankle_r"] + tracks["ankle_l"]) / 2
    return float(np.median(np.linalg.norm(tracks["head_top"] - ankles, axis=1)))


def _facing(tracks, start, end):
    """Horizontal unit vector the feet point along, averaged over the window."""
    total = sum((tracks[f"toe_{s}"] - tracks[f"ankle_{s}"])[start:end + 1].sum(axis=0)
                for s in "rl")[[0, 2]]
    length = np.linalg.norm(total)
    if length <= 1e-9:
        raise ValueError("feet have no horizontal direction; cannot tell which way it faces")
    return total / length


def _project(points, forward):
    """Side view. x: forward, y: down, depth: toward the viewer (the right side)."""
    x = points[..., 0] * forward[0] + points[..., 2] * forward[1]
    depth = -points[..., 0] * forward[1] + points[..., 2] * forward[0]
    return np.stack([x, -points[..., 1], depth], axis=-1)


def _landmarks(track):
    """(frames, 23, 3) joints. Face points and heels are estimated."""
    head, top = track["head"], track["head_top"]
    size = np.linalg.norm((top - head)[:, :2], axis=1, keepdims=True)
    ahead = np.array([1.0, 0, 0])

    def face(up, front):
        return head + up * (top - head) + front * size * ahead

    def heel(side):
        ankle, toe = track[f"ankle_{side}"], track[f"toe_{side}"]
        point = ankle - 0.45 * (toe - ankle)
        point[:, 1] = np.maximum(ankle[:, 1], toe[:, 1])  # on the sole, not in the air
        return point

    columns = [face(.30, .30), track["neck"]]
    for side in "rl":
        columns += [track[f"{p}_{side}"] for p in ("shoulder", "elbow", "wrist")]
    for side in "rl":
        columns += [track[f"{p}_{side}"] for p in ("hip", "knee", "ankle")]
    columns += [face(.42, .142), face(.42, .118), face(.38, -.048), face(.38, -.072), top,
                track["toe_r"], track["toe_l"], heel("r"), heel("l")]
    return np.stack(columns, axis=1)


def _pick_window(tracks, fps, in_place):
    n = len(tracks["root"])
    heights = [(tracks[f"toe_{s}"][:, 1] + tracks[f"ankle_{s}"][:, 1]) / 2 for s in "rl"]
    cycles = find_cycles(*heights, fps)
    if not cycles:
        raise ValueError("no walk/run cycle found: need two steps of alternating feet "
                         f"lasting {MIN_SECONDS}-{MAX_SECONDS} s. Try --slice to select them")
    body = _body_height(tracks)
    names = [k for k in tracks if k != "root"]
    root = tracks["root"][:, [0, 2]]
    best, reasons = None, set()
    for start, end in cycles:
        period = end - start
        # A few phase shifts: heel impacts make a poor place for the seam.
        for shift in range(0, period // 2 + 1, max(1, period // 16)):
            a, b = start + shift, end + shift
            if b >= n:
                break
            move = root[b] - root[a]
            travel = float(np.linalg.norm(move))
            if not in_place:
                if travel < 0.25 * body:
                    reasons.add("standing still")
                    continue
                side = np.array([-move[1], move[0]]) / travel
                bend = float(np.abs((root[a:b + 1] - root[a]) @ side).max())
                if travel / (travel + bend) < 0.9:
                    reasons.add("turning")
                    continue
            gap = max(np.linalg.norm((tracks[k][b] - tracks["root"][b])
                                     - (tracks[k][a] - tracks["root"][a])) for k in names)
            # Ignore rounding noise so equal windows always give the earliest one.
            if best is None or gap < best[0] - 1e-5 * body:
                best = (float(gap), a, b, travel)
    if best is None:
        raise ValueError("no straight, travelling cycle found "
                         f"({', '.join(sorted(reasons)) or 'clip too short'}). "
                         "For treadmill or in-place clips use --in-place")
    gap, a, b, travel = best
    return a, b, gap / body, travel, len(cycles)


def convert(tracks, fps, motion="walk", frames=None, out_fps=12, in_place=False,
            fix_seam=True, window=None):
    """Return a pose dict: one loop, facing right, body height 1, y down."""
    if out_fps <= 0:
        raise ValueError("fps must be positive")
    if frames is not None and frames < 2:
        raise ValueError("a cycle needs at least 2 frames")
    first = 0
    if window:
        first, last = window
        tracks = {k: v[first:last] for k, v in tracks.items()}
    if len(tracks["root"]) < 3:
        raise ValueError("clip has fewer than 3 frames")
    start, end, gap, travel, found = _pick_window(tracks, fps, in_place)
    seconds = (end - start) / fps
    count = frames or max(2, round(seconds * out_fps))
    forward = _facing(tracks, start, end)

    times = np.linspace(start, end, count + 1)  # the last sample closes the loop
    flat = {k: _project(_sample(v, times), forward) for k, v in tracks.items()}
    joints = _landmarks(flat)
    pelvis = (joints[:, 8] + joints[:, 11]) / 2
    local = joints - pelvis[:, None]
    phase = np.linspace(0, 1, count + 1)
    root = pelvis - pelvis[0]
    root -= phase[:, None] * root[-1]  # remove travel, keep bob
    root -= root[:-1].mean(axis=0)
    if fix_seam:  # spread the leftover mismatch evenly so frame N equals frame 0
        local -= (phase - 0.5)[:, None, None] * (local[-1] - local[0])
    local, root = local[:-1], root[:-1]

    ys = local[..., 1] + root[:, None, 1]
    floor, top = ys[:, SOLES].max(), ys[:, 18].min()
    height = float(floor - top)
    if height <= 0:
        raise ValueError("head is below the feet; is the file Y-up?")
    local, root = local / height, root / height
    out = []
    for points, offset in zip(local, root):
        out.append({
            "duration_ms": 1000 / out_fps,
            "root_offset": [float(offset[0]), float(offset[1])],
            "joints": [{"x": float(x), "y": float(y), "depth": float(d),
                        "by": "estimated" if k in ESTIMATED else "mocap"}
                       for k, (x, y, d) in enumerate(points)]})
    data = {
        "schema_version": 1, "motion": motion, "loop": True, "facing": "right",
        "near_side": "right", "coordinate_space": "pelvis_relative_body_height",
        "joint_names": JOINT_NAMES, "floor_y": float(floor / height), "fps": out_fps,
        "duration_ms": count * 1000 / out_fps,
        "stride_body_heights": None if in_place else travel / height,
        "source": {"fps": fps, "frames": [first + start, first + end],
                   "duration_ms": seconds * 1000, "cycles_found": found,
                   "seam_gap_body_heights": gap, "seam_fixed": bool(fix_seam)},
        "frames": out}
    data["contacts"] = contacts(data)
    data["arm_swing"] = arm_swing(data)
    return data


def contacts(data, tolerance=0.02):
    """Frames where heel or toe is near the floor. A height guess, not a force plate."""
    out = {}
    for side, keys in (("right", (19, 21)), ("left", (20, 22))):
        out[side] = [i for i, f in enumerate(data["frames"]) if any(
            data["floor_y"] - f["joints"][k]["y"] - f["root_offset"][1] <= tolerance
            for k in keys)]
    return out


def arm_swing(data):
    """Does each arm swing with the opposite leg? Styles may legitimately differ."""
    def x(k):
        return np.array([f["joints"][k]["x"] for f in data["frames"]])

    feet, hands = x(10) - x(13), x(7) - x(4)
    amount = float(max(np.ptp(x(4)), np.ptp(x(7))))
    if amount < 0.03 or np.std(hands) < 1e-9 or np.std(feet) < 1e-9:
        return {"verdict": "still", "correlation": None, "swing": amount}
    r = float(np.corrcoef(feet, hands)[0, 1])
    verdict = "opposite" if r > 0.5 else "same-side" if r < -0.5 else "unclear"
    return {"verdict": verdict, "correlation": r, "swing": amount}


def set_heads(data, heads):
    """Chibi/heroic proportions: change head size, keep every limb angle."""
    if not math.isfinite(heads) or not 1.5 <= heads <= 12:
        raise ValueError("--heads must be between 1.5 and 12")
    head = float(np.mean([math.hypot(f["joints"][18]["x"] - f["joints"][1]["x"],
                                     f["joints"][18]["y"] - f["joints"][1]["y"])
                          for f in data["frames"]]))
    head_scale = 1 / heads / head
    body_scale = (1 - 1 / heads) / (1 - head)
    out = {**data, "heads": heads, "floor_y": data["floor_y"] * body_scale, "frames": []}
    if data.get("stride_body_heights") is not None:
        out["stride_body_heights"] = data["stride_body_heights"] * body_scale
    for frame in data["frames"]:
        neck = frame["joints"][1]
        joints = []
        for k, joint in enumerate(frame["joints"]):
            point = dict(joint)
            for axis in ("x", "y", "depth"):
                point[axis] = joint[axis] * body_scale
                if k in (0, 14, 15, 16, 17, 18):
                    point[axis] = (neck[axis] * body_scale
                                   + (joint[axis] - neck[axis]) * head_scale)
            joints.append(point)
        out["frames"].append({**frame, "joints": joints,
                              "root_offset": [v * body_scale for v in frame["root_offset"]]})
    out["contacts"] = contacts(out)
    return out
