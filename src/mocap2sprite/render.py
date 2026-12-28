"""Draw poses as mannequin guides or OpenPose control images."""
import json
import math
from pathlib import Path

from PIL import Image, ImageDraw

EDGES = [(1, 2), (1, 5), (2, 3), (3, 4), (5, 6), (6, 7), (1, 8), (8, 9), (9, 10), (1, 11),
         (11, 12), (12, 13), (1, 0), (0, 14), (14, 16), (0, 15), (15, 17)]
COLORS = [(255, 0, 0), (255, 85, 0), (255, 170, 0), (255, 255, 0), (170, 255, 0),
          (85, 255, 0), (0, 255, 0), (0, 255, 85), (0, 255, 170), (0, 255, 255),
          (0, 170, 255), (0, 85, 255), (0, 0, 255), (85, 0, 255), (170, 0, 255),
          (255, 0, 255), (255, 0, 170), (255, 0, 85)]
NEAR_ARM, FAR_ARM = "#f2a65a", "#8a5a34"
NEAR_LEG, FAR_LEG = "#5aa9e6", "#2f5f86"
TORSO, HEAD = "#d9dde6", "#eef1f6"


def _points(data, frame, size, height):
    scale = size * height
    dx, dy = frame["root_offset"]
    return [(size / 2 + (j["x"] + dx) * scale,
             size * 0.92 + (j["y"] + dy - data["floor_y"]) * scale) for j in frame["joints"]]


def _capsule(draw, a, b, width, color):
    r = width / 2
    draw.line((*a, *b), fill=color, width=max(1, round(width)))
    for x, y in (a, b):
        draw.ellipse((x - r, y - r, x + r, y + r), fill=color)


def _mannequin(draw, p, unit):
    def limb(keys, width, color):
        for a, b in zip(keys, keys[1:]):
            _capsule(draw, p[a], p[b], width * unit, color)

    # Far to near: left arm, left leg, torso, head, right leg, right arm.
    limb((5, 6, 7), .045, FAR_ARM)
    limb((11, 12, 13), .06, FAR_LEG)
    limb((22, 20), .04, FAR_LEG)
    hip = ((p[8][0] + p[11][0]) / 2, (p[8][1] + p[11][1]) / 2)
    _capsule(draw, p[1], hip, .1 * unit, TORSO)
    top, neck = p[18], p[1]
    r = math.dist(top, neck) * .42
    cx, cy = top[0] + (neck[0] - top[0]) * .42, top[1] + (neck[1] - top[1]) * .42
    draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=HEAD)
    draw.ellipse((p[0][0] - .012 * unit, p[0][1] - .012 * unit,
                  p[0][0] + .012 * unit, p[0][1] + .012 * unit), fill=NEAR_ARM)
    limb((8, 9, 10), .06, NEAR_LEG)
    limb((21, 19), .04, NEAR_LEG)
    limb((2, 3, 4), .045, NEAR_ARM)


def _openpose(draw, p, size):
    stick = max(2, round(size / 128))
    for k, (a, b) in enumerate(EDGES):
        (x, y), (xx, yy) = p[a], p[b]
        length = math.hypot(xx - x, yy - y)
        if length:
            nx, ny = -(yy - y) / length * stick, (xx - x) / length * stick
            draw.polygon([(x + nx, y + ny), (xx + nx, yy + ny), (xx - nx, yy - ny),
                          (x - nx, y - ny)], fill=tuple(round(v * .6) for v in COLORS[k]))
    for k in range(18):
        x, y = p[k]
        draw.ellipse((x - stick, y - stick, x + stick, y + stick), fill=COLORS[k])


def draw_frame(data, frame, size=256, height=0.8, style="mannequin"):
    """One RGBA image. Every frame shares the same floor and center."""
    if not 16 <= size <= 4096 or not 0 < height <= 0.9:
        raise ValueError("size must be 16-4096 and height in (0, 0.9]")
    zoom = 1 if style == "openpose" else max(1, min(4, 2048 // size))
    big = size * zoom
    image = Image.new("RGBA", (big, big), (0, 0, 0, 255 if style == "openpose" else 0))
    points = _points(data, frame, big, height)
    if any(not (0 <= x < big and 0 <= y < big) for x, y in points):
        raise ValueError("pose does not fit the canvas; use a smaller --height")
    draw = ImageDraw.Draw(image)
    if style == "openpose":
        _openpose(draw, points, big)
    elif style == "mannequin":
        _mannequin(draw, points, big * height)
    else:
        raise ValueError(f"unknown style {style!r}")
    return image if zoom == 1 else image.resize((size, size), Image.Resampling.LANCZOS)


def render(data, out_dir, size=256, height=0.8, style="mannequin", overwrite=False):
    """Write frame PNGs, a sprite strip and a preview GIF."""
    out = Path(out_dir)
    if out.exists() and any(out.iterdir()) and not overwrite:
        raise FileExistsError(f"{out} is not empty; use --overwrite")
    images = [draw_frame(data, f, size, height, style) for f in data["frames"]]
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("frame_*.png"):
        old.unlink()
    strip = Image.new("RGBA", (size * len(images), size))
    for i, image in enumerate(images):
        image.save(out / f"frame_{i:02d}.png")
        strip.paste(image, (i * size, 0))
    strip.save(out / "strip.png")
    # GIF stores 10 ms steps, so carry the rounding error over to the next frame.
    times, elapsed = [], 0.0
    for frame in data["frames"]:
        after = elapsed + frame["duration_ms"]
        times.append(max(20, round(after / 10) * 10 - round(elapsed / 10) * 10))
        elapsed = after
    flat = [Image.alpha_composite(Image.new("RGBA", im.size, "#1b2130"), im).convert("RGB")
            for im in images]
    flat[0].save(out / "preview.gif", save_all=True, append_images=flat[1:], duration=times,
                 loop=0, disposal=2)
    stride = data.get("stride_body_heights")
    info = {"frame_size": size, "frames": len(images), "fps": data["fps"], "style": style,
            "speed_px_per_second":
                None if stride is None else stride * size * height / (data["duration_ms"] / 1000)}
    (out / "sheet.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    return info
