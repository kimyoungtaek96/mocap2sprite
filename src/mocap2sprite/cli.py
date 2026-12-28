"""Command line: mocap2sprite convert | render | joints"""
import argparse
import json
import sys
from pathlib import Path

from . import __version__, bvh, skeleton
from .cycle import convert, set_heads
from .render import render


def _window(text):
    try:
        lo, hi = (int(v) for v in text.split(":"))
    except ValueError:
        raise argparse.ArgumentTypeError("use FIRST:LAST, e.g. 100:400") from None
    if not 0 <= lo < hi:
        raise argparse.ArgumentTypeError("need 0 <= FIRST < LAST")
    return lo, hi


def _add_render_options(p):
    p.add_argument("--size", type=int, default=256, help="canvas width and height (256)")
    p.add_argument("--height", type=float, default=0.8, help="character height / canvas (0.8)")
    p.add_argument("--style", choices=("mannequin", "openpose"), default="mannequin")
    p.add_argument("--overwrite", action="store_true")


def build_parser():
    p = argparse.ArgumentParser(prog="mocap2sprite", description=(
        "Turn a walk/run motion capture clip into a looping 2D side-view pose cycle."))
    p.add_argument("--version", action="version", version=__version__)
    commands = p.add_subparsers(dest="command", required=True)
    c = commands.add_parser("convert", help="mocap file -> pose JSON (and images)")
    c.add_argument("motion_file", help=".bvh, or .amc together with --skeleton")
    c.add_argument("--skeleton", help=".asf file for an .amc")
    c.add_argument("--source-fps", type=float, default=120,
                   help="frame rate of the .amc, which does not store it (120)")
    c.add_argument("-o", "--out", required=True, help="pose JSON to write")
    c.add_argument("--render", metavar="DIR", help="also draw the frames into DIR")
    c.add_argument("--name", default="walk", help="motion name stored in the JSON (walk)")
    c.add_argument("--frames", type=int, help="frames per cycle (default: keep real speed)")
    c.add_argument("--fps", type=float, default=12, help="playback rate (12)")
    c.add_argument("--heads", type=float, help="body height in heads, e.g. 3 for chibi")
    c.add_argument("--slice", type=_window, metavar="FIRST:LAST", help="source frames to search")
    c.add_argument("--in-place", action="store_true", help="treadmill or root-locked clip")
    c.add_argument("--no-seam-fix", action="store_true", help="leave the loop mismatch as captured")
    c.add_argument("--map", metavar="JSON", help="file mapping landmarks to joint names")
    c.add_argument("--license", help="license of the source data, stored in the JSON")
    c.add_argument("--attribution", help="credit line of the source data, stored in the JSON")
    _add_render_options(c)
    r = commands.add_parser("render", help="pose JSON -> PNG frames, strip and GIF")
    r.add_argument("pose")
    r.add_argument("-o", "--out", required=True, metavar="DIR")
    _add_render_options(r)
    j = commands.add_parser("joints", help="show how a BVH's joints are recognized")
    j.add_argument("motion_file")
    return p


def _convert(a):
    out = Path(a.out)
    if out.exists() and not a.overwrite:
        raise FileExistsError(f"{out} exists; use --overwrite")
    kind = Path(a.motion_file).suffix.lower()
    mapping = json.loads(Path(a.map).read_text(encoding="utf-8")) if a.map else None
    if kind == ".bvh":
        tracks, fps = skeleton.load_bvh(a.motion_file, mapping)
    elif kind == ".amc":
        if not a.skeleton:
            raise ValueError("an .amc needs its .asf: add --skeleton FILE.asf")
        if mapping:
            raise ValueError("--map works with .bvh only")
        tracks, fps = skeleton.load_asf_amc(a.skeleton, a.motion_file, a.source_fps)
    else:
        raise ValueError("motion file must be .bvh or .amc")
    data = convert(tracks, fps, a.name, a.frames, a.fps, a.in_place, not a.no_seam_fix, a.slice)
    data["source"].update(file=Path(a.motion_file).name, license=a.license,
                          attribution=a.attribution)
    if a.heads:
        data = set_heads(data, a.heads)
    if a.render:
        info = render(data, a.render, a.size, a.height, a.style, a.overwrite)
        print(f"{a.render}: frames, strip.png, preview.gif, sheet.json")
        if info["speed_px_per_second"]:
            print(f"move the sprite {info['speed_px_per_second']:.0f} px/s to match its feet")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")
    s = data["source"]
    print(f"{out}: {len(data['frames'])} frames at {data['fps']:g} fps from source frames "
          f"{s['frames'][0]}-{s['frames'][1]}, arms: {data['arm_swing']['verdict']}")


def main(argv=None):
    a = build_parser().parse_args(argv)
    try:
        if a.command == "convert":
            _convert(a)
        elif a.command == "render":
            data = json.loads(Path(a.pose).read_text(encoding="utf-8"))
            render(data, a.out, a.size, a.height, a.style, a.overwrite)
            print(f"{a.out}: frames, strip.png, preview.gif, sheet.json")
        else:
            joints, frames, fps = bvh.parse_bvh(a.motion_file)
            found = skeleton.guess_mapping([j.name for j in joints if not j.end])
            print(f"{len(frames)} frames at {fps:.1f} fps")
            for landmark in skeleton.LANDMARKS:
                print(f"{landmark:12} {found.get(landmark, '-')}")
            print("all joints: " + ", ".join(j.name for j in joints if not j.end))
    except (ValueError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0
