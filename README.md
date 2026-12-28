# mocap2sprite

[한국어](README.ko.md)

Turn a walk or run motion capture clip (BVH, or ASF/AMC) into a looping 2D side-view pose cycle: numbered PNG guides to draw sprites over, a sprite strip, a GIF, and a JSON with every joint.

![8-frame walk, normal and 3-heads-tall proportions](docs/strip.png)

![walk](docs/walk.gif) ![chibi walk](docs/chibi.gif)

It finds one clean cycle in the clip, turns it to face right, removes the forward travel but keeps the up-and-down bob, closes the loop, and samples it to the number of frames you want.

## Install

Python 3.10 or newer.

```
pip install git+https://github.com/kimyoungtaek96/mocap2sprite
```

## Try it without any data

```
git clone https://github.com/kimyoungtaek96/mocap2sprite
cd mocap2sprite
pip install .
python examples/make_walk.py walk.bvh
mocap2sprite convert walk.bvh -o walk.json --frames 8 --fps 10 --render out
```

Open `out/preview.gif`. The images above come from this synthetic walk.

## Use

```
# 6-frame chibi run, 3 heads tall, on a 64 px canvas
mocap2sprite convert run.bvh -o run.json --name run --frames 6 --fps 12 --heads 3 --render run --size 64

# CMU-style skeleton + motion
mocap2sprite convert 35_01.amc --skeleton 35.asf -o walk.json --render walk

# OpenPose colors, for ControlNet
mocap2sprite render walk.json -o control --style openpose --size 512
```

| Option | What it does |
| --- | --- |
| `--frames N` | Frames in the cycle. Without it, the original speed is kept |
| `--fps N` | Playback rate, 12 by default |
| `--heads N` | Change the proportions without changing any limb angle |
| `--slice A:B` | Look for the cycle only in these source frames |
| `--in-place` | For treadmill or root-locked clips |
| `--map FILE` | Name the joints yourself, see below |
| `--license`, `--attribution` | Stored in the JSON, so the credit stays with the data |

`convert` prints how many pixels per second to move the sprite so its feet do not slide. The same number is in `sheet.json`.

**Near and far limbs.** The character faces right and you see its right side. Near limbs are bright, far limbs are dark. If you flip the finished sprite, left and right swap.

## Skeletons it recognizes

Joint names from Mixamo, MotionBuilder/CMU BVH, 3ds Max Biped, Unreal, and plain `RightHip`/`RightKnee` naming. To see what was recognized:

```
mocap2sprite joints clip.bvh
```

For anything else, write the missing ones in a JSON file and pass it with `--map`:

```json
{"hip_r": "MyRightThigh", "hip_l": "MyLeftThigh"}
```

## Limits

- Version 0.1. The math is tested against hand-worked positions and synthetic skeletons, **not yet against a large set of real capture files**. If a clip comes out wrong, please open an issue with the output of `mocap2sprite joints`.
- Walks and runs only: it needs two steps with alternating feet, roughly in a straight line. No idles, jumps or attacks.
- Files must be Y-up.
- Eyes, ears, nose and heels are estimated from the head and ankles (`"by": "estimated"` in the JSON).
- `contacts` are guessed from foot height.

## Pose JSON

`x` points forward, `y` points down, `depth` points at the viewer. Joints are relative to the middle of the hips, in body heights. To place a joint on a canvas:

```
px = center_x + (x + root_offset[0]) * height_px
py = floor_px + (y + root_offset[1] - floor_y) * height_px
```

The first 18 joints use the OpenPose BODY-18 order, followed by the head top, toes and heels.

## Motion data

No motion capture data is included. Check the license of what you use; converting a file does not change it.

## Development

```
pip install -e ".[test]"
pytest
```

[MIT](LICENSE)
