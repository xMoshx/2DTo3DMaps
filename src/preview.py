"""Baked sheets under a day's sun: what their maps do, with no engine.

    python 2DTo3DMaps preview Art/Props/oak.aseprite                          # -> .2DTo3DMaps/preview/sun_oak.gif
    python 2DTo3DMaps preview Art/Props/oak.aseprite Art/Props/bench.aseprite    # side by side, each in the other's shadow
    python 2DTo3DMaps preview Art/Props/oak.aseprite --frame 3                # another frame than the first; one inside a tag plays its clip,
                                                                      # and a character with no tags is one clip, all of it

The sun rises on the right, stands straight overhead at noon and sets on the left, and shader.py draws what a shader would: a sprite
lit by its normals, the shadow it casts and the one it casts on itself. It reads the finished maps, so bake first. A lamp glows but
lights nothing round it: the sun and the sky are the only lights.

A game shows its sheets in its own light by calling picture() with its suns, floor and display, after shader.use() with its numbers.
"""
import argparse
import multiprocessing
import os

import numpy as np
from PIL import Image

import aseprite
import bake
import config
import shader
import sheet_reader

STEPS = 36                                             # suns in a day
LOW, HIGH = 25.0, 90.0                                 # degrees up: the sun at its rising and at noon
ACROSS = 90.0                                          # degrees it stands either side of the viewer when it is low
WARM, WHITE = (1.30, 0.88, 0.52), (1.15, 1.08, 0.95)   # its colour low and high (linear)
SKY = (0.30, 0.36, 0.48)
FLOOR = np.full((1, 1, 3), (102, 115, 84), np.uint8)
WIDE, MS, MARGIN, GAP = 960, 90, 6 / 32, 10 / 32       # screen px a picture is wide, about; a step's ms; units round it all and between two sheets
FAINT = 0.1                                            # a sun that lights the ground less than this much of the sky's light has no shadow to see


def suns(steps=STEPS):
    """A day of shader.shade()'s suns."""
    out = []
    for t in (np.arange(steps) + 0.5) / steps:
        high = np.sin(np.pi * t) ** 2                                       # slow at the ends and at noon
        out.append({"dir": shader.direction(LOW + (HIGH - LOW) * high, 180 - ACROSS + 2 * ACROSS * t),
                    "colour": np.array(WARM) + (np.array(WHITE) - WARM) * high, "sky": np.array(SKY), "sky_shape": (0.55, 1.0)})
    return out


def stand(paths, frame=1):
    """Baked sheets side by side on one ground line -> [(a sheet's parts, each its Sprites; the frames it plays)]."""
    out, x = [], 0.0
    for path in paths:
        units = [sheet_reader.read(path, part) for part in sheet_reader.baked_parts(path)]
        ground = aseprite.ground(path) if path.endswith(".aseprite") else None
        n = len(units[0].frames)
        if not 1 <= frame <= n:
            raise SystemExit(f"{config.rel(path)} has {n} frames, no frame {frame}")
        clip = next(c for c, _ in units[0].clips if frame - 1 in c)
        if config.kind(path) == "actor" and len(units[0].clips) == n:          # no tags: the sheet is one move
            clip = range(n)
        painted = np.nonzero(np.any([u.frames[i][..., 3] > 0 for u in units for i in clip], axis=(0, 1)))[0]
        left, right = ((c - units[0].frames[0].shape[1] / 2) / shader.LOOK.ppu for c in (painted[0], painted[-1] + 1))
        x = np.round((x - left) * shader.LOOK.ppu) / shader.LOOK.ppu
        out.append(([shader.sprites(u, ground, x) for u in units], clip))
        x += right + GAP
    return out


def window(sprites, days):
    """The least window that holds the sprites and every shadow that shows, in whole art px (x0, y0, x1, y1 units)."""
    boxes = []
    for sp in sprites:
        there = sp.albedo[..., 3] > 0
        if there.any():
            boxes.append((sp.wx[there].min(), sp.wy[there].min(), sp.wx[there].max(), sp.wy[there].max()))
    corners = np.concatenate([shader.corners(sp) for sp in sprites])
    for sun in days:
        if np.max(sun["colour"]) * sun["dir"][2] > FAINT * np.max(sun["sky"]):
            spots = corners[:, :2] - sun["dir"][:2] * (corners[:, 2:3] / sun["dir"][2])
            boxes.append((*spots.min(0), *spots.max(0)))
    boxes, px = np.array(boxes), shader.LOOK.ppu
    return (*(np.floor((boxes[:, :2].min(0) - MARGIN) * px) / px), *(np.ceil((boxes[:, 2:].max(0) + MARGIN) * px) / px))


def _step(job):
    sprites, sun, where, floor, show = job
    x0, y0, x1, y1 = (int(round(v * shader.LOOK.ppu)) for v in where)
    across, up = np.arange(x0, x1) % floor.shape[1], np.arange(y1 - 1, y0 - 1, -1) % floor.shape[0]     # the floor repeats from the world's origin
    lin = shader.shade(sprites, sun, where, ground_albedo=floor[floor.shape[0] - 1 - up][:, across].reshape(-1, 3) / 255)["lin"]
    return np.round(np.clip(show(lin), 0, 1) * 255).astype(np.uint8)


def picture(paths, frame=1, days=None, floor=FLOOR, show=shader.srgb):
    """Baked sheets under a day of suns (suns()) on a floor (h, w, 3) uint8 that repeats; show: linear colour -> what the screen shows, 0..1.
    -> the pictures, a sun each, (H, W, 3) uint8."""
    days, sheets = days or suns(), stand(paths, frame)
    where = window([part[i] for parts, clip in sheets for part in parts for i in clip], days)
    jobs = [([part[clip[k % len(clip)]] for parts, clip in sheets for part in parts], sun, where, floor, show) for k, sun in enumerate(days)]
    with multiprocessing.Pool(min(os.cpu_count(), 8), shader.use, (shader.LOOK,)) as pool:
        return pool.map(_step, jobs, 1)


def save(pictures, out):
    """Pictures as a looping .gif, as many whole screen px an art px as WIDE holds (2 at least, 8 at most), every one in the colours of them all (no flicker)."""
    h, w = pictures[0].shape[:2]
    scale = min(max(WIDE // w, 2), 8)
    big = [Image.fromarray(p).resize((w * scale, h * scale), Image.NEAREST) for p in pictures]
    colours = Image.fromarray(np.concatenate(pictures)).quantize(256, Image.Quantize.MEDIANCUT)
    big = [b.quantize(palette=colours, dither=Image.Dither.NONE) for b in big]
    big[0].save(out, save_all=True, append_images=big[1:], duration=MS, loop=0)


def baked(sheet):
    """A sheet named on the command line -> its path; it stops when the sheet has no finished maps."""
    path = os.path.normpath(os.path.join(config.ROOT, sheet))
    if not os.path.exists(path):
        raise SystemExit(f"no sheet {config.rel(path)}")
    if not bake.read_stamp(path):
        raise SystemExit(f"{config.rel(path)} has no finished maps: python 2DTo3DMaps bake {config.rel(os.path.dirname(path))}")
    return path


def demo():
    """A box's shadow falls left of it at the day's start, right at its end, and the window holds them all. A floor lies where the world does."""
    box, days = shader.box_sprite(16, 32, 16, x0=-0.25), suns(6)
    x0, y0, x1, y1 = window([box], days)
    first, last = (shader.shade([box], days[i], (x0, y0, x1, y1), with_ao=False) for i in (0, -1))
    dark = [(r["ground_vis"] < 0.5) & ~r["sprite"] for r in (first, last)]
    middle = int((0 - x0) * shader.LOOK.ppu)
    assert dark[0][:, :middle].sum() > 4 * dark[0][:, middle:].sum() and dark[1][:, middle:].sum() > 4 * dark[1][:, :middle].sum()
    assert not any(d[edge].any() for d in dark for edge in (np.s_[0], np.s_[-1], np.s_[:, 0], np.s_[:, -1]))
    floor = np.zeros((2, 2, 3), np.uint8)
    floor[1, 0] = 255                                                                                    # the bottom left of the world's own square
    seen = _step(([box], days[2], (-1, -1, 1, 1), floor, shader.srgb))
    assert seen[-1, 0].min() > 0 and seen[-1, 1].max() == 0 and seen[-2, 0].max() == 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("sheets", nargs="+", help="baked sheets, from the settings' own folder or absolute")
    ap.add_argument("--frame", type=int, default=1, help="which frame of every sheet, from 1")
    ap.add_argument("--out", help="the .gif to write")
    args = ap.parse_args()
    paths = [baked(sheet) for sheet in args.sheets]
    out = args.out or config.cache("preview", f"sun_{'+'.join(bake.sheet_name(p) for p in paths)}.gif")
    save(picture(paths, args.frame), out)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
