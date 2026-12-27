"""Checks a sheet's written maps against its paint, every pixel. Read-only, it only reports.

    python 2DTo3DMaps check                  # every sheet the settings name (config.py)
    python 2DTo3DMaps check Art/Props/Trees  # only these folders

bake.py runs it on every sheet it bakes; a failure leaves the sheet unstamped. The rules, per part and frame:
    layout   every Faces~ and Maps~ strip is one canvas per frame, each the sheet's size
    outline  the face map has a pixel exactly where the paint has one (an actor's: its body, the paint but its light)
    reach    depth (R, G or B) only on the paint (an actor's: its body) or within bake.SPREAD texels of it
    light    an actor's light pixels (sheet_reader.Unit.lit) glow in the emission's R, have a flat normal and no depth, and cast nothing
    kind     on the paint: an actor's depth is SOLID; a translucent part's TRANSLUCENT; else SOLID or FLAT; green is HOLLOW
             exactly under the `hollow` layer, else 0
    body     a body map on every part of a sheet where one part's back strip holds level slices (solve()'s cast): it is
             what bake.prop_depth(body=True) makes of the part's own back strip; any other part's is its depth map
    shape    the paint a mesh casts for (green SHAPED) is `fronds` paint, on every frame whose `ribs` lines give one and on no
             other; the mesh (_shape.json) is closed and nothing of it is under the ground (shadow_mesh.py)
    texture  a texture sheet's <sheet>.png (config.kind) is its visible paint, frames side by side (bake.texture)
Exits non-zero on any failure.
"""
import argparse
import json
import os
import sys

import numpy as np
from scipy import ndimage

import actors
import aseprite
import bake
import shadow_mesh
import config
import detail
import face_maps
import masks
import top_down
import raycaster
import sheet_reader

CROSS = ndimage.generate_binary_structure(2, 1)     # spread() grows through the four side neighbours


def split(px, n, shape, name):
    """A strip -> its n canvases, or a layout message when it is not n canvases of shape."""
    if px.shape[:2] != (shape[0], shape[1] * n):
        return None, f"layout: {name} is {px.shape[1]}x{px.shape[0]} px, not {n} frames of {shape[1]}x{shape[0]}"
    return np.split(px, n, axis=1), None


def spot_text(mask):
    """A mask's spot as 'N px at x a-b, y c-d' (canvas px)."""
    ys, xs = np.nonzero(mask)
    return f"{len(xs)} px at x {xs.min()}-{xs.max()}, y {ys.min()}-{ys.max()}"


def check_frame(paint, faces, depth, lit=None, translucent=False, normal=None,
                emission=None, hollow=None, body=None):
    """One canvas -> its failures. paint, faces, depth, normal, emission, body: (H, W, 4) arrays (None when the part has
    none); lit: an actor's light, a bool mask (None: no actor); hollow: a bool mask or None."""
    out = []
    painted = paint[..., 3] > 0
    actor = lit is not None
    if actor:
        painted &= ~lit
        dark = lit if emission is None else lit & (emission[..., 0] != 255)
        if dark.any():
            out.append(f"light: light pixels not glowing in the emission, {spot_text(dark)}")
        bent = lit & (normal[..., :3] != bake.FLAT_NORMAL[:3]).any(-1) if normal is not None else None
        if bent is not None and bent.any():
            out.append(f"light: light pixels with a surface normal, {spot_text(bent)}")
        stands = np.zeros_like(lit)
        if depth is not None:
            stands |= lit & depth.any(-1)
        if body is not None:
            stands |= lit & (body != (0, bake.LEVEL, 0, 0)).any(-1)
        if stands.any():
            out.append(f"light: light pixels that stand or cast (stale: rebake), {spot_text(stands)}")
    off = np.zeros_like(painted) if faces is None else (faces[..., 3] > 0) != painted
    if off.any():
        out.append(f"outline: face map and paint differ, {spot_text(off)}")
    if depth is None:
        return out
    reach = ndimage.binary_dilation(painted, CROSS, bake.SPREAD) if painted.any() else painted
    stray = depth[..., :3].any(-1) & ~reach
    if stray.any():
        out.append(f"reach: depth past the paint's {bake.SPREAD} texel spread, {spot_text(stray)}")
    a, g = depth[..., 3], depth[..., 1]
    if actor or translucent:
        kind = painted & (a != (bake.SOLID if actor else bake.TRANSLUCENT))
    else:
        kind = painted & (a != bake.SOLID) & (a != bake.FLAT)              # the back strip's call
    if kind.any():
        out.append(f"kind: depth marker wrong on the paint, {spot_text(kind)}")
    wrong = painted & (g != (0 if hollow is None else np.where(hollow, bake.HOLLOW, 0)))
    if wrong.any():
        out.append(f"kind: green is not the `hollow` layer (stale: rebake), {spot_text(wrong)}")
    return out


def check_texture(path):
    """A texture sheet's export (bake.texture) against its paint -> ['<sheet>: failure']; [] for any other sheet."""
    if not bake.is_texture(path):
        return []
    png = bake.read_png(path[:-len(".aseprite")] + ".png")
    paint = np.concatenate(aseprite.read_aseprite(path), axis=1)
    if png is None or not np.array_equal(png, paint):
        return [f"{bake.sheet_name(path)}: texture {bake.sheet_name(path)}.png is not the sheet's visible paint, frames side by side (bake.texture)"]
    return []


def check_sheet(path):
    """Every part's maps on disk against the sheet's paint -> ['<unit> f<i>: failure']."""
    out = []
    parts = sheet_reader.baked_parts(path)
    units = [sheet_reader.read(path, part) for part in parts]
    if parts == [None] and units[0].plan and units[0].tile:
        png = bake.read_png(path[:-len(".aseprite")] + ".png")
        if png is None or not np.array_equal(png, units[0].frames[0]):
            out.append(f"{bake.sheet_name(path)}: colour {bake.sheet_name(path)}.png is not the sheet's visible paint (bake.colour)")
    bodies = []                                                         # (unit, has a body map, has a solid)
    for u in units:
        part, frames, light = u.part, u.frames, u.light
        n, shape = len(frames), frames[0].shape[:2]
        unit = bake.sheet_name(path) + (f".{part}" if part else "")
        strips = {}
        for name, file in (("faces", sheet_reader.face_map(path, u.part) + ".png"),
                           ("back", sheet_reader.face_map(path, u.part) + "_back.png"),
                           *((s, os.path.join(bake.maps_dir(path), unit + "_" + s + ".png")) for s in ("normal", "depth", "body", "emission", "height"))):
            px = bake.read_png(file)
            if px is None or name in ("faces", "back") and not (u.prop or u.plan):    # a character's bake solves it, no Faces~ map
                continue
            if light and name != "emission":
                out.append(f"{unit}: {os.path.basename(file)} exists, but a light part has no surface")
                continue
            if u.below and name not in ("faces", "back"):            # Faces~ is the cut canvas, Maps~ the whole (bake.uncrop)
                px = px[:px.shape[0] - u.below]
            strips[name], msg = split(px, n, shape, os.path.basename(file))
            out += [f"{unit}: {msg}"] if msg else []
        for i, (f, em) in enumerate(zip(frames, strips.get("emission") or [None] * n) if light else ()):
            dark = f[..., 3] > 0 if em is None else (f[..., 3] > 0) & (em[..., 0] != 255)
            if dark.any():
                out.append(f"{unit} f{i}: light: paint of a light part that does not glow (stale: rebake), {spot_text(dark)}")
        if light or any(v is None for v in strips.values()):
            continue
        if "normal" not in strips:
            out.append(f"{unit}: no normal map")
        floor = u.plan
        actor = not u.prop and not floor
        if floor and "height" not in strips:
            out.append(f"{unit}: no height map (a top-down sheet's, bake.plan_height)")
        if floor and "depth" in strips:
            out.append(f"{unit}: a top-down sheet has no depth map (a stale one: delete it)")
            del strips["depth"]
        walls, grows = (face_maps.plan_marks(u), face_maps.plan_spread(u)) if floor and "height" in strips else ([], [])
        for i, hm in enumerate(strips.get("height", []) if floor else []):
            msg = check_height(frames[i], hm, walls[i][0] | walls[i][1], grows[i])
            out += [f"{unit} f{i}: {msg}"] if msg else []
        tones = os.path.exists(os.path.join(bake.maps_dir(path), unit + "_tones.png"))
        if floor and tones != (top_down.TONES in u.data):
            out.append(f"{unit}: " + ("a tones map but no `tones` layer (stale: delete it)" if tones else "a `tones` layer but no tones map"))
        translucent, hollow = u.see_through, u.painted(masks.HOLLOW)
        solid_ = actor or "back" in strips and any(b[..., 1].any() for b in strips["back"])
        if "depth" in strips:
            bodies.append((unit, "body" in strips, solid_))
        if "body" in strips and not solid_:                                 # a solid's sibling: its body is its depth
            if "depth" in strips and any(not np.array_equal(b, d) for b, d in zip(strips["body"], strips["depth"])):
                out.append(f"{unit}: body: a part beside a solid has its depth map as its body map (stale: rebake)")
        for i, (b, d, bk) in enumerate(zip(strips.get("body", []) if solid_ else [], strips.get("depth", []), strips.get("back", []))):
            on = frames[i][..., 3] > 0
            shaped = np.where(b[..., 1] == bake.SHAPED, b[..., 2], 0)
            if (b[on] != bake.prop_depth(strips["faces"][i], bk, translucent, hollow[i], body=True, shaped=shaped)[on]).any():
                out.append(f"{unit} f{i}: body: not what its back strip holds (stale: rebake)")
            if (b[on & (bk[..., 1] == 0)] != d[on & (bk[..., 1] == 0)]).any():
                out.append(f"{unit} f{i}: body: paint with no slice is not its depth texel")
        out += [f"{unit} {msg}" for msg in check_shapes(u, os.path.join(bake.maps_dir(path), unit + bake.SHAPE), strips)]
        lit = u.lit() if actor else [None] * n
        for i in range(n):
            get = lambda name: strips.get(name, [None] * n)[i]
            for msg in check_frame(frames[i], get("faces"), get("depth"), lit[i], translucent,
                                   get("normal"), get("emission"), hollow[i], get("body")):
                out.append(f"{unit} f{i}: {msg}")
    any_solid = any(solid_ for _, _, solid_ in bodies)                       # the caster reads one map for the sheet
    for unit, has, solid_ in bodies:
        if has != any_solid:
            out.append(f"{unit}: " + ("a body map, but no part of the sheet is a solid" if has else
                                       "no body map, but a part of the sheet is a solid") + " (stale: rebake)")
    return out


def check_shapes(u, file, strips):
    """A unit's meshes that cast (_shape.json at file) against its marks and its body map -> ['f<i>: shape: failure']."""
    n = len(u.frames)
    if os.path.exists(file):
        with open(file, encoding="utf-8") as f:
            frames = json.load(f)["frames"]
    else:
        frames = [{"points": [], "triangles": []}] * n
    if len(frames) != n:
        return [f"f0: shape: {len(frames)} frames of meshes, not {n} (stale: rebake)"]
    out = []
    for i, mesh in enumerate(frames):
        points, triangles = np.array(mesh["points"], float).reshape(-1, 3), np.array(mesh["triangles"], int).reshape(-1, 3)
        body = strips.get("body", [None] * n)[i]
        cast_for = np.zeros(u.frames[i].shape[:2], bool) if body is None else (body[..., 1] == bake.SHAPED) & (u.frames[i][..., 3] > 0)
        lined = any(masks.rib_lines(u.data[layer][i], u.marks[i][mark] > 0).any() for mark, (layer, _) in shadow_mesh.RECIPES.items()
                    if layer in u.data and u.marks[i] is not None)
        if not (lined == cast_for.any() == (len(points) > 0)):
            out.append(f"f{i}: shape: its marks {'give' if lined else 'give no'} mesh, {cast_for.sum()} px cast as one and it has {len(points)} points (stale: rebake)")
        elif len(points) and (triangles.max() >= len(points) or not shadow_mesh.closed(triangles) or points[:, 2].min() < 0):
            out.append(f"f{i}: shape: its mesh is not closed, or goes under the ground")
    return out


def check_height(px, hm, wall, spread=None):
    """A top-down frame's height map: off the paint it is the ground (top_down.HEIGHT_ZERO), as every reader assumes;
    G its `Spread` layer (spread (H, W) uint8), 0 with no such layer; B 255 exactly on its wall marks (wall (H, W) bool: top
    and face), else 0.
    -> a message, or None."""
    off = (px[..., 3] == 0) & (hm[..., 0] != top_down.HEIGHT_ZERO)
    if off.any():
        return f"height: {int(off.sum())} px off the paint are not the ground"
    grows = hm[..., 1] != (0 if spread is None else spread)
    if grows.any():
        return f"height: G is not the `{top_down.SPREAD}` layer on {int(grows.sum())} px (stale: rebake)"
    if not np.array_equal(hm[..., 2], np.where(wall & (px[..., 3] > 0), 255, 0)):
        return "height: B is not 255 on exactly the wall marks (top and face)"
    return None


def demo():
    """Self-check: a clean prop canvas passes; one break per rule fails that rule only."""
    paint = np.zeros((16, 16, 4), np.uint8)
    paint[6:10, 6:10] = (90, 90, 90, 255)
    faces = np.zeros_like(paint)
    faces[6:10, 6:10] = (128, 128, 255, 40)
    back = np.zeros_like(paint)
    back[..., 3] = bake.SOLID
    back[6:10, 6:10, 0] = 60
    leaf = np.zeros((16, 16), bool)
    leaf[6:8, 6:10] = True
    depth = bake.prop_depth(faces, back)
    assert check_frame(paint, faces, depth) == []
    assert check_frame(paint, faces, bake.prop_depth(faces, back, True), translucent=True) == []

    def only(rule, msgs):
        assert len(msgs) == 1 and msgs[0].startswith(rule), msgs

    f2 = faces.copy()
    f2[9, 9, 3] = 0                                                    # the paint moved on: a pixel the map lacks
    only("outline", check_frame(paint, f2, None))
    d2 = depth.copy()
    d2[0, 0, 0] = 9                                                    # depth 6 texels from the paint
    only("reach", check_frame(paint, faces, d2))
    d4 = depth.copy()
    d4[..., 3][leaf] = 192                                             # the leaf kind, from before it was dropped
    only("kind: depth marker", check_frame(paint, faces, d4))
    d3 = depth.copy()
    d3[..., 1][leaf] = 178                                             # a density from before one shadow colour
    only("kind: green", check_frame(paint, faces, d3))
    caged = bake.prop_depth(faces, back, hollow=leaf)
    assert check_frame(paint, faces, caged, hollow=leaf) == []
    only("kind: green", check_frame(paint, faces, caged))                                        # a cage the layer no longer has
    assert split(np.zeros((16, 40, 4), np.uint8), 3, (16, 16), "x")[1].startswith("layout")
    assert split(np.zeros((16, 48, 4), np.uint8), 3, (16, 16), "x")[1] is None
    glow = paint.copy()
    glow[5, 6:10] = (130, 230, 245, 120)                               # an actor's glow above its body
    em = np.zeros_like(paint)
    em[5, 6:10, 0] = 255
    flat = np.broadcast_to(np.array(bake.FLAT_NORMAL, np.uint8), paint.shape)
    lit = np.zeros((16, 16), bool)
    lit[5, 6:10] = True
    m = actors.solved(paint, np.full((16, 16), 4.0), np.zeros((16, 16)), 4.0, 10)
    codes = detail.encode(m.alpha, m.north, m.back, actors.picture(paint, m), m.cast)
    past = [bake.prop_depth(codes[..., :4], raycaster.back_strip(codes[..., 4:]), body=b) for b in (False, True)]    # the body's spread left under the glow
    ad, ab = (d.copy() for d in past)
    bake.clear_glow(ad, ab, lit)
    assert check_frame(glow, faces, ad, lit, normal=flat, emission=em, body=ab) == []
    only("light: light pixels that stand", check_frame(glow, faces, past[0], lit, normal=flat, emission=em))
    only("light: light pixels that stand", check_frame(glow, faces, ad, lit, normal=flat, emission=em, body=past[1]))
    only("light: light pixels not glowing", check_frame(glow, faces, ad, lit, normal=flat, emission=None))
    only("outline", check_frame(glow, glow, ad, lit, normal=flat, emission=em))   # the solver shaped the glow
    none = np.zeros(paint.shape[:2], bool)
    hm = bake.plan_height(paint, np.where(paint[..., 3] > 0, -2, 0).astype(np.float32))
    assert check_height(paint, hm, none) is None
    hm[0, 0, 0] = 0
    assert check_height(paint, hm, none).startswith("height: 1 px off the paint")
    wall = paint[..., 3] > 0
    walled = bake.plan_height(paint, np.zeros(paint.shape[:2], np.float32), wall)
    assert check_height(paint, walled, wall) is None and check_height(paint, walled, none).startswith("height: B")
    stale = bake.plan_height(paint, np.zeros(paint.shape[:2], np.float32))
    stale[1, 1, 1] = 2
    assert check_height(paint, stale, none).startswith("height: G is not the")
    grown = np.arange(256, dtype=np.uint8).reshape(16, 16)
    assert check_height(paint, bake.plan_height(paint, np.zeros(paint.shape[:2], np.float32), spread=grown), none, grown) is None


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("roots", nargs="*", help="folders of sheets, from the settings' own (default: every one they name)")
    args = ap.parse_args()
    demo()
    failed = 0
    for path in bake.sheets(args.roots):
        try:
            msgs = check_sheet(path) + check_texture(path)
        except Exception as e:                                         # one unreadable sheet must not stop the rest
            msgs = [f"{type(e).__name__}: {e}"]
        if msgs:
            failed += 1
            print(config.rel(path))
            for m in msgs:
                print(f"  {m}")
    print(f"{failed} sheets with failures")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
