"""The bake: every sheet's final lighting maps, in canvas space, for any engine to place.

    python 2DTo3DMaps bake                      # every stale sheet the settings name (config.py)
    python 2DTo3DMaps bake Art/Props/Trees      # only these folders or sheets (from the settings' own folder, or absolute)
    python 2DTo3DMaps bake --force ...          # stale or not
    python 2DTo3DMaps bake --verbose ...        # with every step of each solve, as `marks` prints it
    python 2DTo3DMaps bake --status out.txt     # for an editor to show, one '<kind><TAB>sheet<TAB>text' a row:
                                        #   ok, failed (with why), line (what the solve made, when it changed),
                                        #   error / warning (the artist's marks: check_marks), lint (an --audit miss)

For each sheet (an .aseprite, or a .png whose file is its one canvas) it writes, beside it in Maps~/:
    <sheet>[.<part>]_normal.png     tangent-space normals, RGB = xyz * 0.5 + 0.5, A = 255
    <sheet>[.<part>]_depth.png      R front north, G 255 on `hollow` paint else 0, B back north, A what kind of depth (below)
    <sheet>[.<part>]_body.png       a sheet with a solid on an upright axis only (shapes.Upright: a tree, a marked block, a cut rock, a character): what it casts with
                                    and shades itself by, which no sightline's front and back can hold. On a slice R the north of
                                    its axis (as the depth map's), G LEVEL, B how far the pixel's slice runs either side of the
                                    axis (255 is NORTH_MAX; 0 none on this row; G TALL: and it stands that much higher than drawn), A 0;
                                    on `fronds` with `ribs` lines (G SHAPED) R the same, B how many px a ray from there may run before it is
                                    out of the mesh that casts for them (_shape.json); elsewhere the depth texel
    <sheet>[.<part>]_emission.png   R glows, G catches a glint; only when something does
    <sheet>[.<part>]_lights.json    each frame's main light, a prop's only (glow_light.py); only when something glows
    <sheet>[.<part>]_shape.json     each frame's closed mesh that casts in its paint's place (shadow_mesh.py); only on a sheet with
                                    a mark that has a recipe there
    <sheet>_height.png              a top-down (plan) sheet's only: R top_down.HEIGHT_ZERO + height in art px, G its `Spread` layer or 0
                                    (unused), B 255 on its `top` and `wall` marks, else 0
    <sheet>_tones.png               a tile atlas with a `tones` layer only: its water palette, one row per atlas row
one canvas per frame side by side, top row first, the same layout as Faces~. A grouped sheet (a fire's logs, flame and
smoke, a character's body and arms) gets one set per part (its top-level groups); a part tagged `light` gets its emission only. Depth: prop texels are
round((north + NORTH_ZERO) / NORTH_MAX * 255) with A = SOLID or FLAT, TRANSLUCENT
over a part whose group says `smoke` and over a marked texture (Unit.see_through), and G = HOLLOW under the hidden `hollow` layer. A floor
sheet (its hidden `plan` layer, top_down.plan_map) is top-down and gets no depth map: a height map
instead (plan_height, from its hidden `Height` layer); its
normal is its height's form alone (top_down.plan_map: shape from height, colour from paint). A character is
solved here, with no Faces~ map (actors.py), measured from the sheet's `ground` slice (its bottom edge is where the feet
stand; one without it fails, a PNG uses its bottom row).

A texture sheet (config.kind: an effect shape a material draws by exact UVs) also gets <sheet>.png beside it, its
visible paint with every frame side by side (texture()), the layout of its maps; its stamp's `texture` is its frame
count. One with a prop's mark on it (a cloud of dust: sheet_reader.is_prop) is solved as a prop is, and gets a depth map. Like a tile atlas's colour (colour()), that PNG is what the engine reads, and it is never edited by hand.

What the settings' `export` asks for goes in Exports/ beside the sheet (export.py), its file names in the stamp's `exports`.

Maps~/<sheet>.stamp also holds `ground`, the row bake.py measured from (an engine can check its own pivot
against it; none for what a character holds, config.held(): it stands nowhere). Freshness (stamp.py): the stamp holds a `faces` digest (the sheet plus what its face solve ran) and a
`maps` digest (the sheet, its Faces~ maps and what its bake ran), each with its dependency names (`faces_deps`,
`maps_deps`). Each Faces~ map also carries its own `solved` record; a stale `faces`, or any face map whose record
is not this digest (copied, half-solved, or solved for older paint), re-solves the sheet's Faces~ (face_maps.py) first; only sheets that already have a face map are
solved (a new sheet's first map is written by face_maps.py --write). The solve's account goes in the stamp too: `made`, what
it made of each frame (check_marks.summary), and `says`, the artist's errors and warnings (check_marks.artist_messages). Every bake reports
the `says` of every sheet it looks at, fresh or not, so they repeat until fixed; `made` only when it changed. Maps are baked
either way. After baking, check_maps.py checks the sheet's maps against its paint; a failure leaves the sheet unstamped and failed.
"""
import argparse
import concurrent.futures
import glob
import hashlib
import importlib
import json
import os
import sys
import types

import numpy as np
from PIL import Image

import actors
import aseprite
import blocks
import shadow_mesh
import check_marks
import detail
import config
import face_maps
import glow_light
import masks
import top_down
import raycaster
import solve
import stamp
import sheet_reader


# ---------------------------------------------------------------------- depth encoding ---
NORTH_MAX = 2.0           # world depth a texel spans
NORTH_ZERO = raycaster.NORTH_ZERO       # every texel is offset by this: a front may stand south of its ground line
PPU = 32.0                # art px per world unit
# Depth alpha, what kind of depth a texel is; 64 apart so a reader takes the nearest.
SOLID, TRANSLUCENT, FLAT = 255, 64, 0      # 192 and 128 are free: the leaf and the actor kind, both SOLID now
#   SOLID        a solid: casts, shadows itself; leaves and actors too
#   TRANSLUCENT  seen through: shaded, no self shadow, casts as a solid
#   FLAT         lies on the ground: no cast, no self shadow
HOLLOW = 255              # green: a cage, its front and back cast with no sides between; 0 a solid
LEVEL = 64                # green of a body map: the texel is a level slice (shapes.Stack), solid
TALL = 80                 # ... whose upper edge is the solid's front, its top out of sight: it stands as much higher as it is half deep
SHAPED = 240              # ... or paint a mesh of its own casts for (shadow_mesh.py): it casts nothing itself
SPREAD = 4                # texels depth grows past the art; a caster's corner on one reads its own cell instead
#   Every channel is copied, kind included, so a corner reads its neighbour's whole texel.
#   Spread texels are padding, not surface: the sheet's alpha is the silhouette, and a reader asking whether
#   something stands at a texel (a self-shadow march) tests that alpha, as the casters' clip does.

# ---------------------------------------------------------------------- relief normals ---
# Every lean snapped to 8 compass steps and a few tilts.
SOLID_ALPHA = 200         # below this a pixel is not body (a contact shadow stays flat)
RIM_STEPS, RIM_TILTS = (1.0, 3.0), (55.0, 30.0)    # silhouette distance <= step -> lean that far out
REACH = 4                 # px searched for the nearest non-body pixel; relief starts here
LUM_STEP = 24.0           # luminance per unit of painted height
BUMP_SLOPES, BUMP_TILTS = (0.25, 0.6), (12.0, 24.0)
FLAT_NORMAL = (128, 128, 255, 255)


DEMOS = ("config", "ase_format", "aseprite", "glow_light", "user_data", "sheet_reader", "shapes", "supports", "blocks", "facets", "solve", "check_solids", "detail", "top_down", "actors", "face_maps", "stamp", "check_maps", "shader", "export", "preview")    # self_check()'s, after bake.py's own


def relief(px):
    """A canvas (H, W, 4) -> tangent-space normals (H, W, 4) uint8 from its silhouette and paint: two stepped rim
    bands lean out along the outline; past them, bright paint stands proud of dark creases. y is up."""
    h, w = px.shape[:2]
    body = px[..., 3] >= SOLID_ALPHA
    pad = np.pad(body, REACH)
    dist = np.full((h, w), REACH, np.float32)
    for dy in range(-REACH, REACH + 1):
        for dx in range(-REACH, REACH + 1):
            out = ~pad[REACH + dy:REACH + dy + h, REACH + dx:REACH + dx + w]
            dist = np.where(out, np.minimum(dist, np.float32(np.sqrt(dx * dx + dy * dy))), dist)
    dist[~body] = 0

    def box(a):                          # 3x3 sum at every cell of a but its outer ring
        return sum(a[1 + dy:a.shape[0] - 1 + dy, 1 + dx:a.shape[1] - 1 + dx] for dy in (-1, 0, 1) for dx in (-1, 0, 1))

    ds = box(np.pad(dist, 2))                                        # (h + 2, w + 2): Ds at -1..h
    rim = np.stack([ds[1:-1, :-2] - ds[1:-1, 2:], ds[2:, 1:-1] - ds[:-2, 1:-1]], -1)   # out through the nearest edge
    lum = (0.299 * px[..., 0].astype(np.float32) + 0.587 * px[..., 1] + 0.114 * px[..., 2]) / np.float32(LUM_STEP)
    lp = box(np.pad(lum, 2, mode="edge")) / 9                        # only read where every neighbour is body
    bump = np.stack([lp[1:-1, :-2] - lp[1:-1, 2:], lp[2:, 1:-1] - lp[:-2, 1:-1]], -1) * np.float32(0.5)

    lean = np.zeros((h, w, 2), np.float32)
    tilt = np.zeros((h, w), np.float32)
    band = np.full((h, w), -1)
    for i in reversed(range(len(RIM_STEPS))):
        band = np.where(dist <= RIM_STEPS[i], i, band)
    on_rim = (dist > 0) & (band >= 0)
    lean[on_rim] = rim[on_rim]
    tilt[on_rim] = np.array(RIM_TILTS, np.float32)[band[on_rim]]
    inner = (dist > 0) & (band < 0) & (dist >= RIM_STEPS[-1] + 1)      # one flat pixel between rim and relief
    mag = np.hypot(bump[..., 0], bump[..., 1])
    step = np.full((h, w), -1)
    for i, s in enumerate(BUMP_SLOPES):
        step = np.where(mag > s, i, step)
    inner &= step >= 0
    lean[inner] = bump[inner]
    tilt[inner] = np.array(BUMP_TILTS, np.float32)[step[inner]]

    on = (on_rim | inner) & ((lean ** 2).sum(-1) >= 1e-6)              # a one-pixel sliver has no side to lean to
    out = np.empty((h, w, 4), np.uint8)
    out[:] = FLAT_NORMAL
    ang = np.round(np.arctan2(lean[..., 1], lean[..., 0]) / (np.pi / 4)) * (np.pi / 4)
    t = np.radians(tilt)
    n = np.stack([np.cos(ang) * np.sin(t), np.sin(ang) * np.sin(t), np.cos(t)], -1)
    out[on, :3] = np.round((n[on] * 0.5 + 0.5) * 255).astype(np.uint8)
    return out


def compose(relief_px, faces):
    """The face map wherever it has a pixel (it already carries the paint's detail), the relief elsewhere."""
    if faces is None:
        return relief_px
    out = relief_px.copy()
    has = faces[..., 3] > 0                                             # the face map's alpha is depth, not cover
    out[has, :3], out[has, 3] = faces[has, :3], 255
    return out


# ---------------------------------------------------------------------------- depth ---
def spread(px, known):
    """Grows px SPREAD texels past the known ones, nearest first: from the left, right, below, then above."""
    px, known = px.copy(), known.copy()
    h, w = known.shape
    for _ in range(SPREAD):
        took = np.zeros_like(known)
        for dy, dx in ((0, -1), (0, 1), (1, 0), (-1, 0)):                 # (row, col) of the neighbour read
            src = np.zeros_like(known)
            src[max(0, -dy):h - max(0, dy), max(0, -dx):w - max(0, dx)] = \
                known[max(0, dy):h - max(0, -dy) or None, max(0, dx):w - max(0, -dx) or None]
            take = ~known & ~took & src
            px[take] = np.roll(px, (-dy, -dx), (0, 1))[take]
            took |= take
        known |= took
    return px


def prop_depth(faces, back, translucent=False, hollow=None, body=False, shaped=None, figure=False):
    """A prop part's depth from its solid: front north from the face map, back north and the flat marker from
    the back strip. A translucent part is TRANSLUCENT all over. hollow (a bool mask): those pixels' green is HOLLOW.
    body: the body map instead (what casts and shades itself): where the back strip holds an axis (its green: solve()'s
    cast) that axis and a slice's half depth, green LEVEL (raycaster.EMPTY: 0, no slice); elsewhere the depth texel.
    shaped: (H, W) px, on the paint a mesh casts for (half depth 0): how many px a ray from there
    may run before it is out of that mesh (cast_shapes()), blue under a green SHAPED. figure: (H, W) bool, a character's unmarked paint (blocks.stands_tall())."""
    d = np.zeros(faces.shape[:2] + (4,), np.uint8)
    d[..., 0], d[..., 2], d[..., 3] = faces[..., 3], back[..., 0], back[..., 3]    # face codes are texels (raycaster.north_code)
    painted = faces[..., 3] > 0
    if translucent:                                                     # on the paint only: spread() carries it past
        d[..., 3][painted] = TRANSLUCENT
    if hollow is not None:
        d[..., 1][hollow & painted] = HOLLOW
    cast = painted & (back[..., 1] > 0) if body else np.zeros_like(painted)
    own = cast & (back[..., 2] == 0)
    d[..., 0][cast], d[..., 1][cast], d[..., 3][cast] = back[..., 1][cast], LEVEL, 0
    d[..., 2][cast] = np.where(back[..., 2] == raycaster.EMPTY, 0, back[..., 2])[cast]
    if own.any():
        d[..., 1][own], d[..., 2][own] = SHAPED, np.clip(shaped[own], 1, 255)
    code = PPU / 255.0 * NORTH_MAX                                      # px a code
    tall = blocks.stands_tall(painted, faces[..., 3] * code, back[..., 1] * code, d[..., 2] * code, figure)
    d[..., 1][cast & ~own & tall] = TALL
    return spread(d, painted)


def clear_glow(depth, body, lit):
    """A character's light (sheet_reader.Unit.lit()) casts and blocks nothing, in place: no depth, and in the body map (None: it has none) an empty slice.
    After the spread, which stood it where the body beside it is."""
    depth[lit] = 0
    if body is not None:
        body[lit] = 0, LEVEL, 0, 0


def cast_shapes(u, i, faces, back):
    """Frame i's things that cast as a mesh of their own (shadow_mesh.RECIPES) -> ([(points, triangles, note)], px: how far each
    of their pixels may be from any point of its mesh, 0 elsewhere). A thing stands on the axis its solve gave it, seated on the
    top of the slices round that axis (none: on the ground)."""
    meshes, clear, marks = [], np.zeros(faces.shape[:2]), u.marks[i]
    code = PPU / 255.0 * NORTH_MAX                                      # px a code
    leaf = (faces[..., 3] > 0) & (back[..., 1] > 0) & (back[..., 2] == 0)
    slices = (back[..., 1] > 0) & (back[..., 2] > 0) & (back[..., 2] <= raycaster.REACH_MAX)
    if marks is None or not leaf.any():
        return meshes, clear
    Y, X = np.indices(leaf.shape)
    for mark, (layer, recipe) in shadow_mesh.RECIPES.items():
        if layer not in u.data:
            continue
        ids, count = masks.patches_of(np.where(leaf | (marks[mark] > 0), solve.nearest(marks[mark]), 0))
        for k in range(1, count + 1):
            mine = leaf & (ids == k)
            if not mine.any():
                continue
            at = np.bincount(back[..., 1][mine]).argmax()
            axis, stem = at * code - NORTH_ZERO * PPU, slices & (back[..., 1] == at)
            rows = np.nonzero(stem.any(1))[0][:3]
            seat = (len(leaf) - rows[0] - axis, float(np.median(back[rows][..., 2][stem[rows]])) * code) if len(rows) else (0.0, 1.0)
            mesh = recipe(ids == k, u.data[layer][i], axis, seat, u.said.get(layer, {}))
            if mesh is None:
                continue
            north = faces[..., 3][mine] * code - NORTH_ZERO * PPU
            stands = np.stack([X[mine] + 0.5, north, len(leaf) - Y[mine] - 0.5 - north], -1)
            clear[mine] = np.ceil(np.linalg.norm(stands[:, None] - mesh[0], axis=-1).max(1)) + 1
            meshes.append(mesh)
    return meshes, clear


def painted_north(px, paint, palette, plane):
    """-> each drawn pixel's north in art px (H, W) from the hidden Depth layer's paint (the depth palette: sheet_reader.read()
    refuses any other colour); unpainted, or no layer at all, is the plane (body_plane()), and a swatch counts from it."""
    north = np.full(px.shape[:2], plane, np.float32)
    if paint is not None:
        for y, x in zip(*np.nonzero((paint[..., 3] > 0) & (px[..., 3] > 0))):
            north[y, x] += palette[tuple(int(v) for v in paint[y, x, :3])]
    return north


palette_of, half_depths, height_of = actors.palette_of, actors.half_depths, actors.height_of


def plan_height(px, h, wall=None, spread=None):
    """A top-down frame's height map (H, W, 4): R top_down.HEIGHT_ZERO + its height in art px,
    G where it grows (spread (H, W) uint8, top_down.spread_of; 0 on a sheet with no such layer), B 255 where wall (H, W) bool (its wall marks, top and face), A 255; the ground (0) off the paint too, so a
    reader never decodes an empty texel as a pit."""
    assert h.min() >= -top_down.HEIGHT_ZERO and h.max() <= 255 - top_down.HEIGHT_ZERO, f"height {h.min()}..{h.max()} px out of R's range"
    out = np.zeros(px.shape[:2] + (4,), np.uint8)
    out[..., 0] = np.where(px[..., 3] > 0, h + top_down.HEIGHT_ZERO, top_down.HEIGHT_ZERO).astype(np.uint8)
    if spread is not None:
        out[..., 1] = spread
    if wall is not None:
        out[..., 2] = np.where(wall & (px[..., 3] > 0), 255, 0)
    out[..., 3] = 255
    return out


SOLE = 2        # rows a foot is read off: its lowest alone can be the tip of a toe


def feet_depths(frames, ground):
    """Half how deep the feet are in each frame of a standing character, px: the deepest round of its lowest rows (SOLE); a
    frame with nothing on the ground says nothing."""
    height = height_of(frames[0], ground)
    soles = [half_depths(np.where(f[..., 3] == 255, 0.0, np.nan), height, ground)[ground - SOLE:ground] for f in frames]
    return [s.max() for s in soles if s[-1].any()]


def standing_sheets(path):
    """The sheets that show the actor whose sheet this is standing (config.standing), each with a `ground` slice."""
    at = config.standing(path)
    found = config.files(at)
    if not found:
        raise ValueError(f"no sheet shows this actor standing ({at}): its feet say where its body stands")
    stamp.depend(at)
    for f in found:
        if aseprite.ground(f) is None:
            raise ValueError(f"no slice named `ground` in {config.rel(f)}: a character needs one, its bottom edge where the feet stand")
    return found


def body_plane(path):
    """How far north of its ground line, px, the body of the actor whose sheet this is stands: as deep as half its feet, so
    their front is on the line, as the front of a prop is. The middle value over the sheets that show it standing,
    one for all of its sheets: its views, clips and rig parts stand together and never shift."""
    return float(np.median([d for f in standing_sheets(path) for d in feet_depths(aseprite.read_aseprite(f), aseprite.ground(f))]))


def figure_height(path, frames, ground):
    """How tall, px, the character whose sheet this is (its frames, whole) stands: the middle value over the sheets that show it
    standing, so it is as deep getting up as it is upright. What a character holds, or a character with no such sheets, is as tall as its first frame."""
    if config.standing(path) is None or config.held(path):
        return height_of(frames[0], ground)
    return float(np.median([height_of(aseprite.read_aseprite(f)[0], aseprite.ground(f)) for f in standing_sheets(path)]))


# ------------------------------------------------------------------------- emission ---
def glowing(px, glow_layer):
    """Where the art glows by its own marks: a hidden Glow layer's paint (None: no layer). The world light stands
    round these alone: an actor's light pixels glow on the sprite but light nothing round it."""
    return None if glow_layer is None else (glow_layer[..., 3] > 0) & (px[..., 3] > 0)


def emission(px, glow_layer, gloss_layer, lit=None):
    """R: the pixels that glow (a hidden Glow layer's paint, plus lit: an actor's light pixels, all of a light part's
    paint); G: the ones that catch a glint (a hidden Gloss layer's paint). None when nothing does."""
    m = None
    if glow_layer is not None or lit is not None:
        on = glowing(px, glow_layer)
        on = np.zeros(px.shape[:2], bool) if on is None else on
        on = on if lit is None else on | lit
        m = np.zeros(px.shape[:2] + (4,), np.uint8)
        m[..., 3] = 255
        m[on, :3] = 255
    if gloss_layer is not None:
        on = (gloss_layer[..., 3] > 0) & (px[..., 3] > 0)
        if on.any():
            if m is None:
                m = np.zeros(px.shape[:2] + (4,), np.uint8)
                m[..., 3] = 255
            m[on, 1] = 255
    return m


# --------------------------------------------------------------------------- sheets ---
# Every map suffix bake writes: what it may delete as stale, and what is never a sheet (a game may place maps under a
# root, where a scan would bake a placed map as art).
LIGHTS, SHAPE = "_lights.json", "_shape.json"      # the sidecars: each frame's main light (glow_light.py), its meshes that cast (shadow_mesh.py)
MAPS = ("_normal", "_depth", "_body", "_emission", "_height", "_tones")


def sheets(roots=()):
    """Every sheet the settings name (config.kind), or those of them under roots (folders or sheets, from the settings' folder or absolute): .aseprite and .png, minus
    maps and the exports of a tile atlas's colour or a texture (a .png beside its .aseprite: colour(),
    texture())."""
    found = []
    for root in roots:
        if not os.path.exists(os.path.join(config.ROOT, root)):
            raise SystemExit(f"no {root} in {config.ROOT}")
    named = [glob.escape(r) if os.path.isfile(os.path.join(config.ROOT, r)) else os.path.join(glob.escape(r), "**", "*.*") for r in roots]
    for pattern in named or [os.path.join(folder, "**", "*.*") for folder in config.folders()]:
        for path in config.files(pattern):
            if not path.endswith((".aseprite", ".png")) or config.kind(path) is None \
                    or sheet_name(path).endswith(MAPS) \
                    or path.endswith(".png") and os.path.exists(path[:-4] + ".aseprite"):
                continue
            found.append(path)
    return list(dict.fromkeys(found))


def sheet_name(path):
    return os.path.splitext(os.path.basename(path))[0]


def maps_dir(path):
    return os.path.join(os.path.dirname(path), "Maps~")


def is_plan(path, part):
    """A top-down sheet: its hidden `plan` layer (sheet_reader.PLAN)."""
    return path.endswith(".aseprite") and sheet_reader.PLAN in sheet_reader.layers(path, part)


def colour(path):
    """A tile atlas's colour for the mesh that draws it: its visible paint, the exact canvas (an engine's own
    importer may trim and pack, and a mesh picks tiles by exact UVs), as <sheet>.png beside the sheet."""
    paint = aseprite.read_aseprite(path)
    if len(paint) != 1:
        raise ValueError(f"a tile atlas is one frame, not {len(paint)}")
    Image.fromarray(paint[0], "RGBA").save(path[:-len(".aseprite")] + ".png")


def is_texture(path):
    """An effect shape a material draws by exact UVs, not as sprites."""
    return path.endswith(".aseprite") and config.kind(path) == "texture"


def texture(path):
    """A texture sheet's export (is_texture): its visible paint as <sheet>.png beside the sheet, every frame side by
    side (an engine's own importer may trim and pack, and the material picks a frame by exact UVs), the layout its maps
    share. -> its frame count; None for any other sheet. A frame with no paint fails the sheet: an actor's maps drop
    it (sheet_reader.read), so they would no longer line up with the texture."""
    if not is_texture(path):
        return None
    paint = aseprite.read_aseprite(path)
    empty = [i for i, f in enumerate(paint) if not f[..., 3].any()]
    if empty:
        raise ValueError(f"texture frame {empty[0]} is empty: its maps would drop it and no longer line up with it")
    Image.fromarray(np.concatenate(paint, axis=1), "RGBA").save(path[:-len(".aseprite")] + ".png")
    return len(paint)


def exports_dir(path):
    return os.path.join(os.path.dirname(path), config.EXPORTED)


def exported(path):
    """The names of the files the sheet's last bake left in Exports/."""
    return [name for name in read_stamp(path).get("exports", "").split(DEPS) if name]


def write_exports(path):
    """The sheet's maps in other formats (export.py), where the settings ask for any or its last bake did -> their file names."""
    last = exported(path)
    return importlib.import_module("export").write(path, last) if config.exports() or last else []


def has_faces(path):
    return any(not f.endswith("_back.png") for f in face_files(path))


def read_png(path):
    return np.array(Image.open(path).convert("RGBA")) if os.path.exists(path) else None


EMPTY = (0, 0, 0, 255)     # an emission texel that glows nothing


def uncrop(strip, rows, fill=None):
    """A strip of a prop cut to its ground slice (sheet_reader.read) with its rows under the slice back: fill, else the
    bottom row repeated (a depth map's off-paint texels hold their nearest paint's, spread())."""
    if fill is None:
        return np.concatenate([strip, np.repeat(strip[-1:], rows, 0)])
    return np.concatenate([strip, np.broadcast_to(np.array(fill, strip.dtype), (rows,) + strip.shape[1:])])


def strip_of(path, suffix, n):
    """A Faces~ strip cut into n canvases; None when missing, an error when its width is not n canvases."""
    px = read_png(path + suffix + ".png")
    if px is None:
        return None
    if px.shape[1] % n:
        raise ValueError(f"{os.path.basename(path)}{suffix}.png is {px.shape[1]} px wide, not {n} canvases")
    return np.split(px, n, axis=1)


def bake_unit(u, ground):
    """One sheet or part, its Unit u (sheet_reader.read) -> {suffix: strip or None}; logs what it noticed. A light part is
    not a surface: its emission only, all its paint (nothing of it is shaded; its Glow says where its world light stands)."""
    path, part, frames, light = u.path, u.part, u.frames, u.light
    face_base = sheet_reader.face_map(path, part)
    unit = os.path.basename(face_base)
    faces = strip_of(face_base, "", len(frames)) if path.endswith(".aseprite") else None
    nones = [None] * len(frames)
    plan = u.plan
    actor = not u.prop and not plan
    kind = config.kind(path)
    figure = actor and kind == "actor"                                  # an effect has no body
    flat = kind in ("effect", "texture") and not u.prop or figure and config.standing(path) is None    # nor any depth, as a character the settings give none: its light is on its own line
    lit = u.lit() if actor else nones
    surface = [f if g is None else np.where(g[..., None], 0, f) for f, g in zip(frames, lit)]
    norths, back, says = None, None, None                               # says: None, its Faces~ solve has the messages
    if actor:
        plane, palette = 0 if flat else body_plane(path), actors.depth_palette()
        norths = [painted_north(f, p, palette, plane) for f, p in zip(frames, u.data.get("Depth") or nones)]
    if figure:                                                          # solved here: its solid needs nothing a Faces~ map would keep
        if ground is None:
            raise ValueError("a character needs a `ground` slice: its bottom edge is where the feet stand")
        tall = figure_height(path, aseprite.read_aseprite(path) if path.endswith(".aseprite") else frames, ground)    # every part's height is the character's
        solved = [actors.solved(f, n, n - plane, tall, ground, m, {k: v[i] for k, v in u.data.items()}, u.held)
                  for i, (f, n, m) in enumerate(zip(surface, norths, u.marks))]
        codes = [detail.encode(m.alpha, m.north, m.back, actors.picture(f, m), m.cast) for f, m in zip(surface, solved)]
        faces, back = [c[..., :4] for c in codes], [raycaster.back_strip(c[..., 4:]) for c in codes]
        says = check_marks.artist_messages(part, check_marks.check_sheet(surface, u.marks, [m.solved() for m in solved], u.data))
    elif u.prop and faces:
        back = strip_of(face_base, "_back", len(frames))

    normals = None if light else [compose(relief(f), fc) for f, fc in zip(surface, faces or nones)]

    depth = body = shape = None
    if light:
        pass
    elif back and not flat:
        hollow = u.painted(masks.HOLLOW)
        depth = [prop_depth(fc, b, u.see_through, hw) for fc, b, hw in zip(faces, back, hollow)]
        if any(b[..., 1].any() for b in back):                      # level slices: what casts is the body map
            shapes_ = [cast_shapes(u, i, fc, b) for i, (fc, b) in enumerate(zip(faces, back))]
            upright = [m.solved_as("body") for m in solved] if figure else [False] * len(frames)
            body = [prop_depth(fc, b, u.see_through, hw, body=True, shaped=far, figure=up) for fc, b, hw, (_, far), up in zip(faces, back, hollow, shapes_, upright)]
            if any(meshes for meshes, _ in shapes_):
                shape = {"canvas": [frames[0].shape[1], frames[0].shape[0] + u.below],
                         "frames": [shadow_mesh.to_json(meshes) for meshes, _ in shapes_]}
                for i, (meshes, _) in enumerate(shapes_):
                    for *_, note in meshes:
                        print(f"  {unit} f{i}: {note}")
        for d, b, g in zip(depth, body or nones, lit):
            if g is not None:
                clear_glow(d, b, g)

    glow, gloss = u.data.get("Glow"), u.data.get("Gloss")
    shines = [f[..., 3] > 0 for f in frames] if light else [g if g is not None and g.any() else None for g in lit]
    em = [emission(f, gl, gs, s) for f, gl, gs, s in zip(frames, glow or nones, gloss or nones, shines)]
    em = None if all(e is None for e in em) else \
        [e if e is not None else np.array(EMPTY, np.uint8) * np.ones(f.shape[:2] + (1,), np.uint8)
         for e, f in zip(em, frames)]

    strip = lambda fs: None if fs is None else np.concatenate(fs, axis=1)
    maps = {"_normal": strip(normals), "_depth": strip(depth), "_body": strip(body), "_emission": strip(em)}
    if u.below:                                          # back to the canvas the importer cuts sprites from (sheet_reader.read)
        maps = {k: None if v is None else uncrop(v, u.below, FLAT_NORMAL if k == "_normal" else EMPTY if k == "_emission" else None)
                for k, v in maps.items()}
    if not light and plan:                               # top-down: the terrain's height format
        heights, marks = face_maps.plan_heights(u), face_maps.plan_marks(u)
        maps["_tones"] = face_maps.plan_tones(u)
        if u.wall_height is not None:                    # the normals keep the lip's own form; where it stands is on its face
            heights = [top_down.on_the_face(h, top, u.tile, u.variety, u.wall_height) for h, (top, _) in zip(heights, marks)]
        maps["_height"] = strip([plan_height(f, h, top | wall, sp) for f, h, (top, wall), sp in zip(frames, heights, marks, face_maps.plan_spread(u))])
    marks = [glowing(f, gl) for f, gl in zip(frames, glow or nones)]
    loops = [range(lo, min(hi + 1, len(frames))) for lo, hi, on in (aseprite.tags(path) if path.endswith(".aseprite") else ()) if on]
    return unit, maps, {LIGHTS: main_lights(u, marks, depth, ground, norths, figure, loops), SHAPE: shape}, says


def main_lights(u, marks, depth, ground, actor_norths=None, figure=False, loops=()):
    """A unit's sidecar of main lights (glow_light.py) round each frame's glow marks (glowing()), None when nothing
    glows. An actor's north: its painted Depth
    (actor_norths; unpainted is the body plane). A prop's: the
    part's north= token, else its depth; a glowing part with neither fails, a silent 0 would stand the light on the
    ground line. figure: a character, loops: the frames of each looping clip (glow_light.steady())."""
    if not any(m is not None and m.any() for m in marks):
        return None
    frames, token = u.frames, u.north
    if actor_norths is not None:
        norths = actor_norths
    elif token is not None:
        norths = [token] * len(frames)
    elif depth is not None:
        norths = [(d[..., 0] / 255.0 * NORTH_MAX - NORTH_ZERO) * PPU for d in depth]
    else:
        raise ValueError(f"part {u.part} glows but has no north: give its group `north=<px>` (where its light stands)")
    h, w = frames[0].shape[:2]
    ground = h if ground is None else ground
    marks = [m if m is not None else np.zeros((h, w), bool) for m in marks]
    lights = [glow_light.main_light(f, m, n, ground, u.light) for f, m, n in zip(frames, marks, norths)]
    return {"canvas": [w, h + u.below], "ground": ground, "frames": glow_light.steady(lights, frames, marks, loops, figure)}


def bake_sheet(path):
    """All of a sheet's maps into Maps~, a grouped sheet's per part (a light part: its emission only); a tile
    atlas's colour beside it (colour()). -> (its ground row: its `ground` slice, a PNG's bottom row as it can have
    no slice, else None; its tile size, None when it is no tile atlas; a character's messages for the artist, (level, text), which its solve here found, None on any other sheet)."""
    ground = aseprite.ground(path) if path.endswith(".aseprite") else read_png(path).shape[0]
    tile = sheet_reader.plan_tile(path) if is_plan(path, None) else None
    parts = sheet_reader.baked_parts(path)
    # Every unit is baked before anything is removed: a part that fails leaves the sheet's last good maps whole.
    baked = [bake_unit(sheet_reader.read(path, part), ground) for part in parts]
    if any(maps["_body"] is not None for _, maps, *_ in baked):         # the caster reads one map for the whole sheet
        for _, maps, *_ in baked:
            if maps["_body"] is None:
                maps["_body"] = maps["_depth"]                          # green 0: not a level slice, read as plain depth
    out = maps_dir(path)
    os.makedirs(out, exist_ok=True)
    olds = glob.glob(os.path.join(out, glob.escape(sheet_name(path)) + ".*.png")) \
        + [f for s in (LIGHTS, SHAPE) for f in glob.glob(os.path.join(out, glob.escape(sheet_name(path)) + ".*" + s))] \
        + [os.path.join(out, sheet_name(path) + s) for s in (LIGHTS, SHAPE, *(m + ".png" for m in MAPS))]
    for old in olds:                                                    # a part or map that no longer is
        if os.path.exists(old):
            os.remove(old)
    for unit, maps, sidecars, _ in baked:
        for suffix, px in maps.items():
            if px is not None:
                Image.fromarray(np.ascontiguousarray(px), "RGBA").save(os.path.join(out, unit + suffix + ".png"))
        for suffix, said in sidecars.items():
            if said is not None:
                with open(os.path.join(out, unit + suffix), "w", encoding="utf-8", newline="\n") as f:
                    json.dump(said, f, separators=(",", ":"))
    if tile:
        colour(path)
    says = [said for *_, said in baked if said is not None]
    return ground, tile, sum(says, []) if says else None


# --------------------------------------------------------------------------- stamps ---
face_files = stamp.face_files


def faces_fresh(path, fh):
    """Every Faces~ map of the sheet was sealed with this digest: a copied, older or half-solved one carries another."""
    return all(stamp.solved_of(f) == fh for f in face_files(path))


def maps_digest(path, deps):
    """The sheet, its Faces~ maps and what its bake ran (deps): any of them changed -> rebake."""
    asked = repr(config.exports()).encode() if config.exports() else b""
    return stamp.digest(path, deps, b"".join(open(f, "rb").read() for f in face_files(path)) + asked)


DEPS = "\t"         # between a stamp's dependency names: a folder's may hold a space


def deps_of(old, key):
    """A stamp's dependency names under key, None when it has none (stamped before dependencies were)."""
    return set(old[key].split(DEPS)) if key in old else None


def outputs(path):
    """What a bake writes for the sheet: its Maps~ files but the stamp, its exports, and a tile atlas's colour or a texture."""
    out = [f for f in glob.glob(os.path.join(maps_dir(path), glob.escape(sheet_name(path)) + "[._]*")) if not f.endswith(".stamp")]
    out += [f for name in exported(path) if os.path.exists(f := os.path.join(exports_dir(path), name))]
    export = read_stamp(path).get("tile") or read_stamp(path).get("texture")
    return sorted(out + ([path[:-len(".aseprite")] + ".png"] if export else []))


def read_stamp(path):
    s = os.path.join(maps_dir(path), sheet_name(path) + ".stamp")
    if not os.path.exists(s):
        return {}
    return dict(line.split(" ", 1) for line in open(s, encoding="utf-8").read().splitlines() if " " in line)


def write_stamp(path, values):
    os.makedirs(maps_dir(path), exist_ok=True)
    with open(os.path.join(maps_dir(path), sheet_name(path) + ".stamp"), "w", encoding="utf-8", newline="\n") as f:
        f.writelines(f"{k} {v}\n" for k, v in sorted(values.items()) if v)


def outcome(rows):
    """A sheet's outcome from its parts' rows: failed, else ok. A lint row is ok here: what of it is the artist's is in
    the sheet's `says`, the rest stays on the command line."""
    bad = [f"{name}: {why}" for s, name, why in rows if s == "failed"]
    return ("failed", " | ".join(bad)) if bad else ("ok", "")


SAYS = " | "        # between the messages of a stamp's `says`, each "<level> <text>"


def stamped_messages(stamp_):
    """A stamp's `says` -> [(level, text)]."""
    return [tuple(s.split(" ", 1)) for s in stamp_["says"].split(SAYS)] if stamp_.get("says") else []


def status_rows(sheet, made, was, says):
    """The status rows a sheet's account gives: its line when it changed from was, then every message."""
    return ([("line", sheet, made)] if made and made != was else []) + [(level, sheet, text) for level, text in says]


def bake_one(job):
    """One stale sheet start to end, (path, its old stamp, whether its faces are re-solved): its solve, its maps, their
    check, its stamp -> (its outcome rows, what it printed). A worker of run(): nothing in it touches another sheet."""
    import io
    import contextlib
    import check_maps
    path, old, resolve = job
    log = io.StringIO()
    with contextlib.redirect_stdout(log):
        rows, sealed, said = [], {}, {}
        if resolve:
            rows, _, _, _, sealed, said = face_maps.solve_all([path], write=True, check=True)
        status, why = outcome(rows)
        account = said.get(path)
        made, says = (account["made"], account["says"]) if account else (old.get("made"), stamped_messages(old))
        if status != "failed":
            try:
                with stamp.Recorder() as rec:                          # what this sheet's maps are made from
                    ground, tile, found = bake_sheet(path)
                    frames = texture(path)
                    exports = write_exports(path)
                    wrong = check_maps.check_sheet(path) + check_maps.check_texture(path)
                says = says if found is None else found
                if wrong:                                              # no stamp: it bakes and fails again until fixed
                    raise ValueError(f"{len(wrong)} map checks failed: " + " | ".join(wrong[:5]))
                fdeps, fh = sealed[path] if status == "ok" and path in sealed else (deps_of(old, "faces_deps"), old.get("faces"))
                write_stamp(path, {"faces": fh, "faces_deps": DEPS.join(sorted(fdeps)) if fdeps else None,
                                   "maps": maps_digest(path, rec.deps), "maps_deps": DEPS.join(sorted(rec.deps)),
                                   "ground": None if ground is None or config.held(path) else str(ground),
                                   "tile": None if tile is None else str(tile),
                                   "texture": None if frames is None else str(frames),
                                   "exports": DEPS.join(exports),
                                   "made": made, "says": SAYS.join(f"{level} {text}" for level, text in says)})
            except Exception as e:                                     # one broken sheet must not stop the rest
                status, why = "failed", f"{type(e).__name__}: {e}"
        if status != "ok":
            print(f"  {status}: {why}")
    return [(status, config.rel(path), why.replace("\n", " | "))] + status_rows(config.rel(path), made, old.get("made"), says), log.getvalue()


def run(roots=(), force=False, audit=0, verbose=False):
    """Bakes every stale sheet under roots (none: every one the settings name) -> [(status, sheet, why)]. A sheet is stale when its stamp's digests
    no longer match (stamp.digest over the dependencies its last solve and bake recorded). audit: rebake that many
    fresh sheets too, and report each that comes out different as lint: a dependency its stamp missed. verbose: print what each solve noticed."""
    import random
    todo, fresh = [], []
    for path in sheets(roots):
        old = read_stamp(path)
        # A prop's depth is its face map's solid: a sheet without one gets its first here, not silently none (unless every
        # part is light: nothing to solve). A character has none: its bake solves it.
        faced = path.endswith(".aseprite") and sheet_reader.is_prop(path) \
            and (has_faces(path) or not set(sheet_reader.baked_parts(path)) <= sheet_reader.light_parts(path))
        fdeps, mdeps = deps_of(old, "faces_deps"), deps_of(old, "maps_deps")
        fh = stamp.digest(path, fdeps) if faced and fdeps is not None else None
        resolve = faced and (force or fh is None or old.get("faces") != fh or not faces_fresh(path, fh))
        if force or resolve or mdeps is None or old.get("maps") != maps_digest(path, mdeps):
            todo.append((path, old, resolve))
        else:
            fresh.append(path)
    print(f"{len(todo)} sheet{'s' * (len(todo) != 1)} to bake" if todo else "every sheet is up to date" if fresh else "no sheets here: the settings name none", flush=True)

    outcome = []
    workers = min(len(todo), os.cpu_count() or 1)
    if workers > 1:                                                    # sheets share no file: one per core
        with concurrent.futures.ProcessPoolExecutor(workers) as pool:
            done = pool.map(bake_one, todo)
    else:
        done = map(bake_one, todo)
    for i, ((path, _, _), (rows, log)) in enumerate(zip(todo, done)):
        print(f"[{i + 1}/{len(todo)}] {config.rel(path)}", flush=True)
        if verbose:
            print(log, end="")
        outcome += rows
    for path in fresh:                                                 # their messages repeat until fixed
        outcome += status_rows(config.rel(path), None, None, stamped_messages(read_stamp(path)))

    for path in random.sample(fresh, min(audit, len(fresh))):
        before = {f: open(f, "rb").read() for f in outputs(path)}
        bake_sheet(path)
        texture(path)
        write_exports(path)
        after = {f: open(f, "rb").read() for f in outputs(path)}
        changed = sorted(os.path.basename(f) for f in before.keys() | after.keys() if before.get(f) != after.get(f))
        print(f"audit {config.rel(path)}: {'differs ' + ' '.join(changed) if changed else 'same'}")
        if changed:                                                    # the new maps are right; the stamp missed why
            outcome.append(("lint", config.rel(path), "audit: fresh, but rebakes different (" + " ".join(changed)
                            + "): its stamp missed a dependency (stamp.py)"))
    return outcome


def demo():
    """Self-checks of the step-4 rules, worked by hand."""
    # A lamp that is red, then blue: a character's light keeps one colour, a still's is as painted.
    red, blue = (np.full((1, 2, 4), (*c, 255), np.uint8) for c in ((200, 0, 0), (0, 0, 200)))
    u, on = types.SimpleNamespace(frames=[red, blue, red], north=None, light=False, below=0, part=None), [np.ones((1, 2), bool)] * 3
    colours = lambda figure: [f["color"] for f in main_lights(u, on, None, 1, [np.zeros((1, 2))] * 3, figure)["frames"]]
    assert colours(True) == [[200, 0, 0]] * 3 and colours(False) == [[200, 0, 0], [0, 0, 200], [200, 0, 0]]
    # A top-down frame's height map: the terrain's encoding where drawn, the ground off the paint.
    sheet = np.zeros((4, 4, 4), np.uint8)
    sheet[1:3, 1:3] = (90, 60, 40, 255)
    hm = plan_height(sheet, np.where(sheet[..., 3] > 0, -2, 0).astype(np.float32))
    assert hm[1, 1, 0] == top_down.HEIGHT_ZERO - 2 and hm[0, 0, 0] == top_down.HEIGHT_ZERO and (hm[..., 3] == 255).all()
    assert not hm[..., 1:3].any()
    # A 12 px disc: its rim leans out, east edge east; the centre (5+ px in, flat paint) stays flat.
    y, x = np.mgrid[:13, :13]
    px = np.zeros((13, 13, 4), np.uint8)
    px[(y - 6) ** 2 + (x - 6) ** 2 <= 36] = (100, 100, 100, 255)
    n = relief(px)
    assert tuple(n[6, 12]) == (round((np.sin(np.radians(55)) * 0.5 + 0.5) * 255), 128,
                               round((np.cos(np.radians(55)) * 0.5 + 0.5) * 255), 255)     # east rim, 55 deg out
    assert n[0, 6, 1] > 200 and n[12, 6, 1] < 50                       # north rim leans up (y up), south down
    assert tuple(n[6, 6]) == FLAT_NORMAL and tuple(n[0, 0]) == FLAT_NORMAL
    faces = np.zeros_like(px)
    faces[6, 6] = (10, 20, 30, 7)
    c = compose(n, faces)
    assert tuple(c[6, 6]) == (10, 20, 30, 255) and tuple(c[6, 12]) == tuple(n[6, 12])
    # Spread: a lone known texel grows SPREAD steps, left neighbour first.
    d = np.zeros((1, 12, 4), np.uint8)
    known = np.zeros((1, 12), bool)
    d[0, 5], known[0, 5] = (9, 9, 9, 255), True
    s = spread(d, known)
    assert (s[0, 1:10, 0] == 9).all() and s[0, 0, 0] == 0 and s[0, 10, 0] == 0
    # Flat marker rides from the back strip's alpha.
    fa, bk = np.zeros((2, 2, 4), np.uint8), np.zeros((2, 2, 4), np.uint8)
    fa[..., 3], bk[..., 0], bk[..., 3] = 255, 255, FLAT
    assert (prop_depth(fa, bk)[..., 3] == FLAT).all()
    # Solid; translucent: the whole part.
    bk[..., 3] = SOLID
    fd = prop_depth(fa, bk)
    assert (fd[..., 3] == SOLID).all()
    assert (prop_depth(fa, bk, True)[..., 3] == TRANSLUCENT).all()
    hd = prop_depth(fa, bk, hollow=np.array([[True, False], [False, False]]))
    assert hd[0, 0, 1] == HOLLOW and hd[1, 1, 1] == 0 and not fd[..., 1].any()
    bk[0, 0, 1], bk[0, 0, 2] = 100, 180                                # a level slice: its axis and half depth, marked LEVEL
    bd = prop_depth(fa, bk, body=True)
    ft, up = fa.copy(), bk.copy()                                      # a card's front, 10 before its axis and 10 deep, open above: it is taller than drawn
    ft[..., 3], up[..., 1], up[..., 2] = 90, 100, 10
    assert (prop_depth(ft, up, body=True)[..., 1] == [[TALL] * 2, [LEVEL] * 2]).all()
    assert tuple(bd[0, 0]) == (100, LEVEL, 180, 0) and tuple(bd[1, 1]) == tuple(fd[1, 1])    # beside it: its depth texel
    fr, leaf = np.zeros((9, 9, 4), np.uint8), np.zeros((9, 9), bool)    # fronds a mesh casts for, every other column, over a trunk in column 4
    leaf[:5, ::2], fr[5:, 4, 3] = True, 128
    fr[leaf, 3] = 128
    bf = np.full((9, 9, 4), 100, np.uint8)
    bf[leaf, 2], bf[5, 4, 2] = 0, raycaster.EMPTY                          # half depth 0 (detail.encode); row 5 has no slice
    own = prop_depth(fr, bf, body=True, shaped=leaf * 40.0)
    assert tuple(own[0, 0]) == (100, SHAPED, 40, 0) and tuple(own[7, 4]) == (100, LEVEL, 100, 0) and tuple(own[5, 4]) == (100, LEVEL, 0, 0)
    # The body curve's ends, texel offset, palette parse.
    assert raycaster.north_code(np.float32(0)) == 128 and raycaster.north_code(np.float32(-5)) == 1     # the ground line is texel 128
    cut = np.arange(2 * 3 * 4, dtype=np.uint8).reshape(2, 3, 4)                              # uncrop: a cut strip back
    assert uncrop(cut, 2).shape == (4, 3, 4) and (uncrop(cut, 2)[3] == cut[1]).all()            # to its canvas
    assert (uncrop(cut, 1, FLAT_NORMAL)[2] == FLAT_NORMAL).all() and (uncrop(cut, 1, EMPTY)[:2] == cut).all()
    assert palette_of("GIMP Palette\n#\n242  36  36\t-8 south\n 0 0 0\tbad\n") == {(242, 36, 36): -8}
    # Feet: 5 px wide under a wide body, they are half that deep, a lifted frame says nothing; on their plane their front is on the line.
    stand = np.zeros((32, 20, 4), np.uint8)
    stand[:28, 2:18] = stand[28:, 8:13] = (50, 50, 50, 255)
    lifted = stand.copy()
    lifted[31] = 0
    assert feet_depths([stand, lifted], 32) == [2.5]
    # Lying in its sheet's first frame it is as tall as it stands; held, or with nothing that shows it standing, it is as tall as it is drawn.
    lying = np.where(np.arange(32)[:, None, None] < 20, 0, stand).astype(np.uint8)
    kept = config.standing, config.held, config.files, aseprite.read_aseprite, aseprite.ground
    try:
        config.files, aseprite.read_aseprite, aseprite.ground = lambda at: ["idle"], lambda f: [stand], lambda f: 32
        for at, held, tall in (("idle", False, 32.0), ("idle", True, 12.0), (None, False, 12.0)):
            config.standing, config.held = lambda _: at, lambda _: held
            assert figure_height("lie", [lying], 32) == tall
    finally:
        config.standing, config.held, config.files, aseprite.read_aseprite, aseprite.ground = kept
    code = lambda n: int(raycaster.north_code(np.float32(n / PPU)))
    m = actors.solved(stand, painted_north(stand, None, {}, 2.5), np.zeros((32, 20)), 32.0, 32)
    codes = detail.encode(m.alpha, m.north, m.back, actors.picture(stand, m), m.cast)
    ad, ab = (prop_depth(codes[..., :4], raycaster.back_strip(codes[..., 4:]), body=b) for b in (False, True))
    assert ab[31, 10, 2] == round(2.5 * 255 / 64) and (ab[..., 0][stand[..., 3] > 0] == code(2.5)).all() and (ab[4:, 8:13, 1] == LEVEL).all()
    # Light beside the body: no depth and an empty slice, not the body's spread; the body is as it was.
    flame, was = np.zeros((32, 20), bool), ab.copy()
    flame[:, 18:20] = True
    clear_glow(ad, ab, flame)
    assert not ad[flame].any() and (ab[flame] == (0, LEVEL, 0, 0)).all() and (ab[~flame] == was[~flame]).all() and was[20, 18, 2]
    # Painted north: a palette swatch where drawn, the plane unpainted or off the body.
    dp = np.zeros((32, 20, 4), np.uint8)
    dp[0, 1] = dp[0, 0] = (242, 36, 36, 255)
    body, at = np.zeros((32, 20, 4), np.uint8), 4.0
    body[:, 1:16] = (50, 50, 50, 255)
    pn = painted_north(body, dp, {(242, 36, 36): -8}, at)
    assert pn[0, 1] == at - 8 and pn[0, 0] == pn[1, 1] == at
    # Emission: Glow paint on the art glows (white); Gloss paint adds green; layer paint off
    # the art (alpha 0 in px) does nothing.
    e = np.zeros((1, 3, 4), np.uint8)
    e[0] = [(10, 10, 10, 255), (101, 99, 100, 255), (200, 0, 0, 0)]
    gl, gs = np.zeros_like(e), np.zeros_like(e)
    gl[0, 1:, 3], gs[0, 0, 3], gs[0, 2, 3] = 255, 255, 255
    m = emission(e, gl, gs)
    assert list(m[0, :, 0]) == [0, 255, 0] and list(m[0, :, 1]) == [255, 255, 0]
    assert list(emission(e, None, gs)[0, :, 0]) == [0, 0, 0]
    assert emission(e, None, None) is None
    assert list(emission(e, None, None, np.array([[True, False, False]]))[0, :, 0]) == [255, 0, 0]   # an actor's light
    assert list(glowing(e, gl)[0]) == [False, True, False] and glowing(e, None) is None
    # The account: a stamp's says read back, its line only when it changed, its messages every time.
    st = {"says": SAYS.join(["error body: frame 2: x y", "warning z"])}
    assert stamped_messages(st) == [("error", "body: frame 2: x y"), ("warning", "z")] and stamped_messages({}) == []
    assert status_rows("s", "blob", "blob", stamped_messages(st)) == [("error", "s", "body: frame 2: x y"), ("warning", "s", "z")]
    assert status_rows("s", "round", "blob", [])[0] == ("line", "s", "round") and status_rows("s", None, None, []) == []
    assert outcome([("lint", "a", "E"), ("ok", "b", "")]) == ("ok", "") and outcome([("failed", "a", "x")])[0] == "failed"


def self_check():
    """Every module's demo() before a bake writes anything, once per version of 2DTo3DMaps and its tools: the last that passed
    is remembered (config.cache), so a sheet saved in Aseprite bakes without the 3 s they take."""
    seen = hashlib.sha256(stamp.env())
    for f in sorted(glob.glob(os.path.join(stamp.HERE, "*.py")) + glob.glob(os.path.join(config.PALETTES, "*.gpl"))):
        with open(f, "rb") as source:
            seen.update(source.read())
    passed = config.cache("checked")
    if os.path.exists(passed) and open(passed).read() == seen.hexdigest():
        return
    print("checking itself first (once for each version)", flush=True)
    demo()
    for name in DEMOS:
        importlib.import_module(name).demo()
    with open(passed, "w") as f:
        f.write(seen.hexdigest())


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("roots", nargs="*", help="folders of sheets, or sheets, from the settings' own folder (default: every one they name)")
    ap.add_argument("--force", action="store_true", help="bake every sheet, stale or not")
    ap.add_argument("--status", metavar="TXT", help="write each sheet's outcome to TXT")
    ap.add_argument("--audit", metavar="N", type=int, default=0, help="also rebake N random fresh sheets, report any that differ")
    ap.add_argument("--verbose", action="store_true", help="print every step of each solve")
    args = ap.parse_args()
    self_check()
    outcome = run(args.roots, args.force, args.audit, args.verbose)
    if args.status:
        with open(args.status, "w", encoding="utf-8") as f:
            f.writelines("\t".join(row) + "\n" for row in outcome)
    failed, baked = [r for r in outcome if r[0] == "failed"], [r for r in outcome if r[0] in ("ok", "failed")]
    for kind, sheet, text in outcome:
        name = os.path.splitext(sheet)[0]
        if kind == "line":
            print(f"{name}: {text}")
        elif kind != "ok":                                             # a solve's failure names its sheet itself
            print(f"{kind}: {sheet}: {text.removeprefix(name + ': ').replace('ValueError: ', '')}")
    if baked:
        print(f"baked {len(baked) - len(failed)} of {len(baked)} sheets")
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
