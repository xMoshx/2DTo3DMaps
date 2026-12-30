"""Face maps from the paint: no 3D model, no per-sprite code.

    python 2DTo3DMaps marks Art/Props/bush.aseprite             # .2DTo3DMaps/preview/marks_bush.png + the lint (check_marks.py)
    python 2DTo3DMaps marks Art/Props/bush.aseprite --write     # also write Faces~/bush.png + bush_back.png, as a bake does
    python 2DTo3DMaps marks --all --diff <old>.npz --snapshot <new>.npz
    python 2DTo3DMaps marks --all --review                      # .2DTo3DMaps/preview/review/<folder>.png + REVIEW.md

A sheet's path is from the settings' folder (config.ROOT) or absolute; several may be given.

The CLI lives here; the sheet's reader and the solve's stages in their own modules:
    sheet_reader.py  read(): the unit (sheet or part) as every stage sees it, its art data checked and typed once
    solve.py         solve(), solve_clip(): a frame's parts to one solid, a unit's frames clip by clip
    supports.py      what an unmarked part hangs on (support_of, rests_on)
    blocks.py        what stands on what, and the closed solid each marked thing is (box, roof, rim, lid, round)
    facets.py        cut rocks: the `facet`s on unmarked paint as one closed solid
    shapes.py        the solids (Solid: Lump, Rod, Sheet, Stack, Crown, Limbs) and the recipes that build them (mound, footed, hung, boxes...)
    check_solids.py  whether the maps hold those solids: the two shadows compared
    detail.py        the paint's detail and edges in the normals (painted, edges), encode()
    top_down.py      a top-down sheet's form (plan_map, apron, height_normals)
    actors.py        a character's solid and its light (solved by bake.py, no face map); the depth and height palettes
    masks.py         the mark vocabulary (SHAPES, marks_of) and the small mask reads every stage shares
    user_data.py     a part's User Data tokens (flags, number, north_of)

Reads a prop's sheet (the visible paint) and writes its face map and back-depth map in the encoding
raycaster.save_faces writes. Each pixel holds where its
camera ray enters (north) and leaves (back) the solid, and that solid's normal: depth and normals describe one
shape. `foliage` (a bush's leaves) is read by nothing yet.

The marks say each thing's form (their vocabulary is below); the paint gives its outline and never makes a face. What
no mark covers splits into 8-connected parts, solved after every mark, lowest first; each one
    rests on / leans on   a solved part: it hangs on it, its middle over that part's (a canopy on its trunk, an arm)
    lump      else: a mound, half an ellipsoid on its footprint fitted to the drawn height and
              inflated from the paint's outline (bush, rock); dark paint is shade, never depth (a carve that
              sank it made a boulder lopsided); depth errs low, since a shadow
              shows height x 1/tan(sun)
Nothing measures the paint to pick another form: a pole is a `round`, a log a `log`, bare branches
`branches`. A `smoke` group is one round column, all its puffs on one axis (solve.smoke()). A floating
part hangs off the nearest solved one; a speck copies the solve beside it.
An animated part keeps one of these through its clip, an Aseprite tag (solve_clip()): the one most of its frames
chose, so it does not change form, and shadow, from frame to frame.

The solve gives each part its form; the paint's own shading gives the detail inside it (painted(): paint
brighter than its colour ramp around it leans toward the sheet's painted light, fitted from the art by
shading_score.py, above the ground), and every edge of the paint is bevelled (edges(): a change of colour ramp,
or EDGE_STEPS ranks within one, tilts both sides toward it; a smaller step is texture, a weaker 1 px groove).
Only the normals take it.

A character (config.kind) has no face map: bake.py solves it as it bakes (actors.py), the same marks and
stages over the upright body its unmarked paint is. Its light (sheet_reader.Unit.lit) has no form.

A sheet with a hidden `plan` layer lies on the floor (blood, scratches, the terrain): drawn in plan on the
ground material, its form is its height alone (plan_map(): shape from height, colour from paint; no detail or
edge stage), in that frame, with no depth. The layer's presence is what counts. Its User Data `tile=<px>` makes
the sheet a tile atlas (plan_tile()): a mesh picks it by exact UVs, so every tile's slope is taken from its
heights in a 1 px ring of what lies beside it in the world (apron()), and bake.py exports its colour as a PNG of the
exact canvas. A tile atlas may carry the 3/4 wall marks (a terrain): `top` stands at the `wall`
layer's User Data height=<px>, `wall` is a south face hanging below it, what else a face tile draws leans on its foot (plan_heights(), plan_map()).

Marks are hidden layers, names exact and lowercase; only where a pixel sits counts, except that touching
patches of one layer are told apart by colour (each one-colour 4-connected patch is one part):
    wall    a vertical flat face. It faces the way its bottom edge runs: flat faces south, rising east faces
            east-south (picture slope s gives the normal (s, -1, 0)). A narrow one beside a wider one is a side
            turning off it. It stands on the top under it or the ground; a wall with no top is a card, as thin
            as drawn unless the layer's User Data thick=<px> gives it that depth: a slab whose back runs that far
            north of its face (a gravestone; never a plant's blades, which are `branches`). thick= is the least depth of a wall
            that stands on nothing, so a box whose top hides under a lid (a chest) is as deep as the lid, not its 1 px rim.
            A wall on another thing keeps its front and gets a back as far behind that thing's middle; a box is at least as
            deep as the deepest thing stacked on it (blocks.py). A slanted wall's box runs with it.
    top     a horizontal flat face, its height where it meets the wall under it; on a round, its cap; on
            unmarked paint, where it meets that paint (its south edge at the paint's north).
    round   one straight round part per colour that stands (shapes.body(): its radius at each height from the width
            drawn there). A round with a solved round (or its cap) directly under its bottom row shares that one's
            axis and centre; else it stands on the middle of what carries it (blocks.py), or on the ground; a
            `stand` swatch on it says the north its lowest row stands at. One patch is one straight, unbranched
            solid: every row is its diameter, so a branch on the patch widens it.
    log     one round part per colour that lies (shapes.Rod: it runs the way its paint is long, at any angle over the ground): a log, a fallen drum, a
            chest lid, a pebble. Along a box it is a half barrel as deep as the box (blocks.py). A `wall` touching one of its ends is that end's cut face,
            unless it stands on a flat foot (a box beside it). One about as long as wide needs that `wall` to say which way it runs, else a warning. It takes no `stand`.
    trunk   a tree's trunk, one colour per trunk: every drawn row a level oval as deep as it is wide (shapes.Stack), on
            the ground at its lowest row, or where a `stand` swatch on it says. Behind paint drawn over it it keeps its width
            (shapes.behind()). Cast and self-shaded as those slices (bake.LEVEL), lit from them.
    crown   leaves in clumps (an oak), or a cap, one colour per crown (shapes.Crown): every drawn row a level slice three quarters as deep as wide, on the
            axis of the trunk it touches most (else the nearest; with none, standing on its own lowest row). From above it has the shape of its lowest
            edge, the near side of its widest ring, front and back alike; under shapes.LEVEL_EDGE rows deep (a cap) that edge is level and it is an
            oval. It is lit as a bush: a bump on the outline shapes the leaves beside it.
    tiers   leaves in rings, one over another (a pine), one colour per tree's: as `crown`, from above too, but lit as if turned on a lathe (shapes.Leaves):
            a step in the outline runs all the way round. Only a mark tells the two: an outline alone does not.
    fronds  long leaves with gaps: round strands standing on their trunk's axis (shapes.Limbs); with `ribs` each lit on its own ridge, and
            a mesh of a whole crown fitted to the lines casts for them (shadow_mesh.py). Unmarked paint under SPECK px or
            closed in by these joins the one it touches; a frame with none of the four has no level slices.
    facet   a plane of unknown lean (a roof slope, a cut side of a rock), fitted over whatever solved it.
            Right above a `wall` it is that wall's roof: with facets at its sides too a hipped one, eave at the wall's front
            and ridge over its middle; without, a rim bevelled to the middle on both sides (blocks.py).
            A `facet` on unmarked paint makes the part a cut rock (facets.py): one flat side a colour, the sides meeting at the
            painted edges and closing the back as they do the front, a `top` its lid, paint left unmarked round. A `top` alone
            resting on it makes it one body (shapes.body()), an oval at every height as wide as drawn there. With neither it stays a lump (several lobes,
            a cactus or a bush, are no single oval).
    branches  thin things that fork or bend (bare branches, twigs), one colour per thing: a stem, the solid a `trunk` is
            (shapes.stem()), and the round strands drawn beside it on the same axis (shapes.Limbs), gaps open, on the ground or where a `stand` on it says.
    stand   depth.gpl swatches on a `wall`, `round`, `trunk` or `branches`: the north it stands at, and its top follows; on any
            other mark an error. A thing on the ground with none, drawn against another thing and standing over
            solve.BEHIND px behind it, is a warning (solve.far_behind()). `Depth` is another thing: an actor's depth, painted
            pixel by pixel.
    foot    on unmarked paint: where the part meets the ground, drawn on the ground in plan (its rows are depth),
            its hidden back half too, one colour per object; one colour in pieces under several parts is each one's own piece. On a hard solid (`facet`, `top`) it gives the body's
            depth and middle. Else the part stands as one ellipsoid cut by the ground
            (shapes.footed()): a footprint as wide as the part is a dome, a narrow one a ball's contact, one filling
            the outline lies flat. The light follows that ellipsoid. It counts however small the paint is. It belongs to the paint above it; a part standing behind another keeps the foot
            hidden behind the front one's paint (the front keeps its southmost). An object standing on
            several points takes the whole oval that runs through them, never the points alone: their rows are its
            depth, and a few rows make a thin standing card. Not under a `dome`. Not on a lying log (a strip is no ellipsoid),
            not with north=, never on an actor.
    bulk    with a `foot`, over the main mass of the part (a skull without its horns), one colour per object: that paint
            alone stands on the foot, as wide and tall as the bulk; what sticks out hangs on its middle, each piece a lump,
            as an arm hangs on any marked thing. Without a `foot` an error.
    dome    over unmarked paint, one colour per object: a dome drawn from straight above (a rib cage, shapes.from_above()):
            the oval is its ground outline, the middle its top, K as tall as half its width; depth, shadow and normals are
            all that dome's, gaps or not. Half a dome takes the full oval, over empty canvas; paint past the oval lies on
            the ground. With a `foot` an error: it is its own.
    hollow  over paint that is a cage and not a solid (a tumbleweed, ribs), any colour, gaps may be filled over; never on an
            actor. The caster draws its front and back with no sides between (bake.HOLLOW), so light passes the gaps;
            with a `foot` it stands on the ellipsoid's own surface.
    ribs    on `fronds`: a line down each frond, from the crown's middle to its tip, one colour each (shapes.ribbed()).
            `foot`, `bulk`, `dome`, `hollow` and `ribs` are the only data layers the solve reads.
Marks stand, they never lean: a marked patch with nothing solved directly under it stands on the ground, and
unmarked paint is solved after every mark, so a mark on unmarked paint stands on the ground too (a top
rests on it: solve lifts it once that paint is solved). A part
growing out at the side (a saguaro's arm, a branch) is left unmarked: unmarked paint leans (support_of).
One colour on one mark layer is one object, its pieces touching or not. One form per pixel (masks.TIE_BREAK); a piece
under STRAY px, or unmarked paint enclosed by marks, joins the form it touches most. check_marks.py lints all of it;
MARKS.md has the recipe for a new sheet.
"""

import argparse
import os
import time
import types

import numpy as np
from PIL import Image

import actors
import config
import detail
import masks
import top_down
import raycaster
import solve
import stamp
import sheet_reader
import user_data

KIND_RGB = np.array([(40, 40, 48), (230, 80, 60), (250, 220, 70), (70, 140, 250), (240, 240, 240), (180, 100, 220),
                     (250, 150, 200), (120, 230, 120), (250, 150, 50), (150, 95, 50), (40, 150, 60), (175, 215, 80),
                     (60, 220, 230), (170, 110, 60), (60, 200, 90), (230, 170, 140), (20, 110, 100)], np.uint8)   # solve.KINDS, in its order
assert len(KIND_RGB) == len(solve.KINDS), "a kind with no preview colour: every sheet that uses it would fail to bake"
SOURCE_RGB = np.array([(40, 40, 48), (240, 240, 240), (70, 200, 90), (230, 80, 60)], np.uint8)   # solve.SOURCES: mark white, declared green, guessed red


def plan_marks(u):
    """A plan Unit's wall marks per frame -> [(top, wall) (H, W) bool each]. As on a 3/4 sheet:
    `top` is a wall's top, `wall` its face; how tall the wall stands is u.wall_height (None with no marks)."""
    mask = lambda n, i, f: (u.shapes[n][i][..., 3] > 0) & (f[..., 3] > 0) if n in u.shapes else np.zeros(f.shape[:2], bool)
    return [(mask("top", i, f), mask("wall", i, f)) for i, f in enumerate(u.frames)]


def plan_heights(u):
    """A plan Unit's heights per frame: a `top` mark stands at the wall's height, a `wall` mark (a face hanging
    one tile below its top) from height - 1 on its tile's top row down to 0, and so does what a face tile draws with no
    mark (grass, a drift: it leans on the wall's foot, plan_map()), the rest at 0; its hidden Height
    layer (decode_heights) wins wherever it is painted."""
    wall_h, paint = u.wall_height, u.data.get(sheet_reader.HEIGHT)
    out = []
    for i, (f, (top, wall)) in enumerate(zip(u.frames, plan_marks(u))):
        h = np.zeros(f.shape[:2], np.float32)
        if wall_h is not None:
            face = np.clip(wall_h - 1 - np.arange(f.shape[0]) % u.tile, 0, None)[:, None]
            h = np.where(top, wall_h, np.where(top_down.face_tiles(wall, u.tile) & (f[..., 3] > 0), face, 0)).astype(np.float32)
        if paint is not None:
            drawn = f[..., 3] > 0
            h = np.where(paint[i][..., 3] > 0, top_down.decode_heights(paint[i], drawn, actors.height_palette()), h)
        out.append(h)
    return out


def plan_tones(u):
    """A tile atlas's water palette (its hidden `tones` layer, top_down.TONE_SLOTS) -> (rows, slots, 4) uint8, one
    pixel row per atlas row, clear on a row with no swatch; None with no such layer. A row with any swatch is a
    water row and needs every one; a swatch anywhere else is an error (a palette read by nothing)."""
    layer = u.data.get(top_down.TONES)
    return None if layer is None else top_down.tones_of(layer[0], u.tile)


def plan_spread(u):
    """A tile atlas's `Spread` layer (top_down.SPREAD) per frame -> (H, W) uint8, where each pixel grows; None per frame with no such layer."""
    layer = u.data.get(top_down.SPREAD)
    return [None] * len(u.frames) if layer is None else [top_down.spread_of(f) for f in layer]


def faces(alpha, marks=None, rgb=None):
    """alpha (H, W) bool, rgb the paint (H, W, 3) float or None -> (H, W, 5) uint8, the same as raycaster.Render.faces."""
    north, back, world, *_ = solve.solve(alpha, marks)
    pic = detail.picture_normal(world)
    return detail.encode(alpha, north, back, pic if rgb is None else detail.edges(detail.painted(pic, rgb, alpha), rgb, alpha, north))


def demo():
    """Self-check of what stays here: faces() packs the solve of the sphere worked by hand (raycaster.sphere()). Each
    stage's own checks are its module's demo()."""
    alpha = raycaster.sphere()
    low = np.nonzero(alpha[:, 29])[0].max()
    f = faces(alpha)
    assert (f[~alpha] == 0).all() and (f[alpha, 4] >= f[alpha, 3]).all() and f[low, 29, 3] >= 1


def drop_maps(base):
    """Delete a light part's leftover Faces~ maps (sheet_reader.face_map), so nothing reads a map that no longer updates."""
    for old in (base + ".png", base + "_back.png"):
        if os.path.exists(old):
            os.remove(old)
            print(f"  removed Faces~/{os.path.basename(old)} (light)")


def strip(frames):
    return np.concatenate(frames, axis=1)


def from_the_side(u, i, solved, encoded):
    """Frame i of a unit seen from the side (check_solids.side_view()): solved its solve()'s answer, encoded detail.encode()'s, off which the
    bake builds the meshes that cast with it."""
    import bake
    import check_solids
    frame, (north, back, *_, cast) = u.surface()[i], solved
    alpha, meshes = frame[..., 3] > 0, []
    if encoded.shape[-1] > 5:
        strip_ = np.dstack([encoded[..., 4:7], np.full(alpha.shape, raycaster.SOLID, np.uint8)])
        meshes = bake.cast_shapes(u, i, encoded[..., :4], strip_)[0]
    m = types.SimpleNamespace(alpha=alpha, drawn=len(alpha) - 1 - np.indices(alpha.shape)[0], north=north, back=back, cast=cast, solved_as=lambda k: solved[3] == solve.KINDS.index(k),
                              hollow=alpha & (np.zeros_like(alpha) if masks.HOLLOW not in u.data else u.data[masks.HOLLOW][i][..., 3] > 0))
    return check_solids.side_view(frame[..., :3].astype(float), m, meshes)


def units():
    """(sheet, part) of every prop unit with a face map, part None for a whole sheet."""
    import bake
    return [(path, part) for path in bake.sheets() if path.endswith(".aseprite") and sheet_reader.is_prop(path)
            for part in sheet_reader.baked_parts(path) if os.path.exists(sheet_reader.face_map(path, part) + ".png")]


BG = np.array([40, 40, 48], np.uint8)
SUNS = ((-0.6, 0.6, 0.55), (0.0, 0.7071, 0.7071), (0.6, 0.6, 0.55))    # picture frame: low west, overhead, low east


def lit(rgb, pic, alpha):
    """The paint shaded by each of SUNS (stacked down): the closest look at an engine's light without one. A wrong shape
    reads at once."""
    rows = []
    for sun in SUNS:
        light = np.array(sun) / np.linalg.norm(sun)
        shade = 0.25 + 0.95 * np.clip(pic @ light, 0, 1)
        rows.append(np.where(alpha[..., None], np.clip(rgb * shade[..., None], 0, 255), BG).astype(np.uint8))
    return np.concatenate(rows, axis=0)


def arrows(img, widths, height, light, scale):
    """Draw the sheet's painted light on each frame of the paint row (the top one): an arrow from the light
    toward the frame's middle, so it reads as "lit from there"."""
    from PIL import ImageDraw
    draw, x0 = ImageDraw.Draw(img), 0
    for w in widths:
        cx, cy = (x0 + w / 2) * scale, height / 2 * scale
        reach = 0.4 * min(w, height) * scale
        tail = (cx + light[0] * reach, cy - light[1] * reach)
        head = (cx + light[0] * reach * 0.2, cy - light[1] * reach * 0.2)
        draw.line([tail, head], fill=(255, 230, 60), width=max(2, scale // 2))
        side = np.array([-light[1], -light[0]]) * reach * 0.12          # picture (x, y down) perpendicular
        back = np.array(head) + np.array([light[0], -light[1]]) * reach * 0.18
        draw.polygon([head, tuple(back + side), tuple(back - side)], fill=(255, 230, 60))
        x0 += w


def guessed_share(alphas, solved):
    """Painted px whose kind the guesser decided (solve.SOURCES) / painted px, over a unit's frames: where a mark or
    a data layer would pay."""
    painted = sum(int(a.sum()) for a in alphas)
    return sum(int((s[6][a] == solve.GUESSED).sum()) for a, s in zip(alphas, solved)) / max(painted, 1)


def run(path, part, write, snap, check=False):
    """One sheet, or its part: print its numbers, write preview/marks_<sheet>.png, put its solve into snap, and with write,
    its Faces~ maps. Preview rows: paint, kind (what solved each pixel, KIND_RGB), source (who decided it,
    SOURCE_RGB), the solids seen from the side (from_the_side()), the committed normals and
    the new, then the committed and the new shaded by SUNS. -> {"rows": preview rows by name, "msgs": lint
    messages, "marks": {layer: frames painted}, "change": (largest normal turn deg, % px changed, largest north
    move px) against the face map on disk, or None, "score": shading_score.score() of the solved form}. A sheet
    with a `plan` layer takes run_plan() and returns None: nothing to lint or score."""
    name, base, u = sheet_reader.name_of(path, part), sheet_reader.face_map(path, part), sheet_reader.read(path, part)
    if u.plan:
        return run_plan(name, base, u, write)
    paint, marks, names = u.surface(), u.marks, u.layers                         # a flame on it has no form (Unit.lit())
    print(f"{name}: {len(paint)} frames, {paint[0].shape[1]}x{paint[0].shape[0]} px")
    import shading_score
    alphas = [f[..., 3] > 0 for f in paint]
    rgbs = [f[..., :3].astype(float) for f in paint]
    if u.north is not None:
        print(f"  user data: upright at north {u.north} px")
    solved = solve.solve_clip(alphas, marks, u.clips, u.data, u.north, u.smoke)
    score = shading_score.score([(c, a, detail.picture_normal(s[2])) for c, a, s in zip(rgbs, alphas, solved)])
    light = shading_score.light2d(score, detail.LIGHT)                         # one painted sun for the whole sheet
    snap[f"{name}/score"] = np.array(np.nan if score["r"] is None else score["r"], np.float32)
    print(f"  score {shading_score.label(score)}; guessed {guessed_share(alphas, solved):.0%} of the paint")
    maps = []
    for i, (a, c, (north, back, world, *_, body)) in enumerate(zip(alphas, rgbs, solved)):
        pic = detail.edges(detail.painted(detail.picture_normal(world), c, a, light), c, a, north)
        maps.append(detail.encode(a, north, back, pic, body))
        for key, v in (("north", north), ("back", back), ("normal", pic)):
            snap[f"{name}/{i}/{key}"] = v.astype(np.float32)
    rows = {"paint": strip([np.where(a[..., None], f[..., :3], BG).astype(np.uint8) for f, a in zip(paint, alphas)]),
            "kind": strip([KIND_RGB[s[3]] for s in solved]),
            "source": strip([SOURCE_RGB[s[6]] for s in solved]),
            "side": strip([from_the_side(u, i, s, e) for i, (s, e) in enumerate(zip(solved, maps))])}
    old = np.array(Image.open(base + ".png").convert("RGBA")) if os.path.exists(base + ".png") else None
    new = strip(maps)
    if old is not None and old.shape[:2] == new.shape[:2]:
        rows["old normals"] = np.where((old[..., 3] > 0)[..., None], old[..., :3], BG).astype(np.uint8)
    rows["new normals"] = np.where((new[..., 3] > 0)[..., None], new[..., :3], BG).astype(np.uint8)
    if "old normals" in rows:
        rows["old lit"] = lit(strip(rgbs), old[..., :3] / 127.5 - 1, strip(alphas))
    rows["new lit"] = lit(strip(rgbs), new[..., :3] / 127.5 - 1, strip(alphas))
    img = Image.fromarray(np.concatenate(list(rows.values()), axis=0), "RGB")
    img = img.resize((img.width * 4, img.height * 4), Image.NEAREST)
    arrows(img, [a.shape[1] for a in alphas], alphas[0].shape[0], light, 4)
    img.save(config.cache("preview", f"marks_{os.path.basename(base)}.png"))

    change = None
    if "old normals" in rows:
        on = (old[..., 3] > 0) | (new[..., 3] > 0)
        a, b = old[..., :3] / 127.5 - 1, new[..., :3].astype(float) / 127.5 - 1
        turn = np.degrees(np.arccos(np.clip((a * b).sum(-1) / np.maximum(np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1), 1e-6), -1, 1)))
        moved = np.abs(old[..., 3].astype(int) - new[..., 3]) * raycaster.NORTH_MAX * raycaster.S / 255
        changed = on & ((turn > 2) | (moved > 0.5) | ((old[..., 3] > 0) != (new[..., 3] > 0)))
        change = (float(turn[on].max()), 100 * changed.sum() / max(on.sum(), 1), float(moved[on].max()))
    painted_marks = {n: sum(1 for m in marks if m is not None and (m[n] > 0).any()) for n in masks.SHAPES if n in names}
    if "stand" in names:
        painted_marks["stand"] = sum(1 for m in marks if m is not None and (~np.isnan(m["swatch"])).any())

    import check_marks
    msgs = []
    if check:
        msgs = check_marks.check_sheet(paint, marks, solved, u.data)
        for level, frame, msg in msgs:
            print(f"  {level} {'sheet' if frame is None else f'f{frame}'}: {msg}")
    if write:
        raycaster.save_faces(base, maps, stamp.UNSEALED)
        print(f"  wrote Faces~/{os.path.basename(base)}.png and its _back.png")
    return {"rows": rows, "msgs": msgs, "marks": painted_marks, "change": change, "score": score,
            "made": check_marks.summary(alphas, solved)}


def run_plan(name, base, u, write):
    """One sheet on the floor, its Unit u (plan_map()), its sheet_reader.name_of and sheet_reader.face_map: preview/marks_<sheet>.png (paint, normals, shaded by SUNS), and
    with write, its face map."""
    paint, tile = u.frames, u.tile
    maps = [top_down.plan_map(f, h, tile, u.variety, wall, top) for f, h, (top, wall) in zip(paint, plan_heights(u), plan_marks(u))]
    print(f"{name}: {len(paint)} frames, on the floor{f', a tile atlas of {tile} px tiles' if tile else ''}")
    alpha, new = strip([f[..., 3] > 0 for f in paint]), strip(maps)
    rows = [np.where(alpha[..., None], strip(paint)[..., :3], BG).astype(np.uint8),
            np.where(alpha[..., None], new[..., :3], BG).astype(np.uint8),
            lit(strip(paint)[..., :3].astype(float), new[..., :3] / 127.5 - 1, alpha)]
    img = Image.fromarray(np.concatenate(rows, axis=0), "RGB")
    img.resize((img.width * 4, img.height * 4), Image.NEAREST).save(config.cache("preview", f"marks_{os.path.basename(base)}.png"))
    if write:
        raycaster.save_faces(base, maps, stamp.UNSEALED)
        print(f"  wrote Faces~/{os.path.basename(base)}.png")


def diff(snap, path):
    """Per sheet: the largest change in north, back and normal against an earlier snapshot, how many pixels
    moved, and the score old -> new (shading_score: a drop over DROP warns). -> {sheet: (north, back, normal,
    pixels)}."""
    import shading_score
    old = np.load(path)
    out, scores = {}, {}
    for key in sorted(snap):
        if key.endswith("/score"):
            sheet = key[:-len("/score")]
            was = float(old[key]) if key in old.files else np.nan
            scores[sheet] = (was, float(snap[key]))
            continue
        sheet, _frame, kind = key.rsplit("/", 2)
        if key not in old.files or old[key].shape != snap[key].shape:
            out[sheet] = (np.inf, np.inf, np.inf, -1)
            continue
        d = np.abs(snap[key] - old[key])
        d = d.max(-1) if d.ndim == 3 else d
        north, back, normal, moved = out.get(sheet, (0.0, 0.0, 0.0, 0))
        big = float(d.max())
        north, back, normal = (max(north, big) if kind == "north" else north, max(back, big) if kind == "back" else back,
                               max(normal, big) if kind == "normal" else normal)
        out[sheet] = (north, back, normal, moved + int((d > 1e-4).sum()))
    fmt = lambda v: " n/a" if np.isnan(v) else f"{v:.2f}"
    drops = []
    for sheet, (n, b, w, moved) in out.items():
        was, now = scores.get(sheet, (np.nan, np.nan))
        drop = not np.isnan(was) and not np.isnan(now) and now < was - shading_score.DROP
        drops += [sheet] if drop else []
        tail = f"  score {fmt(was)} -> {fmt(now)}" + ("  W score dropped" if drop else "")
        print((f"  {sheet:34s} north {n:7.3f}  back {b:7.3f}  normal {w:6.3f}  {moved} px" if moved >= 0
               else f"  {sheet:34s} NEW or resized") + tail)
    known = [v for v in scores.values() if not np.isnan(v[0]) and not np.isnan(v[1])]
    if known:
        print(f"  mean score {np.mean([v[0] for v in known]):.3f} -> {np.mean([v[1] for v in known]):.3f} over {len(known)} sheets"
              + (f"; W dropped > {shading_score.DROP}: {drops}" if drops else ""))
    return out


def solve_all(sheets, write, check, snap=None):
    """Solve sheets (their paths), a grouped one per part, each in its own try: one broken sheet must not stop
    the rest. -> (status rows ('ok'|'lint'|'failed', sheet_reader.name_of, why), [(path, part, run() result)],
    [name per lint E], ['name: error'], {sheet path: (its face dependencies, its face digest)} per
    sheet written with no part failing: its face maps sealed with that digest (stamp.seal)), {sheet path: {"made":
    what the solve made of it (check_marks.summary), "says": the artist's [(level, text)] (check_marks.artist_messages), with check}}."""
    import check_marks
    snap = {} if snap is None else snap
    status, results, errors, failed, said = [], [], [], [], {}
    sealed = {}
    for path in sheets:
        parts = sheet_reader.baked_parts(path)
        before = len(failed)
        made, says = [], []
        with stamp.Recorder() as rec:                                  # what this sheet's face maps were made from
            for part in parts:
                name = sheet_reader.name_of(path, part)
                try:
                    if part and part in sheet_reader.light_parts(path):
                        print(f"{name}: light, not solved")
                        if write:
                            drop_maps(sheet_reader.face_map(path, part))
                        made.append((part, "light"))
                        u = sheet_reader.read(path, part)
                        if check and u.prop and u.north is None and any(f is not None and f.any() for f in u.painted("Glow")):
                            says.append((check_marks.ERROR, f"{part}: this `light` group glows but has no north=: write north=<px> on the group"))
                        status.append(("ok", name, user_data.LIGHT_FLAG))
                        continue
                    sheet = run(path, part, write, snap, check)
                    if sheet is None:                                          # on the floor: nothing to lint or score
                        made.append((part, "floor"))
                        status.append(("ok", name, ""))
                        continue
                    made.append((part, sheet["made"]))
                    says += check_marks.artist_messages(part, sheet["msgs"])
                    lint = [msg for level, _, msg in sheet["msgs"] if level in ("E", check_marks.ERROR)]
                    errors += [name] * len(lint)
                    results.append((path, part, sheet))
                    status.append(("lint" if lint else "ok", name, " | ".join(lint)))
                except Exception as e:                                         # one broken sheet must not stop the rest
                    failed.append(f"{name}: {type(e).__name__}: {e}")
                    status.append(("failed", name, f"{type(e).__name__}: {e}".replace("\n", " | ")))
        said[path] = {"made": "; ".join(f"{p}: {m}" if p else m for p, m in made), "says": says}
        if write and len(failed) == before:
            solved = stamp.digest(path, rec.deps)
            try:                                                       # a write is the sheet's, like its solve: a
                stamp.seal(stamp.face_files(path), solved)             # file held by another process (OSError 22,
                sealed[path] = (rec.deps, solved)                      # 2026-12-12) fails this sheet, not the run;
            except OSError as e:                                       # left unsealed, the next bake re-solves it
                failed.append(f"{sheet_reader.name_of(path)}: {type(e).__name__}: {e}")
                status += [("failed", sheet_reader.name_of(path, p), f"sealing its face maps: {type(e).__name__}: {e}") for p in parts]
    return status, results, errors, failed, sealed, said


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sheets", nargs="*", help="props' sheets, e.g. Art/Props/bush.aseprite")
    ap.add_argument("--all", action="store_true", help="every prop sheet with a Faces~ map")
    ap.add_argument("--status", metavar="TXT", help="write each sheet's outcome to TXT: 'ok|lint|failed<TAB>its name<TAB>why'")
    ap.add_argument("--write", action="store_true", help="write Faces~/<name>.png and <name>_back.png")
    ap.add_argument("--snapshot", metavar="NPZ", help="save north, back and normal per sheet and frame")
    ap.add_argument("--diff", metavar="NPZ", help="compare with an earlier --snapshot")
    ap.add_argument("--check", action="store_true", help="lint the marks (check_marks.py); exit non-zero on any E")
    ap.add_argument("--review", action="store_true", help="also write .2DTo3DMaps/preview/review/<folder>.png and REVIEW.md (review.py)")
    args = ap.parse_args()
    if args.all == bool(args.sheets):
        ap.error("give sheets, or --all")
    todo = [os.path.normpath(os.path.join(config.ROOT, s)) for s in args.sheets]
    for path in todo:
        if not os.path.isfile(path):
            ap.error(f"no sheet {path}")
        if not path.endswith(".aseprite") or not sheet_reader.is_prop(path):
            ap.error(f"{config.rel(path)} has no face map: only a prop's .aseprite does (config.py). bake.py solves a character itself")
    demo()
    import check_marks
    import shading_score
    check_marks.demo()
    shading_score.demo()

    start, snap = time.time(), {}
    if args.all:
        todo = list(dict.fromkeys(path for path, _ in units()))
    status, results, errors, failed, *_ = solve_all(todo, args.write, args.check or args.review, snap)
    if args.status:
        with open(args.status, "w", encoding="utf-8") as f:
            f.writelines("\t".join(row) + "\n" for row in status)
    print(f"previews -> {config.cache('preview')}; {time.time() - start:.0f} s")
    if args.check:
        print(f"lint: {len(errors)} E" + (f" in {sorted(set(errors))}" if errors else ""))
    if args.diff:
        print("changes against", args.diff)
        diff(snap, args.diff)
    if args.review:
        import review
        review.write(results)
    if args.snapshot:
        os.makedirs(os.path.dirname(os.path.abspath(args.snapshot)), exist_ok=True)
        np.savez_compressed(args.snapshot, **snap)
    if failed or errors:
        raise SystemExit("lint errors" if not failed else "failed:\n  " + "\n  ".join(failed))


if __name__ == "__main__":
    main()
