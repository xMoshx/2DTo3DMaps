"""One description per unit: read(path, part) -> Unit, the sheet as every stage sees it.

A unit is a sheet, or one part of a grouped prop (its top-level group). read() is the one reader of the art data:
the paint, the shape marks, every hidden data layer, the clips (tags), the group's User Data tokens and the mark and
plan layers' own User Data, each parsed once into a typed field. face_maps.run(), bake.bake_unit(),
check_maps.check_sheet() and shader.sprites() all take the Unit, so a solve and a bake of one
sheet cannot read it two ways. Every boundary check on the art data lives here and fires for both stages, so a sheet
that breaks one is not baked and keeps its old maps:
    a visible mark or data layer      it would draw in game
    a hidden layer its kind does not take (TAKES; a typo, an old name, a mark on the wrong kind of sheet)
    a User Data token nobody reads    on a group (user_data.GROUP) or a hidden layer (LAYER_TOKENS)
    a group inside a group, or loose layers beside groups: only top-level groups are parts
    smoke with light                  smoke is not a light
    a `light` or `smoke` group with any hidden layer but `Glow`: its form is its token's
    a plan's wall marks               need the `wall` layer's height=<px> and a tile atlas; so does a `tones` layer
    tile=                             whole px
    a `foot` layer                    with north= (a foot places the depth)
    a prop's `Glow` layer             `light` without north=, or north= without `light`; `light` in a group that is light or smoke itself
    an actor's `Depth` colour         not in depth.gpl; north= on its group
A hidden layer whose name starts with NOTE is the artist's note: never read. A shape mark counts only on the paint
(_marks crops it); a mark colour with no paint under it at all is kept as "lost", for check_marks to warn about.
Unit.of() builds one in memory (golden cases, demos) through the same token parse.

read() is never cached: the stamp's Recorder records what ran (stamp.py), and a cache hit runs nothing.
"""
import dataclasses
import difflib
import os

import numpy as np
from PIL import Image

import actors
import aseprite
import shadow_mesh
import config
import masks
import top_down
import user_data

PLAN = "plan"       # the hidden layer of a sheet that lies on the floor (face_maps.run_plan, top_down.plan_map)
HEIGHT = "Height"   # a plan sheet's hidden layer: each pixel's height in art px, height.gpl swatches (face_maps.plan_heights)
STAND = "stand"     # depth.gpl swatches on a wall: its north (masks)
TILE_KEY = "tile"   # the plan layer's User Data tile=<px>: the sheet is a tile atlas of px tiles
THICK_KEY = "thick"   # the wall layer's User Data thick=<px>: every wall is at least that deep, a card (no top) a slab
VARIETY_KEY = "variety"   # the plan layer's User Data variety=<row,row,..>: rows whose column is a variant, not a corner mask
# Layers a reader takes as data, by name: shown, they would draw in game.
DATA = ("foliage", masks.FOOT, masks.BULK, masks.DOME, masks.HOLLOW, masks.RIBS, "Glow", "Gloss", "Depth", STAND, HEIGHT, top_down.TONES, top_down.SPREAD, PLAN)
NOTE = "_"     # a hidden layer whose name starts with this is the artist's note: never read
LIGHTS = ("Glow", "Gloss")
# The hidden layers each kind of sheet takes (kind_of()); any other stops its bake. `foliage` on a prop does nothing
# yet, kept for a later use; a tree is `trunk`, `crown`, `fronds`.
TAKES = {
    "prop": (*masks.SHAPES, "foliage", masks.FOOT, masks.BULK, masks.DOME, masks.HOLLOW, masks.RIBS, STAND, *LIGHTS),
    "floor": (PLAN, HEIGHT, *LIGHTS),
    "tile atlas": (PLAN, HEIGHT, top_down.TONES, top_down.SPREAD, "top", "wall", *LIGHTS),
    "actor": ("Depth", *masks.SHAPES, masks.FOOT, masks.BULK, masks.DOME, masks.HOLLOW, *LIGHTS),    # a mark is placed by `Depth`, no `stand`
    "effect": LIGHTS,
}
SHAPING = frozenset(TAKES["prop"]) - frozenset(LIGHTS)     # a mark that says what shape a thing has
KNOWN = tuple(dict.fromkeys(n for names in TAKES.values() for n in names))
# The User Data tokens a hidden layer takes, by (kind, layer); every other hidden layer takes none.
LAYER_TOKENS = {("prop", "wall"): (THICK_KEY + "=",), ("actor", "wall"): (THICK_KEY + "=",), ("prop", masks.RIBS): tuple(k + "=" for k in shadow_mesh.PARAMS), ("tile atlas", "wall"): (user_data.HEIGHT_KEY + "=",),
                ("tile atlas", PLAN): (TILE_KEY + "=", VARIETY_KEY + "="), ("actor", "Glow"): (user_data.LIGHT_FLAG,), ("prop", "Glow"): (user_data.LIGHT_FLAG, user_data.NORTH_KEY + "="), ("actor", "Depth"): (user_data.HELD_FLAG,)}


@dataclasses.dataclass(frozen=True, eq=False)
class Unit:
    """frames: RGBA (H, W, 4) uint8 per kept frame (an actor's empty frames make no sprite, so they are dropped; a
    prop or a part keeps every frame); keep: their indices in the sheet. marks: masks.marks_of() per frame (+ depth_off,
    thick, swatch), None per frame on a unit with no shape marks or on a plan sheet. shapes: the shape mark layers'
    frames {name: frames}; data: every other hidden layer's {name: frames}. clips: [(frame indices, loops)] from the
    tags, None for one looping clip. layers: {name: visible}. The rest are the tokens, typed."""
    frames: list
    marks: list
    data: dict
    clips: list = None
    path: str = None
    part: str = None
    keep: list = None
    layers: dict = dataclasses.field(default_factory=dict)
    shapes: dict = dataclasses.field(default_factory=dict)
    prop: bool = True
    smoke: bool = False
    north: float = None
    light: bool = False
    glow_light: bool = False    # its `Glow` layer says `light`: what it marks is a flame, no surface (lit())
    glow_north: float = None    # ... and on a prop `north=<px>`: where that flame's light stands, as no solid of its own says it
    held: bool = False          # an actor's `Depth` layer says `held`: what it moves is a thing in its hands (actors.half_depths())
    thick: float = 0.0
    tile: int = None
    variety: frozenset = frozenset()
    wall_height: float = None
    said: dict = dataclasses.field(default_factory=dict)    # {data layer: what its User Data says of the shape it stands for} (shadow_mesh.parameters())
    below: int = 0          # canvas rows under a standing prop's `ground` slice, cropped off (read); the bake pads them back

    @property
    def plan(self):
        """A sheet on the floor: its hidden `plan` layer (its presence is what counts)."""
        return PLAN in self.layers

    @property
    def see_through(self):
        """It shades what is behind it and is itself no surface to shade: a `smoke` part, and a marked texture (a cloud of dust)."""
        return self.smoke or self.path is not None and config.kind(self.path) == "texture"

    def painted(self, name):
        """A data layer as a bool mask per frame; None per frame when the unit has no such layer."""
        return [f[..., 3] > 0 for f in self.data[name]] if name in self.data else [None] * len(self.frames)

    def lit(self):
        """Its light per frame, bool masks: under a `Glow` layer that says `light` all it marks, and an actor's semi-transparent
        paint (actors.light). Emission only, never a surface: no shape, normal or depth, and it casts nothing. None per frame:
        no actor, and no layer that says so."""
        if self.prop and not self.glow_light or self.plan:
            return [None] * len(self.frames)
        glow = self.painted("Glow") if self.glow_light else [False] * len(self.frames)
        return [(False if self.prop else actors.light(f)) | (g & (f[..., 3] > 0)) for f, g in zip(self.frames, glow)]

    def surface(self):
        """Its paint per frame without its light (lit()): what has a form."""
        return [f if g is None else np.where(g[..., None], 0, f) for f, g in zip(self.frames, self.lit())]

    @classmethod
    def of(cls, frames, marks=None, tokens=frozenset(), clips=None, data=None):
        """An in-memory unit (a golden case, a demo): its tokens parsed as a part's group User Data is."""
        data = data or {}
        return cls(list(frames), list(marks or [None] * len(frames)), data, clips, keep=list(range(len(frames))),
                   **declared(set(tokens), None, data))


def declared(tokens, part, hidden=()):
    """A part's group User Data tokens -> its typed fields {smoke, north, light}; hidden: its hidden layers' names."""
    bad = user_data.unknown(tokens, user_data.GROUP)
    if bad:
        raise ValueError(f"User Data `{' '.join(bad)}` on group `{part}` is not known. Groups take "
                         f"{', '.join(f'`{t}`' for t in user_data.GROUP)}: fix the word or remove it")
    said = sorted(tokens & {user_data.LIGHT_FLAG, user_data.SMOKE_FLAG})
    if len(said) == 2:
        raise ValueError(f"part {part}: `light` and `smoke` cannot both be")
    extra = sorted(set(hidden) - {"Glow"})
    if said and extra:
        raise ValueError(f"part {part}: a `{said[0]}` group takes no hidden layer but `Glow`. Remove "
                         f"{', '.join(f'`{n}`' for n in extra)}, or start the name with `{NOTE}` if it is your note")
    north = user_data.north_of(tokens)
    if masks.FOOT in hidden and north is not None:
        raise ValueError(f"part {part}: a `{masks.FOOT}` layer places the depth; north= would move it off its foot")
    return {"smoke": user_data.SMOKE_FLAG in tokens, "north": north, "light": user_data.LIGHT_FLAG in tokens}


def kind_of(path, names, tile):
    """What kind of sheet a unit is, for TAKES: a floor sheet (a `plan` layer; with tile=, a tile atlas), a prop
    (is_prop: a marked texture too), an effect or an actor (config.kind)."""
    if PLAN in names:
        return "tile atlas" if tile else "floor"
    if is_prop(path):
        return "prop"
    return "effect" if config.kind(path) in ("effect", "texture") else "actor"


def refuse_unread(path, part, names, kind):
    """Raises on what nobody would read (the module docstring's list): a visible mark, a hidden layer its kind does
    not take, a token on a hidden layer that takes none, a part that is not a top-level group. names: {name: visible},
    notes left out."""
    tree = aseprite.tree(path, "--all-layers")
    if any("blendMode" not in l and "group" in l for l in tree):
        raise ValueError("a group inside a group is read as paint: keep every part a top-level group")
    if any("blendMode" not in l for l in tree) and any("blendMode" in l and "group" not in l for l in tree):
        raise ValueError("layers beside groups are never baked: put every layer in a top-level group")
    for n, visible in names.items():
        if visible:
            if n in KNOWN:
                raise ValueError(f"its `{n}` layer is visible and would draw in game: hide it in Aseprite")
            continue
        if n not in TAKES[kind]:
            if n in KNOWN:
                raise ValueError(f"hidden layer `{n}` is not read on a {kind} sheet: remove it, or start its name "
                                 f"with `{NOTE}` if it is your note")
            near = difflib.get_close_matches(n.lower(), [k.lower() for k in KNOWN], 1, 0.6)
            hint = f" Did you mean `{next(k for k in KNOWN if k.lower() == near[0])}`?" if near else ""
            raise ValueError(f"hidden layer `{n}` is not a mark.{hint} Rename it, or start its name with `{NOTE}` "
                             f"if it is your note")
        bad = user_data.unknown(layer_tokens(path, part, n), LAYER_TOKENS.get((kind, n), ()))
        if bad:
            raise ValueError(f"User Data `{' '.join(bad)}` on layer `{n}` is not known: fix the word or remove it")


def read(path, part=None):
    """The unit at path (an .aseprite, or a .png whose file is its one canvas), part a top-level group or None ->
    Unit. Raises on art data no stage could read right (the module docstring's checks)."""
    if path.endswith(".png"):
        return Unit([np.array(Image.open(path).convert("RGBA"))], [None], {}, [([0], False)], path, part, [0],
                    prop=is_prop(path))
    names = {n: v for n, v in layers(path, part).items() if v or not n.startswith(NOTE)}
    tile = plan_tile(path, part)
    kind = kind_of(path, names, tile)
    refuse_unread(path, part, names, kind)
    paint = aseprite.read_aseprite(path, *(("--layer", part) if part else ()))
    prop = is_prop(path)
    # A prop or a part keeps every frame: an engine lays a part's strip by its sheet's frame count,
    # and a part is often empty on some (an arm in the death frames).
    keep = [i for i, f in enumerate(paint) if prop or part or f[..., 3].any()]
    at = (lambda n: f"{part}/{n}") if part else (lambda n: n)
    hidden = {}
    for n, visible in names.items():
        if not visible:                         # Aseprite answers an unknown --layer with the whole paint: listed only
            frames = aseprite.read_aseprite(path, "--layer", at(n))
            hidden[n] = [frames[i] for i in keep]
    frames = [paint[i] for i in keep]
    on_floor = PLAN in names
    # Every stage measures height from the canvas's bottom row: a standing prop is cut to its `ground` slice (the line
    # its pivot stands it on, as an actor's depth is measured from it), so the slice is the ground for every sheet.
    below = 0
    if prop and not on_floor:
        h, ground = frames[0].shape[0], aseprite.ground(path)
        below = 0 if ground is None else max(0, h - ground)
        if below and any(f[ground:, :, 3].any() for f in frames):
            raise ValueError(f"paint below the `ground` slice (row {ground}): a prop stands on its ground line, nothing "
                             f"of it is under it. Move the slice and the pivot down to its lowest pixel")
        if below:
            frames = [f[:ground] for f in frames]
            hidden = {n: [f[:ground] for f in v] for n, v in hidden.items()}
    shapes = {n: v for n, v in hidden.items() if n in masks.SHAPES}
    data = {n: v for n, v in hidden.items() if n not in masks.SHAPES}
    if "Depth" in data:                                           # the bake reads it, solved or not: refused here for both
        palette = actors.depth_palette()
        for i, f, d in zip(keep, frames, data["Depth"]):
            off = swatches(d, palette)[1] & (f[..., 3] > 0)
            if off.any():
                raise ValueError(f"frame {i + 1}: this `Depth` colour is not in depth.gpl {masks.bounds_text(off)} "
                                 f"({off.sum()} px): repaint it with a swatch")
    wall = layer_tokens(path, part, "wall")
    thick = user_data.number(wall, THICK_KEY, None, zero=True)    # None: not written (check_marks tells a card from paper)
    variety = layer_tokens(path, part, PLAN)
    variety = next((t for t in variety if t.startswith(VARIETY_KEY + "=")), None)
    variety = frozenset(int(r) for r in variety[len(VARIETY_KEY) + 1:].split(",")) if variety else frozenset()
    wall_height = None
    if on_floor and shapes.keys() & {"top", "wall"}:              # a plan's wall marks
        wall_height = user_data.number(wall, user_data.HEIGHT_KEY, None)
        if wall_height is None:
            raise ValueError(f"wall marks need the `wall` layer's User Data {user_data.HEIGHT_KEY}=<px>: how tall the wall stands")
        if not tile:
            raise ValueError("wall marks need a tile atlas (the plan layer's tile=<px>): a face's height runs down its tile")
    if top_down.TONES in data and not tile:
        raise ValueError(f"a `{top_down.TONES}` layer needs a tile atlas (the plan layer's tile=<px>)")
    tokens = group_tokens(path).get(part, set()) if part else set()
    if kind == "actor" and user_data.north_of(tokens) is not None:
        raise ValueError(f"part {part}: nobody reads `north=` on a character. Paint its `Depth` layer; the engine places a held part")
    glow = layer_tokens(path, part, "Glow")
    glow_light, glow_north = user_data.LIGHT_FLAG in glow, user_data.north_of(glow)
    if kind == "prop" and glow and (not glow_light or glow_north is None):
        raise ValueError(f"User Data `{' '.join(sorted(glow))}` on the `Glow` layer: a flame drawn on a prop takes both, `light north=<px>` "
                         f"(north: how far behind the ground line it stands)")
    if glow_light and tokens & {user_data.LIGHT_FLAG, user_data.SMOKE_FLAG}:
        raise ValueError(f"part {part}: its group says what all of it is, so its `Glow` layer takes no `light`")
    return Unit(frames, [None] * len(frames) if on_floor else _marks(frames, shapes, data.get(STAND), thick), data,
                aseprite.clips(aseprite.tags(path), len(paint)), path, part, keep, names, shapes, prop,
                thick=thick or 0.0, tile=tile, variety=variety, wall_height=wall_height, below=below,
                said={n: shadow_mesh.parameters(layer_tokens(path, part, n)) for n, _ in shadow_mesh.RECIPES.values() if n in data},
                glow_light=glow_light, glow_north=glow_north, held=user_data.HELD_FLAG in layer_tokens(path, part, "Depth"),
                **declared(tokens, part, hidden))


def _marks(frames, shapes, stand, thick):
    """Per frame masks.marks_of(...), each shape mark cropped to the paint (a mark is read only where there is paint;
    off it, it changed no solve on any sheet, 2026-12-20), plus "lost" {name: mask of a colour with no paint under it
    at all}, "depth_off" (`stand` paint off the palette), "thick" and with a `stand` layer "swatch"; None per frame with
    no shape marks."""
    if not shapes:
        return [None] * len(frames)
    palette = actors.depth_palette()
    marks = []
    for i, f in enumerate(frames):
        alpha = f[..., 3] > 0
        ids = {n: masks.colour_ids(v[i]) for n, v in shapes.items()}
        m = masks.marks_of(f.shape[:2], **{n: np.where(alpha, c, 0) for n, c in ids.items()})
        m["lost"] = {n: np.isin(c, np.setdiff1d(c[c > 0], c[alpha & (c > 0)])) & (c > 0) for n, c in ids.items()}
        m["depth_off"] = np.zeros(f.shape[:2], bool)
        m["thick"] = thick
        if stand is not None:
            m["swatch"], m["depth_off"] = swatches(stand[i], palette)
        marks.append(m)
    return marks


def is_prop(path):
    """A sheet that is a thing of its own: its depth comes from its face map's solid, and it keeps every frame. What the settings
    say is one (config.kind), and a texture sheet with a prop's mark on it (a cloud of dust, which casts); one with none is a flat effect."""
    kind = config.kind(path)
    return kind == "prop" or kind == "texture" and path.endswith(".aseprite") and any(l["name"] in SHAPING for l in aseprite.tree(path, "--all-layers"))


def name_of(path, part=None):
    """A unit as every report calls it: its sheet from the settings' folder, a part after a dot ("Art/Props/bonfire.fire")."""
    return os.path.splitext(config.rel(path))[0] + (f".{part}" if part else "")


def face_map(path, part=None):
    """Where a unit's face map is kept, its ending left off: Faces~/<sheet>[.<part>] beside the sheet."""
    return os.path.join(os.path.dirname(path), "Faces~", os.path.basename(name_of(path, part)))


def layers(path, part=None):
    """The sheet's layers, or with part only that group's children -> {name: visible}."""
    def listed(*flags):
        return [l["name"] for l in aseprite.tree(path, *flags) if l.get("group") == part and "blendMode" in l]
    shown = set(listed())
    return {n: n in shown for n in listed("--all-layers")}


def baked_parts(path):
    """What a sheet is baked and checked as: one unit per top-level group (a prop's parts, an actor's body and limbs,
    each its own maps), else [None], the whole sheet."""
    return (parts(path) if path.endswith(".aseprite") else []) or [None]


def parts(path):
    """A sheet's parts: its top-level groups, each solved as a sheet of its own; [] for an ungrouped sheet.
    known limit: one level only; a group inside a part is read as that part's paint, not as a part."""
    return [l["name"] for l in aseprite.tree(path, "--all-layers") if "blendMode" not in l and "group" not in l]


def group_tokens(path):
    """The prop's parts -> their group User Data tokens (user_data.flags)."""
    return {l["name"]: user_data.flags(l.get("data")) for l in aseprite.tree(path, "--all-layers")
            if "blendMode" not in l and "group" not in l}


def light_parts(path):
    """The prop's parts whose group User Data says `light`: never solved, their maps removed on --write."""
    return {p for p, t in group_tokens(path).items() if user_data.LIGHT_FLAG in t}


def layer_tokens(path, part, name):
    """A layer's own User Data tokens (the `wall` layer's thick=, the `plan` layer's tile=); empty with no such layer."""
    return user_data.flags(next((l.get("data") for l in aseprite.tree(path, "--all-layers")
                                 if l["name"] == name and l.get("group") == part), None))


def plan_tile(path, part=None):
    """A plan sheet's tile size in px (its `plan` layer's tile=<px>), None when it is no tile atlas."""
    tile = user_data.number(layer_tokens(path, part, PLAN), TILE_KEY, None)
    if tile is not None and tile != int(tile):
        raise ValueError(f"{TILE_KEY}={tile}: a tile is whole px")
    return None if tile is None else int(tile)


def swatches(frame, palette):
    """A `stand` layer frame -> (north px per pixel, NaN unpainted or off the palette; mask of the ones off it)."""
    out = np.full(frame.shape[:2], np.nan)
    off = np.zeros(frame.shape[:2], bool)
    for r, c in zip(*np.nonzero(frame[..., 3] > 0)):
        north = palette.get(tuple(int(v) for v in frame[r, c, :3]))
        off[r, c] = north is None
        out[r, c] = np.nan if north is None else north
    return out, off


def demo():
    """Self-check: the tokens parse into typed fields and every bad combination refuses; Unit.of keeps the frames."""
    d = declared({"smoke", "north=2"}, "smoke", {"Glow"})
    assert d["smoke"] and d["north"] == 2 and not d["light"]
    assert declared({"light", "north=0"}, "fire")["north"] == 0
    assert declared(set(), "rock", {"foot"})["north"] is None                    # a foot with no placing token
    assert masks.FOOT in SHAPING and "round" in SHAPING and not SHAPING & set(LIGHTS)    # a texture with only light on it stays flat (is_prop)
    for bad, hidden in [(b, ()) for b in ({"smoke", "light"}, {"north=-4"}, {"flat"}, {"height=1.5"}, {"norht=3"})] + [
            ({"north=2"}, {"foot"}), ({"smoke"}, {"Glow", "round"}), ({"light"}, {"hollow"}), ({"smoke"}, {"Gloss"})]:
        try:
            declared(bad, "p", hidden)
            assert False, bad
        except ValueError:
            pass
    u = Unit.of([np.zeros((2, 2, 4), np.uint8)] * 3, tokens={"smoke"})
    assert u.smoke and u.marks == [None] * 3 and u.keep == [0, 1, 2] and not u.plan and u.data == {}
    # Light: an actor's translucent pixel always, `Glow` on opaque paint only when the layer says `light`, off the paint never.
    flame = np.zeros((1, 4, 4), np.uint8)
    flame[0, :3, 3] = 255, 120, 255
    marked = np.zeros((1, 4, 4), np.uint8)
    marked[0, 2:, 3] = 255
    crystal = dataclasses.replace(Unit.of([flame], data={"Glow": [marked]}), prop=False)
    assert crystal.lit()[0].tolist() == [[False, True, False, False]]
    assert dataclasses.replace(crystal, glow_light=True).lit()[0].tolist() == [[False, True, True, False]]
    candle = dataclasses.replace(crystal, prop=True)                    # a prop: what its layer marks, or none of it
    assert candle.lit() == [None] and candle.surface()[0] is flame
    candle = dataclasses.replace(candle, glow_light=True)
    assert candle.lit()[0].tolist() == [[False, False, True, False]] and candle.surface()[0][0, :, 3].tolist() == [255, 120, 0, 0]
    assert masks.colour_ids(np.array([[[1, 2, 3, 255], [9, 9, 9, 0]]], np.uint8)).tolist() == [[(1 << 16 | 2 << 8 | 3) + 1, 0]]
    # A mark counts on the paint only; a colour wholly off it is lost (red half on, blue all off).
    paint = np.zeros((1, 4, 4), np.uint8)
    paint[0, :2, 3] = 255
    top = np.zeros((1, 4, 4), np.uint8)
    top[0, 1:3] = (255, 0, 0, 255)
    top[0, 3] = (0, 0, 255, 255)
    m = _marks([paint], {"top": [top]}, None, 0.0)[0]
    assert (m["top"] > 0).tolist() == [[False, True, False, False]] and m["lost"]["top"].tolist() == [[False, False, False, True]]
    assert kind_of("x/a.aseprite", {PLAN: False}, 32) == "tile atlas" and kind_of("x/a.aseprite", {PLAN: False}, None) == "floor"
    assert name_of(os.path.join(config.ROOT, "Art", "a.b.png"), "fire") == "Art/a.b.fire" and face_map("x/a.png").replace(os.sep, "/") == "x/Faces~/a"


if __name__ == "__main__":
    demo()
