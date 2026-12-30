# How to mark a sprite

How to mark a sheet so it is lit, shaded and shadowed right. **Marks** are hidden layers, **tokens** are User Data text.
If this page and the code disagree, the code wins: the docstrings of `src/face_maps.py` (marks) and `src/config.py` (settings).

**In a hurry:** find your object in [Recipes](#recipes-marks-that-work-together), paint its marks, save, bake, read what the bake prints.

- [Part 1: marks](#part-1-marks) · [Recipes](#recipes-marks-that-work-together) · [Reference](#reference) · [A new sheet](#a-new-sheet)
- [Part 2: Aseprite for this pipeline](#part-2-aseprite-for-this-pipeline)

---

## Part 1: marks

### Five rules

1. **No mark = a soft lump**, hung on what it touches. Bushes, sacks, sand and side arms need nothing. Mark only what a lump gets wrong.
2. **One colour on one layer = one object**, its pieces touching or not. Two objects need two colours.
3. **A mark stands on what is right under its bottom row**, else on the ground. It never leans on its side. Mark from the bottom up.
4. **Marks that pair must touch.** One unmarked row between a `wall` and its `top` splits them, and the upper piece lands on the ground.
5. **Every frame that needs a mark has it.** Layers stay hidden, names exact and lowercase (`Glow`, `Gloss`, `Depth`, `Height` as written).

An unknown hidden layer or token, or a mark on the wrong kind of sheet, stops that sheet's bake; its old maps stay. Start a
layer's name with `_` (`_ideas`) to keep it as your own note.

### Shape marks (props)

| Mark | Paint over | You get |
|---|---|---|
| `wall` | a flat upright side | as tall as its rows (1 row = a 1 px step); faces the way its bottom edge runs, and a slanted one's box runs with it. A narrow one beside a wide one is its side. Depth from its `top`, or `thick=<px>`; on another thing, from that thing's middle |
| `top` | a level face | on a `wall` a lid, on a `round` a cap, on unmarked paint it makes the part a hard block. Nothing under it: flat on the ground |
| `facet` | a leaning flat side, one colour per side | on a `wall`: bevels its top edge, front to back. On unmarked paint: makes the part a cut rock, its sides meeting at the edges you paint and closing the back the same way. Else tilts what is under it |
| `round` | a straight round thing that **stands** | each row's width is its diameter, so leave branches off it. It stands on the **middle** of what carries it |
| `log` | a round thing that **lies** | round along its length, which is the way its paint is longest, at any angle. A `wall` on its end is the cut face. As long as it is wide (it points at you)? Paint that end, or the bake warns: it can't tell which way the log runs |
| `trunk` | a tree's trunk | round, as deep as wide; keeps its width behind leaves drawn over it |
| `crown` | leaves in clumps (an oak), a mushroom's cap, a stone among touching ones | one mass, three quarters as deep as wide, round its trunk's axis. Seen from above it has the shape of its lowest edge, so the noon shadow follows the edge you draw under the leaves; a cap's flat edge gives an oval. A bump on the outline shapes only the leaves beside it |
| `tiers` | leaves in rings, one over another (a pine) | the same mass with the same noon shadow, but lit in rings: every step in the outline runs all the way round |
| `fronds` | long leaves with gaps (palm) | with `ribs`: each frond is lit on its own, and the shadow is a whole crown spread round the trunk. Without: each round, standing where you drew it |
| `branches` | thin things that fork or bend | the stem as a `trunk`, each branch round where you drew it, gaps open. None is added at the front or the back |

Overlap: `top` > `wall` > `log` > `round` > `trunk` > `branches` > `fronds` > `tiers` > `crown`; `facet` lies over any. A slip under 3 px, or
unmarked paint under 12 px or closed in by marks, joins its neighbour.

### Place and body marks (props, and characters but for `stand` and `ribs`)

| Mark or token | Use | Not with |
|---|---|---|
| `stand` | `depth.gpl` swatch on a `wall`, `round`, `trunk` or `branches`, or on a `crown`, `tiers` or `fronds` with no `trunk`: how far north it stands (`+` behind the ground line, `-` in front). For a thing drawn on another, or standing back | any other mark |
| `foot` | under unmarked paint: its footprint on the ground, hidden back half too, one colour per object (a cluster of separate crystals may share one: each gets its own piece). Wide = dome, narrow = ball, whole outline = flat: no shadow, and lit flat too. Read however small the paint is. Several legs: one oval through them all | `log`, `north=`, `dome` |
| `bulk` | with a `foot`: over the main mass, without what sticks out (a skull without its horns). Each piece left out is a lump that hangs on it | used without a `foot` |
| `dome` | over a dome drawn from straight above (ribs): its full ground oval, empty canvas too. A quarter as tall as wide | `foot` |
| `ribs` | on `fronds`: a 1 px line down the middle of each frond, from the crown's middle to its tip, one colour per frond. Each frond is then lit as a leaf of its own, and the crown casts as a solid the bake fits to your lines: an arch over the trunk, as many even fronds as lines. Not happy with it? Say so in the layer's User Data (below). A colour under 3 px is an error | anything but `fronds` |
| `count=` `deep=` `width=` `droop=` `dip=` | on the `ribs` **layer**, each optional, else measured off your paint. `count` fronds all round (3 or more; default: your lines); `deep` front to back for its width (0.75; 1 = round); px: `width` of a frond, `droop` of its tips under the crown's top ring, `dip` of the middle under that ring. E.g. `count=9 droop=14`. They change the shadow only | other layers |
| `hollow` | roughly over a cage (gaps too): light passes the gaps. With or without a `foot` | leaves (an error on `trunk`, `crown`, `tiers`, `fronds`) |
| `thick=<px>` | on the `wall` **layer**: the least depth of a wall that stands on **nothing**; one on another thing is as deep as that thing's middle makes it | |
| `north=<px>` | on a **group**: where a part with no foot stands. Same place on screen; bigger = further back and lower | `foot` |

### Light and data marks

| Mark or token | Use | Sheets |
|---|---|---|
| `Glow` | over glowing pixels. The biggest blob per frame is that frame's light | all |
| `Gloss` | catches a glint: a channel of its own, for a shader that wants it | all |
| `light` | group token: the part is only light, no surface: all its paint glows. No hidden layer but `Glow`, which says where its light stands | props |
| `light` | on the `Glow` **layer**: what it marks is flame, not surface: it glows and casts nothing. Leave it off a glowing solid (crystal, watch). A prop writes `light north=<px>`, where that flame stands | actors, props |
| `smoke` | group token: smoke or steam, see-through. All its puffs are one round column on one axis; `north=` says where it rises. No hidden layer but `Glow`, not with `light` | props |
| `Depth` | `depth.gpl` swatches, for what bends off the body (a leg stepping back): in front (`-`), behind (`+`). Unpainted = the body plane. Any other colour stops the sheet | actors |
| `held` | on the `Depth` **layer**: all it moves is a thing in the hands (a spear, a staff), as deep as it is thick whichever way it points. Without it a row is as deep as it is wide, and a spear drawn across is a slab that shades what is under it | actors |
| `plan` | the sheet lies on the floor (its presence counts) | floors, decals, terrain |
| `Height` | `height.gpl` swatches: px above or below the floor | `plan` sheets |
| `tones` | water palette: one px per `top_down.TONE_SLOTS` name, first row of a water row's column-0 tile | tile atlases |
| `Spread` | greys: where a tile that grows over another shows. Black first, white last, unpainted never. For an engine that blends its ground by a noise; the bake only carries it | tile atlases |
| `foliage` | does nothing yet; tree leaves are `crown`, `tiers` or `fronds` | props |

Several tokens: separate with spaces (`light north=4`). Numbers above 0; `north=` may be 0.

---

## Recipes: marks that work together

**Built things**

| Object | Marks |
|---|---|
| crate, bench, box | `wall` front + `top` lid, touching |
| steps, a stepped base | per step: a `wall` as many rows as the step is tall + a `top` right above it. A new colour per step, no unmarked row between |
| ring, gate, arch | `wall` on the ring + `thick=6` + a `facet` per arc of its upper rim. On a base: its bottom row right above the base's `top` |
| pitched roof, tower | a `wall` per storey, `thick=` for the lowest one's depth + a `facet` per roof side + `stand` on storeys set back (further back = thinner) |
| something drawn on a face (clock hands) | its own group: `wall` + `stand` at the face's depth |
| slab, gravestone | `wall` + `thick=` |
| banner on a pole | `round` pole + `wall` cloth, `thick=4` + `stand` |
| chest with a round lid | `wall` front + `log` lid + `thick=10` (small `top`s where the box's rim shows) |

**Round things**

| Object | Marks |
|---|---|
| barrel, drum | `round` + `top` cap |
| pole | `round` |
| fallen logs | a `log` colour per log (+ `wall` on a cut end) |
| stump with roots | `round` + `top` cut face + a `log` colour per root |
| cactus with arms | `round` on the trunk, arms unmarked: they hang on it |

**Nature**

| Object | Marks |
|---|---|
| leafy tree (oak) | `trunk` + `crown`; mark the trunk where it shows between leaves too |
| pine, spruce | `trunk` + `tiers` (`tiers` alone if no trunk shows). Marked `crown` it loses its rings; an oak marked `tiers` gets grooves right across its leaves |
| palm | `trunk` + `fronds` + `ribs` |
| bare tree | `branches` over all of it |
| grass, reeds, flowers, twigs | `branches` over all of it, a colour per plant that reaches the ground. A loose flower head takes the colour of its plant, and stays in the air over it |
| mushroom | `trunk` stem + `crown` cap |
| cut rock | a `facet` colour per side, all of the stone covered (what you leave is round) + `top` for its lid, which may climb sideways + `foot` for its depth (deeper foot = thicker stone, blunter shadow) |
| bush | nothing, or a `foot` for its footprint |
| loose stones | one `foot` colour per stone, its lowest rows only (as deep as the stone is drawn = a flat plate). A stick touching a stone: `log` on the stick, else they are one lump |
| stones that touch | a `crown` colour over each stone (a `foot` can't part paint that touches) + `stand` on one that stands well behind its neighbour |
| tumbleweed | `foot` + `hollow` |
| ball of dust, a texture sheet | a narrow `foot` under it, on each frame that is still a ball; rags need none |
| ribs from above; skull | `dome` + `hollow`; `bulk` + `foot` |
| flyer from above | `top` over all of it, every frame. Not `plan`: that drops its shadow to the floor |

**Fire, light, floor**

| Object | Marks |
|---|---|
| campfire | three groups: `body`: a `crown` colour per stone of its ring, `top` over the burnt wood · `fire` `light north=4` + `Glow` · `smoke` `smoke north=4`. Unmarked, the ring is one mound round the flame, and its front stones face away from their own fire |
| torch, lamp | body as a pole + a group `light north=<its depth>` + `Glow` on the source only |
| candle, its flame drawn on the same layer | `round` + `top` on the wax · `Glow` over every flame, its User Data `light north=<the wax's middle>`. Without it the flame is a solid, and the light stands inside it: a dark pool round the foot |
| ball in a cage of rings | `round` on the ball's own paint only, `hollow` on every ring, those drawn over the ball too: marked `round` they stand at the ball, in the cage's shadow |
| scattered loot, a dropped sword | `plan` + `Height`: 1 to 3 px on lit tops, 0 on the shaded front edge |
| blood, a scorch | `plan` |
| terrain tiles | `plan` with `tile=` + `wall` with `height=` + `top` (+ `tones` for water, `Spread` for what grows over a tile). Grass or a drift over a wall's foot: no mark, it leans on the wall |
| a character that is no upright person | the marks a prop would take: a slime `foot`; a horse `log` on `round` legs, its rider unmarked. No mark = an upright body. `Depth` still moves what it covers |

---

## Reference

### Painting rules

| Rule | Why |
|---|---|
| One light, top-left, above the ground, inside each material's ramp | the shading becomes the normals' detail |
| No outlines | read as grooves |
| No painted cast shadows, contact ellipses or AO | drawn twice |
| Dark paint is shade, never depth | depth comes from the outline and the marks |
| **Actors**: semi-transparent paint glows (no surface, no light round it), anti-aliasing too | paint a halo opaque unless it should glow |
| Cels trimmed to content | an engine's importer may slice untrimmed ones wrong, silently |
| Many parts: one file, one group each, one beat; no loose layers beside groups, no group in a group | parts share one timeline |
| One tag per animation, one-shots `repeat 1`, variants in no tag | a part keeps one form through its tag |

**`ground` slice:** its bottom edge is the ground line, on the row your engine puts the sprite's pivot. Actors need one; a prop without one
stands on the canvas's bottom row. On a prop, paint under it stops the bake; a character may swing or fall below it.

### Layer User Data

| Layer | Token |
|---|---|
| `wall` | `thick=<px>`; on a tile atlas `height=<px>` (the `top` stands there, the `wall` hangs one tile below) |
| `ribs` | `count=` `deep=` `width=` `droop=` `dip=` (Place and body marks, above) |
| `plan` | `tile=<px>` (column = corner bitmask, `top_down.TILE_CORNERS`; row = variant); `variety=<row,row>` (rows whose columns are variants) |

### By sheet kind

| Kind | Which sheets are (`2DTo3DMaps.json`) | Needs | Gets |
|---|---|---|---|
| Prop | all under `sheets` that are nothing else | marks where a lump is wrong | normal, depth, body, emission, lights |
| Actor | under `actors` | `ground`; shape marks only where it is no upright body; `Depth` for parts off the body plane; `Glow` | the same, with no face map |
| Effect | under `effects` | `Glow` | emission, a light a frame; no depth |
| Texture | under `textures` | a frame per shape, not touching | its paint as `<sheet>.png` (never edit it), normal, emission. With a prop's shape or place mark on it (a cloud of dust: a narrow `foot`), a solid too: a depth map, see-through as `smoke` is, so it can cast |
| Floor, decal | any, with a `plan` layer | `Height` where not flat | height, normal |
| Tile atlas | any, with a `plan` layer that says `tile=` | the rules of `top_down.TILE_CORNERS` | its paint as `<sheet>.png`, height, normal, tones |

Folders under `skip` are not baked.

### Light from `Glow`

- **Where:** the largest touching blob. Mark the source; leave halos and spill unmarked.
- **Depth:** the group's `north=`, else the part's own depth; an actor's `Depth` under the blob. A `light` part needs `north=`, and so does a prop's `Glow` layer that says `light`.
- **Colour:** a `light` part's whole paint averaged; else the blob's most common colour.
- **Steady:** a clip whose tag loops is one light, the mean of its frames, however its paint flickers. A clip that plays once (tag repeat 1) follows its paint: a blast, a seal that breaks. A character's sheet is one clip: one colour, and its size dims it. Want a flicker? Add it in the engine.
- **Strength:** the blob's area, so a shrinking flame dims by itself. No `Glow` in a frame = light off.

### Bake and check

| What | How |
|---|---|
| Bake what changed | `python 2DTo3DMaps bake`, or `python 2DTo3DMaps bake Art/Props/Camp` for one folder (`--force`: changed or not) |
| See what solved each pixel | `python 2DTo3DMaps marks Art/Props/oak.aseprite` (changes no map) |
| See it under a moving sun | `python 2DTo3DMaps preview Art/Props/oak.aseprite` (after a bake) |
| Check the maps only | `python 2DTo3DMaps check <folders>` |

**Read what the bake prints.** One line says what it made (`oak: frames 1-3 trunk + crown`): is it what you meant? Errors and warnings
name the part, frame and pixels, and repeat until fixed. "2DTo3DMaps fault, not your marks" is not yours: report it.

**The `marks` picture** (`.2DTo3DMaps/preview/marks_<name>.png`), top to bottom: the paint; what solved each pixel (`wall` red, `top` yellow, `round`
blue, `log` cyan, `facet` white, `branches` brown, smoke green, lump purple, lump hung on something pink, `foot` light green, `dome` orange); which
of it no mark said; what casts, seen from the side; the normals, on disk and new; both under three suns. Lint: **E** fix, **W** fix or know why, **I** info.

`bake --verbose` prints every step of each solve, as `marks` does for one sheet.

Keep `Faces~/` and `Maps~/`, stamps included, in version control with the sheet.

### A new sheet

1. Paint it, its form shaded from one light above the ground (top-left) inside each material's ramp: that shading becomes the normals'
   detail. Add a `ground` slice whose bottom edge is the ground line.
2. Run `python 2DTo3DMaps marks <sheet>` and look at the picture's second row. Paint with no mark is a lump. Where that is wrong, paint the mark on a hidden layer, on every
   frame, one colour per object.
3. Repeat until it shows no **E**, and every **W** is fixed or has a reason.
4. Bake, then look at it under the moving sun.

### When it looks wrong

| You see | Do |
|---|---|
| "stands on the ground N px behind it" | close any unmarked row between the two; a thing drawn on another: `stand`; a side arm: unmark it |
| Shadow starts off the base | line up the `ground` slice and the lowest pixel, and your engine's pivot with both |
| One egg-shaped shadow | split the part with `round`, or `wall` + `top` |
| Paper-thin shadow | `top` on the `wall`, or `thick=` |
| A step or base reads as floor | its `wall` is 1 row: make it as tall as the step |
| A flat top lit like a front | it is `facet` or unmarked: make it `top` |
| A bulge and bright band on a `round` | a branch is on its mark: unmark the branch |
| Pieces float | drawn lying on the floor: `plan` + `Height`; 3/4 stones: a `foot` each |
| Light pool in the wrong place or colour | trim `Glow` to the source; move tinted halos off a `light` part |
| Light floats or sinks | `north=` (props), `Depth` under the glow (actors) |
| Too bumpy | smooth the paint inside each ramp |
| Form changes for one frame | one tag per animation; the mark is on every frame |
| Sheet does not bake | the bake says why: `ground`, a token, a visible or unknown layer |

---

## Part 2: Aseprite for this pipeline

Default keys; check or rebind in **Edit → Keyboard Shortcuts** (bind the ones you use most here).

### Keys

| Key | Does | Key | Does |
|---|---|---|---|
| `B` | pencil | `Shift`+click | straight line from last point |
| `E` | eraser | `Alt` (hold) | eyedropper while painting |
| `G` | paint bucket (confined to selection) | `X` | swap fore/background colour |
| `M` | rectangle select | `W` | magic wand |
| `Q` | lasso | `V` | move |
| `L` | line | `U` | rectangle |
| `Space` drag / `H` | pan | `Z` / wheel | zoom |
| `Ctrl+A` / `Ctrl+D` | select all / deselect | `Ctrl+Shift+D` | reselect |
| `Ctrl+Shift+I` | invert selection | `Del` | clear selection on current cel |
| `Shift+N` | new layer | `Alt+N` | new frame |
| `←` `→` / `,` `.` | prev / next frame | `↑` `↓` | prev / next layer |
| `Enter` | play / stop | `Tab` | show / hide timeline |
| `Ctrl+S` | save | `Ctrl+Shift+E` | export |

### Recipes

**Mark a whole silhouette** (e.g. `Glow` on every painted pixel of a flame part):
1. On the paint layer: `W`, click the transparent area, `Ctrl+Shift+I` (now the silhouette is selected).
2. `↑`/`↓` to the mark layer (selection stays), `G` with Contiguous **off**, click inside. `Ctrl+D`.
3. Selections survive frame changes: `→`, repeat for the next frame.

**Mark part of a sprite:** magic wand with Contiguous on picks one colour region of the ramp;
`Shift`+click adds, `Alt`+click subtracts. Then fill on the mark layer as above.

**See marks while painting them:** make the mark layer visible at low layer opacity
(double-click layer → Opacity). **Hide it before you save**: a visible mark stops the bake.

**Same mark every frame** (a static prop): paint frame 1, select the mark layer's cels across the
frames in the timeline, right-click → **Link Cels**. Animated silhouettes need a mark per frame.

**Make a part (group):** Layer → New → **New Group**, drag the part's layers in. Double-click the group →
User Data (the note icon in Layer Properties) → type tokens (`light north=2`).

**Ground slice:** Slice tool, drag a box whose **bottom edge** is the ground row, double-click it → name
`ground`. One slice serves every frame unless the feet move (then key it per frame).

**Depth / Height palettes:** palette menu (☰ above the palette) → **Load Palette** →
`depth.gpl` or `height.gpl`, in the tool's `palettes/` folder. Hover a swatch: the status bar shows its name
(the north / height in px). Keep the sheet in **RGB** mode: loading a palette in RGB changes no pixels;
Indexed mode would remap them. Save your art palette first (☰ → Save Palette) to switch back.
Tip: drop both `.gpl` files into the Presets folder (palette Presets → Open Folder) for one-click swaps.

**Recolour inside a ramp without touching edges:** ink dropdown → **Lock Alpha**, then paint.
**Shade along a ramp:** ink → **Shading** (steps through the palette range you pick).

**Pixel-perfect lines:** tick **Pixel-perfect** in the pencil's options bar for 1 px curves.

**Onion skin** (timeline button): check a mark sits on the same pixels frame to frame.

### Don'ts

- **Sprite → Trim / Canvas Size**: changes the canvas, so the `ground` row and your engine's pivots move.
  Cels shrink to content on their own when you erase.
- **Re-time one part** of a multi-part prop: its parts share one timeline.
- **Edit `Faces~/` / `Maps~/` / exported `<sheet>.png`**: outputs, rewritten every bake.
- **Bulk edits by hand across many sheets**: `aseprite.write_layer` writes a mark layer from numpy, and refuses if the visible paint changes.
