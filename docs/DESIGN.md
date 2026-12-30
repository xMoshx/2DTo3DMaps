# How 2DTo3DMaps works

For whoever changes it. How to use it: [README.md](../README.md); how to mark a sprite: [MARKS.md](MARKS.md); what the maps hold:
[FORMAT.md](FORMAT.md). The code wins over all four.

The code is in `src/`, every module named here is a file there, and `__main__.py` holds the commands.

**It knows no engine.** What is an engine's or a game's own goes in that game's `2DTo3DMaps.json` or its own scripts, never here.

Stale sheets bake in parallel, one per core (`bake.bake_one`, each start to end: solve, maps, exports, check, stamp), and a run reads
each sheet once per recording (`aseprite.read_aseprite` and `ground` cache on the file's time and size; `stamp.Recorder` clears the
cache so a recording sees what it reads). 300 sheets forced: 50 s on 8 threads; nothing stale: 4 s.

2DTo3DMaps reads `.aseprite` files itself (`ase_format.py`). The Aseprite program is needed only to write a mark layer (`aseprite.write_layer`) and for a
sheet that uses what `ase_format.py` does not draw (`ase_format.Unsupported`: other blend modes, tilemaps, reference layers): such a sheet is
read through Aseprite's command line (`ASEPRITE` overrides the install paths in `aseprite.py`).

## What goes in

- **The sheet**, `<name>.aseprite` (or a `.png` that is its own one canvas). Every frame is a canvas; the art is
  albedo, shaded only by its material's ramp.
- **`ground` slice.** Its bottom edge is the ground line, where the feet or the prop's front base stand.
  Required on an actor; a prop without one stands on the canvas's bottom row. A prop is cut to its slice before the
  solve (`sheet_reader.read`: paint under it fails the sheet) and its maps padded back to the canvas (`bake.uncrop`).
- **Parts.** A prop's top-level groups are its parts (body, fire, smoke...), each solved and mapped on its own.
  A group's User Data takes three tokens and no others (`user_data.GROUP`): `light` (the part is light, not surface:
  emission only), `smoke` (a column you see through: shaded, no self shadow, casts as a solid) and `north=<px>`. A
  `light` or `smoke` group takes no hidden layer but `Glow`.
  `north=<px>` (a part with no foot, smoke rising from a fire: its solve moves north as one piece, thickness kept,
  until its lowest row's frontmost pixel stands at that north, so its shadow starts where it rises from, and its main
  light stands there; rows above may widen south of it; 0 is the ground line).
  An actor's group takes none (it fails the sheet): its `Depth` paint says what stands off the body plane. An actor's `Glow`
  layer takes one, `light`: what it marks is a flame, not a surface (without it a glowing crystal stays solid). A prop's takes the
  same with `north=<px>`, both or neither: the flame is left out of the solve (`Unit.surface`), so no solid says where its light stands.
  Each key once: a key given twice fails the sheet.
- **Nothing unread** (`sheet_reader.read`): a hidden layer that the sheet's kind does not
  take (`sheet_reader.TAKES`: prop, floor, tile atlas, actor, effect), a token nobody reads (on a group, or on a hidden layer
  outside `sheet_reader.LAYER_TOKENS`), a group inside a group or layers beside groups each fail the sheet, which keeps its old
  maps; the message names a near mark ("did you mean"). A hidden layer whose name starts with `_` is the artist's note,
  never read. A shape mark counts only where there is paint; a mark colour with no paint under it at all is a warning.
- **Hidden data layers**, never drawn: `Depth` (how far off the body plane an actor's pixel stands, painted in `depth.gpl`
  swatches whose names are north in px), `Height` (a top-down sheet's height, painted in
  `height.gpl` swatches whose names are height in px, signed; only on a sheet with a `plan` layer;
  height, not depth: depth is how far north a pixel stands), `Glow` (what glows), `Gloss` (what catches a glint), `foliage` (a bush's
  leaves: read, does nothing yet; on an ungrouped sheet at its top level), `foot` (where an
  unmarked part meets the ground, drawn in plan, its hidden back half too, one colour per object (one standing on
  several points takes the whole oval through them); a part behind another may hide its foot behind the front one's paint: its pose; props
  only, not with `north=`), `bulk` (one colour per object, with a `foot`: the main mass that
  stands on it, horns and lumps left out), `dome` (one colour per object: the ground outline of a dome drawn from straight above), `hollow` (a cage seen through: cast with
  no sides between its front and back), `ribs` (on `fronds`: a line a frond, from the crown's middle to its tip, one colour each: every frond is lit on its own ridge, and the crown casts as a mesh fitted to them, `shadow_mesh.py`; its User Data may set `count=`, `deep=`, `width=`, `droop=`, `dip=`), and the face marks `wall`, `top`, `round`, `log`, `trunk`, `branches`, `crown`, `tiers`, `fronds`, `facet`, `stand` (their vocabulary is `face_maps.py`'s docstring). The `wall`
  layer's User Data `thick=<px>` is the least depth of every wall on it that stands on nothing, so side light casts a band,
  not a line (ground flora). A wall that stands on another thing gets its back from that thing's middle (`blocks.py`).
- **`plan` layer User Data** (a top-down sheet): `tile=<px>` makes it a tile atlas, one frame of px tiles that a
  mesh picks by exact UVs. Its layout is `top_down.TILE_CORNERS` (column = corner bitmask, row = variant); tiles sharing a corner
  pair must share their 1 px edge there. Each tile is mapped ringed by its world neighbour's 1 px edge (`top_down.apron`),
  its heights sloped there, so a wall-top rim reads its real neighbour; its colour is exported.
  `variety=<row,row,..>` names rows whose column is a variant, not a mask (any lies beside any): their tiles are ringed
  by their own edge instead.
- **Water palette on a tile atlas**: no water marks (where water is, is the engine's); a hidden `tones`
  layer holds one opaque swatch per `top_down.TONE_SLOTS` name, left to right on the first pixel row of a water row's
  column-0 tile. A row with any swatch needs all of them; a swatch anywhere else fails the sheet.
- **Growth on a tile atlas**: a hidden `Spread` layer, one grey a pixel (a colour fails the sheet), carried to the height map's green
  as it is (`top_down.spread_of`). When a grey shows is the engine's, as where water is.
- **Wall marks on a tile atlas** (the terrain): `top` stands at the `wall` layer's User Data `height=<px>`; `wall` is a
  south face hanging one tile below its top, its height from `height - 1` on the tile's top row down to 0, its normal the
  plane `(0, -1, 0)`, and its tile gets no ring (a row holding faces rings its other tiles
  with their own edge: faces keep no corner rule). What a face tile draws with no mark (grass, a drift) leans on the wall's foot: the
  face's height, facing the viewer (`top_down.LEANS`). The ground beside a wall is level up to its foot; only the wall's own edge rounds
  (`top_down.height_normals`). A `top` drawn over the face under it, or raised right above it, stands on that face's line in the height map
  (`top_down.on_the_face`): a height field holds no overhang, so it stood as a pillar that shaded the face. A painted `Height` pixel wins over both marks. The height map's B is
  255 on both marks.
  A sheet with a `plan` layer is a floor or terrain whatever its folder is.

## How it works

1. **Read** (`aseprite.py`): frames, layers, slices, tags and User Data, read from the file by `ase_format.py` as Aseprite would draw them. Each tag is a clip (`aseprite.clips`: a frame in two tags is the first's, a
   frame in none a clip of its own), and a clip loops unless the tag plays once (`repeat 1`) or ping-pongs.
   **One description per unit** (`sheet_reader.py`): `sheet_reader.read(path, part)` is the one reader of a unit's art data, the
   paint, shape marks, every hidden data layer, clips and User Data tokens, each token parsed once into a typed
   field (`smoke`, `north`, `light`, `thick`, `tile`, `variety`). The solve
   (`face_maps.run`), the bake (`bake.bake_unit`), `check_maps` and `shader.sprites` all take that `Unit`, and every
   art-data check (a visible data layer, an unknown layer or token, `foot` with `north=`...) fires in `read`
   for all of them.
2. **Solve the form** (`face_maps.py`, the `marks` command; its stages in `solve.py`, `supports.py`,
   `blocks.py`, `facets.py`, `shapes.py`, `shadow_mesh.py` (what casts in the paint's place), `detail.py`, `top_down.py`, `actors.py`, `masks.py`, `user_data.py`, listed in its docstring; `raycaster.py`,
   `shading_score.py`): each part's outline and marks become a
   solid (walls, tops, bodies, branches, lumps...), its paint's shading tilts the normals for detail. The paint never
   makes faces: only a `wall` or `top` mark does, and nothing measures an unmarked part to pick its form. A marked
   thing is one closed solid, even front to back about one upright axis, and **what stands on a thing stands on its middle**
   (`blocks.py`), so a stack looks the same from the back as from the front. An
   unmarked part hangs on the solved part it rests or leans on; else it is a lump. A `smoke` part is one round column,
   every puff on one axis (`solve.smoke()`, `upright()`). A pole is marked `round`, a log or a root `log`, bare branches `branches` (a stem
   solid as a trunk's, every other strand round on the same axis, `Limbs`; only what is drawn, none made up at the front or the back). A lump is a grounded mound (half an ellipsoid on its footprint): its
   depth comes from the outline alone, the paint's darkness is shade and never sinks it, and since a cast shadow
   multiplies a height error by 1/tan(elevation), depth errs low. An outline holds no pose (a ball, a dome and a
   disc lying down draw one oval; a low bush and a stone too), so a part may declare its footprint: the hidden `foot`
   layer, drawn on the ground where drawn = north. A part over a foot is no plain lump: it stands as one ellipsoid
   cut by the ground (`footed()`): as wide as the part, a dome; narrower, a ball's contact; filling the outline, flat.
   Its width and top come from the outline, or from the `bulk` layer where the outline holds more than the body (a
   skull's horns): what sticks out of the `bulk` hangs on its middle as lumps, as an arm hangs on any solved thing.
   **A recipe builds a solid and never writes a map** (`shapes.Solid`): `sight()` looks
   along a pixel's sightline through it, `see()` gives that pixel's front, back and normal, the normal the slope of the solid's own skin (`lit()`; never
   of the finished depth map, which breaks off at every outline and draws a dark rim). Every lump is one kind of it, `Lump`.
   A `crown` (`Crown`) and `tiers` (`Leaves`) are the same solid: rows as wide as drawn, each shaped from above by the leaves' lowest edge, the near side of their widest ring; what the outline cannot tell is whether a bump on it is a clump or a ring that
   runs round, so the mark does, and it only changes the light: `tiers` are lit as the lathe's rows (`Stack`), a `crown` off the film of its outline, as a bush.
   What still writes its maps with a formula: `fronds` with `ribs` (the palm: its crown is a solid of its own, the mesh that casts) and `smoke`. `python src/check_solids.py Art/Props` counts them.
   `hollow` paint is a shell: the same skin, front and back, with air between.
   **The maps are held to the solids** (`check_solids.py`): the solve casts both on the ground at four suns and warns where the two shadows
   part, since the body map holds one slice a column and height, and a pixel may have taken another solid's.
   Paint under the `hollow` layer stands on that ellipsoid's own surface instead of the paint's film: thin twigs with gaps
   give the film a depth of their own each.
   A `dome` is drawn from straight above (`from_above()`): from there the
   outline is the ground it stands on, so the oval is its rim at height 0 and its middle the top, `raycaster.K` as tall as half
   its width (the drawing holds no height). Depth, shadow and normals are all that dome's. A pixel z high still stands at
   drawn - z: the engine has the one projection, plan sheets included, so `plan` would give the same shape but for the whole
   sheet and without the paint's detail.
   A part with a `facet` is a cut rock (`facets.py`): each `facet` one flat side, the sides meeting at the painted edges and closing
   the back as they do the front, a `top` its lid, paint left unmarked round. The sides' planes are one least squares fit; how far the rock runs either side of
   its upright axis is the least of them, and never more than its width there allows in its `foot`'s proportion. It casts from the body map as a box does.
   A part with only a `top` resting on it and every `round` stand as one body
   instead (`shapes.body()`): one upright axis, at every height an oval as wide as the paint drawn there,
   as deep as the `foot` says (else `raycaster.K`); a `top` at the summit is its lid. A `facet` with `wall` paint right under it is that wall's top edge bevelled instead: lowest row at the wall's front, highest at its back, one plane (`solve.solve()`). Front, back,
   normals and cast are all read off that one solid. It is for marked solids only: tried on every lump, one oval
   per row flattened a cactus's pads, banded the bushes and darkened a rock's unmarked moss. Every solved pixel also records who decided its kind (`solve.SOURCES`): the artist's `mark` (a foot included), a `declared`
   data layer or token (none yet), or `guessed`: no mark said it (a lump, or one hanging on what it touches; a
   speck copies its neighbour's). The preview's `source` row
   paints it (mark white, declared green, guessed red), and `face_maps.py` prints each
   unit's guessed share: where a mark or a layer would pay. A sheet's frames are solved clip by clip (`solve_clip`, the one frame loop): every part keeps
   one decision through its clip (speck or part; then hang or stand: attached, lump or column), the most common
   among its frames, the part followed from frame to frame by mutual best overlap; a frame that chose otherwise is
   solved again held to it, so an animated part does not change form, and shadow, between frames. `solve()`
   keeps every pixel at or above the ground for every stage inside it, and `stand_at()`, the one step that moves
   a solve after it (a `north=` part), holds it again the same way; what either took off comes back as `cut`, and
   `check_marks.py` reports it as "under the ground", so a stage that broke the rule is seen though the map ships
   clamped. `check_marks.py` also lints the marks, `review.py` writes review sheets.
3. **Bake** (`bake.py`): normals are the face map where solved, else a relief from the silhouette and paint;
   depth is the prop's solid, or a character's, solved here with no `Faces~` map (`actors.py`): its unmarked paint is one upright body (`Figure`: each stretch of a row a
   level round about its painted Depth, no deeper than the body curve), what is marked is what a prop's mark is, and its light is the slope of that solid, leaned
   `actors.LEAN` toward the viewer (a face stands upright, so a sun overhead would miss it; no shadow moves); emission from the
   hidden Glow/Gloss layers (nothing glows or glints without one).
4. **Freshness** (`stamp.py`): while a sheet is solved and baked, a `Recorder` notes the 2DTo3DMaps functions that
   ran, the module constants they name, the palettes they read; the stamp keeps those names and a
   digest of the sheet, what the settings make of it, its Faces~ maps, the tools' versions and each one's value today. A sheet is rebuilt when
   that digest changes, so an edit to code a sheet never ran leaves it alone. Each Faces~ map carries a `solved`
   record (PNG text): its sheet's face digest, sealed when every part is solved. A write that fails (a file another
   process holds) fails that sheet, not the run: it stays unsealed and the next bake re-solves
   it. A face map copied in, solved for
   older paint or left half-solved carries another record and is re-solved. A dependency the recorder cannot see
   would ship stale maps silently: `--audit N` rebakes N fresh sheets and reports any that change.
5. **Check** (`check_maps.py`): every written map against the paint, every pixel: layout (one canvas per frame),
   outline (the face map has a pixel exactly where the paint has one), reach (depth only within `SPREAD` of the
   paint), kind (the depth marker the part's data says), light (`Unit.lit()`: what a `Glow` layer
   that says `light` marks, and an actor's semi-transparent paint; it glows in the emission, has no surface and
   casts nothing), body (the solid its back strip holds, on every part of the sheet), and an exported `<name>.png` against
   the paint. The bake fails a sheet that breaks one; `python 2DTo3DMaps check [folders]` reports without baking.

Each module's `demo()` holds its own self-checks; a bake runs them first (`bake.DEMOS`), once for each version of the code
(`bake.self_check`). `python 2DTo3DMaps test` runs them all, always.

## Changing the solver

`python 2DTo3DMaps marks --all --diff <old>.npz` is the regression net for changes to the
solver, `--all --review` writes the review pack (`.2DTo3DMaps/preview/review/REVIEW.md`). The diff also prints each sheet's
score old -> new (how much of the paint's shading the solved form explains, under the sheet's fitted light) and
warns on a drop over `DROP`. Take a fresh `--snapshot` as the baseline before a solver change.

A change that should alter no map: bake everything by force before and after, and compare the pictures' pixels, not the files' bytes
(a face map carries its sheet's digest in its text). Then `python 2DTo3DMaps bake --audit 20`.

What a bake left in `Exports/` is named in the sheet's stamp (`exports`), so the next one removes its own files there and no others.

The light and the exports (`shader.py`, `export.py`, `preview.py`) read only the finished maps, never the solver, so they say what an engine
would see. `shader.use()` swaps in an engine's own numbers, and `preview.picture()` takes its suns, floor and display: a game's own preview is a short
script on its side.
