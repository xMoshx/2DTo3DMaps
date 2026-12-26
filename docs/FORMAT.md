# The maps, channel by channel

What 2DTo3DMaps writes for `<sheet>.aseprite`, and how to read it. A sheet with groups gets one set per group, named `<sheet>.<group>`.

- [The picture and the world](#the-picture-and-the-world)
- [Which export for what](#which-export-for-what)
- [Exports](#exports): formats other tools know
- [Packed maps](#packed-maps): 2DTo3DMaps' own, in `Maps~/`
- [In a shader](#in-a-shader)

## The picture and the world

**Layout.** Every map is one row of canvases, a frame each, left to right, exactly as big as the sheet's canvas. Pixel (x, y) of a map
is pixel (x, y) of the paint.

**The one camera.** The art looks north from above. A step north (away from you) and a step up both move one pixel up the picture:

```
drawn = north + up          drawn: px over the ground line, at the pixel's middle = ground - 0.5 - row
```

`ground` is the row of the ground line, the bottom edge of the sheet's `ground` slice (the canvas's bottom without one). Knowing how
far north a pixel stands, you know its height too: `up = drawn - north`. That is why one depth number a pixel is enough.

**World axes** here are x east (right), y north (away), z up. 32 px are one unit.

## Which export for what

| You want | Ask for |
|---|---|
| a 2D engine's own lights to shade the sprite | `normal` (Unity, Godot, OpenGL) or `normal_y_down` (Unreal, DirectX), with `color` |
| things to cast shadows on the ground and on each other, in a 3D engine | `solid`: draw the sprite, and let the mesh cast its shadow without showing |
| the same in a shader of yours | the packed maps, below; or `depth`, which is easier to read and leaves out what the body map adds |
| fog, sorting, water lines, anything by distance | `depth` |
| bloom, or paint the light does not touch | `glow` |
| a lamp's light where the flame is | `Maps~/<sheet>_lights.json`, below |

## Exports

In `Exports/` beside the sheet, written for the names in `2DTo3DMaps.json`'s `export`. Take a name out and its files go at the next
bake; 2DTo3DMaps removes only files it wrote.
A map a sheet has not got is not written: a floor has no depth, a flame has no surface.

| `export` | File | What is in it |
|---|---|---|
| `color` | `_color.png` | the visible paint, RGBA |
| `normal` | `_normal.png` | `normal = rgb / 127.5 - 1`: x right, y up the picture, z at the viewer |
| `normal_y_down` | `_normal_y_down.png` | the same with y down |
| `depth` | `_depth_front.png`, `_depth_back.png` | 16-bit grey, **0 where nothing is drawn**: how far north the solid's front and back stand at that pixel. `north px = value / 65535 * span - zero` |
| | `_depth.json` | `span` (64) and `zero` (32.1255) in px, `frames`, `canvas`, `ground` |
| `glow` | `_glow.png` | white where the paint glows, black elsewhere; only when something does |
| `solid` | `.glb` | glTF 2.0: a closed mesh a frame, facing out, wearing the paint |

**The solid.** y is up, the viewer is at +z, 1 unit is 32 px, and the origin is the middle of the first frame's ground line. Each frame
is a node of its own (`oak 1`, `oak 2`), standing side by side as in the strip. It holds what the drawing shows and what the marks
say of the rest, so its back wears the paint of its front. A 3D camera 45 degrees up sees it as drawn, but 0.707 as tall: stretch
the picture by 1.414, or draw the sprite itself and use the mesh for its shadow alone.

## Packed maps

In `Maps~/` beside the sheet, always written. `32.125` below is `128 * 64 / 255`: byte 128 is the ground line.

| File | R | G | B | A |
|---|---|---|---|---|
| `_normal.png` | x right | y up | z at the viewer | 255 |
| `_depth.png` | front: `north px = R * 64 / 255 - 32.125` | 255 on `hollow` paint, else 0 | back, as R | what it is, the nearest of 255 solid, 64 smoke, 0 flat on the ground |
| `_body.png` | see below | | | |
| `_emission.png` | glows | glints (`Gloss`) | | |
| `_height.png` | a top-down sheet's height: `R - 128` px | a tile atlas's `Spread` grey: 0 grows first, 254 last, 255 never; 0 all over with no such layer | 255 on its `wall` and `top` marks | 255 |
| `_tones.png` | a tile atlas's water colours: a row per atlas row, a column per name in `top_down.TONE_SLOTS` | | | |

A top-down sheet (a `plan` layer) has `_height` and no `_depth`, and its normals are the world's own: x east, y north, z up. `_emission` is
written only when something glows or glints.

**Padding.** Depth and body texels are copied 4 px past the paint, for readers that sample beside an edge. They are no surface: the
paint's alpha says where the sprite is.

**`_body.png`: what the depth map cannot say.** A depth map holds one front and one back a pixel, so it knows nothing of what lies behind
the crown you see. Where a solid stands on an upright axis (a tree, a crate, a barrel, a cut rock, a character), this map holds the whole
of it, a level slice a row. Use it for casting shadows, on others and on itself; use `_depth` for where the drawn pixel is.

| G | The texel is | R | B |
|---|---|---|---|
| 64 | a slice, its height the pixel's `drawn - axis` | the slice's axis: `north px`, as in `_depth` | how far it runs north and south of that axis: `B * 64 / 255` px; 0 is an empty row, which casts nothing |
| 80 | the same, but its top is out of sight: its upper edge stands higher than drawn, by as much as it runs south of its axis | as above | as above |
| 240 | paint that a mesh of its own casts for (`_shape.json`); it casts nothing | the axis | how many px a ray from here runs before it is out of that mesh |
| other | no slice: the depth texel, as in `_depth` | front | back |

**`_shape.json`** (a palm's crown): `{"canvas": [w, h], "frames": [{"points": [x, north, up, ...], "triangles": [a, b, c, ...]}]}`, a closed mesh a
frame, in px, x from the canvas's left edge.

**`_lights.json`** (when a `Glow` layer marks something): where the frame's lamp is.
`{"canvas": [w, h], "ground": row, "frames": [{"x", "y", "north", "area", "color", "axes"}]}`: x and y the middle of the biggest glowing patch
in the picture (px from the top left), `north` how far behind the ground line it stands, `area` its px (its strength), `color` 0 to 255,
`axes` the ellipsoid it fills: three half axes, longest first, each `east, north, up` px.

**`<sheet>.png`, beside the sheet**: a tile atlas's or a texture's colour, on its exact canvas.

**`<sheet>.stamp`**: what the maps were made from. 2DTo3DMaps reads it to know what changed; `ground` (the row the sheet stands on; none for what a character holds) and `tile` in it are for you.

`Faces~/` holds the solver's own result, which the maps are made from. Nothing else needs it.

## In Python

After a bake, with the tool's `src/` folder on Python's path and the project's `2DTo3DMaps.json` found as always:

```python
import aseprite, shader, sheet_reader

path = "C:/game/Art/Props/campfire.aseprite"
for part in sheet_reader.baked_parts(path):                              # [None] for a sheet with no groups
    for frame in shader.sprites(sheet_reader.read(path, part), aseprite.ground(path)):
        frame.albedo, frame.n_art, frame.front, frame.back       # (H, W, ...) arrays; front and back in units north of the ground line
```

## In a shader

`src/shader.py` lights a sprite with nothing but these maps. Each step is a short function; port the ones you need:

| Step | Function |
|---|---|
| a normal texel to a world normal (turned 45 degrees: the art's normals are the picture's) | `unpack_normal`, `world_normal` |
| a pixel to where it stands | `caster_point` |
| does the sprite shade this pixel itself: a ray to the sun through its own maps | `self_march` (`body_march` on a slice, `slab_march` elsewhere) |
| the shadow on everything else: the maps as a grid mesh, moved along the light onto the ground, the highest point kept | `relief_cells`, `cast_map` |
| that map read with a soft edge | `visibility` |
| the dark where it touches the ground | `ContactMap`, `ao` |
| all of it added up | `shade` |

The three lines most readers get wrong:

- Light a pixel at its own point, `(x, north, drawn - north)`, not at the sprite's foot.
- Start a ray a little off the surface (`Look.standoff`, 1.5 px), or a sprite shades itself with stripes.
- Read these maps as plain numbers: no sRGB, no filtering, no mipmaps, no compression.
