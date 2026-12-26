# 2DTo3DMaps

[![checks](https://github.com/xMoshx/2DTo3DMaps/actions/workflows/checks.yml/badge.svg)](https://github.com/xMoshx/2DTo3DMaps/actions/workflows/checks.yml)

**Flat pixel art in, 3D light out.** 2DTo3DMaps reads your Aseprite sprites, works out the solid each one draws, and writes the maps that let
an engine light it: normals, depth, what glows, and a closed 3D mesh that casts its shadow.

![Seven sprites under a moving sun: a tree, a bench, a rock, a mage, a campfire, a torch and a palm, each lit and casting its own shadow](docs/images/samples.webp)

No 3D modelling and no engine needed: it is a command line tool in Python. You help it with **marks**, a few flat colours on hidden layers that say
"this is a wall, this is its top, this is a trunk". Unmarked paint becomes a soft lump, which is already right for a bush.

| Your sprite | Your marks | Normals | Depth | In the light |
|:---:|:---:|:---:|:---:|:---:|
| ![A rock](docs/images/rock_sprite.png) | ![Its three sides and top, a colour each](docs/images/rock_marks.png) | ![Its normal map](docs/images/rock_normal.png) | ![Its depth, near is light](docs/images/rock_depth.png) | ![The rock with a shadow](docs/images/rock_lit.png) |
| ![A palm](docs/images/palm_sprite.png) | ![Its trunk, crown and fronds](docs/images/palm_marks.png) | ![Its normal map](docs/images/palm_normal.png) | ![Its depth, near is light](docs/images/palm_depth.png) | ![The palm with a shadow](docs/images/palm_lit.png) |

- [Try the samples](#try-the-samples)
- [Use it on your own art](#use-it-on-your-own-art)
- [What you get](#what-you-get)
- [Commands](#commands)
- [Limits](#limits)
- [What is where](#what-is-where)
- [Contributing](#contributing)
- [Credits](#credits)
- [Licence](#licence)

## Try the samples

You need [Python](https://www.python.org/downloads/) 3.12 or later, on Windows or Linux (each is checked with 3.12 and 3.14). In a terminal:

```
git clone https://github.com/xMoshx/2DTo3DMaps.git
cd 2DTo3DMaps
python -m pip install -r requirements.txt
cd samples
python .. bake
python .. preview Props/oak.aseprite
```

No git? Download the ZIP (**Code**, then **Download ZIP**), unpack it, and start from the third line in its folder. The first bake
checks the tool itself too, so give it half a minute.

The last line writes `samples/.2DTo3DMaps/preview/sun_oak.gif`: the oak under a day's sun. Open a sample in Aseprite to see its marks: the hidden layers.

| Sample | Shows | Marks |
|---|---|---|
| `Props/bench` | a box, its sides and lid | `wall`, `top` |
| `Props/rock` | a stone with flat cut sides | `foot`, `facet`, `top` |
| `Props/oak` | a tree with a leafy crown | `trunk`, `crown` |
| `Props/palm` | fronds, with a shadow mesh of their own | `trunk`, `fronds`, `ribs` |
| `Props/campfire` | fire, smoke and the light they give | a group each, `Glow` |
| `Props/torch` | a round pole with a lamp | `round`, `Glow` |
| `Characters/Mage/mage_front_idle` | a character, which needs no marks for its shape | `Glow` |

## Use it on your own art

1. Put this folder in your project's folder, beside your art, as `2DTo3DMaps` (a ZIP unpacks as `2DTo3DMaps-main`: rename it), and install its libraries:

   ```
   python -m pip install -r 2DTo3DMaps/requirements.txt
   ```

2. In the project's folder write `2DTo3DMaps.json`. This one says "every sheet under `Art` is a prop", and asks for
   everything 2DTo3DMaps can export:

   ```json
   { "sheets": ["Art"], "export": ["color", "normal", "depth", "glow", "solid"] }
   ```

3. Bake, from that folder:

   ```
   python 2DTo3DMaps bake
   ```

   Each sheet gets its exports in `Exports/` beside it, and 2DTo3DMaps' own maps in `Maps~/` and `Faces~/`. The bake prints what it made of
   each frame (`oak: frames 1-3 trunk + crown`) and what it could not read. Run it again whenever you like: only sheets that
   changed are baked.

4. See it lit, a day's sun going round it:

   ```
   python 2DTo3DMaps preview Art/oak.aseprite
   ```

   It writes `.2DTo3DMaps/preview/sun_oak.gif`.

5. A character is no prop: it is as round as a body, and stands where its feet are. Name its folder under `actors`, with the sheets
   that show it standing still, and give each of its sheets a slice called `ground` whose bottom edge is where the feet stand:

   ```json
   { "sheets": ["Art/Props"], "actors": { "Art/Hero": "*_idle.aseprite" }, "export": ["color", "normal", "depth", "glow", "solid"] }
   ```

6. Not the shape you meant? Mark it: **[docs/MARKS.md](docs/MARKS.md)** has a recipe for most things (a crate, a tree, a barrel, a campfire).

## What you get

| `export` | File in `Exports/` | For |
|---|---|---|
| `color` | `<name>_color.png` | the sprite itself, its frames in the same places as in the maps |
| `normal` | `<name>_normal.png` | 2D lights that take a normal map (Unity, Godot, OpenGL) |
| `normal_y_down` | `<name>_normal_y_down.png` | the same for Unreal and DirectX |
| `depth` | `<name>_depth_front.png`, `_depth_back.png`, `_depth.json` | a shader of yours: where each pixel stands, front and back, 16-bit |
| `glow` | `<name>_glow.png` | bloom, or paint that ignores the light |
| `solid` | `<name>.glb` | real shadows in a 3D engine: put the mesh under the sprite and let only its shadow show |

`Maps~/` holds the same in 2DTo3DMaps' own packed maps, which say more (which paint is smoke, where a lamp stands, how far a solid runs
behind its drawing). **[docs/FORMAT.md](docs/FORMAT.md)** has every channel, and how to read it in a shader; `src/shader.py` is that shader, written
out in plain Python.

## Commands

Every path is from the folder of `2DTo3DMaps.json`, or absolute. `python 2DTo3DMaps <command> --help` lists a command's options.

```
python 2DTo3DMaps bake                          # every sheet that changed
python 2DTo3DMaps bake Art/Props                # only these folders, or sheets
python 2DTo3DMaps bake --force                  # changed or not
python 2DTo3DMaps preview Art/oak.aseprite      # a gif: the sheet under a moving sun; name several to stand them side by side
python 2DTo3DMaps marks Art/oak.aseprite        # a picture of what solved each pixel, and what is wrong with the marks
python 2DTo3DMaps check                         # the written maps against the paint
```

`src/config.py` lists every setting: characters, effects, textures, folders to skip. 2DTo3DMaps uses the first `2DTo3DMaps.json` in the working
folder or above it, else in or above its own folder, or the one the `TO3DMAPS_CONFIG` variable names. A wrong key or folder stops
the bake and is named.

What 2DTo3DMaps keeps for itself (previews, its last self-check) is in `.2DTo3DMaps/` beside the settings, and git ignores it. Keep
`Maps~/` and `Faces~/` in version control with the sheets: they are how it knows what changed. People who share a project should have the
same versions of Python and the three libraries (`requirements.txt` names the ones used here): with others, every sheet bakes again.

## Limits

- **Aseprite files.** The marks are hidden layers, so you need Aseprite to paint them, though not to bake. A `.png` can be baked too, but
  it has no marks: it gets simple normals from its outline and shading, and no depth.
- **One camera.** Art drawn from the front and above, where a step back and a step up both move one pixel up the picture. Depth is kept
  up to 32 px in front of the ground line and 32 px behind it.
- **32 pixels a unit** in the exports' 3D sizes.
- **Smoke casts a full shadow.** A shadow is as dark as any other, however thin the smoke is painted.
- **The preview's only lights are the sun and the sky.** A flame glows in it but lights nothing round it.
- **Characters** are read as upright people unless marked. Other bodies (a slime, a horse) take a prop's marks; that is new and little tried.

## What is where

| Folder | Holds |
|---|---|
| [`docs/`](docs) | [MARKS.md](docs/MARKS.md), how to mark a sprite · [FORMAT.md](docs/FORMAT.md), what every map holds · [DESIGN.md](docs/DESIGN.md), how it works inside |
| [`palettes/`](palettes) | two Aseprite palettes whose colours stand for numbers: `depth.gpl` (how far in front or behind) and `height.gpl` (how high). The `Depth`, `stand` and `Height` layers are painted in them |
| [`samples/`](samples) | seven marked sprites to try it on ([their terms](samples/LICENSE.md)) |
| [`src/`](src) | the code |

## Contributing

Problems, ideas and pull requests are welcome: [CONTRIBUTING.md](CONTRIBUTING.md) says what helps, how to set up and what to run before you send a change.

## Credits

Made by [xMoshx](https://github.com/xMoshx), who set what it should do, made the decisions and judged the results by eye in a game, together with
[Claude](https://claude.com), Anthropic's AI model, which wrote code, guides and sample art with them.

## Licence

- **The tool** is free software under the [GNU General Public License, version 3](LICENSE). Use it for anything, paid games included. If
  you pass on a changed version, pass on its source under the same licence.
- **What you bake is yours.** The licence covers the tool, not your sprites or the maps and exports it makes of them.
- **The sample art** has [its own terms](samples/LICENSE.md): use it to try, test and show the tool, not in your own work.

2DTo3DMaps is not made by Aseprite or connected with it.
