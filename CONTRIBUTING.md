# Contributing

Thank you for helping. This page says how to report a problem, how to set up, and what a change needs before it goes in.

For anything bigger than a small fix, please open an issue first, so we agree on it before you write code. By sending a change you agree that it
is released under the tool's licence, the [GNU GPL, version 3](LICENSE). Send only sprites you made yourself or may share.

## Report a problem

Open an issue with the bug form. What helps most:

- **The sprite**, as an `.aseprite` with its hidden layers, or a small one that shows the same thing.
- **What the tool made of it:** the lines `python 2DTo3DMaps bake` prints, and the picture `python 2DTo3DMaps marks <sheet>` writes.
- **What you expected.** A quick drawing of the shape you meant says more than words.

If a shape looks wrong, read [When it looks wrong](docs/MARKS.md#when-it-looks-wrong) in the marking guide first: most of the time a mark fixes it.

## Set up

```
git clone https://github.com/xMoshx/2DTo3DMaps.git
cd 2DTo3DMaps
python -m pip install -r requirements.txt
python . test
```

`test` runs every module's self-check and takes about ten seconds. The Aseprite program is not needed.

## Find your way

[docs/DESIGN.md](docs/DESIGN.md) explains how it works, stage by stage. In short, a sheet goes through these files in `src/`:

| Stage | Files |
|---|---|
| read the settings, the sheet and its marks | `config.py`, `ase_format.py`, `aseprite.py`, `sheet_reader.py`, `user_data.py`, `masks.py` |
| work out the solid | `face_maps.py`, `solve.py`, `shapes.py`, `blocks.py`, `facets.py`, `supports.py`, `actors.py`, `top_down.py` |
| write the maps | `bake.py`, `detail.py`, `glow_light.py`, `shadow_mesh.py`, `stamp.py` |
| check them | `check_marks.py`, `check_maps.py`, `check_solids.py`, `shading_score.py`, `review.py` |
| use them | `export.py`, `shader.py`, `preview.py` |
| test with | `raycaster.py`: draws solids whose true shape is known, and holds the camera's numbers |

## Change something

- **Keep it engine-free.** What belongs to one engine or one game goes in that project's `2DTo3DMaps.json` or its own scripts.
- **Fix the rule, not the sprite.** No special case for one sheet's name, and no offset tuned until one picture looks right.
- **Never guess silently.** What the drawing cannot say, a mark says. An unread mark stops the bake with a message that names it.
- **Leave a check.** Each module's `demo()` holds its self-checks: add the smallest one that fails without your change.
- **Comments say why**, not what. No new library without talking about it first.

## Before you open a pull request

1. `python . test` passes.
2. The samples bake and check, from `samples/`:

   ```
   python .. bake --force
   python .. check
   ```

3. **A change that should move no map moves none.** Bake by force before and after, and compare the pictures' pixels, not the files' bytes.
4. **A change of look shows it.** Put a `python .. preview` picture from before and one from after in the pull request.
5. The guides still tell the truth: `docs/MARKS.md` for a mark, `docs/FORMAT.md` for a map, `docs/DESIGN.md` for how it works.

Keep one change to a pull request. The same checks run on Windows and Linux when you open it.
