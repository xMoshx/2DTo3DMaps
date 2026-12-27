"""A project's settings: its 2DTo3DMaps.json, which says where its sheets are and what each one is. Everything 2DTo3DMaps knows of
the project it bakes for is there; the rest of 2DTo3DMaps takes it as given. The smallest one, every sheet a prop:

    { "sheets": ["Art"] }

Each key names folders, from the file's own, with forward slashes; a * is any one name. Only `sheets` is usual:
    sheets     props, each a solid of its own; a sheet with a `plan` layer is a floor
    actors     {folder: the sheets that show its character standing, a glob from that folder ("idle/*.aseprite")}: characters,
               and what they hold. Those sheets say how tall it stands (bake.figure_height) and, by its feet, how far behind its ground line
               (bake.body_plane), one number each for everything in the folder. null for a character with no depth: it lies flat and casts nothing
    effects    light and flat marks: no body, so no depth
    textures   effects a material draws by exact UVs, flat unless they wear a prop's marks (MARKS.md): also exported as <sheet>.png, every frame side by side (bake.texture)
    skip       folders under those whose pictures are not sheets
    export     no folders but names (EXPORTS): what else to write of every sheet, in formats other tools know, into Exports/ beside it (export.py)
A folder inside another's is what its own key says: textures, effects, actors, sheets, in that order. An unknown key or a folder
that is not there stops the bake.
"""
import fnmatch
import glob
import json
import os
import pathlib
import posixpath

NAME = "2DTo3DMaps.json"
PALETTES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "palettes")    # the swatches the number layers are painted in
KEYS = {"sheets": list, "actors": dict, "effects": list, "textures": list, "skip": list, "export": list}
EXPORTS = "color", "normal", "normal_y_down", "depth", "glow", "solid"
EXPORTED = "Exports"    # their folder
KINDS = {"textures": "texture", "effects": "effect", "actors": "actor", "sheets": "prop"}    # what a folder's key makes its sheets, the first that has it


def find():
    """The settings file: the TO3DMAPS_CONFIG variable's, else the first 2DTo3DMaps.json in or above the working folder, else in or
    above this one (2DTo3DMaps kept inside the project it bakes for works from any folder)."""
    if os.environ.get("TO3DMAPS_CONFIG"):
        return os.path.abspath(os.environ["TO3DMAPS_CONFIG"])
    here = pathlib.Path(os.path.abspath(__file__)).parent
    for start in (pathlib.Path.cwd(), here):
        for folder in (start, *start.parents):
            if (folder / NAME).is_file():
                return str(folder / NAME)
    raise SystemExit(f"no {NAME} in {pathlib.Path.cwd()} or above it: write one in your project's folder, "
                     f"for example {{ \"sheets\": [\"Art\"] }} (2DTo3DMaps/src/config.py lists its keys)")


def load(file):
    """A settings file, checked -> {every key: its folders, normalised (actors: {folder: glob or None})}."""
    def stop(why):
        raise SystemExit(f"{file}: {why}")
    try:
        with open(file, encoding="utf-8-sig") as f:
            said = json.load(f)
    except (OSError, ValueError) as e:
        stop(e)
    if not isinstance(said, dict):
        stop("the settings are one { } of keys")
    for key in said.keys() - KEYS.keys():
        stop(f"`{key}` is not a setting. They are: {', '.join(KEYS)}")
    out = {"export": said.pop("export", [])}
    if type(out["export"]) is not list or not all(name in EXPORTS for name in out["export"]):
        stop(f"`export` is a list of these: {', '.join(EXPORTS)}")
    for key, kind in KEYS.items():
        if key in out:
            continue
        folders = said.get(key, kind())
        if type(folders) is not kind or not all(isinstance(f, str) for f in folders):
            stop(f"`{key}` is a list of folders" if kind is list else f"`{key}` is {{folder: the sheets that show it standing, or null}}")
        clean = lambda f: posixpath.normpath(f.replace("\\", "/"))
        for folder in folders:
            if not any(os.path.isdir(p) for p in glob.glob(os.path.join(glob.escape(os.path.dirname(file)), clean(folder)))):
                stop(f"`{key}` names {folder}, and there is no such folder")
        if kind is dict and not all(v is None or isinstance(v, str) for v in folders.values()):
            stop(f"`{key}` gives each folder the sheets that show it standing, or null")
        out[key] = [clean(f) for f in folders] if kind is list else {clean(f): v for f, v in folders.items()}
    if not any(out[key] for key in KINDS):
        stop("no folder to bake: name one in `sheets`")
    return out


FILE = find()
ROOT = os.path.dirname(FILE)            # what every path here and in a stamp is written from
_said = load(FILE)                      # private: a stamp holds what they say of its own sheet, not the tables (stamp.digest)


def rel(path):
    """An absolute path as the settings write it: from ROOT, forward slashes."""
    return os.path.relpath(path, ROOT).replace(os.sep, "/")


def files(pattern):
    """The files of a glob from ROOT, absolute, sorted, no folders; an absolute glob is taken as it is."""
    found = (os.path.normpath(os.path.join(ROOT, p)) for p in glob.glob(pattern, root_dir=ROOT, recursive=True))
    return sorted(p for p in found if os.path.isfile(p))


def folders():
    """Every folder the settings name sheets in, from ROOT (a * may stand in it)."""
    return [folder for key in KINDS for folder in _said[key]]


def _within(sheet, named):
    """The first of the named folders this sheet, from ROOT, is under -> (that folder with its * filled in, as named); None for none."""
    at = sheet.split("/")[:-1]
    for folder in named:
        want = [] if folder == "." else folder.split("/")
        if len(want) <= len(at) and all(map(fnmatch.fnmatchcase, at, want)):
            return "/".join(at[:len(want)]) or ".", folder
    return None


def kind(path):
    """What the settings make of a sheet: "prop", "actor", "effect" or "texture" (an effect too); None when it is not theirs."""
    sheet = rel(path)
    if "~/" in sheet or f"/{EXPORTED}/" in "/" + sheet and sheet.endswith(".png") or _within(sheet, _said["skip"]):    # Faces~, Maps~ and the exports: 2DTo3DMaps' own
        return None
    return next((name for key, name in KINDS.items() if _within(sheet, _said[key])), None)


def standing(path):
    """The sheets that show this actor standing, a glob from ROOT; None when its settings name none."""
    folder, named = _within(rel(path), _said["actors"])
    said = _said["actors"][named]
    return None if said is None else posixpath.normpath(f"{glob.escape(folder)}/{said}")


def held(path):
    """Whether this sheet is what a character holds (a sword): the sheets its settings name to show it standing are in another
    folder, its holder's. It has no ground of its own."""
    at = standing(path) if kind(path) == "actor" else None
    return at is not None and posixpath.relpath(at, glob.escape(_within(rel(path), _said["actors"])[0])).startswith("..")


def exports():
    """What to write of every sheet beside its maps (EXPORTS)."""
    return _said["export"]


def cache(*names):
    """A path in .2DTo3DMaps, beside the settings: what 2DTo3DMaps keeps for itself (previews, its last self-check). Made when
    missing, and git ignores all of it."""
    folder = os.path.join(ROOT, ".2DTo3DMaps")
    os.makedirs(os.path.join(folder, "preview"), exist_ok=True)
    ignore = os.path.join(folder, ".gitignore")
    if not os.path.exists(ignore):
        with open(ignore, "w") as f:
            f.write("*\n")
    return os.path.join(folder, *names)


def demo():
    """Self-check: each folder's sheets are what its key says, the nearer key first; every bad file stops and names why."""
    global ROOT, _said
    import tempfile
    kept = ROOT, _said
    with tempfile.TemporaryDirectory() as d:
        for folder in ("Art/Props/Data", "Art/Orcs/Orc 1/idle", "Art/Swords", "Art/Fx/Dust", "Art/Boss"):
            os.makedirs(os.path.join(d, folder))
        file = os.path.join(d, NAME)

        def told(said):
            with open(file, "w", encoding="utf-8") as f:
                f.write(said if isinstance(said, str) else json.dumps(said))
            return load(file)
        try:
            ROOT, _said = d, told({"sheets": ["Art\\"], "skip": ["Art/Props/Data"], "effects": ["Art/Fx"], "textures": ["Art/Fx/Dust"],
                                   "actors": {"Art/Orcs/*": "idle/*.aseprite", "Art/Swords": "../Orcs/*/idle/*.aseprite", "Art/Boss": None}})
            at = lambda sheet: os.path.join(d, *sheet.split("/"))
            assert [kind(at(s)) for s in ("Art/a.png", "Art/Props/a.png", "Art/Props/Data/a.png", "Art/Orcs/a.png", "Art/Orcs/Orc 1/walk/a.png",
                                          "Art/Fx/a.png", "Art/Fx/Dust/a.png", "Art/Maps~/a.png", "Art/Exports/a.png", "Else/a.png")] == \
                ["prop", "prop", None, "prop", "actor", "effect", "texture", None, None, None]
            assert standing(at("Art/Orcs/Orc 1/walk/a.png")) == "Art/Orcs/Orc 1/idle/*.aseprite" and standing(at("Art/Boss/a.png")) is None
            assert standing(at("Art/Swords/a.png")) == "Art/Orcs/*/idle/*.aseprite"
            assert held(at("Art/Swords/a.png")) and not any(held(at(s)) for s in ("Art/Orcs/Orc 1/walk/a.png", "Art/Boss/a.png", "Art/a.png"))
            assert files("Art/*") == [] and [os.path.basename(p) for p in files("*")] == [NAME]
            _said = told({"sheets": ["."]})
            assert kind(at("a.png")) == kind(at("Art/a.png")) == "prop"
        finally:
            ROOT, _said = kept
        for bad, why in (("{", "Expecting"), ([], "one { }"), ({"sheet": ["Art"]}, "`sheet` is not a setting"), ({"sheets": "Art"}, "list of folders"),
                         ({"sheets": ["Arts"]}, "Arts, and there is no such folder"), ({}, "no folder to bake"),
                         ({"actors": {"Art/Boss": 3}}, "or null"), ({"actors": ["Art"]}, "or null"),
                         ({"sheets": ["Art"], "export": ["normals"]}, "a list of these: color, normal")):
            try:
                told(bad)
            except SystemExit as e:
                assert why in str(e), (bad, str(e))
            else:
                raise AssertionError(f"passed: {bad}")


if __name__ == "__main__":
    demo()
