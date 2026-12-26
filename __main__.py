"""2DTo3DMaps' commands:

    python 2DTo3DMaps bake [folder ...]        the maps of every sheet that changed (--force: of all)
    python 2DTo3DMaps preview <sheet> ...      a gif: baked sheets under a day's sun, side by side
    python 2DTo3DMaps marks <sheet> ...        a picture of what solved each pixel, and what is wrong with the marks
    python 2DTo3DMaps check [folder ...]       the written maps against the paint
    python 2DTo3DMaps test                     every module's self-check

Paths are from the folder of 2DTo3DMaps.json, or absolute. `<command> --help` lists a command's options.
"""
import glob
import importlib
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "src")
COMMANDS = {"bake": ("bake",), "preview": ("preview",), "marks": ("infer_faces", "--check"), "check": ("check_maps",)}    # its module, what it is always told


def test():
    """Runs the demo() of every module that has one, on the samples' settings when it is run outside a project."""
    try:
        import config                                                          # noqa: F401  it looks for the settings as it loads
    except SystemExit:
        os.environ["TO3DMAPS_CONFIG"] = os.path.join(HERE, "samples", "2DTo3DMaps.json")
    for name in sorted(os.path.splitext(os.path.basename(f))[0] for f in glob.glob(os.path.join(SRC, "*.py"))):
        demo = getattr(importlib.import_module(name), "demo", None)
        if demo:
            demo()
            print(f"ok  {name}")


def main():
    command = sys.argv[1] if len(sys.argv) > 1 else ""
    if command not in COMMANDS and command != "test":
        print(__doc__.strip())
        raise SystemExit(0 if command in ("", "-h", "--help", "help") else f"\nno command `{command}`")
    sys.path.insert(0, SRC)
    if command == "test":
        return test()
    module, *told = COMMANDS[command]
    sys.argv = [f"{sys.argv[0]} {command}", *told, *sys.argv[2:]]               # what argparse prints as the command's name
    importlib.import_module(module).main()


if __name__ == "__main__":
    main()
