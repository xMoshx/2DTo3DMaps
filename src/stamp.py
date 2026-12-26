"""Freshness: what a written file was made from, per sheet, as the code that actually ran.

A Recorder, open while one sheet is solved or baked, collects its dependencies:
    fn:<file>:<name>       a 2DTo3DMaps function that ran (a nested function or lambda counts as its top-level def)
    const:<file>:<NAME>    a 2DTo3DMaps module constant a function that ran names in its source (a default too)
    file:<path>            a file of 2DTo3DMaps' own the code read (palettes), from its folder
    art:<glob>             other sheets the code read (depend(); an actor's standing ones), from the settings' folder: names and bytes
digest() hashes the sheet, and what the settings make of it (config.kind, config.standing), with today's value of each
(a function's source, a constant's value, a file's bytes; "missing" for one that is gone) and the tools' versions (Python, numpy, scipy, Pillow). The stamp keeps
the names and the digest, so a change to code a sheet never ran leaves it fresh, and a renamed or deleted function
it ran makes it stale. Wide, never narrow: a branch that did not run still names its constants. A miss would ship
stale maps silently: bake --audit N rebakes N fresh sheets and reports any that come out different.

A face map carries its own record, `solved` in its PNG text: its sheet's face digest, sealed once every part of
the sheet is solved (UNSEALED until then). Copied in from another branch or written for older paint, its record
no longer matches the stamp, so bake.py re-solves it instead of baking from it.
"""
import ast
import functools
import glob
import hashlib
import importlib
import os
import sys
import types

import numpy as np
from PIL import Image, PngImagePlugin

import config

HERE = os.path.dirname(os.path.abspath(__file__))    # the code
HOME = os.path.dirname(HERE)                         # the tool's folder
SOLVED_KEY = "solved"
UNSEALED = "unsealed"                          # a face map's record until seal() gives it its sheet's digest
TOOL = sys.monitoring.COVERAGE_ID
_recording = None                              # the Recorder open now
_trees = {}                                    # file name -> (source text, its top-level defs by name)
_env = None


def face_files(sheet):
    """The sheet's Faces~ maps, every part's front and back strips."""
    d, s = os.path.join(os.path.dirname(sheet), "Faces~"), glob.escape(os.path.splitext(os.path.basename(sheet))[0])
    return sorted(glob.glob(os.path.join(d, s + ".png")) + glob.glob(os.path.join(d, s + "_back.png"))
                  + glob.glob(os.path.join(d, s + ".*.png")))


# ------------------------------------------------------------------------- recording ---
def _modules():
    """2DTo3DMaps' loaded modules by file name (bake.py run as a script is __main__)."""
    return _loaded(len(sys.modules))


@functools.lru_cache(maxsize=1)
def _loaded(count):                            # count: looked through again once anything more is imported
    return {os.path.basename(m.__file__): m for m in list(sys.modules.values())
            if isinstance(getattr(m, "__file__", None), str) and os.path.dirname(os.path.abspath(m.__file__)) == HERE}


def _module(file):
    return _modules().get(file) or importlib.import_module(os.path.splitext(file)[0])


def _defs(file):
    if file not in _trees:
        text = open(os.path.join(HERE, file), "rb").read().replace(b"\r", b"").decode("utf-8")
        _trees[file] = (text, {n.name: n for n in ast.parse(text).body
                               if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))})
    return _trees[file]


@functools.lru_cache(maxsize=None)
def _segment(file, name):
    """A top-level def's source with its decorators, None when the file has none by that name."""
    if not os.path.exists(os.path.join(HERE, file)):
        return None
    text, defs = _defs(file)
    node = defs.get(name)
    if node is None:
        return None
    return "".join(ast.get_source_segment(text, d) + "\n" for d in node.decorator_list) + ast.get_source_segment(text, node)


def _constant(v):
    return not (callable(v) or isinstance(v, (types.ModuleType, type)))


@functools.lru_cache(maxsize=None)
def _consts(file, name, count):
    """The constants a top-level def names: identifiers in its source that some 2DTo3DMaps module holds as a
    non-callable top-level value (private `_` names are state, not settings). count: as _loaded's."""
    seg = _segment(file, name)
    if seg is None:
        return set()
    names = {n.id if isinstance(n, ast.Name) else n.attr for n in ast.walk(ast.parse(seg)) if isinstance(n, (ast.Name, ast.Attribute))}
    return {f"const:{f}:{n}" for f, m in _modules().items() for n in names
            if not n.startswith("_") and n in vars(m) and _constant(vars(m)[n])}


def _started(code, offset):
    if os.path.dirname(code.co_filename) == HERE:
        name = code.co_qualname.split(".")[0]
        key = f"fn:{os.path.basename(code.co_filename)}:{name}"
        if not name.startswith("<") and key not in _recording.deps:
            _recording.deps.add(key)
            _recording.deps |= _consts(os.path.basename(code.co_filename), name, len(sys.modules))
    return sys.monitoring.DISABLE                 # once per code object per recording (restart_events re-arms)


def _audit(event, args):
    if _recording is None or event != "open" or not isinstance(args[0], str) or not isinstance(args[1], str):
        return
    path, mode = os.path.abspath(args[0]), args[1]
    if any(c in mode for c in "wax+") or not path.startswith(HOME + os.sep) or path.endswith((".py", ".pyc")):
        return
    _recording.deps.add("file:" + os.path.relpath(path, HOME).replace(os.sep, "/"))


sys.addaudithook(_audit)


def depend(pattern):
    """Notes that the sheet being recorded is made from the sheets of this glob too (from config.ROOT)."""
    if _recording is not None:
        _recording.deps.add("art:" + pattern)


class Recorder:
    """Records what the code run inside it depends on (the module docstring's kinds) into .deps. Clears
    2DTo3DMaps' lru_caches on entry, so a cached body runs, and is seen, in every recording. Recordings never nest."""

    def __enter__(self):
        global _recording
        assert _recording is None, "a Recorder is already open"
        self.deps = set()
        for m in _modules().values():
            for v in list(vars(m).values()):
                wrapped = getattr(v, "__wrapped__", None)
                if hasattr(v, "cache_clear") and getattr(wrapped, "__module__", None) != __name__:
                    v.cache_clear()
        sys.monitoring.use_tool_id(TOOL, "2DTo3DMaps")
        sys.monitoring.register_callback(TOOL, sys.monitoring.events.PY_START, _started)
        sys.monitoring.set_events(TOOL, sys.monitoring.events.PY_START)
        sys.monitoring.restart_events()
        _recording = self
        return self

    def __exit__(self, *exc):
        global _recording
        _recording = None
        sys.monitoring.set_events(TOOL, 0)
        sys.monitoring.register_callback(TOOL, sys.monitoring.events.PY_START, None)
        sys.monitoring.free_tool_id(TOOL)


# ---------------------------------------------------------------------------- digest ---
def _canon(v):
    """A constant's value as bytes, the same in every process: sets and dicts sorted, arrays by their bytes, a function
    by its name (its code is a dependency of its own once it runs), paths from config.ROOT (a moved checkout is not a
    change). Refuses what prints its memory address: it would make every sheet stale on every bake."""
    if isinstance(v, np.ndarray):
        return repr((v.dtype.str, v.shape)).encode() + v.tobytes()
    if isinstance(v, dict):
        return b"{" + b",".join(sorted(_canon(k) + b":" + _canon(x) for k, x in v.items())) + b"}"
    if isinstance(v, (set, frozenset)):
        return b"set(" + b",".join(sorted(_canon(x) for x in v)) + b")"
    if isinstance(v, (list, tuple)):
        return b"(" + b",".join(_canon(x) for x in v) + b")"
    if isinstance(v, str):
        v = v.replace(os.sep, "/").replace(config.ROOT.replace(os.sep, "/"), "<ROOT>")
    if isinstance(v, types.FunctionType):
        return f"{v.__module__}.{v.__qualname__}".encode()
    if " at 0x" in repr(v):
        raise ValueError(f"a constant holding {v!r}: no value to compare from one bake to the next")
    return repr(v).encode()


def _value(dep):
    kind, rest = dep.split(":", 1)
    if kind == "file":
        p = os.path.join(HOME, rest)
        return open(p, "rb").read() if os.path.exists(p) else b"missing"
    if kind == "art":
        return b"\0".join(config.rel(p).encode() + b"\0" + open(p, "rb").read() for p in config.files(rest))
    file, name = rest.split(":", 1)
    if kind == "fn":
        s = _segment(file, name)
        return b"missing" if s is None else s.encode()
    if kind == "const":
        if not os.path.exists(os.path.join(HERE, file)):
            return b"missing"
        m = vars(_module(file))
        return _canon(m[name]) if name in m else b"missing"
    raise ValueError(f"dependency {dep!r}: unknown kind (a stamp from another 2DTo3DMaps?)")


def env():
    """The tools' versions: an upgrade can change any map, so it is in every digest."""
    global _env
    if _env is None:
        import PIL
        import scipy
        _env = repr((sys.version_info[:2], np.__version__, scipy.__version__, PIL.__version__)).encode()
    return _env


def digest(sheet, deps, extra=b""):
    """The sheet, what the settings make of it, extra (bytes it was made from beside the sheet: its face maps) and today's
    value of every dependency in deps (Recorder names) -> a hash; the stamp's `faces` and `maps`."""
    kind = config.kind(sheet)
    told = repr((kind, config.standing(sheet) if kind == "actor" else None)).encode()
    h = hashlib.sha256(env() + b"\0" + told + b"\0" + extra + b"\0" + open(sheet, "rb").read())
    for d in sorted(deps):
        h.update(b"\0" + d.encode() + b"\0" + _value(d))
    return h.hexdigest().upper()


# -------------------------------------------------------------------------- face maps ---
def save_png(px, path, solved):
    """Writes an RGBA face map with its record."""
    info = PngImagePlugin.PngInfo()
    info.add_text(SOLVED_KEY, solved)
    Image.fromarray(px, "RGBA").save(path, pnginfo=info)


def seal(files, solved):
    """Gives face maps their sheet's record, once every part is solved."""
    for f in files:
        with Image.open(f) as img:
            px = np.array(img.convert("RGBA"))
        save_png(px, f, solved)


def solved_of(path):
    """A face map's record; None when it has none (written before records, or by hand)."""
    with Image.open(path) as img:
        return img.text.get(SOLVED_KEY)


def demo():
    """Self-check: a record survives the round trip; a recording names the function, its constant and the file
    it read; a digest is stable, and a missing dependency changes it."""
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        px = np.zeros((2, 2, 4), np.uint8)
        save_png(px, os.path.join(d, "a.png"), "ABC")
        Image.fromarray(px, "RGBA").save(os.path.join(d, "b.png"))
        assert solved_of(os.path.join(d, "a.png")) == "ABC" and solved_of(os.path.join(d, "b.png")) is None
        seal([os.path.join(d, "b.png")], "DEF")
        assert solved_of(os.path.join(d, "b.png")) == "DEF"
    with Recorder() as rec:
        settings = config.rel(config.FILE)
        open(os.path.join(config.PALETTES, "height.gpl"), "rb").close()
        depend(settings)
    assert {"fn:config.py:rel", "const:config.py:ROOT", "file:palettes/height.gpl", "art:" + settings} <= rec.deps, rec.deps
    assert settings.encode() in _value("art:" + settings) and _value("art:no such folder/*.gpl") == b""
    sheet = config.FILE
    assert digest(sheet, rec.deps) == digest(sheet, set(rec.deps))
    assert digest(sheet, rec.deps) != digest(sheet, rec.deps | {"fn:config.py:no_such_def"})
    assert _canon({"a": ("b", digest)}) == _canon({"a": ("b", digest)}) and b"0x" not in _canon((digest,))
    try:
        _canon([object()])
        raise AssertionError("an address passed for a value")
    except ValueError:
        pass
    print("stamp.py demo ok")
