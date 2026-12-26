"""Aseprite file access for 2DTo3DMaps: frames, layers (hidden ones too), group User Data, tags (the sheet's clips), and
writing one hidden layer back. Every read returns canvas-sized RGBA arrays, top row first. The file is read here (ase_format.py);
the Aseprite command line writes, and draws the rare sheet ase_format.py refuses. The ASEPRITE variable overrides the install
paths below.
"""
import functools
import os
import shutil
import subprocess
import tempfile

import numpy as np
from PIL import Image

import ase_format

HERE = os.path.dirname(os.path.abspath(__file__))

ASEPRITE = next(
    (p for p in (
        os.environ.get("ASEPRITE"),
        r"C:\Program Files (x86)\Steam\steamapps\common\Aseprite\Aseprite.exe",
        r"C:\Program Files\Aseprite\Aseprite.exe",
        "/usr/bin/aseprite",
        "/Applications/Aseprite.app/Contents/MacOS/aseprite",
    ) if p and os.path.exists(p)),
    None,
)


def _stamp(path):
    """The file's (mtime, size): a cache key that a write (write_layer, the artist's save) makes new."""
    st = os.stat(path)
    return st.st_mtime_ns, st.st_size


@functools.lru_cache(maxsize=None)
def _file(path, stamp):
    return ase_format.read(path)


def _read(path):
    """The sheet as ase_format.File, read once a run (again once written). It is shared: read only."""
    return _file(path, _stamp(path))


def read_aseprite(path, *flags):
    """Every frame as a canvas-sized RGBA array: the visible layers merged, or with flags ("--layer", X) layer X (hidden or
    not; "group/name" inside a group) or group X. Raises KeyError for a layer the sheet has not got."""
    if flags and (len(flags) != 2 or flags[0] != "--layer"):
        raise ValueError(f"read_aseprite takes (\"--layer\", name), not {flags}")
    try:
        return _read(path).frames(flags[1] if flags else None)
    except ase_format.Unsupported:
        return drawn_by_aseprite(path, *flags)


def _cli(*args):
    """One Aseprite command line call -> what it printed."""
    if ASEPRITE is None:
        raise FileNotFoundError("Aseprite is not installed where aseprite.ASEPRITE looks; set the ASEPRITE variable to its path")
    return subprocess.run([ASEPRITE, "--batch", *args], capture_output=True, text=True, check=True).stdout


def drawn_by_aseprite(path, *flags):
    """read_aseprite by Aseprite itself, ~0.2 s a call: what ase_format.py refuses to draw, and what to check ase_format.py by."""
    tmp = tempfile.mkdtemp()
    try:
        _cli(*flags, path, "--save-as", os.path.join(tmp, "f{frame}.png"))
        files = sorted(os.listdir(tmp), key=lambda f: int(f[1:-4]))
        return [np.array(Image.open(os.path.join(tmp, f)).convert("RGBA")) for f in files]
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def tree(path, *flags):
    """The sheet's layers, bottom first: [{"name", "group" (its parent's name, absent at the top), "blendMode" (absent on a
    group), "data" (User Data text, absent when empty)}]. Visible layers only unless flags has --all-layers."""
    return _read(path).listing("--all-layers" in flags)


def tags(path):
    """The sheet's Aseprite tags [(from, to, loops)] in the file's order: loops is False for a tag that plays once
    (repeat 1) or ping-pongs, which never steps from its last frame to its first."""
    return [(t["from"], t["to"], t["repeat"] != 1 and t["direction"] in ("forward", "reverse")) for t in _read(path).tags]


WRAP_MIN = 3        # frames: a looping clip this long pairs its last frame with its first; a two-frame clip has one pair


def clips(tags_, frames):
    """tags()'s answer for a sheet of `frames` frames -> [(frame indices, loops)] per clip, first frame first: each
    tag's range (a frame already in a tag listed earlier stays there: `locked` inside `unlock`), then every frame
    in no tag a clip of its own (a variant sheet's prop, a still)."""
    seen, out = set(), []
    for lo, hi, loops in tags_:
        clip = [i for i in range(lo, min(hi, frames - 1) + 1) if i not in seen]
        if clip:
            out.append((clip, loops))
            seen.update(clip)
    return sorted(out + [([i], False) for i in range(frames) if i not in seen], key=lambda c: c[0][0])


def pairs(n, loops=True):
    """A clip of n frames -> its adjacent (t, u) positions as it plays: the last to the first too when it loops
    and has WRAP_MIN frames or more."""
    return [(t, (t + 1) % n) for t in range(n if loops and n >= WRAP_MIN else n - 1)]


def ground(path):
    """The sheet's ground line: the bottom edge of its `ground` slice, in canvas rows from the top (the slice's
    first key; known limit: one ground for every frame). None when it has none."""
    b = next((s["bounds"] for s in _read(path).slices if s["name"] == "ground"), None)
    return None if b is None else b[1] + b[3]


def read_layer(path, name):
    """One layer, hidden or not, as read_aseprite's frames; None when the sheet has no such layer."""
    return read_aseprite(path, "--layer", name) if name in (l["name"] for l in tree(path, "--all-layers")) else None


def write_layer(path, name, frames, delete=(), data=None):
    """Write one hidden layer of an existing .aseprite (aseprite_layer.lua): frames are canvas-sized RGBA, one per
    sprite frame; layers named in delete are removed; data, when given, is the layer's User Data text. The visible paint must come back byte-identical, or the
    file is put back as it was and this raises."""
    before = read_aseprite(path)
    assert len(frames) == len(before), f"{path}: {len(frames)} frames for {len(before)}"
    keep = path + ".bak"
    shutil.copyfile(path, keep)
    tmp = tempfile.mkdtemp()
    try:
        for i, f in enumerate(frames):
            Image.fromarray(np.ascontiguousarray(f, dtype=np.uint8), "RGBA").save(os.path.join(tmp, f"f{i}.png"))
        said = _cli("--script-param", f"file={path}", "--script-param", f"layer={name}", "--script-param", f"dir={tmp}",
                    "--script-param", f"delete={','.join(delete)}", *(("--script-param", f"data={data}") if data else ()),
                    "--script", os.path.join(HERE, "aseprite_layer.lua"))
        if "OK" not in said:
            raise RuntimeError(f"aseprite_layer.lua: {said}")
        after = read_aseprite(path)
        if len(after) != len(before) or any(not np.array_equal(a, b) for a, b in zip(after, before)):
            shutil.copyfile(keep, path)
            raise RuntimeError(f"{path}: writing `{name}` changed the visible paint; put back as it was")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
        if os.path.exists(keep):
            os.remove(keep)


def edit_layers(path, rename=None, data=None):
    """Rename layers and set User Data in an existing .aseprite (aseprite_edit.lua): rename {old: new}, data {name: text}
    ("" clears it); a name is a top-level layer or group, or "group/name". Every layer's pixels, the visible paint
    included, must come back byte-identical (a renamed one under its new name), or the file is put back as it was and
    this raises."""
    rename, data = rename or {}, data or {}
    def layers_of():
        return {(l.get("group"), l["name"]) for l in tree(path, "--all-layers") if "blendMode" in l}
    def pixels(names):
        return {k: read_aseprite(path, "--layer", f"{k[0]}/{k[1]}" if k[0] else k[1]) for k in names}
    names = layers_of()
    before, paint = pixels(names), read_aseprite(path)
    keep = path + ".bak"
    shutil.copyfile(path, keep)
    try:
        spec = lambda d: "|".join(f"{k}>{v}" for k, v in d.items())
        said = _cli("--script-param", f"file={path}", "--script-param", f"rename={spec(rename)}",
                    "--script-param", f"data={spec(data)}", "--script", os.path.join(HERE, "aseprite_edit.lua"))
        if "OK" not in said:
            raise RuntimeError(f"aseprite_edit.lua: {said}")
        moved = {(g, n): (g, rename.get(f"{g}/{n}" if g else n, n)) for g, n in names}
        after = pixels(moved.values())
        same = all(len(after[moved[k]]) == len(v) and all(np.array_equal(a, b) for a, b in zip(after[moved[k]], v))
                   for k, v in before.items())
        if not same or layers_of() != set(moved.values()) or \
                any(not np.array_equal(a, b) for a, b in zip(read_aseprite(path), paint)):
            shutil.copyfile(keep, path)
            raise RuntimeError(f"{path}: the edit changed pixels or layers; put back as it was")
    finally:
        if os.path.exists(keep):
            os.remove(keep)


def best_overlaps(overlap, mutual=True):
    """overlap[i, j]: how much part i of a clip's frame overlaps part j of the next -> the (i, j) pairs: each i with
    the j it overlaps most (an i overlapping none pairs with nothing), and with mutual only when i is also the one
    j overlaps most (a wisp touching the next frame's plume is not the plume). Ties go to the first. The one pairing
    the solver's tracks (solve.solve_clip) read, and any measure of a clip should."""
    out = []
    for i in range(overlap.shape[0]):
        j = int(overlap[i].argmax())
        if overlap[i, j] > 0 and (not mutual or int(overlap[:, j].argmax()) == i):
            out.append((i, j))
    return out


def demo():
    """clips(), pairs() and best_overlaps() on plain values (the reads: ase_format.py's demo)."""
    assert clips([(0, 1, True), (2, 3, True)], 5) == [([0, 1], True), ([2, 3], True), ([4], False)]
    assert clips([], 2) == [([0], False), ([1], False)]
    assert clips([(0, 2, False), (1, 3, True)], 4) == [([0, 1, 2], False), ([3], True)]    # the first tag keeps a frame
    assert clips([(0, 8, True)], 3) == [([0, 1, 2], True)]                                # a tag past the last frame
    assert pairs(3) == [(0, 1), (1, 2), (2, 0)] and pairs(3, loops=False) == [(0, 1), (1, 2)]
    assert pairs(2) == [(0, 1)] and pairs(1) == []                                          # two frames: one pair
    wisp = np.array([[9, 0], [2, 0], [0, 0]])                                          # plume, wisp, gone -> plume
    assert best_overlaps(wisp) == [(0, 0)] and best_overlaps(wisp, mutual=False) == [(0, 0), (1, 0)]


if __name__ == "__main__":
    demo()
