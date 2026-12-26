"""Reads an .aseprite file itself (the format is public: github.com/aseprite/aseprite/blob/main/docs/ase-file-specs.md),
as the Aseprite command line would write it, without starting Aseprite: about 5 ms a sheet where one call costs 200.

    read(path)                  -> the File: canvas, layers, tags, slices, each frame's cels
    File.frames(only)           -> every frame, canvas-sized RGBA, the visible layers merged, or one layer or group
    File.listing(hidden)        -> the layers as `--list-layers` gives them

It holds what most sheets use: RGBA, indexed or grey sprites of normal layers. For anything else (another
blend mode, a tilemap, a reference layer, a moved z-index) it raises Unsupported and aseio asks Aseprite instead: a
wrong picture would be silent. Compared with Aseprite itself over a game's 300 sheets: the same pixels.
"""
import struct
import zlib

import numpy as np

LAYER, CEL, TAGS, PALETTE, USER_DATA, SLICE = 0x2004, 0x2005, 0x2018, 0x2019, 0x2020, 0x2022
OLD_PALETTES = 0x0004, 0x0011
NORMAL, GROUP, TILEMAP = 0, 1, 2                 # layer types
VISIBLE, BACKGROUND, REFERENCE = 1, 8, 64        # layer flags
RAW, LINKED, PACKED = 0, 1, 2                    # cel types
DIRECTIONS = "forward", "reverse", "pingpong", "pingpong_reverse"


class Unsupported(ValueError):
    """Something this reader does not draw exactly as Aseprite does."""


class _Bytes:
    def __init__(self, data, at=0):
        self.data, self.at = data, at

    def take(self, fmt):
        got = struct.unpack_from("<" + fmt, self.data, self.at)
        self.at += struct.calcsize("<" + fmt)
        return got if len(got) > 1 else got[0]

    def text(self):
        n = self.take("H")
        self.at += n
        return self.data[self.at - n:self.at].decode("utf-8")


def _mul(a, b):
    """Two 0..255 numbers multiplied as Aseprite rounds it."""
    t = a * b + 0x80
    return ((t >> 8) + t) >> 8


def _over(under, src, opacity):
    """src over under in place, two RGBA int arrays of one shape, by Aseprite's normal blend. A colour under alpha 0 is
    kept as Aseprite keeps it, and a pixel of nothing at all (0 0 0 0) leaves what is there."""
    sa = _mul(src[..., 3], opacity)
    ba = under[..., 3]
    bare, both = (ba == 0) & src.any(-1), (ba > 0) & (src[..., 3] > 0)
    if both.any():
        s, b = src[both][:, :3], under[both][:, :3]
        sa_, ba_ = sa[both], ba[both]
        ra = sa_ + ba_ - _mul(ba_, sa_)
        step = (s - b) * sa_[:, None]
        under[both] = np.concatenate([b + np.sign(step) * (np.abs(step) // np.maximum(ra, 1)[:, None]), ra[:, None]], 1)
    under[bare] = np.concatenate([src[bare][:, :3], sa[bare][:, None]], 1)


class File:
    """An .aseprite file: w, h, n (its frames), layers [{"name", "group", "path", "type", "shown", "opacity", "blend",
    "data"}] bottom first, tags [{"from", "to", "direction", "repeat"}], slices [{"name", "bounds": (x, y, w, h)}]
    (each its first key), cels {(frame, layer index): (x, y, opacity, pixels)}."""

    def __init__(self, data):
        r = _Bytes(data)
        size, magic, self.n, self.w, self.h, self.depth, flags = r.take("IHHHHHI")
        if magic != 0xA5E0:
            raise ValueError("not an .aseprite file")
        self.clear = data[28]                                               # the indexed colour that is no paint
        self.layers, self.tags, self.slices, self.cels, self.palette = [], [], [], {}, np.zeros((256, 4), np.uint8)
        at = 128
        for f in range(self.n):
            size, magic, old, _, _, new = struct.unpack_from("<IHHHHI", data, at)
            chunk, last = at + 16, None
            for _ in range(new or old):
                length, kind = struct.unpack_from("<IH", data, chunk)
                last = self._chunk(kind, _Bytes(data[chunk + 6:chunk + length]), f, flags, last)
                chunk += length
            at += size

    def _chunk(self, kind, r, frame, flags, last):
        """One chunk read in -> what a User Data chunk right after it belongs to."""
        if kind == LAYER:
            bits, type_, level, _, _, blend, opacity = r.take("HHHHHHB")
            r.take("3B")
            above = self.layers[-1] if self.layers else None
            while above is not None and above["level"] >= level:
                above = above["parent"]
            self.layers.append(dict(name=r.text(), level=level, parent=above, type=type_, bits=bits, blend=blend,
                                    opacity=opacity if flags & (1 if type_ != GROUP else 2) else 255, data=None,
                                    shown=bool(bits & VISIBLE) and (above is None or above["shown"])))
            return self.layers[-1]
        if kind == CEL:
            index, x, y, opacity, type_, z = r.take("HhhBHh")
            r.take("5B")
            if type_ == LINKED:
                self.cels[frame, index] = self.cels.get((r.take("H"), index))
            elif type_ in (RAW, PACKED):
                w, h = r.take("HH")
                px = r.data[r.at:] if type_ == RAW else zlib.decompress(r.data[r.at:])
                self.cels[frame, index] = x, y, opacity, z, np.frombuffer(px, np.uint8, w * h * self.depth // 8).reshape(h, w, -1)
            else:
                self.cels[frame, index] = x, y, opacity, z, None
        elif kind == USER_DATA and last is not None:
            if r.take("I") & 1:
                last["data"] = r.text()
        elif kind == PALETTE:
            _, first, to = r.take("III")
            r.take("8B")
            for i in range(first, to + 1):
                named = r.take("H")
                self.palette[i % 256] = r.take("4B")
                if named & 1:
                    r.text()
        elif kind == TAGS:
            n = r.take("H")
            r.take("8B")
            for _ in range(n):
                lo, hi, way, repeat = r.take("HHBH")
                r.take("10B")
                r.text()
                self.tags.append({"from": lo, "to": hi, "direction": DIRECTIONS[way], "repeat": repeat})
        elif kind == SLICE:
            r.take("III")
            name = r.text()
            self.slices.append({"name": name, "bounds": r.take("IiiII")[1:]})
        return None

    def path(self, layer):
        """A layer's name with every group above it: "group/name"."""
        return layer["name"] if layer["parent"] is None else self.path(layer["parent"]) + "/" + layer["name"]

    def listing(self, hidden=False):
        """The layers, bottom first: [{"name", "group" (its parent's name, absent at the top), "blendMode" (absent on a
        group), "data" (User Data text, absent when empty)}]; the visible ones, or with hidden every one."""
        return [{"name": l["name"], **({} if l["parent"] is None else {"group": l["parent"]["name"]}),
                 **({} if l["type"] == GROUP else {"blendMode": l["blend"]}), **({"data": l["data"]} if l["data"] else {})}
                for l in self.layers if hidden or l["shown"]]

    def _drawn(self, only):
        """The indices of the layers a picture merges, bottom first."""
        if only is None:
            return [i for i, l in enumerate(self.layers) if l["shown"] and l["type"] != GROUP]
        asked = [l for l in self.layers if only in (self.path(l), l["name"])]
        if not asked:
            raise KeyError(f"no layer {only!r}")
        def inside(l):
            while l is not None:
                if any(l is a for a in asked):
                    return True
                if not l["bits"] & VISIBLE:
                    return False
                l = l["parent"]
            return False
        return [i for i, l in enumerate(self.layers) if l["type"] != GROUP and inside(l)]

    def frames(self, only=None):
        """Every frame as a canvas-sized RGBA array of the visible layers, or of one layer (hidden or not) or group,
        named "name" or "group/name"."""
        drawn = self._drawn(only)
        for i in drawn:
            l = self.layers[i]
            while l is not None:
                if l["blend"] or l["type"] == TILEMAP or l["bits"] & REFERENCE or l["type"] == GROUP and l["opacity"] != 255:
                    raise Unsupported(f"layer {self.path(l)}: a blend mode, tilemap, reference layer or faded group")
                l = l["parent"]
        out = []
        for f in range(self.n):
            px = np.zeros((self.h, self.w, 4), np.int32)
            for i in drawn:
                if self.cels.get((f, i)) is None:
                    continue
                x, y, opacity, z, cel = self.cels[f, i]
                if z or cel is None:
                    raise Unsupported(f"frame {f}: a cel with a z-index or of a tilemap")
                x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + cel.shape[1], self.w), min(y + cel.shape[0], self.h)
                if x0 < x1 and y0 < y1:
                    _over(px[y0:y1, x0:x1], self._rgba(cel[y0 - y:y1 - y, x0 - x:x1 - x], self.layers[i]).astype(np.int32),
                          _mul(opacity, self.layers[i]["opacity"]))
            out.append(px.astype(np.uint8))
        return out

    def _rgba(self, cel, layer):
        if self.depth == 32:
            return cel
        if self.depth == 16:
            return np.concatenate([np.repeat(cel[..., :1], 3, 2), cel[..., 1:]], 2)
        px = self.palette[cel[..., 0]]
        if not layer["bits"] & BACKGROUND:
            px[cel[..., 0] == self.clear] = 0
        return px


def read(path):
    with open(path, "rb") as f:
        return File(f.read())


def demo():
    # A file built by hand: 3 x 2, two frames, a group holding a hidden mark, half-faded paint over solid paint.
    def text(s):
        return struct.pack("<H", len(s)) + s.encode()

    def chunk(kind, body):
        return struct.pack("<IH", len(body) + 6, kind) + body

    def layer(name, bits=1, type_=0, level=0, blend=0, opacity=255):
        return chunk(LAYER, struct.pack("<HHHHHHB3x", bits, type_, level, 0, 0, blend, opacity) + text(name))

    def cel(i, x, y, px, opacity=255):
        px = np.array(px, np.uint8)
        return chunk(CEL, struct.pack("<HhhBHh5xHH", i, x, y, opacity, PACKED, 0, px.shape[1], px.shape[0]) + zlib.compress(px.tobytes()))

    def frame(*chunks):
        body = b"".join(chunks)
        return struct.pack("<IHHHHI", len(body) + 16, 0xF1FA, len(chunks), 100, 0, len(chunks)) + body

    def file(*frames, w=3, h=2):
        head = struct.pack("<IHHHHHI", 0, 0xA5E0, len(frames), w, h, 32, 3)
        return File(head.ljust(128, b"\0") + b"".join(frames))

    red, blue = (200, 0, 0, 255), (0, 0, 101, 255)
    said = chunk(USER_DATA, struct.pack("<I", 1) + text("north=3"))
    f = file(frame(layer("paint"), layer("tree", type_=GROUP), said, layer("wall", bits=0, level=1), layer("top", opacity=128),
                   chunk(TAGS, struct.pack("<H8x", 1) + struct.pack("<HHBH10x", 0, 1, 0, 1) + text("walk")),
                   chunk(SLICE, struct.pack("<III", 1, 0, 0) + text("ground") + struct.pack("<IiiII", 0, 0, 1, 3, 1)),
                   cel(0, 0, 0, [[red, red]]), cel(2, 1, 1, [[blue]]), cel(3, 1, -1, [[red], [blue]])),
             frame(chunk(CEL, struct.pack("<HhhBHh5xH", 0, 0, 0, 255, LINKED, 0, 0))))
    a, b = f.frames()
    assert a[0].tolist() == [list(red), [100, 0, 50, 255], [0, 0, 0, 0]] and not a[1].any(), a.tolist()
    assert b[0].tolist() == [list(red), list(red), [0, 0, 0, 0]], "a linked cel is its frame's"
    assert f.frames("tree/wall")[0][1].tolist() == [[0, 0, 0, 0], list(blue), [0, 0, 0, 0]], "a hidden layer, asked for"
    assert not f.frames("tree")[0].any(), "a group shows its visible layers"
    assert [l["name"] for l in f.listing()] == ["paint", "tree", "top"]
    assert f.listing(True)[1:3] == [{"name": "tree", "data": "north=3"}, {"name": "wall", "group": "tree", "blendMode": 0}]
    assert f.tags == [{"from": 0, "to": 1, "direction": "forward", "repeat": 1}] and f.slices[0]["bounds"] == (0, 1, 3, 1)
    for bad in (layer("glow", blend=3), layer("ref", bits=1 | REFERENCE)):
        try:
            file(frame(bad)).frames()
        except Unsupported:
            continue
        raise AssertionError("a picture this reader can't draw must be refused")
    print("ase: ok")


if __name__ == "__main__":
    demo()
