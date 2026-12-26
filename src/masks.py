"""Masks: what every 2DTo3DMaps stage reads off a mask of painted pixels, and the mark layers' vocabulary.

A mark is a hidden layer whose pixels say what shape a patch is (SHAPES; face_maps.py's docstring is the
vocabulary); FOOT is the data layer that says where an unmarked part meets the ground (shapes.footed()), BULK the
one that says which of a footed part's paint stands on that foot (what sticks out hangs on it), DOME the one that says a
part is a dome drawn from straight above, RIBS the one that
says where each long leaf of a `fronds` runs (shapes.ribbed()), HOLLOW the one that says the light passes between the paint (the caster draws no
sides, and a footed part keeps its ellipsoid's own surface).
marks_of() is a frame's marks, patches_of() a mark layer's objects (one colour, one object), colour_ids() a mark
or data layer's colours as ints, STRAY the size under which a patch of a face is a slip of the brush, TIE_BREAK
the rule when two faces claim a pixel. bounds_text(), most_common() and patch_ids() are the small reads of any mask the solve,
the shapes and the lint share; principal() a patch's direction and aspect (which way a log runs). A `round` always
stands and a `log` always lies: the mark says which, nothing measures it.
"""

import numpy as np
from scipy import ndimage

LEVELS = ("trunk", "fronds", "tiers", "crown")   # the marks hung on one upright axis (solve._levels), in TIE_BREAK order
BRANCHES = "branches"   # thin things that fork or bend (bare branches, twigs): every strand round on its own (shapes.upright())
FORMS = ("top", "wall", "log", "round", "trunk", BRANCHES, "fronds", "tiers", "crown")     # the form marks, one per pixel: the first that covers it counts (TIE_BREAK)
FACET = "facet"     # a plane of unknown lean (a roof slope, a cut side): fitted over whatever form solved it
SHAPES = (*FORMS, FACET)   # the mark layers that say what shape a patch is
FOOT = "foot"   # hidden data layer: where an unmarked part meets the ground, its hidden back half too, one colour per object
BULK = "bulk"   # hidden data layer, one colour per object: the main mass of a part with a `foot`; its horns and lumps, left out, hang on it
DOME = "dome"   # hidden data layer, one colour per object: a dome drawn from straight above, its full ground oval (shapes.from_above())
HOLLOW = "hollow"   # hidden data layer: paint that is a cage, not a solid (a tumbleweed, ribs): only its drawn pixels count
RIBS = "ribs"   # hidden data layer on `fronds`: one line a frond, from the middle of the crown to its tip, one colour each (shapes.ribbed())
TIE_BREAK = "one face per pixel: top beats wall beats log beats round beats trunk beats branches beats fronds beats tiers beats crown; a facet lies over whatever solved it"
STRAY = 3       # px: a patch of a face smaller than this is a slip of the brush, not a face (crates: strays 1, real faces from 6)


def colour_ids(frame):
    """A mark or data layer's frame (H, W, 4) -> its colour per pixel as one int, 0 where unpainted."""
    c = frame.astype(np.int64)
    return np.where(c[..., 3] > 0, (c[..., 0] << 16 | c[..., 1] << 8 | c[..., 2]) + 1, 0)


def rib_lines(frame, thing):
    """A `ribs` frame (H, W, 4) (None: no layer) on one `fronds` thing's pixels -> its line's number per pixel, 0 none; a colour on under STRAY px
    of it is a slip of the brush, no line."""
    ids, count = patches_of(np.where(thing, colour_ids(frame), 0)) if frame is not None else (np.zeros(thing.shape, int), 0)
    for k in range(1, count + 1):
        if (ids == k).sum() < STRAY:
            ids[ids == k] = 0
    return ids


def bounds_text(mask):
    """A mask's bounding box as x0-x1,y0-y1 canvas px, for messages."""
    rows, cols = np.nonzero(mask)
    return f"@x{cols.min()}-{cols.max()},y{rows.min()}-{rows.max()}"


def most_common(values):
    """The most common value."""
    found, counts = np.unique(values, return_counts=True)
    return found[counts.argmax()]


def patch_ids(masks):
    """Masks -> each pixel's patch number across all of them, 0 on none. A patch is one face's connected pixels."""
    ids, count = np.zeros(masks[0].shape, int), 0
    for mask in masks:
        labels, n = ndimage.label(mask)
        ids[mask] = labels[mask] + count
        count += n
    return ids


def patches_of(colours):
    """A mark layer's colour per pixel (H, W) int, 0 none -> (patch number per pixel, count). A patch is one
    colour's pixels, touching or not: one colour is one object (a trunk seen in pieces between fronds is one
    trunk), and two objects, touching or apart, are told apart by painting them in different colours."""
    found = np.unique(colours[colours > 0])
    ids = np.zeros(colours.shape, int)
    for k, colour in enumerate(found, 1):
        ids[colours == colour] = k
    return ids, len(found)


def marks_of(shape_, **masks):
    """A frame's marks: per shape layer (H, W) int, its colour per pixel (0 none; a bool mask is one colour),
    and swatch (H, W) north px, NaN unpainted; thick, a card's depth in px (the wall layer's thick=, sheet_reader.read). The ones not given are empty."""
    out = {n: np.zeros(shape_, int) for n in SHAPES}
    out["swatch"] = np.full(shape_, np.nan)
    out["thick"] = 0.0
    out.update(masks)
    for n in SHAPES:
        out[n] = np.asarray(out[n]).astype(int)
    return out


def principal(mask):
    """A patch's principal direction in the picture (degrees, 0 = east, 90 = up) and its aspect (>= 1)."""
    rows, cols = np.nonzero(mask)
    if len(rows) < 3:
        return 90.0, 1.0
    values, vectors = np.linalg.eigh(np.cov(np.stack([cols, -rows]).astype(float)) + np.eye(2) / 12)
    x, y = vectors[:, 1]
    return float(np.degrees(np.arctan2(y, x)) % 180), float(np.sqrt(values[1] / max(values[0], 1e-9)))

