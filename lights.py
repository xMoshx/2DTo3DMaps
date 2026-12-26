"""Each frame's main light, so an engine can stand a light where the art glows.

The main light is the frame's largest glowing blob (8-neighbour: pixel-art flames touch at corners); the other
blobs light nothing round them, their glow is the emission map's and their light on the sprite is painted. The
light stands across at the blob's mean column, `north` px behind the ground line, at its drawn height less that
north (as a pixel stands, light.caster_point()). It is an ellipsoid round the blob, not a point: each
blob pixel stands at its 3D point (x, north, up) and the light fills the ellipsoid those points fill, so a standing
flame lights up its height, a strip lying on the ground lights along it and a lone pixel is a pixel-sized ball. The
shader cuts it at the ground, counts the radius from its surface and shades from its centre. Its colour: a `light` part's whole paint averaged in linear (the part is all
light; its Glow marks only the hottest spot), else the blob's most common paint colour (sRGB).

    <sheet>[.<part>]_lights.json    {"canvas": [w, h], "ground": row, "frames": [{"x", "y", "north", "area", "color", "axes"}]}

x, y: the blob's centre in canvas px from the top-left (a pixel's centre at +0.5); north: px behind the ground
line; area: its pixels, 0 for a frame where nothing glows (the rest then 0); axes: the ellipsoid's three
semi-axes, longest first, flat [east, north, up] x 3 in px. ground: the ground line's row from the top, as the
stamp has it.
"""
import numpy as np
from scipy import ndimage

EIGHT = np.ones((3, 3), bool)   # diagonal neighbours join a blob
MIN_SEMI = 0.5                  # px: the smallest semi-axis, a pixel's half, so a lone ember is still a shape
NONE = {"x": 0.0, "y": 0.0, "north": 0.0, "area": 0, "color": [0, 0, 0], "axes": [0.0] * 9}


def main_blob(glow):
    """A frame's glow mask (H, W) bool -> the largest 8-connected blob's mask, or None when nothing glows. Equal
    sizes: the first in scan order, so a sheet bakes the same every time."""
    labels, n = ndimage.label(glow, EIGHT)
    if n == 0:
        return None
    return labels == 1 + int(np.argmax(np.bincount(labels.ravel())[1:]))


def mean_colour(rgb):
    """(N, 3) sRGB uint8 -> their mean as light adds, in linear, back to sRGB ints."""
    c = rgb.astype(np.float64) / 255
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4).mean(0)
    return [int(round(v)) for v in np.where(lin <= 0.0031308, lin * 12.92, 1.055 * lin ** (1 / 2.4) - 0.055) * 255]


def ellipsoid_axes(points):
    """(N, 3) points -> the ellipsoid they fill: its three semi-axes as rows (3, 3), longest first. A filled flat
    ellipse spreads along each of its axes with variance semi^2 / 4, so semi = 2 sqrt(variance). Painted art has no
    thickness: the thinnest axis is at least the middle one (as deep as it is wide), and every one at least
    MIN_SEMI. Signs: each axis's largest component positive (the ellipsoid is the same either way; the bake is
    stable)."""
    if len(points) < 2:
        values, vectors = np.zeros(3), np.eye(3)
    else:
        values, vectors = np.linalg.eigh(np.cov(points, rowvar=False, bias=True))
    semi = 2 * np.sqrt(np.maximum(values[::-1], 0.0))
    semi[2] = max(semi[2], semi[1])
    axes = vectors[:, ::-1].T * np.maximum(semi, MIN_SEMI)[:, None]
    return np.array([a if a[np.argmax(np.abs(a))] >= 0 else -a for a in axes])


def main_light(paint, glow, north, ground, light=False):
    """A frame (H, W, 4) uint8 and its glow mask -> its main light (the sidecar's frame entry; NONE when nothing
    glows). north: px behind the ground line, one number (the part's north= token) or an (H, W) array (its depth)
    averaged over the blob. ground: the ground line's row from the top. light: the part is all light, so its colour
    is its whole paint's."""
    blob = main_blob(glow)
    if blob is None:
        return dict(NONE)
    ys, xs = np.nonzero(blob)
    ns = np.full(len(xs), float(north)) if np.isscalar(north) else north[blob].astype(np.float64)
    at = float(ns.mean())
    axes = ellipsoid_axes(np.stack([xs + 0.5, ns, ground - (ys + 0.5) - ns], 1))
    if light:
        colour = mean_colour(paint[paint[..., 3] > 0][:, :3])
    else:
        colours, counts = np.unique(paint[blob][:, :3], axis=0, return_counts=True)
        colour = [int(c) for c in colours[np.argmax(counts)]]
    return {"x": round(float(xs.mean()) + 0.5, 3), "y": round(float(ys.mean()) + 0.5, 3), "north": round(at, 3),
            "area": int(blob.sum()), "color": colour, "axes": [round(float(v), 3) for v in axes.ravel()]}


def demo():
    """Self-checks, worked by hand."""
    paint = np.zeros((4, 6, 4), np.uint8)
    glow = np.zeros((4, 6), bool)
    glow[0, 0] = True                                   # a lone eye
    glow[1, 3], glow[2, 4], glow[3, 4] = True, True, True   # a flame joined at a corner: one blob of 3
    paint[1, 3] = paint[2, 4] = (250, 150, 60, 255)
    paint[3, 4] = (255, 240, 200, 255)
    m = main_light(paint, glow, 2, 4)
    assert m["area"] == 3 and m["x"] == round((3 + 4 + 4) / 3 + 0.5, 3) and m["y"] == 2.5
    assert m["north"] == 2.0 and m["color"] == [250, 150, 60]
    north = np.zeros((4, 6), np.float32)
    north[1, 3], north[2, 4], north[3, 4] = 3, 3, 6
    assert main_light(paint, glow, north, 4)["north"] == 4.0
    assert main_light(paint, np.zeros((4, 6), bool), 2, 4) == NONE
    paint[0, 1] = (194, 58, 28, 255)                    # unglowing flame paint: a light part's colour counts it
    assert main_light(paint, glow, 2, 4, light=True)["color"] == mean_colour(paint[paint[..., 3] > 0][:, :3])
    assert mean_colour(np.array([[255, 0, 0], [0, 0, 0]], np.uint8)) == [188, 0, 0]   # linear mean, not 128
    two = np.zeros((1, 5), bool)
    two[0, 0] = two[0, 4] = True                        # equal blobs: the first in scan order
    assert main_light(np.zeros((1, 5, 4), np.uint8), two, 1, 1)["x"] == 0.5
    # The ellipsoid: a standing column runs up, a strip lying north-south (north grows up the screen) runs north, a
    # row runs east, each 2 sqrt(variance) long, its thin axes at least MIN_SEMI; a filled disc is a ball of its
    # radius (as deep as wide); a lone pixel is a MIN_SEMI ball.
    semis = lambda m: np.array(m["axes"]).reshape(3, 3)
    col = np.zeros((8, 3), bool)
    col[2:8, 1] = True
    a = semis(main_light(np.zeros((8, 3, 4), np.uint8), col, 0, 8))
    assert abs(a[0, 2] - 2 * np.sqrt(35 / 12)) < 1e-3 and abs(a[0, 0]) < 1e-6 and abs(a[0, 1]) < 1e-6
    assert all(abs(np.linalg.norm(a[k]) - MIN_SEMI) < 1e-6 for k in (1, 2))
    lying = np.zeros((8, 3), np.float32)
    lying[2:8, 1] = 7 - np.arange(2, 8)                  # each row up the screen is 1 px further north, on the ground
    a = semis(main_light(np.zeros((8, 3, 4), np.uint8), col, lying, 8))
    assert abs(a[0, 0]) < 1e-6 and a[0, 1] > 3 and abs(a[0, 2]) < 1e-3
    row = np.zeros((2, 7), bool)
    row[1, :] = True
    a = semis(main_light(np.zeros((2, 7, 4), np.uint8), row, 0, 2))
    assert abs(a[0, 0] - 2 * np.sqrt(4)) < 1e-3 and abs(a[0, 1]) < 1e-6 and abs(a[0, 2]) < 1e-6
    yy, xx = np.mgrid[:21, :21]
    disc = (xx - 10) ** 2 + (yy - 10) ** 2 <= 64              # radius 8, standing in the (east, up) plane
    a = semis(main_light(np.zeros((21, 21, 4), np.uint8), disc, 0, 21))
    assert all(abs(np.linalg.norm(a[k]) - 8) < 0.5 for k in range(3)), np.linalg.norm(a, axis=1)
    one = np.zeros((2, 2), bool)
    one[0, 0] = True
    a = semis(main_light(np.zeros((2, 2, 4), np.uint8), one, 0, 2))
    assert np.allclose(np.abs(a).sum(0), MIN_SEMI) and np.allclose(np.abs(a).sum(1), MIN_SEMI)   # one per world axis
    print("lights.py demo ok")


if __name__ == "__main__":
    demo()
