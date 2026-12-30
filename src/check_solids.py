"""Do a frame's maps hold the solids they were made from?

A mark builds a solid (shapes.Solid) and every map is read off it, but an engine only ever gets the maps. mismatch_note() casts both on the
ground at a few suns and says where the two shadows part: a solid the maps cannot hold, or a pixel that took another's slice.
Only an upright solid can part from its maps: any other is stored as its own pixels see it. formula_paint() is the paint no solid stands
behind yet, where a formula still writes the maps.

side_view() draws the same matter as you would see it from the side: the picture to judge a solid by (face_maps.py's `side` row).

    python src/check_solids.py                          # demo(): the self-check
    python src/check_solids.py <folder or sheet> ...    # every prop there: what the check measures, and the bare paint by what solved it
"""

import numpy as np
from scipy import ndimage

import blocks
import shapes

SUNS = ((1.0, 0.1, 0.36), (-1.0, 0.1, 0.36), (0.5, -0.5, 0.5), (-0.3, -0.8, 1.5))    # toward each (east, north, up): two low ones, half way up, high
FINE = 3            # samples a px of height: under a low sun a px of it is nearly three of shadow
NEAR = 1            # px: the two shadows' edges may be this far apart
APART = 0.05        # ... and more of the shadow than this share past that is told; under it a thing hides a little of another's back
AIR = 40, 40, 48    # side_view()'s ground, face_maps.BG
LEAST = 12          # ... if it is this many px at least: a smaller patch does not show


def _ground(matter, sun):
    """Matter in columns down the sun's ray onto the ground -> a (H, W) bool shadow each, over the same ground. matter: a list of spans,
    each (x, height, from north, to north, the row it is drawn on) px."""
    down = [(np.floor(x - sun[0] / sun[2] * z).astype(int), *(np.floor(n - sun[1] / sun[2] * z).astype(int) for n in (n0, n1)))
            for x, z, n0, n1, _ in matter]
    cols, lows, highs = (np.concatenate(v) for v in zip(*down))
    if not len(cols):                                                  # it lies flat on the ground
        return [np.zeros((1, 1), bool)] * len(matter)
    west, south = cols.min() - NEAR - 1, lows.min() - NEAR - 1
    h, w = highs.max() - south + NEAR + 3, cols.max() - west + NEAR + 2
    out = []
    for col, lo, hi in down:
        at = lambda row: np.bincount((row - south) * w + col - west, minlength=h * w)
        out.append((at(lo) - at(hi + 1)).reshape(h, w).cumsum(0) > 0)
    return out


def _join(spans):
    return [np.concatenate(v) for v in zip(*spans)] if spans else [np.zeros(0)] * 5


def _slices(m, on):
    """What the pixels on cast from the body map: each the slice on its row, a wall's open top as high as it stands."""
    axis, half = m.cast
    on = on & np.isfinite(axis) & (half > 0)
    y, x = np.nonzero(on)
    tall = np.where(blocks.stands_tall(m.alpha, m.north, axis, half, m.solved_as("body")), half, 0)[on]
    out = []
    for i in range(int(np.ceil(FINE * (1 + tall.max()))) if len(y) else 0):
        z = m.drawn[y, x] - axis[y, x] + (i + 0.5) / FINE
        k = (z >= 0) & (i < FINE * (1 + tall))
        out.append((x[k] + 0.5, z[k], (axis - half)[y, x][k], (axis + half)[y, x][k], y[k]))
    return out


def _slabs(m):
    """What the rest of the paint casts from the depth map: its front to its back along the sightline, of a shell those two alone."""
    plain = m.alpha if m.cast is None else m.alpha & ~np.isfinite(m.cast[0])
    out = []
    for t in np.linspace(0, 1, 13):
        y, x = np.nonzero(plain & (~m.hollow | (t in (0, 1))))
        n = np.minimum(m.north + t * (m.back - m.north), m.drawn)[y, x]
        out += [(x + 0.5, m.drawn[y, x] - n + up, n, n, y) for up in (0.25, 0.75)]
    return out


def _solids(m):
    """The upright solids themselves, what no pixel shows of them too."""
    (h, w), out = m.alpha.shape, []
    X, up = (v.ravel() for v in np.meshgrid(np.arange(w).astype(float), (np.arange(h * FINE) + 0.5) / FINE))
    for thing in m.things:
        if isinstance(thing, shapes.Upright):
            axis = thing.at(X)
            Z = up - axis                                               # the heights _slices() samples a drawn row at
            half = np.where(Z >= 0, thing.depth(X, np.maximum(Z, 0)), -1)
            k = half >= 0
            out.append((X[k] + 0.5, Z[k], (axis - half)[k], (axis + half)[k], h - 1 - up[k]))
    return out


def shadows(m):
    """A frame's solve (solve._Maps) -> [(the solids' shadow, all the maps cast, what the solids' own pixels cast)], one a sun."""
    upright = np.array([isinstance(t, shapes.Upright) for t in m.things] + [False])
    if m.cast is None or not upright.any():
        return []
    own, rest = _slices(m, m.alpha & upright[m.shows]), _slices(m, m.alpha & ~upright[m.shows])
    spans = [_join(s) for s in (_solids(m), own + rest + _slabs(m), own)]
    return [_ground(spans, sun) for sun in SUNS]


def shadow_difference(m):
    """-> (px of the solids' shadow the maps leave out, px their pixels cast that no solid does, the shadow's px), all suns together."""
    grown = lambda s: ndimage.binary_dilation(s, np.ones((3, 3)), iterations=NEAR)
    out = np.zeros(3, int)
    for true, held, own in shadows(m):
        out += [(true & ~grown(held)).sum(), (own & ~grown(true)).sum(), true.sum()]
    return tuple(int(v) for v in out)


def mismatch_note(m):
    """solve()'s note when a frame's maps do not hold its solids."""
    missing, extra, whole = shadow_difference(m)
    says = [f"{n / max(whole, 1):.0%} of it {what}" for n, what in ((missing, "is missing"), (extra, "comes from no solid"))
            if n > max(APART * whole, LEAST * len(SUNS))]
    return [f"warning the maps' shadow is not the solids': {', '.join(says)}"] if says else []


def _points(meshes):
    """Closed meshes [(points (x, north, up), triangles, ...)] px -> points all over the skin the east sees, half a px apart at most."""
    out = [np.zeros((0, 3))]
    for points, triangles, *_ in meshes:
        a, b, c = (np.asarray(points, float)[np.asarray(triangles)[:, i]] for i in range(3))
        faces = np.abs(np.cross(b - a, c - a)[:, 0]) > 1e-6                  # not edge-on
        a, b, c = a[faces], b[faces], c[faces]
        steps = np.ceil(2 * np.max([np.linalg.norm(v, axis=1) for v in (b - a, c - a, c - b)], 0)).astype(int) + 1
        for k in np.unique(steps):
            on, (i, j) = steps == k, np.mgrid[:k + 1, :k + 1].reshape(2, -1)
            u, v = ((w[i + j <= k][:, None, None] + 1 / 3) / (k + 1) for w in (i, j))
            out.append((a[on] + u * (b - a)[on] + v * (c - a)[on]).reshape(-1, 3))
    return np.concatenate(out)


def side_view(rgb, m, meshes=()):
    """What casts, seen straight from the east: north to the right, the ground at the foot -> (H, W, 3) uint8, W the frame's, on what stands
    there most in the middle. Each spot shows the paint of what is nearest, darker the further away; what only a mesh holds, the mean
    colour of its height. rgb: the frame's paint; m: its alpha, drawn, north, back, cast and hollow (a solve._Maps, or the same by name);
    meshes: shadow_mesh.py's."""
    h, w = m.alpha.shape
    img = np.tile(np.array(AIR, np.uint8), (h, w, 1))
    x, z, n0, n1, y = _join((_slices(m, m.alpha) if m.cast is not None else []) + _slabs(m))
    long = np.maximum(np.ceil(2 * (n1 - n0)).astype(int), 1)
    own, step = np.repeat(np.arange(len(x)), long), np.arange(long.sum()) - np.repeat(np.cumsum(long) - long, long)
    skin = _points(meshes)
    x, n, z, row = (np.r_[a, b] for a, b in ((x[own], skin[:, 0]), (n0[own] + (step + 0.5) / long[own] * (n1 - n0)[own], skin[:, 1]),
                                             (z[own], skin[:, 2]), (y[own], np.full(len(skin), -1))))
    if not len(x):
        return img
    mean = np.array([rgb[r][m.alpha[r]].mean(0) if m.alpha[r].any() else (np.nan,) * 3 for r in range(h)])
    shown = np.nonzero(m.alpha.any(1))[0]
    mean = mean[shown[np.abs(np.arange(h)[:, None] - shown).argmin(1)]]
    axis = np.nanmedian(m.cast[0]) if m.cast is not None and np.isfinite(m.cast[0]).any() else np.median(n)
    colour = np.where((row < 0)[:, None], mean[np.clip(h - 1 - z - axis, 0, h - 1).astype(int)], rgb[row.astype(int), np.clip(x, 0, w - 1).astype(int)])
    c, r = np.floor(n - axis + w / 2).astype(int), h - 1 - np.floor(z).astype(int)
    order = np.argsort(x, kind="stable")
    order = order[((c >= 0) & (c < w) & (r >= 0) & (r < h))[order]]           # deeper than the frame is wide: cut off
    dark = 0.5 + 0.5 * (x - x.min()) / max(np.ptp(x), 1e-6)
    img[r[order], c[order]] = np.clip(colour * dark[:, None], 0, 255)[order]
    return img


def formula_paint(m):
    """(H, W) bool: the paint whose maps a formula wrote, with no solid to read them off."""
    return m.alpha & (m.shows < 0)


def main(roots):
    """The table of the module docstring, over every non-floor prop frame under roots."""
    import collections
    import contextlib
    import io

    import bake
    import solve
    import sheet_reader

    total, kinds, paint, worst = np.zeros(3, int), collections.Counter(), 0, []
    for path in bake.sheets(roots):
        if not sheet_reader.is_prop(path):
            continue
        with contextlib.redirect_stdout(io.StringIO()):
            units = [u for part in sheet_reader.baked_parts(path) if (u := sheet_reader.read(path, part)) is not None and not (u.plan or u.light or u.smoke)]
        for u in units:
            for i, frame in enumerate(u.surface()):
                m = solve.fill(frame[..., 3] > 0, u.marks[i], data={k: layer[i] for k, layer in (u.data or {}).items()})
                found, off = shadow_difference(m), formula_paint(m)
                total += found
                paint += int(m.alpha.sum())
                kinds.update(solve.KINDS[k] for k in m.kind[off])
                worst.append((max(found[:2]) / max(found[2], 1), f"{bake.sheet_name(path)}{'.' + u.part if u.part else ''} frame {i + 1}", found))
    for share, name, (missing, extra, whole) in sorted(worst, reverse=True)[:12]:
        print(f"{share:6.1%}  {name}: {missing} px missing, {extra} from no solid, of {whole}")
    print(f"{len(worst)} frames: {total[0] / max(total[2], 1):.2%} of the solids' shadow missing, {total[1] / max(total[2], 1):.2%} from no solid")
    print(f"paint no solid stands behind yet: {sum(kinds.values())} of {paint} px: " + ", ".join(f"{k} {n}" for k, n in kinds.most_common()))


def demo():
    """A tree's maps hold it; the same maps with their slices too thin, or too deep, are told."""
    import masks
    import solve

    Y, X = np.mgrid[:70, :60]
    crown, post = (X - 30) ** 2 + (Y - 24) ** 2 <= 18 ** 2, (abs(X - 30) <= 4) & (Y >= 36)
    alpha = crown | post
    marks = masks.marks_of(alpha.shape, trunk=post & ~crown, crown=crown)
    m = solve.fill(alpha, marks)
    missing, extra, whole = shadow_difference(m)
    assert whole > 1000 and max(missing, extra) < 0.02 * whole and not mismatch_note(m), (missing, extra, whole)
    assert not formula_paint(m).any() and not any("shadow" in n for n in m.notes)
    half = m.cast[1].copy()
    m.cast[1] = half * 0.4
    assert "is missing" in mismatch_note(m)[0]
    m.cast[1] = half * 2
    assert "comes from no solid" in mismatch_note(m)[0]
    m.cast[1] = half
    paint = np.where(crown[..., None], (40, 160, 40), (120, 80, 40))
    seen = side_view(paint, m)
    there = (seen != AIR).any(-1)
    wide = there.sum(1)
    assert (there == there[:, ::-1]).all() and abs(wide.max() - shapes.CROWN_DEEP * 37) <= 3, wide.max()    # even, as deep as it is
    assert seen[wide.argmax(), 30, 1] > seen[wide.argmax(), 30, 0] and seen[-1, 30, 0] > seen[-1, 30, 1]                    # green over brown
    arm = np.array([(x, m.cast[0][crown][0] + n, z) for x in (28, 32) for n in (0, 25) for z in (30, 33)], float)      # a beam to the back
    assert (side_view(paint, m, [(arm, [(0, 2, 3), (4, 6, 7)])]) != AIR).any(-1)[70 - 32, 52]
    sack = np.hypot((X - 30) / 20, (Y - 50) / 15) <= 1                  # a lump is stored as its own pixels see it: nothing to part
    m = solve.fill(sack)
    assert shadows(m) == [] and not formula_paint(m).any() and len(m.things) == 1


if __name__ == "__main__":
    import sys
    main(sys.argv[1:]) if len(sys.argv) > 1 else demo()
