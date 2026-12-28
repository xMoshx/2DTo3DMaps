"""Characters, and what they hold (the settings' `actors`). A character is a solid like any prop: solve.fill() solves it,
marks and all, but paint with no mark on it is not a lump, it is an upright figure (Figure): every drawn row a round about one upright axis, as
deep as it is wide and no deeper than a body is at that height (half_depths()). Its axis is the sheet's (bake.body_plane()), or that of the marked thing it rests on; the
painted Depth layer moves it, and marked things, from there. picture() is its light: the slope of that solid, leaned a little toward the
viewer (LEAN), with the paint's own detail and edges on it (detail.py).

light() is a character's glow: emission only, never a surface. The palettes painted north and height are read through are here too (palette_of();
depth.gpl, which `stand` marks are painted in; height.gpl, a plan sheet's Height).
"""

import functools
import os

import numpy as np
from scipy import ndimage

import config
import detail
import shapes
import solve


# How far a character's light leans toward the viewer, in lengths of its normal (picture()): a face stands upright, so a sun overhead
# would leave it dark. One number for every character; it moves no shadow.
LEAN = 0.6
TEXTURE = 0.05          # a character's skin is painted in big neighbour steps that are shading, not cuts: a whisper of grain
SMOOTH = 1.6, 0.8       # px, down and across: how far a figure's skin is evened out for its light, so a drawn row's jags are no ridges
# The body curve: (height above the ground line, thickness front to back), fractions of the character's height.
# Legs, torso, neck, head, crown. known limit: one curve for every actor and facing; a per-sheet scale if a bulky or
# thin character reads wrong.
BODY = np.array([(0, 0.24), (0.25, 0.24), (0.32, 0.31), (0.58, 0.31), (0.64, 0.21), (0.72, 0.28), (0.88, 0.28),
                 (1, 0.1)], np.float32)



def light(frame):
    """A character frame's semi-transparent paint, a glow: light whatever the marks say (sheet_reader.Unit.lit())."""
    return (frame[..., 3] > 0) & (frame[..., 3] < 255)


def thickness(t):
    """The body's thickness at t of its height, as a fraction of its height."""
    return np.interp(t, BODY[:, 0], BODY[:, 1]).astype(np.float32)


def runs(row):
    """A row's (W,) stretches of one value, NaN between them -> [(first column, one past the last)]."""
    ends = np.nonzero(np.r_[True, (row[1:] != row[:-1]) & ~(np.isnan(row[1:]) & np.isnan(row[:-1])), True])[0]
    return [(a, b) for a, b in zip(ends[:-1], ends[1:]) if not np.isnan(row[a])]


def half_depths(north, height, ground, held=None):
    """An actor canvas's half depth in px (H, W), 0 where nothing is drawn. north: painted_north(), NaN off the paint.
    Every stretch of a row that stands on one north is a level round about it: as deep as it is wide, never deeper than
    thickness(its height above the ground row), so a staff or an arm beside the body is as thin as it is drawn. held (H, W)
    bool: a thing in its hands, a round of its own whichever way it points: no deeper than it is tall either, so a spear drawn
    across is a stick and not a plank. height: the character's, px."""
    half = np.zeros(north.shape, np.float32)
    for y, row in enumerate(north):
        deepest = 0.5 * thickness((ground - y - 0.5) / height) * height
        for a, b in runs(row):
            r = 0.5 * (b - a)
            half[y, a:b] = min(r, deepest) * np.sqrt(1 - ((np.arange(a, b) + 0.5 - a - r) / r) ** 2)
    for x, column in enumerate(np.where(held, 0.0, np.nan).T if held is not None else ()):
        for a, b in runs(column):
            r = 0.5 * (b - a)
            half[a:b, x] = np.minimum(half[a:b, x], r * np.sqrt(1 - ((np.arange(a, b) + 0.5 - a - r) / r) ** 2))
    return half


def height_of(frame, ground):
    """How tall a character is in this frame of it, px: its top row to the ground row."""
    top = np.nonzero(frame[..., 3].any(1))[0]
    return max(1.0, float(ground - top[0]) if len(top) else 1.0)


class Figure(shapes.Upright):
    """One upright figure, or the part of it that stands on one axis: half (H, W) px, half_depths() over the canvas, whose foot is the
    ground; on (H, W) bool its own pixels."""

    def __init__(self, half, on, axis):
        self.axis, self.half, self.deep = float(axis), np.where(on, half, -1.0), float(half[on].max())
        share = ndimage.gaussian_filter(np.pad(on.astype(float), PAD), SMOOTH)
        self.smooth = np.where(np.pad(on, PAD), ndimage.gaussian_filter(np.pad(np.where(on, half, 0.0), PAD), SMOOTH) / np.maximum(share, 1e-6), 0.0)

    def _at(self, x, z):
        return len(self.half) - 1 - (z + self.axis), x

    def depth(self, x, z):
        x, up = np.broadcast_arrays(np.round(x).astype(int), np.floor(z + self.axis + 1e-6).astype(int))    # a drawn row is the slice from its lower edge up
        y = len(self.half) - 1 - up
        inside = (y >= 0) & (y < self.half.shape[0]) & (x >= 0) & (x < self.half.shape[1])
        return np.where(inside, self.half[np.where(inside, y, 0), np.where(inside, x, 0)], -1.0)

    def sight(self, part, aside=0):
        """A pixel its solid misses (the outline, the sole of a foot) stands on the front of its own row's slice."""
        front, back, on = super().sight(part, aside)
        miss = part & ~on & (self.half[:len(part)] > 0)
        drawn = len(part) - 1.0 - np.indices(part.shape)[0]
        front[miss] = np.minimum(self.axis - self.half, drawn)[miss]
        back[miss] = np.maximum(np.minimum(self.axis + self.half, drawn), front)[miss]
        return front, back, on | miss

    def skin(self, x, n, z):
        at = [v + PAD for v in np.broadcast_arrays(*self._at(x, z))]
        return np.abs(n - self.axis) - ndimage.map_coordinates(self.smooth, at, order=1, mode="constant")


PAD = 4                 # px of air round a figure's skin


def figures(half, north):
    """solve.fill()'s `body`: what stands for unmarked paint. half, north (H, W) px: how deep it is, and where it stands of its own.
    -> body(part, over): [(mask, Figure)], one for each north its paint is drawn at; over: the middle of the marked thing the part rests on, or None."""
    def body(part, over):
        stands = north if over is None else north + over - np.median(north[part])
        return [(mask, Figure(half, mask, v)) for v in np.unique(stands[part]) for mask in [part & (stands == v)]]
    return body


def solved(px, north, moved, height, ground, marks=None, data=None, held=False):
    """A character's canvas, its light off -> (solve.fill()'s _Maps, over the whole canvas). north (H, W): where each pixel stands with no mark on it
    (bake.painted_north()); moved (H, W): how much of that its Depth paint said, which moves marked things too; height: the character's, px; held: that paint is
    of a thing in its hands (`held` on the `Depth` layer: half_depths()); ground: the row its feet stand on. What is drawn under that row (a foot stepping toward you, a body lying down) is the same figure, the ground out of its way."""
    alpha = px[..., 3] > 0
    half = half_depths(np.where(alpha, north, np.nan), height, ground, alpha & (moved != 0) if held else None)
    m = solve._Maps(alpha)
    m.casts()
    under = alpha & (np.arange(len(alpha)) >= ground)[:, None]
    for rows, mask in ((slice(ground), alpha[:ground]), (slice(None), under)):
        if not mask.any():
            continue
        cut = lambda layers: {k: v[rows] if isinstance(v, np.ndarray) else {n: q[rows] for n, q in v.items()} if isinstance(v, dict) else v
                              for k, v in (layers or {}).items()}
        got = solve.fill(alpha[rows], cut(marks) or None, data=cut(data), body=figures(half[rows], north[rows]))
        shift = np.where(got.solved_as("body"), 0, moved[rows])
        for of, to in ((got.north, m.north), (got.back, m.back)):
            to[rows][mask] = (of + shift)[mask]
        for of, to in ((got.world, m.world), (got.kind, m.kind), (got.source, m.source)):
            to[rows][mask] = of[mask]
        m.shows[rows][mask] = np.where(got.shows >= 0, got.shows + len(m.things), -1)[mask]
        if got.cast is not None:
            m.cast[(slice(None), rows)][:, mask] = np.stack([got.cast[0] + shift, got.cast[1]])[:, mask]
        m.things += got.things
        m.notes += got.notes
    return m


def picture(px, m):
    """A character's picture normals (H, W, 3) from its solve m: the paint's detail leans toward the fixed LIGHT (a character's painted sun fits poorly);
    edges only where a ramp changes or the body ends, and TEXTURE grain."""
    alpha, rgb = px[..., 3] > 0, px[..., :3].astype(float)
    pic = detail.picture_normal(m.world) + (0, 0, LEAN)
    pic /= np.linalg.norm(pic, axis=-1, keepdims=True)
    return detail.edges(detail.painted(pic, rgb, alpha, detail.LIGHT), rgb, alpha, m.north, np.inf, TEXTURE)

def palette_of(gpl):
    """A palette's text -> {(r, g, b): the number each swatch's name starts with} (depth.gpl: north px, height.gpl:
    height px)."""
    table = {}
    for line in gpl.splitlines():
        p = line.split()
        try:
            table[tuple(int(v) for v in p[:3])] = int(p[3])
        except (ValueError, IndexError):
            continue
    return table


@functools.lru_cache(maxsize=None)
def height_palette():
    return palette_of(open(os.path.join(config.PALETTES, "height.gpl"), encoding="utf-8").read())


def depth_palette():
    """depth.gpl: (r, g, b) -> north px."""
    return palette_of(open(os.path.join(config.PALETTES, "depth.gpl"), encoding="utf-8").read())


def demo():
    """Self-check: a figure 32 px tall with a staff beside it, worked by hand; the same with a marked part; its light and its glow."""
    import masks

    assert depth_palette()[(242, 36, 36)] == -8
    assert abs(thickness(0.0) - 0.24) < 1e-6 and abs(thickness(1.0) - 0.1) < 1e-6 and abs(thickness(0.61) - 0.26) < 1e-3
    assert runs(np.array([np.nan, 1, 1, 2, np.nan])) == [(1, 3), (3, 4)]
    # Legs 15 px wide are as deep as the curve's legs, 0.24 of 32; a 1 px staff is as thin as drawn, both on one axis.
    body = np.zeros((32, 20, 4), np.uint8)
    body[:, 1:16] = body[:, 18:19] = (50, 50, 50, 255)
    alpha, at, none = body[..., 3] > 0, np.full((32, 20), 4.0), np.zeros((32, 20))
    m = solved(body, at, none, 32.0, 32)
    legs = 0.5 * 0.24 * 32
    assert np.allclose(m.cast[0][alpha], 4) and abs(m.cast[1][31, 8] - legs) < 0.05 and m.cast[1][31, 18] == 0.5
    assert m.north[29, 1] > m.north[29, 3] > m.north[29, 8] and abs(m.north[29, 8] - (4 - legs)) < 0.2 and abs(m.north[31, 8]) < 0.2    # round: its sides fall back
    assert abs(m.north[20, 18] - 3.5) < 0.2 and (m.shows[alpha] >= 0).all()
    pic, world = picture(body, m), m.world
    assert world[20, 1, 0] < -0.5 and world[20, 8, 1] < -0.9 and world[20, 14, 0] > 0.5 and world[0, 8, 2] > 0.7, "round, and lit from above on its head"
    assert pic[20, 8, 2] > 0.9 and abs(pic[20, 3, 0]) < abs(world[20, 3, 0]) + 0.35
    # An arm painted 4 in front is a round of its own; the body behind it is the two rounds left.
    arm = none.copy()
    arm[:, 6:9] = -4
    apart = solved(body, at + arm, arm, 32.0, 32)
    assert np.allclose(apart.cast[0][:, 6:9], 0) and apart.cast[1][31, 7] == 1.5 and len(apart.things) == 3
    # A spear held out across the body, 2 px thick, is a stick when the sheet says `held` and a slab when not; upright it is as thin either way.
    spear, across, pole = none.copy(), body.copy(), none.copy()
    spear[14:16], across[14:16], pole[:, 18] = -4, (50, 50, 50, 255), -4
    deep = [solved(across, at + spear, spear, 32.0, 32, held=h).cast[1] for h in (False, True)]
    assert deep[0][14:16].max() > 3 and deep[1][14:16].max() < 1 and np.array_equal(deep[0][16:], deep[1][16:], equal_nan=True), "a held stick is as deep as it is thick"
    assert solved(body, at + pole, pole, 32.0, 32, held=True).cast[1][16, 18] == 0.5
    # Paint under the ground line is the same figure still: no hole, no wall where the ground would cut it.
    low = solved(body, at, none, 28.0, 28)
    assert np.allclose(low.cast[0][alpha], 4) and abs(low.north[30, 8] - low.north[24, 8]) < 0.5 and np.isfinite(low.world[alpha]).all()
    # A `log` on the sheet is a log, a horse's back on its legs, and the paint with no mark is a figure still, standing on it.
    horse, rider = np.zeros((40, 40, 4), np.uint8), np.zeros((40, 40), bool)
    horse[20:30, 4:36], horse[30:40, 6:10], horse[30:40, 30:34], horse[4:20, 16:24] = ((90, 60, 40, 255),) * 4
    rider[4:20, 16:24] = True
    back, legs = np.zeros((40, 40), bool), np.zeros((40, 40), int)
    back[20:30, 4:36] = True
    legs[30:40, 6:10], legs[30:40, 30:34] = 1, 2
    m = solved(horse, np.full((40, 40), 2.0), np.zeros((40, 40)), 40.0, 40, masks.marks_of((40, 40), log=back, round=legs))
    kinds = lambda on: {solve.KINDS[k] for k in np.unique(m.kind[on])}
    assert kinds(back) == {"log"} and kinds(legs > 0) == {"round"} and kinds(rider) == {"body"}, m.notes
    assert abs(np.median(m.cast[0][rider]) - np.median((m.north + m.back)[back]) / 2) < 1, "the rider sits on the middle of its back"
    # A contact shadow (alpha 132) is light, no surface.
    body[31] = (20, 20, 40, 132)
    assert light(body)[31, 1:16].all() and not light(body)[:31].any()


if __name__ == "__main__":
    demo()
