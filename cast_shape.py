"""What a thing casts as when its paint cannot hold it: a closed mesh of its own, baked beside the maps (FORMAT.md, `_shape.json`).

A caster is its drawn paint stood in depth (the depth or body map), which holds one solid a sightline. A crown of long leaves
spreads all round its middle and most of it is not drawn, so its paint only says what the shape is like, and the shape casts in
its place: the body map marks that paint as casting nothing (bake.prop_depth `shaped`).

One recipe a mark, RECIPES: (the thing, its unit's data) -> a mesh. Today `fronds` with `ribs` lines: arch(). Nothing here knows
a sheet by name; what differs between two shapes is measured off their paint, or said by the mark's own User Data (PARAMS).

Frame: px, x from the canvas's left, north behind the ground line, up over the ground. The camera draws a point at north + up.
"""
import dataclasses

import numpy as np
from scipy import ndimage
from scipy.optimize import differential_evolution, least_squares

import masks
import shapes
import user_data

# What the `ribs` layer's User Data may say of the crown its lines stand for: token -> may it be 0. Unsaid, the paint says it.
PARAMS = {"count": False,    # how many leaves stand round the middle (as many as there are lines)
          "deep": False,     # its depth front to back for its width (shapes.CROWN_DEEP, a `crown`'s)
          "width": False,    # px across a leaf at its widest (as drawn)
          "droop": True,     # px its tips hang under its highest ring (as the lines do)
          "dip": True}       # px its middle lies under that ring (as the lines do)

REACH = 28.0        # px: the reach of the crowns the limits below were set on; every one of them grows with a crown's own
RINGS = 14          # cross-sections along a leaf
THICK = 1.5         # px a leaf is thick at its rib
FALL = 0.35         # px a leaf's edge lies under its rib, a px out
TIP = 0.35          # a leaf's width at its tip for its width before it
SIDE_ON = 0.5       # a line that runs this much of the widest one's way across shows its leaf's width; one that comes at you does not
LEAN = 0.8          # a drawn leaf's half width counts its hanging side: this much of it is its width seen from above


@dataclasses.dataclass
class Arch:
    """Leaves out of one middle, over a ring and down: the outer side of a donut whose hole is filled by a bump. px.
    ring: how far out the highest ring runs; out: how much further the leaves reach at most; tall: the ring's height over the
    middle's foot; middle: the bump's height for the ring's; end: where a tip is, radians round the donut's tube (pi/2 the
    ring, pi its widest); turn: the first leaf's way; x, y: the middle's foot as the camera draws it, from hub; deep: PARAMS."""
    ring: float
    out: float
    tall: float
    middle: float
    end: float
    turn: float
    x: float
    y: float
    deep: float

    def path(self, m, end=None):
        """m points along a leaf, middle to tip -> (its way out, its height over the middle's foot); end: (N, 1) tips of its own
        for N leaves -> (N, m) each."""
        k = max(int(m * 0.45), 2)
        r = np.linspace(0, self.ring, k)
        t = np.pi / 2 + ((self.end if end is None else end) - np.pi / 2) * np.linspace(0, 1, m - k + 1)[1:]
        q = r / self.ring
        rise = self.middle + (1 - self.middle) * q * q * (3 - 2 * q)
        inner = lambda v: np.broadcast_to(v, t.shape[:-1] + v.shape)
        return (np.concatenate([inner(r), self.ring - self.out * np.cos(t)], -1),
                self.tall * np.concatenate([inner(rise), np.sin(t)], -1))


def _even(line, n):
    """n points evenly along a line, its hand-drawn steps smoothed out."""
    run = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
    fine = np.linspace(0, run[-1], max(int(2 * run[-1]) + 1, 3))
    x, y = (ndimage.gaussian_filter1d(np.interp(fine, run, line[:, k]), 3, mode="nearest") for k in (0, 1))
    return np.stack([np.interp(np.linspace(0, run[-1], n), fine, v) for v in (x, y)], 1)


def widths(part, lines, bins=20):
    """Half a leaf's width in px at bins steps from the middle to the tip: how far its paint reaches from its line, over the
    lines drawn side-on (SIDE_ON)."""
    paths = [_even(line, 4 * bins) for line in lines]
    at = np.argwhere(part)[:, ::-1] + 0.5
    away = np.array([np.linalg.norm(at[:, None] - p, axis=-1) for p in paths])          # (lines, px, points)
    owner, across = away.min(-1).argmin(0), np.array([abs(line[-1][0] - line[0][0]) for line in lines])
    out = []
    for k in np.nonzero(across >= SIDE_ON * across.max())[0]:
        mine = away[k][owner == k]
        w = np.zeros(bins)
        np.maximum.at(w, mine.argmin(1) * bins // (4 * bins), np.minimum(mine.min(1), 0.3 * REACH) + 0.5)
        out.append(w)
    return ndimage.gaussian_filter1d(np.mean(out, 0), 1.5, mode="nearest") * LEAN


def _half(width, r):
    """Half the leaf's width at each point of its path, r out from the middle: narrower at the tip, a wedge at the middle, where
    the leaves meet with no hole."""
    s = np.linspace(0, 1, len(r))
    w = np.interp(s, np.linspace(0, 1, len(width)), width) * np.interp(s, [0, 0.88, 1], [1, 1, TIP])
    return np.minimum(w, 0.95 * r + 0.3)


def fit(part, lines, middle, said):
    """The Arch whose leaves, spread evenly, look most like the drawn ones through the camera -> (Arch, how many leaves, half
    widths). Two steps. The path: every line is one leaf of the same crown going its own way and ending where it ends
    (least squares over the lines). The place: that crown with its leaves spread evenly, turned and moved until its picture
    and the paint lie closest. said: {PARAMS name: px or ratio}, each kept as said in both."""
    drawn = [(_even(line, 24) - middle) * (1, -1) for line in lines]                     # east, drawn up
    tips, n = np.array([d[-1] for d in drawn]), len(lines)
    big = max(np.abs(tips[:, 0]).max(), 0.5 * np.linalg.norm(tips, axis=1).max(), 1.0) / REACH     # this crown's size for the limits'
    drawn, tips = [d / big for d in drawn], tips / big
    deep, width = said.get("deep", shapes.CROWN_DEEP), widths(part, lines)
    if "width" in said:
        width = width * said["width"] / 2 / width.max()

    def arch(p, end, turn=0.0):
        a = Arch(*p[:4], end, turn, p[4], p[5], deep)
        if "droop" in said:                                                             # the tip that far under the ring
            a.tall = max(a.tall, said["droop"] / big / 1.9)
            a.end = np.pi - np.arcsin(1 - said["droop"] / big / a.tall)
        if "dip" in said:
            a.middle = 1 - min(said["dip"] / big / a.tall, 1)
        return a

    lined = np.array(drawn)                                                             # (lines, 24, 2)

    def misses(p):
        ends, way = p[6 + n:, None], p[6:6 + n, None]
        a = arch(p, 2.9)
        r, h = a.path(40, ends)
        q = np.stack([a.x + r * np.cos(way), a.y + deep * r * np.sin(way) + h], -1)
        far = ((lined[:, :, None] - q[:, None]) ** 2).sum(-1).min(-1)
        out = [np.sqrt(far + 1e-12).ravel() / np.sqrt(lined.shape[1]), 0.5 * np.linalg.norm(lined[:, -1] - q[:, -1], axis=-1)]
        # Weak wishes, for what the lines leave open: a filled middle, over where the lines meet, tips past the widest ring.
        return np.concatenate(out + [[1.5 * (p[3] - 0.8), 0.2 * p[4], 0.25 * (p[5] + p[2] * p[3])], 0.5 * (p[6 + n:] - 2.9)])

    low = np.r_[5, 6, 4, 0.55, -4, -22, np.full(n, -9.0), np.full(n, 1.8)]
    high = np.r_[20, 24, 26, 1.15, 4, 4, np.full(n, 9.0), np.full(n, 3.5)]
    best = min((least_squares(misses, np.r_[0.42 * REACH, 0.55 * REACH, tall, 0.8, 0, -0.8 * tall,
                                            np.arctan2((tips[:, 1] + droop) / deep, tips[:, 0]), np.full(n, 2.9)],
                              bounds=(low, high), max_nfev=40) for tall, droop in ((9, 3), (15, 9))), key=lambda o: o.cost)
    p, end, count = best.x, np.median(best.x[6 + n:]), int(said.get("count", n))

    # The place, against the paint, on a grid of this crown's own px round it.
    room = 6
    rows, cols = np.nonzero(part)
    y0, x0 = rows.max() + room, cols.min() - room
    paint = np.pad(part[rows.min():rows.max() + 1, cols.min():cols.max() + 1], room)[::-1]
    off = ndimage.distance_transform_edt(~paint)
    far = np.hypot(*paint.shape)

    def placed(v):
        q = np.r_[p[:2], p[2] * v[0], p[3], p[4] + v[3], p[5] + p[2] * p[3] * (1 - v[0]) + v[4]]          # taller: its foot stays
        a = arch(q, min(end + v[1], 3.5), v[2])
        return dataclasses.replace(a, ring=a.ring * big, out=a.out * big, tall=a.tall * big, x=a.x * big, y=a.y * big)

    def miss(v):
        at = leaves(placed(v), count, width, np.linspace(-1, 1, 5), 40).reshape(-1, 3)
        x = np.floor(at[:, 0] + middle[0] - x0).astype(int)
        y = np.floor(at[:, 1] + at[:, 2] + y0 + 1 - middle[1]).astype(int)
        inside = (x >= 0) & (x < paint.shape[1]) & (y >= 0) & (y < paint.shape[0])
        shown = np.zeros(paint.shape, bool)
        shown[y[inside], x[inside]] = True
        if not shown.any():
            return far
        over = np.where(inside, off[np.clip(y, 0, paint.shape[0] - 1), np.clip(x, 0, paint.shape[1] - 1)],
                        room + np.maximum(np.maximum(-x, x - paint.shape[1] + 1), np.maximum(-y, y - paint.shape[0] + 1)))
        return np.minimum(ndimage.distance_transform_edt(~shown)[paint], 12 * big).mean() \
            + np.minimum(over, 16 * big).mean() + 0.02 * abs(v[4]) * big

    place = differential_evolution(miss, [(1, 1.25), (0, 0.35), (0, 2 * np.pi / count), (-4, 4), (-6, 2)], seed=1, popsize=8,
                                   maxiter=30, polish=False)
    return placed(place.x), count, width, place.fun


def leaves(a, count, width, across, m):
    """The leaves as (count, across, m, 3) points round the middle's foot: across, places from edge (-1) over the rib (0) to edge
    (1). A leaf bends round with the ring and its edges lie under its rib."""
    r, h = a.path(m)
    half, u = _half(width, r), np.asarray(across, float)[:, None]
    way = a.turn + 2 * np.pi * np.arange(count)[:, None, None] / count + u * half / np.maximum(r, 0.6)
    x, north = a.x + r * np.cos(way), a.deep * r * np.sin(way)
    return np.stack([x, north, np.broadcast_to(a.y + h - FALL * np.abs(u) * half, x.shape)], -1)


def _tube(rings, close):
    """Closed rings of points (m, k, 3) -> triangles (indices) between each two, and with close a fan over both ends."""
    m, k = rings
    i, j = np.meshgrid(np.arange(m - 1), np.arange(k), indexing="ij")
    a, b, c, d = i * k + j, i * k + (j + 1) % k, (i + 1) * k + j, (i + 1) * k + (j + 1) % k
    tri = [np.stack([a, c, b], -1).reshape(-1, 3), np.stack([b, c, d], -1).reshape(-1, 3)]
    if close:
        fan = np.stack([np.zeros(k - 2, int), np.arange(1, k - 1), np.arange(2, k)], -1)
        tri += [fan, fan[:, ::-1] + (m - 1) * k]
    return np.concatenate(tri)


def arch(part, frame, axis, seat, said):
    """RECIPES' `fronds`: long leaves drawn with a `ribs` line each, part their pixels, frame the `ribs` layer's; axis the north of
    what they stand on, seat (its top, half its width there), up from the ground -> (points (N, 3), triangles (T, 3), a note), None
    with no lines. Every leaf is a closed tube of four edges; the middle is a closed bump, solid down onto what carries it."""
    ribs = masks.rib_lines(frame, part)
    if not ribs.any():
        return None
    lines, middle = shapes.rib_paths(ribs)
    a, count, width, miss = fit(part, lines, middle, said)
    foot = np.array([middle[0], axis, len(part) - middle[1] - axis])
    edge = leaves(a, count, width, (-1, 0, 1), RINGS)
    under = edge[:, 1] - (0, 0, THICK)
    points, triangles, at = [], [], 0
    for ring in np.stack([edge[:, 0], edge[:, 1], edge[:, 2], under], 2):                  # (m, 4, 3) a leaf
        points.append(ring.reshape(-1, 3) + foot)
        triangles.append(_tube(ring.shape[:2], True) + at)
        at += len(points[-1])
    top, stem = seat
    r = np.linspace(0, min(stem, a.ring), 4)
    q = r / a.ring
    h = a.y + a.tall * (a.middle + (1 - a.middle) * q * q * (3 - 2 * q))
    down = min(top - 1 - foot[2], h[-1] - THICK)
    way = np.linspace(0, 2 * np.pi, 12, endpoint=False)
    bump = np.stack([np.stack([a.x + s * np.cos(way), a.deep * s * np.sin(way), np.full(12, z)], -1)
                     for s, z in [*zip(np.maximum(r, 1e-3), h), (r[-1], down)]])
    points.append(bump.reshape(-1, 3) + foot)
    triangles.append(_tube(bump.shape[:2], True) + at)
    points = np.concatenate(points)
    points[:, 2] = np.maximum(points[:, 2], 0)                                          # nothing hangs into the ground
    return points, np.concatenate(triangles), \
        f"casts as {count} leaves round {masks.where(part)}: reach {a.ring + a.out:.0f} px, tips {a.tall * (1 - np.sin(a.end)):.0f} under the ring, {miss:.1f} px off the paint"


RECIPES = {"fronds": ("ribs", arch)}        # a mark -> (the data layer that says its shape, the recipe); the layer's tokens are PARAMS


def said(tokens):
    """The parameters a recipe layer's User Data gives -> {name: value}."""
    out = {k: user_data.number(tokens, k, None, zero=zero) for k, zero in PARAMS.items()}
    out = {k: v for k, v in out.items() if v is not None}
    if out.get("count", 3) != int(out.get("count", 3)) or out.get("count", 3) < 3:
        raise ValueError(f"count={out['count']:g}: whole leaves, 3 or more")
    return out


def packed(meshes):
    """One frame's meshes [(points, triangles, note)] -> the sidecar's frame: flat lists, points to 1/100 px."""
    points, triangles, at = [], [], 0
    for p, t, _ in meshes:
        points.append(p)
        triangles.append(t + at)
        at += len(p)
    return {"points": np.round(np.concatenate(points), 2).ravel().tolist() if points else [],
            "triangles": np.concatenate(triangles).ravel().tolist() if triangles else []}


def closed(triangles):
    """Whether every edge is shared by exactly two triangles."""
    edges = np.sort(np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]]), 1)
    return (np.unique(edges, axis=0, return_counts=True)[1] == 2).all()


def drawn_crown(size=1.0):
    """A made-up crown for the checks: five leaves through the camera -> (paint, `ribs` frame)."""
    a = Arch(11 * size, 15 * size, 14 * size, 0.85, 2.8, 0.4, 0, -12 * size, 0.75)
    s = int(90 * size)
    paint, frame = np.zeros((s, s), bool), np.zeros((s, s, 4), np.uint8)
    for u, on in ((np.linspace(-1, 1, 15), paint), ((0,), None)):
        at = leaves(a, 5, np.full(20, 3.0 * size), u, 200)
        x, y = np.floor(at[..., 0] + s / 2).astype(int), np.floor(s / 2 - at[..., 1] - at[..., 2]).astype(int)
        if on is not None:
            on[y, x] = True
        else:
            for k in range(5):
                keep = 25                                                               # apart from the others' starts
                frame[y[k, 0, keep:], x[k, 0, keep:]] = (40 * k + 40, 10, 10, 255)
    return paint, frame


def demo():
    """Self-check on a made-up crown at two sizes: closed, even, seated, close to its paint, and every parameter kept."""
    for size in (1.0, 1.6):
        paint, frame = drawn_crown(size)
        points, triangles, note = arch(paint, frame, 4.0, (30.0 * size, 3.0 * size), {})
        assert closed(triangles) and points[:, 2].min() >= 0, note
        assert len(points) == 5 * 4 * RINGS + 5 * 12
        assert float(note.rsplit(", ", 1)[1].split()[0]) < 3 * size, note
        assert abs(points[:, 2].min() - 0) >= 0 and abs(points[-12:, 2] - (30 * size - 1)).max() < 1e-6      # onto its stem
    kept = arch(paint, frame, 4.0, (48.0, 5.0), said({"count=9", "deep=1", "width=4", "droop=20", "dip=0"}))[0][:9 * 4 * RINGS].reshape(9, RINGS, 4, 3)
    rib = kept[:, :, 1]
    assert abs((rib[:, :, 2].max(1) - rib[:, -1, 2]) - 20).max() < 1                      # droop
    assert np.ptp(rib[:, 0, 2]) < 1e-6 and abs(rib[0, 0, 2] - rib[0, :, 2].max()) < 0.2     # no dip
    assert abs(np.linalg.norm(kept[:, :, 0] - kept[:, :, 2], axis=-1).max() - 4) < 0.3    # width
    reach = np.linalg.norm(rib[:, -1, :2] - rib[:, 0, :2], axis=1)
    assert np.ptp(reach) < 1e-6                                                         # as deep as wide
    assert arch(paint, np.zeros_like(frame), 4.0, (48.0, 5.0), {}) is None               # no lines: no shape of its own
    for bad in ("count=2", "count=4.5", "deep=0"):
        try:
            said({bad})
            assert False, bad
        except ValueError:
            pass


if __name__ == "__main__":
    demo()
    print("cast_shape.py demo ok")
