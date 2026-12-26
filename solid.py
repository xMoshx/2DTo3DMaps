"""A tiny ray caster that draws props as real 3/4 solids.

Props are built from a few convex and round primitives in WORLD units (x east, y north
from the prop's front base line, z up) and drawn the way the camera sees them: a front
face square to the viewer at 32 px per unit, one unit north K * 32 = 16 px up the picture.
In the world the prop stands as that drawing on the one projection (x, north + height): a
solid K as deep as its model, seen by a camera 45 degrees up. Every
canvas pixel casts one ray; the nearest hit gives

  * the material (a PAL ramp and a level, from the primitive's painter),
  * its world normal, which becomes the face map (the normal of the
    solid K as deep, the one the world shadows),
  * where it stands: its depth north of the base line, packed into the face map's alpha,
    so at runtime the pixel is lit and shadowed at its real 3D point, not on the front plane,
  * how far back the solid runs behind it at that height (the back surface, traced from the
    north), so the pixel casts as the solid between the two, not as a sheet,
  * a ray straight up, so what an eave or sill covers sits a step darker (sky occlusion: the
    one piece of light that belongs to the shape, not to where the sun is).

The sheet is albedo, HD-2D style: no light is painted in. A face's colour is its material
at the painter's level whichever way it faces; the sun, the sky and world lights shade it
at runtime, and the prop's own pixels, cast at their depth,
throw its self-shadows, so they turn with the day. Levels are chosen as a south face looks under the
sky alone, and the engine's exposure makes up for it (light.Look.albedo_gain).
Painters work in canvas pixels (X, Y, y down) or world points, whichever is natural: a
front face maps 1:1 to pixels.
"""
import numpy as np

S = 32.0                      # px per world unit, across and up a front face
TILT_DEG = 45.0               # the one projection's camera
K = 0.5                       # px up the picture per px of depth north
NORTH_MAX = 2.0               # world depth the face map's alpha spans
NORTH_ZERO = 128 / 255 * NORTH_MAX   # a code spans -NORTH_ZERO .. NORTH_MAX - NORTH_ZERO, so a
                              # pixel drawn above the ground may stand south of its foot line; depth texel
                              # 128 is the ground line exactly (a zero between texels lifts every front face 1/8 px)
VIEW = np.array([0.0, 1.0, -K])          # a camera ray's direction: away from the viewer
EPS = 1e-4


def _dot(a, b):
    return np.einsum("ij,ij->i", a, b)


def _unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True).clip(1e-9)


# ================================================================ primitives ===
class Prim:
    """Something a ray can hit. `paint(hit)` -> (ramp, level): ramp a PAL name (str or
    per-pixel object array), level the ramp step: the material's albedo there, whichever way it faces."""

    def __init__(self, paint, lit=True, casts=True, leaf=False):
        self.paint, self.lit, self.casts, self.leaf = paint, lit, casts, leaf

    def hit(self, o, d, tmin):
        """(t, normal) per ray, t = inf on a miss."""
        raise NotImplementedError


class Convex(Prim):
    """Intersection of half-spaces n.p <= c."""

    def __init__(self, planes, paint, **kw):
        super().__init__(paint, **kw)
        self.n = _unit(np.array([p[0] for p in planes], float))
        self.c = np.array([p[1] for p in planes], float) / np.linalg.norm([p[0] for p in planes], axis=1)

    def hit(self, o, d, tmin):
        den = d @ self.n.T                       # (M, P)
        num = self.c[None, :] - o @ self.n.T
        par = np.abs(den) < 1e-12
        with np.errstate(divide="ignore", invalid="ignore"):
            t = num / np.where(par, 1.0, den)
        enter = np.where(den < -1e-12, t, -np.inf)
        leave = np.where(den > 1e-12, t, np.inf)
        tn = enter.max(1)
        idx = enter.argmax(1)
        tf = leave.min(1)
        ok = (tn <= tf) & ~(par & (num < 0)).any(1) & (tf > tmin)
        t = np.where(ok, np.maximum(tn, tmin), np.inf)
        return t, self.n[idx]


def box(x0, x1, y0, y1, z0, z1, paint, **kw):
    return Convex([((1, 0, 0), x1), ((-1, 0, 0), -x0), ((0, 1, 0), y1), ((0, -1, 0), -y0),
                   ((0, 0, 1), z1), ((0, 0, -1), -z0)], paint, **kw)


def hip(x0, x1, y0, y1, eave, pitch_deg, paint, fascia=0.0, ridge=None, **kw):
    """Hip roof over [x0,x1]x[y0,y1]: four slopes rising at pitch from the eave, a fascia
    board below the eave, optionally cut flat at `ridge`."""
    s, c = np.sin(np.radians(pitch_deg)), np.cos(np.radians(pitch_deg))
    pl = [((0, 0, -1), -(eave - fascia)),
          ((1, 0, 0), x1), ((-1, 0, 0), -x0), ((0, 1, 0), y1), ((0, -1, 0), -y0),
          ((0, -s, c), -s * y0 + c * eave), ((0, s, c), s * y1 + c * eave),
          ((-s, 0, c), -s * x0 + c * eave), ((s, 0, c), s * x1 + c * eave)]
    if ridge is not None:
        pl.append(((0, 0, 1), ridge))
    return Convex(pl, paint, **kw)


def rock(cx, cy, z0, rx, ry, rz, paint, seed, facets=14, jitter=0.18, **kw):
    """A faceted stone sitting on z0: random plane cuts round an ellipsoid."""
    rng = np.random.default_rng(seed)
    pl = [((0, 0, -1), -z0), ((1, 0, 0), cx + rx), ((-1, 0, 0), -(cx - rx)),
          ((0, 1, 0), cy + ry), ((0, -1, 0), -(cy - ry)), ((0, 0, 1), z0 + rz)]
    for _ in range(facets):
        v = rng.normal(size=3)
        v[2] = abs(v[2]) * 0.8 + 0.1
        v /= np.linalg.norm(v)
        n = v / np.array([rx, ry, rz])            # an ellipsoid's tangent plane normal
        n /= np.linalg.norm(n)
        centre = np.array([cx, cy, z0])
        reach = np.sqrt(  # the ellipsoid's support along n
            (n[0] * rx) ** 2 + (n[1] * ry) ** 2 + (n[2] * rz) ** 2)
        pl.append((tuple(n), n @ centre + reach * (1 - jitter * rng.random())))
    return Convex(pl, paint, **kw)


class Frustum(Prim):
    """Upright round: radius r0 at z0 to r1 at z1 about (cx, cy); cylinder, cone, tapered post."""

    def __init__(self, cx, cy, z0, z1, r0, r1, paint, caps=True, **kw):
        super().__init__(paint, **kw)
        self.cx, self.cy, self.z0, self.z1, self.r0, self.r1, self.caps = cx, cy, z0, z1, r0, r1, caps
        self.s = (r1 - r0) / (z1 - z0)

    def r(self, z):
        return self.r0 + self.s * (z - self.z0)

    def hit(self, o, d, tmin):
        ox, oy = o[:, 0] - self.cx, o[:, 1] - self.cy
        w = self.r0 + self.s * (o[:, 2] - self.z0)
        sd = self.s * d[:, 2]
        A = d[:, 0] ** 2 + d[:, 1] ** 2 - sd ** 2
        B = 2 * (ox * d[:, 0] + oy * d[:, 1] - w * sd)
        C = ox ** 2 + oy ** 2 - w ** 2
        best = np.full(len(o), np.inf)
        nrm = np.zeros_like(o)
        disc = B * B - 4 * A * C
        with np.errstate(invalid="ignore", divide="ignore"):
            sq = np.sqrt(np.maximum(disc, 0))
            for sign in (-1, 1):
                t = (-B + sign * sq) / (2 * A)
                p = o + t[:, None] * d
                ok = (disc >= 0) & (np.abs(A) > 1e-12) & (t > tmin) & (p[:, 2] >= self.z0) & (p[:, 2] <= self.z1) \
                    & (self.r(p[:, 2]) >= 0) & (t < best)
                n = np.stack([p[:, 0] - self.cx, p[:, 1] - self.cy, -self.s * self.r(p[:, 2])], 1)
                best = np.where(ok, t, best)
                nrm = np.where(ok[:, None], n, nrm)
            if self.caps:
                for z, r, nz in ((self.z1, self.r1, 1.0), (self.z0, self.r0, -1.0)):
                    t = (z - o[:, 2]) / d[:, 2]
                    p = o + t[:, None] * d
                    ok = (t > tmin) & ((p[:, 0] - self.cx) ** 2 + (p[:, 1] - self.cy) ** 2 <= r * r) & (t < best) \
                        & (np.abs(d[:, 2]) > 1e-12)
                    best = np.where(ok, t, best)
                    nrm = np.where(ok[:, None], np.array([0, 0, nz]), nrm)
        return best, _unit(nrm)


class Log(Prim):
    """A capped cylinder along any axis: from point a, direction u, length L, radius r."""

    def __init__(self, a, u, L, r, paint, **kw):
        super().__init__(paint, **kw)
        self.a, self.u, self.L, self.rad = np.array(a, float), _unit(np.array([u], float))[0], L, r

    def axial(self, p):
        return (p - self.a) @ self.u

    def hit(self, o, d, tmin):
        u, a, r = self.u, self.a, self.rad
        oa = o - a
        dp = d - (d @ u)[:, None] * u
        op = oa - (oa @ u)[:, None] * u
        A, B, C = _dot(dp, dp), 2 * _dot(op, dp), _dot(op, op) - r * r
        best = np.full(len(o), np.inf)
        nrm = np.zeros_like(o)
        disc = B * B - 4 * A * C
        with np.errstate(invalid="ignore", divide="ignore"):
            sq = np.sqrt(np.maximum(disc, 0))
            for sign in (-1, 1):
                t = (-B + sign * sq) / (2 * A)
                p = o + t[:, None] * d
                s = self.axial(p)
                ok = (disc >= 0) & (A > 1e-12) & (t > tmin) & (s >= 0) & (s <= self.L) & (t < best)
                n = (p - a) - s[:, None] * u
                best = np.where(ok, t, best)
                nrm = np.where(ok[:, None], n, nrm)
            for s0, sgn in ((0.0, -1.0), (self.L, 1.0)):
                den = d @ u
                t = (s0 - oa @ u) / den
                p = o + t[:, None] * d
                q = (p - a) - s0 * u
                ok = (t > tmin) & (_dot(q, q) <= r * r) & (t < best) & (np.abs(den) > 1e-12)
                best = np.where(ok, t, best)
                nrm = np.where(ok[:, None], sgn * u, nrm)
        return best, _unit(nrm)


class Blob(Prim):
    """An ellipsoid: centre, radii."""

    def __init__(self, c, radii, paint, **kw):
        super().__init__(paint, **kw)
        self.c, self.rr = np.array(c, float), np.array(radii, float)

    def hit(self, o, d, tmin):
        oo, dd = (o - self.c) / self.rr, d / self.rr
        A, B, C = _dot(dd, dd), 2 * _dot(oo, dd), _dot(oo, oo) - 1
        disc = B * B - 4 * A * C
        with np.errstate(invalid="ignore"):
            sq = np.sqrt(np.maximum(disc, 0))
        t = (-B - sq) / (2 * A)
        t2 = (-B + sq) / (2 * A)
        t = np.where(t > tmin, t, t2)
        ok = (disc >= 0) & (t > tmin)
        p = o + t[:, None] * d
        return np.where(ok, t, np.inf), _unit((p - self.c) / self.rr ** 2)


# ===================================================================== scene ===
class Hit:
    """What a painter sees: its own pixels only."""

    def __init__(self, X, Y, p, n):
        self.X, self.Y, self.p, self.n = X, Y, p, n
        self.x, self.y, self.z = p[:, 0], p[:, 1], p[:, 2]

    def up(self, lim=0.7):
        return self.n[:, 2] > lim


class Render:
    """A canvas w x h whose bottom row is the ground line, world x = 0 at column ox."""

    def __init__(self, w, h, ox=None, ao=1, ao_reach=0.16):
        self.w, self.h = w, h
        self.ox = w / 2.0 if ox is None else ox
        self.ao, self.ao_reach = ao, ao_reach
        self.prims = []

    def leaves(self):
        """Canvas pixels drawn by a leaf primitive (after draw)."""
        idx = [i for i, pr in enumerate(self.prims) if pr.leaf]
        return np.isin(self.which, idx) if idx else np.zeros((self.h, self.w), bool)

    def mask(self, prim):
        """Canvas pixels a primitive won (after draw)."""
        return self.which == self.prims.index(prim)

    def add(self, *prims):
        self.prims.extend(prims)
        return prims[0] if len(prims) == 1 else prims

    def px(self, x, y, z):
        """Canvas pixel (column, row) a world point lands on."""
        return int(np.floor(self.ox + x * S)), int(np.floor(self.h - (z + K * y) * S))

    def ground_rays(self):
        Y, X = np.mgrid[0:self.h, 0:self.w]
        X, Y = X.ravel(), Y.ravel()
        x = (X + 0.5 - self.ox) / S
        c = (self.h - (Y + 0.5)) / S               # z + K*y on this pixel's ray
        far = -20.0
        o = np.stack([x, np.full_like(x, far), c - K * far], 1)
        d = np.tile(_unit(VIEW[None])[0], (len(x), 1))
        return X, Y, o, d

    def trace(self, o, d, tmin, only=None):
        best = np.full(len(o), np.inf)
        which = np.full(len(o), -1)
        nrm = np.zeros_like(o)
        for i, pr in enumerate(self.prims):
            if only is not None and not only(pr):
                continue
            t, n = pr.hit(o, d, tmin)
            closer = t < best
            best = np.where(closer, t, best)
            which = np.where(closer, i, which)
            nrm = np.where(closer[:, None], n, nrm)
        return best, which, nrm

    def draw(self):
        """-> (ramp, level) canvases (ramp '' = empty), and the world normal per pixel.
        Also keeps self.north: each pixel's depth north of the base line on the floor, world
        units (the floor is drawn in plan, so a depth of y covers K * y of it), and self.back:
        the same for the solid's far side at that pixel's height (>= north)."""
        self.ramp = np.full((self.h, self.w), "", object)
        self.level = np.zeros((self.h, self.w), np.float32)
        self.normal = np.zeros((self.h, self.w, 3), np.float32)
        self.north = np.zeros((self.h, self.w), np.float32)
        self.back = np.zeros((self.h, self.w), np.float32)
        self.point = np.zeros((self.h, self.w, 3), np.float32)
        self.which = np.full((self.h, self.w), -1)
        X, Y, o, d = self.ground_rays()
        self._fill(X, Y, o, d)
        return self.ramp, self.level, self.normal

    def _fill(self, X, Y, o, d, only=None):
        """Trace these pixels' rays and paint what they hit (misses are cleared)."""
        t, which, n = self.trace(o, d, 0.0, only)
        self.ramp[Y, X], self.level[Y, X], self.normal[Y, X], self.north[Y, X], self.which[Y, X] = "", 0, 0, 0, -1
        self.back[Y, X] = 0
        self.point[Y, X] = 0
        hit = np.isfinite(t)
        X, Y, o, d, t, which, n = X[hit], Y[hit], o[hit], d[hit], t[hit], which[hit], n[hit]
        p = o + t[:, None] * d
        # sky occlusion: whatever has something just above it (under an eave, a sill)
        up, _, _ = self.trace(p + n * 2e-3, np.tile([0.0, 0.0, 1.0], (len(p), 1)), EPS, only=lambda pr: pr.casts)
        covered = up < self.ao_reach
        self.which[Y, X] = which
        self.point[Y, X] = p
        self.north[Y, X] = np.maximum(p[:, 1], 0) * K
        # The far side at this height: a ray from well north, back along -y, through a point just
        # inside the surface (a ray along a top face would graze it). The furthest solid on the
        # line, so a gap between two parts on it is filled (ponytail: fine for one prop a sheet).
        q = p - n * 2e-3
        far = np.full(len(p), 20.0)
        tb, _, _ = self.trace(np.stack([q[:, 0], far, q[:, 2]], 1), np.tile([0.0, -1.0, 0.0], (len(p), 1)), 0.0,
                              only=lambda pr: pr.casts and (only is None or only(pr)))
        self.back[Y, X] = np.maximum(np.where(np.isfinite(tb), far - tb, 0), p[:, 1]).clip(0) * K
        for i, pr in enumerate(self.prims):
            m = which == i
            if not m.any():
                continue
            r, l = pr.paint(Hit(X[m], Y[m], p[m], n[m]))
            l = np.broadcast_to(np.asarray(l, np.float32), m.sum()).copy()
            if pr.lit:
                l -= self.ao * covered[m]
            self.ramp[Y[m], X[m]] = r
            self.level[Y[m], X[m]] = l
            self.normal[Y[m], X[m]] = n[m]

    # ------------------------------------------------------------ silhouette detail --
    # A solid's outline is where its geometry ends, so on its own every edge is a ruled line.
    # Worn stone and shingles are not: a course's end block stands proud or has lost a corner,
    # a shingle butt hangs over the fascia. These edit pixels after draw(), keeping every
    # channel honest: a carved pixel is re-traced past its own solid (so whatever stands behind
    # it shows, with its own normal and depth), a grown pixel is a copy of its neighbour on the
    # solid (the same face, one pixel further out).

    def carve(self, mask):
        """Removes the masked pixels from the solids they show, revealing what lies behind."""
        Ys, Xs = np.nonzero(mask & (self.which >= 0))
        X, Y, o, d = self.ground_rays()
        at = {(y, x): k for k, (y, x) in enumerate(zip(Y, X))}
        for i in np.unique(self.which[Ys, Xs]):
            sel = self.which[Ys, Xs] == i
            k = np.array([at[(y, x)] for y, x in zip(Ys[sel], Xs[sel])])
            skip = self.prims[i]
            self._fill(X[k], Y[k], o[k], d[k], only=lambda pr, s=skip: pr is not s)

    def grow(self, mask, dx, dy, level=None):
        """Extends solids into the masked pixels by copying the pixel (dx, dy) away, which must
        be on a solid. level: overrides the copied ramp step (a shingle butt a step darker)."""
        Ys, Xs = np.nonzero(mask)
        sy, sx = Ys + dy, Xs + dx
        ok = (sy >= 0) & (sy < self.h) & (sx >= 0) & (sx < self.w)
        Ys, Xs, sy, sx = Ys[ok], Xs[ok], sy[ok], sx[ok]
        ok = self.which[sy, sx] >= 0
        Ys, Xs, sy, sx = Ys[ok], Xs[ok], sy[ok], sx[ok]
        for a in (self.ramp, self.level, self.normal, self.north, self.back, self.point, self.which):
            a[Ys, Xs] = a[sy, sx]
        if level is not None:
            self.level[Ys, Xs] = level

    def rim(self, prim, dx, dy):
        """The prim's pixels whose neighbour (dx, dy) away is not the prim: its edge on that side."""
        me = self.mask(prim)
        pad = np.pad(self.which, 1, constant_values=-1)
        nb = pad[1 + dy:1 + dy + self.h, 1 + dx:1 + dx + self.w]
        return me & (nb != self.prims.index(prim))

    def open_rim(self, prim, dx, dy):
        """Like rim(), but only where the neighbour is empty canvas: the true silhouette."""
        pad = np.pad(self.which, 1, constant_values=-1)
        nb = pad[1 + dy:1 + dy + self.h, 1 + dx:1 + dx + self.w]
        return self.rim(prim, dx, dy) & (nb < 0)

    def shift(self, m, dx, dy):
        """Mask m moved by (dx, dy), zero-filled."""
        out = np.zeros_like(m)
        ys, xs = np.nonzero(m)
        ys, xs = ys + dy, xs + dx
        ok = (ys >= 0) & (ys < self.h) & (xs >= 0) & (xs < self.w)
        out[ys[ok], xs[ok]] = True
        return out

    def jag_sides(self, prim, runs, seed, out=0.3, inward=0.25, chip=0.3, keep_rows=()):
        """Course-by-course side silhouette of a wall: each run of rows (a stone course, top-down
        (y0, y1) inclusive) stands a pixel proud, a pixel in, or flush, and a course may lose the
        pixel at its top outer corner. Only where the side is open canvas."""
        rng = np.random.default_rng(seed)
        rows = np.zeros(self.h, bool)
        for side in (-1, 1):
            edge = self.open_rim(prim, side, 0)
            for (y0, y1) in runs:
                rows[:] = False
                rows[y0:y1 + 1] = True
                rows[list(keep_rows)] = False
                e = edge & rows[:, None]
                if not e.any():
                    continue
                u = rng.random()
                if u < out:
                    self.grow(self.shift(e, side, 0) & (self.which < 0), -side, 0)
                elif u < out + inward:
                    self.carve(e)
                elif rng.random() < chip:
                    top = np.nonzero(e.any(1))[0][0]
                    self.carve(e & (np.arange(self.h)[:, None] == top))

    def tabs(self, prim, cols, below=1, level=None):
        """Hanging tabs along a solid's lower edge (shingle butts over the fascia): in the
        columns `cols` (bool per canvas column) the edge drops `below` pixels over whatever lies
        under it, copying the edge pixel (level: its ramp step instead)."""
        for _ in range(below):
            self.grow(self.shift(self.rim(prim, 0, 1) & cols[None, :], 0, 1), 0, -1, level=level)

    def bumps(self, prim, period, seed):
        """A ridge of rounded tiles: along the solid's flat top edges (runs of three or more
        top-edge pixels in one row), every `period` columns a pixel stands up."""
        top = self.open_rim(prim, 0, -1)
        flat = top & self.shift(top, 1, 0) & self.shift(top, -1, 0)
        rng = np.random.default_rng(seed)
        phase = int(rng.integers(0, period))
        cols = ((np.arange(self.w) - phase) % period) != 0
        self.grow(self.shift(flat & cols[None, :], 0, -1) & (self.which < 0), 0, 1)

    def faces(self, alpha):
        """This render's face map (art_normals) with each pixel's depth in its alpha, and a fifth
        channel: its back depth, encoded the same way (save_faces writes it as <name>_back.png)."""
        back = np.where(alpha, north_code(np.maximum(self.back, self.north)), 0)
        return np.concatenate([art_normals(self.normal, alpha, self.north), back[..., None].astype(np.uint8)], -1)


def speckle(X, Y, seed, p):
    """Deterministic per-pixel coin flips with probability p: texture specks."""
    h = (X.astype(np.uint64) * np.uint64(0x9E3779B1) + Y.astype(np.uint64) * np.uint64(0x85EBCA77)
         + np.uint64(seed) * np.uint64(0xC2B2AE3D)) & np.uint64(0xFFFFFFFF)
    h ^= h >> np.uint64(15)
    h = (h * np.uint64(0x2C1B3C6D)) & np.uint64(0xFFFFFFFF)
    h ^= h >> np.uint64(12)
    return (h & np.uint64(0xFFFF)) < p * 0x10000


# ================================================================== output ===
def resolve(ramp, level, pal):
    """(ramp, level) canvases -> RGBA, levels rounded and clamped into each ramp."""
    h, w = ramp.shape
    img = np.zeros((h, w, 4), np.uint8)
    for name in set(ramp.ravel()) - {""}:
        m = ramp == name
        cols = np.array(pal[name], np.uint8)
        idx = np.clip(np.floor(level[m] + 0.5).astype(int), 0, len(cols) - 1)
        img[m, :3] = cols[idx]
        img[m, 3] = 255
    return img


def edges(ramp, level):
    """No outlines: silhouette pixels open to the south or east step one down their
    own ramp -- the form turning into shade; the lit side keeps its colour."""
    solid = ramp != ""
    pad = np.pad(solid, 1, constant_values=False)
    level[solid & (~pad[2:, 1:-1] | ~pad[1:-1, 2:])] -= 1


def ranked(ranks, alpha):
    """Paint in five ranks of one ramp, its rim one rank down as edges() paints it: the demos' shaded test paint."""
    level = np.where(alpha, ranks, 0).astype(np.float32)
    edges(np.where(alpha, "x", ""), level)
    v = 0.28 + 0.62 * np.clip(level, 0, 4) / 4
    return np.where(alpha[..., None], np.stack([v * 200, v * 150, v * 100], -1), 0.0)


def sphere():
    """The demos' sphere worked by hand: a 60 px canvas, world radius 10 in the centre column, 40 px wide."""
    Y, X = np.mgrid[:60, :60]
    return ((X - 29.5) / 20) ** 2 + ((Y - 29.5) / (10 * np.sqrt(2))) ** 2 <= 1


def art_normals(normal, alpha, north=None):
    """Model normals -> the packed art-frame face map of the solid the
    world sees, K as deep (a normal scales by the inverse: north / K). Alpha is 0 off the prop,
    else north_code(the pixel's depth north)."""
    t = np.radians(TILT_DEG)
    n = normal * np.array([1.0, 1.0 / K, 1.0])
    n = n / np.linalg.norm(n, axis=-1, keepdims=True).clip(1e-6)
    wx, wy, wz = n[..., 0], n[..., 1], n[..., 2]
    a = np.stack([wx, wy * np.sin(t) + wz * np.cos(t), -wy * np.cos(t) + wz * np.sin(t)], -1)
    out = np.zeros(alpha.shape + (4,), np.uint8)
    out[..., :3] = np.round((a * 0.5 + 0.5) * 255).clip(0, 255)
    depth = np.zeros(alpha.shape, np.float32) if north is None else north
    out[..., 3] = np.where(alpha, north_code(depth), 0)
    return out


def north_code(north):
    """World north (units, may be negative) -> its depth code 1..255, round((north + NORTH_ZERO) / NORTH_MAX * 255)
    (0 is no paint). The one encoder of a face map's alpha, its back strip and every depth texel (bake copies the face
    codes as they are: one grid, rounded once)."""
    return np.clip(np.round((np.asarray(north) + NORTH_ZERO) / NORTH_MAX * 255), 1, 255)


REACH_MAX, EMPTY = 253, 254   # <name>_back.png blue: the furthest a slice runs, a row with no slice (detail.encode())
SOLID, FLAT = 255, 0   # <name>_back.png alpha, copied to the depth map's: flat parts never cast


def back_strip(codes):
    """What detail.encode() gives past the face map's four channels -> the <name>_back.png canvas: red the back depth; a solid's cast in
    green (its axis) and blue (its half depth); alpha SOLID."""
    back = np.zeros(codes.shape[:2] + (4,), np.uint8)
    back[..., :codes.shape[-1]], back[..., 3] = codes, SOLID
    return back


def save_faces(base, maps, solved):
    """<base>.png (unit.face_map()): the face maps of every frame side by side, as
    the bake reads them. Maps from Render.faces carry the back depth as a fifth channel,
    written to <base>_back.png (red, encoded like the face map's alpha; alpha SOLID). A tree's
    sixth and seventh, its cast's axis and half depth (solve()'s, shapes.Stack), go to that file's green and blue.
    Both carry solved, the record of what they were solved from (stamp.UNSEALED until stamp.seal)."""
    import os
    from stamp import save_png
    os.makedirs(os.path.dirname(base), exist_ok=True)
    strip = np.concatenate(maps, axis=1)
    save_png(np.ascontiguousarray(strip[..., :4]), base + ".png", solved)
    if strip.shape[-1] >= 5:
        save_png(back_strip(strip[..., 4:]), base + "_back.png", solved)


def demo():
    """Self-check: a box's front, top and a roof land where the projection says."""
    r = Render(64, 64, ox=32)
    r.add(box(-0.5, 0.5, 0.0, 1.0, 0.0, 1.0, lambda h: ("stone", 3)))
    ramp, lvl, n = r.draw()
    assert ramp[63, 32] == "stone" and n[63, 32, 1] < -0.99          # front face at the ground line
    assert ramp[63 - 32, 32] == "stone" and n[63 - 32, 32, 2] > 0.99  # top starts 32 px up
    assert ramp[63 - 32 - 15, 32] == "stone" and ramp[63 - 32 - 17, 32] == ""   # 1 u deep = 16 px
    assert r.px(0, 0, 0) == (32, 64)
    assert lvl[63 - 40, 32] == lvl[63, 32]                            # albedo: no light painted in
    assert r.north[63, 32] == 0 and abs(r.north[63 - 40, 32] - 0.25) < 0.02   # top 8 px up: 0.5 u deep
    assert abs(r.back[63, 32] - 0.5) < 0.02 and abs(r.back[63 - 40, 32] - 0.5) < 0.02  # the box runs 1 u back
    f = r.faces(ramp != "")
    assert f[63, 32, 3] == 128 and f[0, 0, 3] == 0 and f[63, 32, 4] == north_code(0.5)
    assert north_code(-NORTH_ZERO) == 1 and north_code(-0.5) < north_code(0) == 128    # south of the line
    h = round((np.sqrt(0.5) * 0.5 + 0.5) * 255)                       # the 45 degree frame: wall and
    assert tuple(f[63, 32, :3]) == (128, 255 - h, h) and tuple(f[63 - 40, 32, :3]) == (128, h, h)  # top mirror
    slope = art_normals(np.array([[[0.0, -1.0, 1.0]]]), np.ones((1, 1), bool))[0, 0, :3] / 127.5 - 1
    assert abs(slope[1] - (-2 * 0.7071 + 0.7071) / np.sqrt(5)) < 0.01   # a 45 degree roof stands half as deep: steeper
    m = np.zeros((64, 64), bool)
    m[63, 32] = True
    r.carve(m)                                                        # nothing stands behind it
    assert ramp[63, 32] == "" and r.which[63, 32] == -1
    m[:] = False
    m[62, 15] = True
    r.grow(m, 1, 0)                                                   # one pixel past the west edge
    assert ramp[62, 15] == "stone" and r.north[62, 15] == r.north[62, 16] and n[62, 15, 1] < -0.99
    print("solid.py ok")


if __name__ == "__main__":
    demo()
