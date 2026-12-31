"""A sprite lit by its maps, with no engine: one sun and a sky, the shadow it casts on the ground, the one it casts on itself.
It is what a shader does with the maps, one plain function a step, so it is also the page to write a shader from:

    unpack_normal, world_normal     the normal map: a texel -> the way the surface faces in the world
    caster_point                    the depth map: a drawn pixel -> where it stands
    self_shadow                     a pixel's ray to the sun through the sheet's own depth (slab_march) or body map (body_march)
    relief_triangles, cast_map      the maps as a mesh, moved along the light onto the ground: the height of what shades each spot
    visibility                      that map read with a soft edge
    ContactMap, ao                  the dark where a thing touches the ground
    shade                           all of it, over a ground

World axes: x east, y north (away from the viewer), z up, PPU art px a unit; the picture shows a point at (x, y + z).
The numbers come from LOOK: how the maps are written, which is 2DTo3DMaps' own, and how the light is drawn, a plain look here. An
engine that lights the same maps hands its own in (use()), so its look can be measured without it.
"""
import dataclasses
import json
import os

import numpy as np
from scipy import ndimage

import bake
import raycaster
import sheet_reader


@dataclasses.dataclass
class Look:
    """What the light needs to know: first how the maps are written, then how it is drawn. Lengths in world units."""
    ppu: float = bake.PPU
    north_max: float = raycaster.NORTH_MAX                 # what a depth byte spans ...
    north_zero: float = raycaster.NORTH_ZERO               # ... and what is taken off it
    tilt_sin: float = float(np.sin(np.radians(raycaster.TILT_DEG)))
    tilt_cos: float = float(np.cos(np.radians(raycaster.TILT_DEG)))
    north_scale: float = 1.0                           # a stored north stands this many times nearer
    kinds: dict = dataclasses.field(default_factory=lambda: {"FLAT": bake.FLAT // 64, "TRANSLUCENT": bake.TRANSLUCENT // 64, "SOLID": round(bake.SOLID / 64)})
    greens: dict = dataclasses.field(default_factory=lambda: {"LEVEL": bake.LEVEL, "TALL": bake.TALL, "SHAPED": bake.SHAPED})
    drawn_alpha: float = 0.6                           # paint this solid casts
    albedo_gain: float = 1.0                           # how much brighter than its paint a sprite is shown
    glow_light: float = 1.0                            # the light a glowing pixel gives itself
    texel: float = 1 / bake.PPU                        # of the shadow on the ground: one art px
    standoff: float = 1.5 / bake.PPU                   # how far off its surface a ray starts
    self_steps: int = 16                               # px a ray looks for its own sprite
    slab_pad: float = 0.5 / bake.PPU                   # how far past its solid a texel still blocks
    height_eps: float = 0.001                          # this much higher than a point shades it
    light_radius_deg: float = 1.5                      # the sun's half width: how fast a shadow softens
    search_taps: int = 32                              # samples looking for what casts there ...
    soft_taps: int = 24                                # samples of a soft edge, each this many radians on from the last
    golden_angle: float = 2.39996323
    ao_strength: float = 0.5                           # how dark the ground is where a thing touches it, and how far round
    ao_radius: float = 0.2
    ao_contact: float = 2 / bake.PPU                   # this near the ground a thing touches it


LOOK = Look()


def use(look):
    """Lights with an engine's own numbers from here on: anything with Look's names."""
    global LOOK
    LOOK = look


def linear(srgb_):
    c = np.asarray(srgb_, float)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def srgb(lin):
    c = np.clip(np.asarray(lin, float), 0, None)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)


def direction(elevation_deg, azimuth_deg):
    """The unit vector toward a light: azimuth 0 north, 90 east, 180 the viewer."""
    e, a = np.radians(elevation_deg), np.radians(azimuth_deg)
    return np.array([np.sin(a) * np.cos(e), np.cos(a) * np.cos(e), np.sin(e)])


# ------------------------------------------------------------------------------------------- the maps ---
def unpack_normal(px):
    """A baked _normal texel (H, W, 4) uint8 -> its art normal: x, y from R, G and z rebuilt from them, as engines
    read a normal map."""
    xy = px[..., :2].astype(np.float64) / 255.0 * 2 - 1
    z = np.sqrt(np.clip(1 - (xy ** 2).sum(-1), 0, 1))
    return np.concatenate([xy, z[..., None]], -1)


def world_normal(n_art):
    """An art normal (x right, y up the picture, z at the viewer) through the 45 degree camera."""
    s, c = LOOK.tilt_sin, LOOK.tilt_cos
    n = np.stack([n_art[..., 0], n_art[..., 1] * s - n_art[..., 2] * c, n_art[..., 1] * c + n_art[..., 2] * s], -1)
    return n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-9)


def art_normal(n_world):
    """The inverse of world_normal (a rotation: its transpose)."""
    s, c = LOOK.tilt_sin, LOOK.tilt_cos
    return np.stack([n_world[..., 0], n_world[..., 1] * s + n_world[..., 2] * c,
                     -n_world[..., 1] * c + n_world[..., 2] * s], -1)


def kind_of(alpha_u8):
    """What kind of paint a depth texel is: the nearest of five markers 64 apart."""
    return np.round(alpha_u8.astype(np.float64) / 64).astype(int)


class Sprite:
    """One canvas as an engine draws it: albedo, art normals, depth texels, glow; its canvas's left edge at world x0 and its
    ground line, `below` rows over the canvas's bottom edge (a sword swung in front of the feet is drawn under it), at world y
    foot. Pixel (X, Y) is drawn at screen (x0 + (X + 0.5) / ppu, foot + (H - below - Y - 0.5) / ppu)."""

    def __init__(self, albedo, normal, depth, emission=None, x0=0.0, foot=0.0, body=None, shape=None, below=0):
        self.albedo = albedo.astype(np.float64) / 255.0
        self.h, self.w = albedo.shape[:2]
        self.below = below
        self.n_art = unpack_normal(normal)
        d = depth.astype(np.float64) / 255.0
        self.kind = kind_of(depth[..., 3])
        self.front = d[..., 0] * LOOK.north_max - LOOK.north_zero
        self.back = d[..., 2] * LOOK.north_max - LOOK.north_zero
        self.hollow = d[..., 1] > 0.5                                          # a shell: air between its front and back
        self.clear = np.zeros((self.h, self.w))
        self.axis = None                                                       # a solid casts and shades itself as its body map
        if body is not None:
            self.axis = body[..., 0] / 255.0 * LOOK.north_max - LOOK.north_zero
            self.half = body[..., 2] / 255.0 * LOOK.north_max
            green, says = body[..., 1].astype(int), LOOK.greens
            self.level = np.abs(green - says["LEVEL"]) < 32
            self.tall = self.level & (green > (says["LEVEL"] + says["TALL"]) / 2)    # its upper edge stands `half` higher than drawn
            shaped = np.abs(green - says["SHAPED"]) < 8                         # a mesh of its own casts for it (shape)
            self.empty = self.level & (body[..., 2] == 0) | shaped             # a row its solid is not on, or that paint
            self.clear = np.where(shaped, body[..., 2] / LOOK.ppu, 0)          # how far a ray runs before it is out of that mesh
        self.glow = np.zeros((self.h, self.w)) if emission is None else emission[..., 0] / 255.0
        self.x0, self.foot = x0, foot
        self.shape = np.zeros((0, 3, 3))                                       # the mesh that casts for the shaped paint: 2DTo3DMaps' frame, px
        if shape is not None and len(shape[1]):
            self.shape = (np.asarray(shape[0]) / LOOK.ppu + (x0, foot, 0))[np.asarray(shape[1])]
        a = self.albedo[..., 3]
        self.drawn = np.where(self.kind == LOOK.kinds["TRANSLUCENT"], a > 0, a >= LOOK.drawn_alpha)
        self.casts = self.drawn & (self.kind != LOOK.kinds["FLAT"])            # the cells that hold any solid
        if body is not None:
            self.casts &= ~self.empty
        Y, X = np.mgrid[:self.h, :self.w]
        self.wx = x0 + (X + 0.5) / LOOK.ppu
        self.wy = foot + (self.h - below - Y - 0.5) / LOOK.ppu
        flat = self.kind == LOOK.kinds["FLAT"]
        self.n = np.where(flat[..., None], self.n_art, world_normal(self.n_art))
        self.n /= np.maximum(np.linalg.norm(self.n, axis=-1, keepdims=True), 1e-9)
        self.at = np.where(flat[..., None], np.stack([self.wx, self.wy, 0 * self.wx], -1),
                           caster_point(self.wx, self.wy, foot, self.front))
        self.p = np.where(flat[..., None], self.at, self.at + self.n * LOOK.standoff)


def caster_point(wx, wy, foot, north):
    """The pixel drawn at (wx, wy) on ground line foot, its stored north `north` (picture units up the
    sprite), stands north / north_scale behind the line, at its drawn height less the stored north."""
    return np.stack([wx, foot + north / LOOK.north_scale, np.maximum(wy - foot - north, 0)], -1)


def sprites(u, ground=None, x=0.0):
    """A baked unit (sheet_reader.Unit) as its finished maps hold it, a Sprite a frame, the ground line's middle at (x, 0); ground: the
    sheet's ground row (aseprite.ground; None: the canvas's bottom). What has no depth map (a flame, a floor) lies flat, and what has no
    normal map is light."""
    n = len(u.frames)
    paint = bake.uncrop(np.concatenate(u.frames, axis=1), u.below, (0, 0, 0, 0))
    w, below = paint.shape[1] // n, 0 if ground is None else len(paint) - ground
    base = os.path.join(bake.maps_dir(u.path), os.path.basename(sheet_reader.name_of(u.path, u.part)))
    normal, depth, body, glow = (bake.read_png(base + s + ".png") for s in ("_normal", "_depth", "_body", "_emission"))
    if normal is None:
        normal, glow = np.full_like(paint, 128), np.full_like(paint, 255)
    shapes = [None] * n
    if os.path.exists(base + bake.SHAPE):
        with open(base + bake.SHAPE, encoding="utf-8") as f:
            shapes = [(np.reshape(s["points"], (-1, 3)), np.reshape(s["triangles"], (-1, 3))) for s in json.load(f)["frames"]]
    cut = lambda strip, i: None if strip is None else strip[:, i * w:(i + 1) * w]
    return [Sprite(cut(paint, i), cut(normal, i), cut(np.zeros_like(paint) if depth is None else depth, i), cut(glow, i),
                   x0=x - w / 2 / LOOK.ppu, body=cut(body, i), shape=shapes[i], below=below) for i in range(n)]


# ---------------------------------------------------------------------------------------- self shadow ---
def self_shadow(sp, L):
    """The shade a sprite throws on itself: every pixel of sprite sp toward light L, each from its texel's centre -> (H, W)
    1 open .. 0 behind a solid."""
    out = np.ones((sp.h, sp.w))
    Ys, Xs = np.nonzero(np.ones((sp.h, sp.w), bool))
    out[Ys, Xs] = self_march(sp, L, Ys, Xs, np.full(len(Ys), 0.5), np.full(len(Ys), 0.5))
    return out


def self_march(sp, L, Ys, Xs, fx, fy):
    """self_shadow() of fragments in texels (Ys, Xs) at fractions (fx right, fy down) inside them (a
    fragment's uv) toward light L -> (N,) 1 open .. 0 behind a solid. The march's rect is the canvas."""
    if sp.axis is not None:                                                    # each pixel marches its own thing: a solid's its body, a leaf's its depth
        tree = sp.level[Ys, Xs]
        out = np.ones(len(Ys))
        for on, march in ((tree, body_march), (~tree, slab_march)):
            out[on] = march(sp, L, Ys[on], Xs[on], fx[on], fy[on])
        return out
    return slab_march(sp, L, Ys, Xs, fx, fy)


def body_march(sp, L, Ys, Xs, fx, fy):
    """A solid's pixels through its body map, a texel a step."""
    lit = np.ones(len(Ys))
    on = sp.drawn[Ys, Xs]
    axis = sp.axis[Ys, Xs]
    north = sp.front[Ys, Xs] - axis
    at = sp.n[Ys, Xs] * LOOK.standoff
    inside = lambda px, py: (px >= 0) & (px <= sp.w) & (py >= 0) & (py <= sp.h)

    def body_at(px, py, off):
        X = np.clip(np.floor(px).astype(int), 0, sp.w - 1)
        Y = np.clip(np.floor(py).astype(int), 0, sp.h - 1)
        mine = inside(px, py) & (sp.albedo[Y, X, 3] >= LOOK.drawn_alpha) & sp.level[Y, X] & ~sp.empty[Y, X]
        return mine & (np.abs(sp.axis[Y, X] - axis) <= LOOK.slab_pad) & (np.abs(off) <= sp.half[Y, X] + LOOK.slab_pad)

    for _ in range(LOOK.self_steps):
        at = at + np.asarray(L) / LOOK.ppu
        off = north + at[:, 1]
        px, py = Xs + fx + at[:, 0] * LOOK.ppu, Ys + fy + (north - at[:, 2]) * LOOK.ppu
        on = on & inside(px, py)
        block = on & body_at(px, py, off)
        lit[block] = 0.0
        on = on & ~block
    return lit


def slab_march(sp, L, Ys, Xs, fx, fy):
    """The march through the depth map's slabs."""
    k = sp.kind
    light = np.ones(len(Ys))
    march = sp.drawn[Ys, Xs] & ~np.isin(k[Ys, Xs], [LOOK.kinds["FLAT"], LOOK.kinds["TRANSLUCENT"]])
    e = LOOK.north_scale                     # a world step north moves the stored north and the picture e times it
    screen = np.array([L[0], e * L[1] + L[2]])
    ln = np.linalg.norm(screen)
    if ln < 1e-4 or not march.any():
        return light
    idx = np.nonzero(march)[0]
    Ys, Xs, fx, fy = Ys[idx], Xs[idx], fx[idx], fy[idx]
    t = 1.0 / (LOOK.ppu * ln)
    step = np.array([L[0] * t * LOOK.ppu, -(e * L[1] + L[2]) * t * LOOK.ppu])    # texels (X right, Y down)
    north_step = e * L[1] * t                                                    # stored north
    off = sp.n[Ys, Xs] * LOOK.standoff
    north = sp.front[Ys, Xs] + e * off[:, 1]
    px = Xs + fx + off[:, 0] * LOOK.ppu
    py = Ys + fy - (e * off[:, 1] + off[:, 2]) * LOOK.ppu
    lit = np.ones(len(Ys))
    live_ = np.ones(len(Ys), bool)
    back = np.maximum(sp.back, sp.front)
    for _ in range(LOOK.self_steps):
        px, py, north = px + step[0], py + step[1], north + north_step
        live_ &= (px >= 0) & (px <= sp.w) & (py >= 0) & (py <= sp.h)
        X = np.clip(np.floor(px).astype(int), 0, sp.w - 1)
        Y = np.clip(np.floor(py).astype(int), 0, sp.h - 1)
        kk = k[Y, X]
        block = live_ & (sp.albedo[Y, X, 3] >= LOOK.drawn_alpha) \
            & ~np.isin(kk, [LOOK.kinds["FLAT"], LOOK.kinds["TRANSLUCENT"]]) \
            & (north >= sp.front[Y, X] - LOOK.slab_pad) & (north <= back[Y, X] + LOOK.slab_pad)
        lit[block] = 0.0
        live_ &= ~block
    light[idx] = lit
    return light


# --------------------------------------------------------------------------------------- caster mesh ---
SIDES = "front", "back", "west", "east", "under", "over"     # a cell's six


def relief_cells(sp):
    """The solid the maps hold, one cell an art pixel, no corner shared between cells. Each corner reads the depth texel up and right
    of it (the last column and row clamped back in) where that texel is drawn and no flat paint or light, else its own cell's, and stands at
    caster_point(corner, foot, north): the front sheet at the front north, the back sheet at the back one, never before it. A solid
    (sp.axis) stands as its level slices. -> (points (6, H W, 4, 3) world, uv (6, H W, 4, 2) the corner in texels from the sprite's
    bottom left), a quad a side (SIDES) as (low, high, low, high), its two triangles (0, 1, 2) and (2, 1, 3)."""
    H, W = sp.h, sp.w
    ys, xs = np.mgrid[:H, :W]                                            # the cell: its own texel

    def corner(ox, oy):                  # -> (front point, back point, uv) of every cell's corner (ox, oy), gy up
        gx, gy = xs + ox, (H - 1 - ys) + oy
        col, row = np.minimum(gx, W - 1), H - 1 - np.minimum(gy, H - 1)
        take = sp.drawn[row, col] & (sp.kind[row, col] != LOOK.kinds["FLAT"])    # what casts nothing lends no depth: a light's texel is empty
        if sp.axis is not None:
            take = take & (sp.level[row, col] == sp.level) & (sp.empty[row, col] == sp.empty) & ~sp.tall    # never across between a slice, an empty row and plain depth
        row, col = np.where(take, row, ys), np.where(take, col, xs)
        wx, wy = sp.x0 + gx / LOOK.ppu, sp.foot + (gy - sp.below) / LOOK.ppu
        uv = np.stack([gx, gy], -1).astype(np.float64)
        if sp.axis is not None:
            void = sp.empty[row, col]                                          # folded to a point: it draws nothing
            wx, wy = np.where(void, sp.x0, wx), np.where(void, sp.foot, wy)
            drop = sp.axis[row, col] - np.where(sp.tall[row, col] & (oy == 1), sp.half[row, col], 0)
            axis, half, plain = sp.axis[row, col], sp.half[row, col], ~sp.level[row, col]
            drop, axis, half, plain = np.where(void, 0, drop), np.where(void, 0, axis), np.where(void, 0, half), plain & ~void
            front = np.where(plain, sp.front[row, col], axis - half)
            back = np.where(plain, np.maximum(sp.back[row, col], front), axis + half)
            at = lambda north: np.stack([wx, sp.foot + north, np.maximum(wy - sp.foot - np.where(plain, north, drop), 0)], -1).reshape(-1, 3)
            return at(front), at(back), uv.reshape(-1, 2)
        front = sp.front[row, col]
        back = np.maximum(sp.back[row, col], front)
        return (caster_point(wx, wy, sp.foot, front).reshape(-1, 3), caster_point(wx, wy, sp.foot, back).reshape(-1, 3),
                uv.reshape(-1, 2))

    a, a1, c, c1 = corner(0, 0), corner(1, 0), corner(0, 1), corner(1, 1)
    sheet = lambda i: (a[i], c[i], a1[i], c1[i])
    wall = lambda lo, hi: (lo[0], hi[0], lo[1], hi[1])
    walls = (a, c), (a1, c1), (a, a1), (c, c1)
    points = [sheet(0), sheet(1), *(wall(*w) for w in walls)]
    uv = [sheet(2), sheet(2), *((lo[2], hi[2], lo[2], hi[2]) for lo, hi in walls)]
    return np.stack([np.stack(q, 1) for q in points]), np.stack([np.stack(q, 1) for q in uv])


def relief_triangles(sp):
    """relief_cells() as the triangles a caster draws -> (points (T, 3, 3) world, uv (T, 3, 2), whether each is a wall (T,)): both sheets,
    then the walls down both column lines of every cell and, of a solid, along both row lines. An engine draws every cell and cuts what
    has no paint; here the cells no painted one touches are left out from the start, which changes nothing but the time."""
    on = ndimage.binary_dilation(sp.casts, np.ones((3, 3), bool)).ravel()
    pick = lambda q: np.concatenate([side[on][:, t] for side in q[:4 if sp.axis is None else 6] for t in ((0, 1, 2), (2, 1, 3))])
    points, uv = (pick(q) for q in relief_cells(sp))
    return points, uv, np.arange(len(points)) >= 4 * on.sum()


def corners(sp):
    """Every corner of what casts for a sprite, its ground line's middle with them -> (N, 3) world."""
    cells = relief_cells(sp)[0][:2, sp.casts.ravel()].reshape(-1, 3)
    return np.concatenate([[(sp.x0 + sp.w / 2 / LOOK.ppu, sp.foot, 0)], cells, sp.shape.reshape(-1, 3)])


RASTER_CHUNK = 2_000_000   # samples tested at once (memory)


def raster(ground, attr, x0, y0, nx, ny):
    """Triangles (T, 3, 2) in ground units rasterised onto the texel grid at (x0, y0) of LOOK.texel, sampled at
    texel centres (a GPU's rule: inside, or on a top or left edge), attributes (T, 3, m) interpolated linearly
    (the map's projection is orthographic) -> (texel index j * nx + i (F,), attributes (F, m))."""
    q = (ground - np.array([x0, y0])) / LOOK.texel
    v0, v1, v2 = q[:, 0], q[:, 1], q[:, 2]
    cross = lambda a, b: a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]
    area = cross(v1 - v0, v2 - v0)
    flip = area < 0
    v1, v2 = np.where(flip[:, None], v2, v1), np.where(flip[:, None], v1, v2)
    a0, a1, a2 = attr[:, 0], np.where(flip[:, None], attr[:, 2], attr[:, 1]), np.where(flip[:, None], attr[:, 1], attr[:, 2])
    area = np.abs(area)
    lo, hi = np.minimum(np.minimum(v0, v1), v2), np.maximum(np.maximum(v0, v1), v2)
    i0, j0 = np.maximum(np.ceil(lo - 0.5), 0).astype(int).T
    i1 = np.minimum(np.floor(hi[:, 0] - 0.5), nx - 1).astype(int)
    j1 = np.minimum(np.floor(hi[:, 1] - 0.5), ny - 1).astype(int)
    ni, nj = np.maximum(i1 - i0 + 1, 0), np.maximum(j1 - j0 + 1, 0)
    n = np.where(area > 1e-12, ni * nj, 0)
    out_idx, out_attr = [], []
    ends = np.cumsum(n)
    start = 0
    while start < len(n):
        stop = int(np.searchsorted(ends, (ends[start - 1] if start else 0) + RASTER_CHUNK, side="right"))
        stop = max(stop, start + 1)
        sl = slice(start, stop)
        cnt = n[sl]
        if cnt.sum():
            tri = np.repeat(np.arange(start, stop), cnt)
            k = np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt)
            pi, pj = i0[tri] + k % ni[tri], j0[tri] + k // ni[tri]
            p = np.stack([pi + 0.5, pj + 0.5], -1)
            A, B, C = v0[tri], v1[tri], v2[tri]

            def edge(a, b):      # > 0 inside a counter-clockwise triangle; 0 on the edge: kept on a top or left one
                e = (b[:, 0] - a[:, 0]) * (p[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (p[:, 0] - a[:, 0])
                d = b - a
                top_left = (d[:, 1] < 0) | ((d[:, 1] == 0) & (d[:, 0] < 0))
                return e, (e > 0) | ((e == 0) & top_left)
            e0, in0 = edge(B, C)
            e1, in1 = edge(C, A)
            e2, in2 = edge(A, B)
            hit = in0 & in1 & in2
            w1, w2 = (e1 / area[tri])[hit, None], (e2 / area[tri])[hit, None]
            t = tri[hit]
            out_attr.append(a0[t] + w1 * (a1[t] - a0[t]) + w2 * (a2[t] - a0[t]))
            out_idx.append(pj[hit] * nx + pi[hit])
        start = stop
    if not out_idx:
        return np.zeros(0, int), np.zeros((0, attr.shape[-1]))
    return np.concatenate(out_idx), np.concatenate(out_attr)


def relief_fragments(sp, project, x0, y0, nx, ny):
    """The sprite's caster mesh, each point moved by `project` ((N, 3) -> (N, 2) ground), rasterised and cut to
    the paint (what is drawn at the fragment's uv; a wall on a hollow texel is air) -> (texel index, height, kind) per fragment."""
    pts, uv, wall = relief_triangles(sp)
    T = len(pts)
    ground = project(pts.reshape(-1, 3)).reshape(T, 3, 2)
    fin = np.broadcast_to(wall[:, None, None], (T, 3, 1)).astype(float)
    attr = np.concatenate([pts[..., 2:3], uv, fin], -1)
    idx, a = raster(ground, attr, x0, y0, nx, ny)
    X = np.clip(np.floor(a[:, 1]).astype(int), 0, sp.w - 1)
    Y = sp.h - 1 - np.clip(np.floor(a[:, 2]).astype(int), 0, sp.h - 1)
    keep = sp.drawn[Y, X] & ~(sp.hollow[Y, X] & (a[:, 3] > 0.5))
    idx, height, kind = idx[keep], a[keep, 0], sp.kind[Y, X][keep]
    if len(sp.shape):                                                          # the mesh of its own: no paint to cut it by
        more, h = raster(project(sp.shape.reshape(-1, 3)).reshape(-1, 3, 2), sp.shape[..., 2:3], x0, y0, nx, ny)
        idx, height = np.r_[idx, more], np.r_[height, h[:, 0]]
        kind = np.r_[kind, np.full(len(more), LOOK.kinds["SOLID"])]
    return idx, height, kind


def map_rect(spots, margin):
    """A rect round ground spots (N, 2), its corner on the world texel grid (so a still sprite's shadow holds still)
    -> (x0, y0, nx, ny)."""
    t = LOOK.texel
    lo = np.floor((spots.min(0) - margin) / t) * t
    hi = spots.max(0) + margin
    return lo[0], lo[1], int(np.ceil((hi[0] - lo[0]) / t)), int(np.ceil((hi[1] - lo[1]) / t))


# ---------------------------------------------------------------------------------------- cast shadow ---
class GroundMap:
    """A ground-space map over rect (x0, y0, nx, ny texels of LOOK.texel): R the highest solid point
    on each texel's ray toward the light, G the highest translucent one (smoke); tallest: the tallest caster's drawn top above its ground line."""

    def __init__(self, x0, y0, nx, ny):
        self.x0, self.y0, self.nx, self.ny = x0, y0, nx, ny
        self.R, self.G = np.zeros((ny, nx)), np.zeros((ny, nx))
        self.tallest = 0.0

    def centres(self):
        j, i = np.mgrid[:self.ny, :self.nx]
        return self.x0 + (i + 0.5) * LOOK.texel, self.y0 + (j + 0.5) * LOOK.texel

    def away(self, g):
        """How far, in units, each ground spot g (N, 2) is from the nearest texel with a caster (from the rect's own edge, outside it)."""
        far = ndimage.distance_transform_edt((self.R <= 0) & (self.G <= 0)) * LOOK.texel if (self.R > 0).any() or (self.G > 0).any() else np.full(self.R.shape, np.inf)
        at = (g - (self.x0, self.y0)) / LOOK.texel
        inside = np.clip(at, 0, (self.nx, self.ny))
        i, j = np.minimum(inside.astype(int), (self.nx - 1, self.ny - 1)).T
        return np.maximum(far[j, i], np.linalg.norm(at - inside, axis=1) * LOOK.texel)

    def texel(self, g):
        """Point sample at ground spots g (..., 2); 0 outside the rect."""
        i = np.floor((g[..., 0] - self.x0) / LOOK.texel).astype(int)
        j = np.floor((g[..., 1] - self.y0) / LOOK.texel).astype(int)
        ok = (i >= 0) & (i < self.nx) & (j >= 0) & (j < self.ny)
        i, j = np.clip(i, 0, self.nx - 1), np.clip(j, 0, self.ny - 1)
        return tuple(np.where(ok, m[j, i], 0.0) for m in (self.R, self.G))


def tallest(sprites):
    """The tallest caster's drawn top above its ground line, not its tallest point."""
    return max((max((sp.h - sp.below) / LOOK.ppu, sp.shape[..., 2].max(initial=0)) for sp in sprites), default=0.0)


def cast_map(sprites, L, margin=0.25):
    """Every sprite's caster mesh (relief_triangles), each point moved along the light's ray to the ground, rasterised at one
    texel per world pixel, the highest kept: R the fragment's height (solid), G its height (translucent); flat texels never block."""
    def project(p):
        return p[:, :2] - L[:2] * (p[:, 2:3] / L[2])
    m = GroundMap(*map_rect(np.concatenate([project(corners(sp)) for sp in sprites]), margin))
    m.tallest = tallest(sprites)
    R, G = m.R.ravel(), m.G.ravel()
    for sp in sprites:
        idx, h, kind = relief_fragments(sp, project, m.x0, m.y0, m.nx, m.ny)
        see = kind == LOOK.kinds["TRANSLUCENT"]
        solid = ~see & (kind != LOOK.kinds["FLAT"])
        np.maximum.at(R, idx[solid], h[solid])
        np.maximum.at(G, idx[see], h[see])
    m.R, m.G = R.reshape(m.ny, m.nx), G.reshape(m.ny, m.nx)
    return m


def top(m, g, solid_only=False):
    """The highest caster point at ground spots g, smoke left out for a smoke receiver."""
    r, smoke = m.texel(g)
    return r if solid_only else np.maximum(r, smoke)


def passes(m, g, ref, solid_only=False):
    """At ground spots g: 0 under any caster above ref (solid_only: smoke left out), else 1."""
    return np.where(top(m, g, solid_only) > ref, 0.0, 1.0)


def filtered(m, s, ref, solid_only=False):
    """passes() weighted bilinearly over the four texels about s."""
    t = LOOK.texel
    p = (s - np.array([m.x0, m.y0])) / t - 0.5
    f = p - np.floor(p)
    g = np.array([m.x0, m.y0]) + (np.floor(p) + 0.5) * t
    v00 = passes(m, g, ref, solid_only)
    v10 = passes(m, g + [t, 0], ref, solid_only)
    v01 = passes(m, g + [0, t], ref, solid_only)
    v11 = passes(m, g + [t, t], ref, solid_only)
    fx, fy = f[..., 0], f[..., 1]
    return (v00 * (1 - fx) + v10 * fx) * (1 - fy) + (v01 * (1 - fx) + v11 * fx) * fy


def visibility(m, L, p, solid_only=False):
    """Of points p (N, 3) above the ground -> (N,) the light let through, its edge softer the higher the caster is over the point (PCSS)."""
    texel = LOOK.texel
    ref = p[:, 2] + LOOK.height_eps
    out = np.ones(len(p))
    s = p[:, :2] - L[:2] * (p[:, 2:3] / L[2])
    k = np.tan(np.radians(LOOK.light_radius_deg)) * np.linalg.norm(L[:2]) / L[2]
    search = np.maximum(1.5 * texel, k * (m.tallest - p[:, 2]))                                    # the widest soft edge there can be
    todo = np.nonzero((m.tallest > ref) & (m.away(s) <= search + 2 * texel))[0]                     # the rest has no caster in reach
    s, ref, z, search = s[todo], ref[todo], p[todo, 2], search[todo]
    total, found, blocked = np.zeros(len(s)), np.zeros(len(s)), np.zeros(len(s), int)
    off, finer = search, (0.5 * texel / search) ** (1 / (LOOK.search_taps - 1))                      # down to half a texel, as many samples on every scale
    for i in range(LOOK.search_taps):
        a = i * LOOK.golden_angle
        h = top(m, s + np.stack([np.cos(a) * off, np.sin(a) * off], -1), solid_only)
        within = off / np.maximum(k * (h - z), 1.5 * texel)                                        # a caster counts only inside its own soft edge ...
        share = np.where((h > ref) & (within <= 1), within ** 2, 0)                                # ... by the part of it this sample stands for
        total += h * share
        found += share
        blocked += h > ref
        off = off * finer
    out[todo[blocked == LOOK.search_taps]] = 0
    edge = (found > 0) & (blocked < LOOK.search_taps)
    s, ref, z, total, found = s[edge], ref[edge], z[edge], total[edge], found[edge]
    radius = np.maximum(0.5 * texel, k * (total / found - z))
    lit = np.zeros(len(s))
    for j in range(LOOK.soft_taps):                                    # round a disc, a golden angle apart
        r, a = np.sqrt((j + 0.5) / LOOK.soft_taps), j * LOOK.golden_angle
        lit += filtered(m, s + np.array([np.cos(a), np.sin(a)]) * r * radius[:, None], ref, solid_only)
    out[todo[edge]] = lit / LOOK.soft_taps
    return out


def ground_shadow(m, x0, y0, nx, ny, see=False):
    """The hard cast mask on the ground (z = 0) over a rect of texels: R above the ground at the texel's own ray;
    see: G too, a translucent caster's shadow."""
    j, i = np.mgrid[:ny, :nx]
    g = np.stack([x0 + (i + 0.5) * LOOK.texel, y0 + (j + 0.5) * LOOK.texel], -1)
    return top(m, g, not see) > LOOK.height_eps


# ------------------------------------------------------------------------------------------ grounding ---
class ContactMap:
    """Every sprite's caster mesh straight down onto its own ground spot, solid paint only; contact where the lowest point is
    within ao_contact of the ground."""

    def __init__(self, sprites, margin):
        def project(p):
            return p[:, :2]
        self.x0, self.y0, self.nx, self.ny = map_rect(np.concatenate([project(corners(sp)) for sp in sprites]), margin)
        bottom = np.full(self.nx * self.ny, np.inf)
        for sp in sprites:
            idx, h, kind = relief_fragments(sp, project, self.x0, self.y0, self.nx, self.ny)
            keep = (kind != LOOK.kinds["FLAT"]) & (kind != LOOK.kinds["TRANSLUCENT"])
            np.minimum.at(bottom, idx[keep], h[keep])
        self.contact = (bottom <= LOOK.ao_contact).reshape(self.ny, self.nx)
        away = ndimage.distance_transform_edt(~self.contact) * LOOK.texel if self.contact.any() else np.inf
        self.near = np.clip(1 - away / LOOK.ao_radius, 0, 1) * np.ones(self.contact.shape)

    def at(self, g):
        """How near a contact is, sampled bilinearly at ground spots g: 1 on a contact .. 0 at the grounding's reach."""
        y, x = (g[..., 1] - self.y0) / LOOK.texel - 0.5, (g[..., 0] - self.x0) / LOOK.texel - 0.5
        return ndimage.map_coordinates(self.near, [y, x], order=1, mode="constant")


def ao(cm, p):
    """At points p (N, 3): darkness by the distance to the nearest contact, along the floor and up."""
    reach = 1 - np.clip(np.hypot(1 - cm.at(p[:, :2]), p[:, 2] / LOOK.ao_radius), 0, 1)
    return 1 - LOOK.ao_strength * reach * reach


# ------------------------------------------------------------------------------------------------ shade ---
def lambert(n, L):
    return np.clip(n @ np.asarray(L), 0, 1)


def shade(sprites, sun, window, ground_albedo=(0.45, 0.45, 0.45), with_cast=True, with_ao=True, sub=1):
    """A screen window (x0, y0, x1, y1 world units; the ground drawn in plan, sprites over it, 1 px per art px)
    lit by one sun and the sky -> {"rgb": (H, W, 3) sRGB 0..1, "lin": linear scene colour, "light": the linear light before
    albedo, "sprite": which screen pixels a sprite covers, "ground_vis": the cast visibility on the ground pixels}.
    Sprites draw in the order given (later over earlier). ground_albedo: sRGB, one colour or one a pixel ((H W, 3)). sub: fragments per art pixel a side, as a camera at sub screen px per art px shades them (each at its
    own world spot), averaged back to one per art pixel."""
    L, col, sky, (sb, st) = sun["dir"], sun["colour"], sun["sky"], sun["sky_shape"]
    x0, y0, x1, y1 = window
    W, H = int(round((x1 - x0) * LOOK.ppu)), int(round((y1 - y0) * LOOK.ppu))
    Ws, Hs = W * sub, H * sub
    j, i = np.mgrid[:Hs, :Ws]
    sx, sy = x0 + (i + 0.5) / (LOOK.ppu * sub), y1 - (j + 0.5) / (LOOK.ppu * sub)
    up = L[2] > 0 and (np.asarray(col) > 0).any()
    m = cast_map(sprites, L) if up and with_cast else None
    cm = ContactMap(sprites, LOOK.ao_radius + 2 * LOOK.texel) if with_ao else None

    # the ground: normal up, at height 0
    g = np.stack([sx.ravel(), sy.ravel(), np.zeros(sx.size)], -1)
    vis_g = visibility(m, L, g) if m is not None else np.ones(len(g))
    sky_g = np.asarray(sky) * st * (ao(cm, g) if cm is not None else np.ones(len(g)))[:, None]
    light_g = sky_g + (np.asarray(col) * max(L[2], 0) * vis_g[:, None] if up else 0)
    rgb_lin = (np.asarray(linear(ground_albedo)) * LOOK.albedo_gain * light_g).reshape(Hs, Ws, 3)
    light_img = light_g.reshape(Hs, Ws, 3).copy()
    covered = np.zeros((Hs, Ws), bool)

    for sp in sprites:
        u = (sx - sp.x0) * LOOK.ppu
        v = sp.h - sp.below - (sy - sp.foot) * LOOK.ppu
        Xs, Ys = np.floor(u).astype(int), np.floor(v).astype(int)
        on = (Xs >= 0) & (Xs < sp.w) & (Ys >= 0) & (Ys < sp.h)
        on[on] = sp.albedo[Ys[on], Xs[on], 3] > 0
        jj, ii = np.nonzero(on)
        Y, X = Ys[on], Xs[on]
        fx, fy = u[on] - X, v[on] - Y
        wx, wy = sx[on], sy[on]
        flat = (sp.kind[Y, X] == LOOK.kinds["FLAT"])[:, None]
        n = sp.n[Y, X]
        at = np.where(flat, np.stack([wx, wy, 0 * wx], -1), caster_point(wx, wy, sp.foot, sp.front[Y, X]))
        p = np.where(flat, at, at + n * LOOK.standoff)
        out = p + np.asarray(L) * sp.clear[Y, X][:, None]                      # from past the mesh that casts for it
        smoke = sp.kind[Y, X] == LOOK.kinds["TRANSLUCENT"]
        light = np.asarray(sky)[None] * (sb + (st - sb) * (n[:, 2] * 0.5 + 0.5))[:, None] \
            * (ao(cm, at) if cm is not None else np.ones(len(at)))[:, None]
        if up:
            lit = lambert(n, L)
            gate = lit > 0
            selfs = self_march(sp, L, Y, X, fx, fy)
            cast = visibility(m, L, out, solid_only=False) if m is not None else np.ones(len(p))
            cast = np.where(smoke, visibility(m, L, p, solid_only=True) if m is not None else 1, cast)
            sh = np.where(gate, np.minimum(selfs, cast), 1)
            light = light + np.asarray(col)[None] * (lit * sh)[:, None]
        light = np.maximum(light, (sp.glow[Y, X] * LOOK.glow_light)[:, None])
        a = sp.albedo[Y, X, 3][:, None]
        c = linear(sp.albedo[Y, X, :3]) * LOOK.albedo_gain * light
        rgb_lin[jj, ii] = c * a + rgb_lin[jj, ii] * (1 - a)
        light_img[jj, ii] = light
        covered[jj, ii] = True
    block = lambda a: a.reshape(H, sub, W, sub, *a.shape[2:]).mean((1, 3))
    rgb_lin, light_img = block(rgb_lin), block(light_img)
    return {"rgb": np.clip(srgb(rgb_lin), 0, 1), "lin": rgb_lin, "light": light_img,
            "sprite": block(covered.astype(float)) > 0.5, "ground_vis": block(vis_g.reshape(Hs, Ws)), "window": window}


# ----------------------------------------------------------------------------------------------- demo ---
def box_sprite(w_px, h_px, d_px, x0=0.0, foot=0.0, below=0):
    """A test box of w x h x d world px (east, up, north) as the maps a perfect solve writes: its front (south face)
    and top drawn by the one projection (d draws d * NORTH_SCALE rows), each texel's stored front and back north,
    encoded as bake.py does; below: empty rows under its ground line."""
    e = LOOK.north_scale
    H, W = h_px + round(d_px * e), w_px
    alb = np.zeros((H, W, 4), np.uint8)
    alb[..., :3], alb[..., 3] = 160, 255
    nrm = np.zeros((H, W, 4), np.uint8)
    dep = np.zeros((H, W, 4), np.uint8)
    for Y in range(H):
        drawn = H - Y - 0.5                                 # px above the ground line, pixel centre
        top = drawn > h_px
        north = drawn - h_px if top else 0.0
        n = np.array([0, 0, 1.0]) if top else np.array([0, -1.0, 0])
        a = art_normal(n)
        nrm[Y, :, :3] = np.round((a * 0.5 + 0.5) * 255)
        nrm[Y, :, 3] = 255
        dep[Y, :, 0] = min(round((north / LOOK.ppu + LOOK.north_zero) / LOOK.north_max * 255), 255)
        dep[Y, :, 2] = min(round((d_px * e / LOOK.ppu + LOOK.north_zero) / LOOK.north_max * 255), 255)
        dep[Y, :, 3] = 255
    return Sprite(*(np.pad(m, ((0, below), (0, 0), (0, 0))) for m in (alb, nrm, dep)), None, x0, foot, below=below)


def demo():
    """A box's normals turn back to world; a perfect box's cast shadow is h / tan(e) long; a step shades the lower
    top s / tan(e) deep; a lit top is open and the ground in front of a south sun's box is lit."""
    n = np.array([[0.3, -0.5, 0.81]])
    n /= np.linalg.norm(n)
    assert np.allclose(world_normal(art_normal(n)), n)
    sp = box_sprite(16, 32, 16)
    top = sp.n[0, 8]
    front = sp.n[-1, 8]
    assert top[2] > 0.999 and front[1] < -0.999, (top, front)
    ns = LOOK.north_scale                                 # the top row's centre stands half a drawn row short of 16
    assert abs(sp.at[-1, 8, 2] - 0.5 / LOOK.ppu) < 1e-9 and abs(sp.at[0, 8, 1] - (16 - 0.5 / ns) / LOOK.ppu) < 0.02
    # cast: dawn-like sun from the east at 25 degrees: shadow west, h / tan(e) long
    e = np.radians(25)
    L = np.array([np.cos(e), 0, np.sin(e)])
    m = cast_map([sp], L)
    reach = 1.0 / np.tan(e)                               # 32 px tall = 1 unit
    g = np.array([[-reach * 0.9, 0.25], [-reach * 1.1, 0.25], [-0.2, 0.25]])
    r, _ = m.texel(g)
    assert r[0] > 0 and r[1] == 0 and r[2] > 0, r
    # a hollow box: its side on to the sun is all fins, so the light goes through it; solid it blocks.
    depth = np.zeros((sp.h, sp.w, 4), np.uint8)
    depth[..., 0], depth[..., 1], depth[..., 2], depth[..., 3] = 128, 255, 178, 255
    blocks = lambda d: (cast_map([Sprite(np.full_like(d, 255), np.full_like(d, 128), d)], L).R > 0).sum()
    solid_ = depth.copy()
    solid_[..., 1] = 0
    assert blocks(depth) < 0.5 * blocks(solid_), (blocks(depth), blocks(solid_))
    # paint under the ground line: the same box on a canvas 5 rows longer casts the same
    low = box_sprite(16, 32, 16, below=5)
    assert np.allclose(low.at[:sp.h], sp.at) and (cast_map([low], L).R == m.R).all()
    # paint a mesh casts for: only the mesh is in the map, its own paint is past it, and a taller caster still shades it
    px, far = np.zeros((40, 24, 4), np.uint8), np.zeros((40, 24, 4), np.uint8)
    px[4:16, 2:22] = 255
    far[..., 0], far[..., 1], far[..., 2] = 140, 240, 60
    stands = np.where(px > 0, np.array([140, 0, 140, 255], np.uint8), 0).astype(np.uint8)
    slab = (np.array([(x, y, z) for z in (20, 32) for y in (-10, 10) for x in (0, 24)], float),
            np.array([(0, 1, 2), (1, 3, 2), (4, 5, 6), (5, 7, 6), (0, 1, 4), (1, 5, 4), (2, 3, 6), (3, 7, 6), (0, 2, 4), (2, 6, 4), (1, 3, 5), (3, 7, 5)]))
    own, wall = Sprite(px, np.full_like(px, 128), stands, body=far, shape=slab), box_sprite(24, 200, 8, foot=1.5)
    L = np.array([0, 0.5, 0.8660])                                       # from the north, over the wall
    seen_ = lambda sprites, past: visibility(cast_map(sprites, L), L, own.p[8:12, 8:16].reshape(-1, 3) + L * past).min()
    assert (cast_map([own], L).R > 0).any() and not (cast_map([Sprite(px, np.full_like(px, 128), px, body=far)], L).R > 0).any()
    assert seen_([own], 60 / LOOK.ppu) == 1 and seen_([own], 0) < 1 and seen_([own, wall], 60 / LOOK.ppu) == 0
    # a body map's texel that is no slice is plain depth: it casts as the same sprite does without the body map
    plain = Sprite(np.full_like(solid_, 255), np.full_like(solid_, 128), solid_, body=solid_)
    whole = cast_map([Sprite(np.full_like(solid_, 255), np.full_like(solid_, 128), solid_)], L).R
    assert ((cast_map([plain], L).R > 0) != (whole > 0)).sum() < 0.04 * (whole > 0).sum()    # its row fins reach half a texel more
    # a light beside solid paint (its texel is empty) lends it no depth: the paint casts as it does without the light
    lamp = solid_.copy()
    lamp[:, 8:] = 0
    alone, L = np.full_like(solid_, 255), np.array([0.64, -0.3, 0.7071])
    alone[:, 8:] = 0
    count = lambda art: (cast_map([Sprite(art, np.full_like(solid_, 128), lamp)], L).R > 0).sum()
    assert count(np.full_like(solid_, 255)) == count(alone) > 0, (count(np.full_like(solid_, 255)), count(alone))
    # self shadow: a taller box behind (north of) a lower one, sun from the south at 25 degrees: the lower top is
    # shaded s / tan(e) deep from its back edge, s the step. World px; a north of n draws n * NORTH_SCALE rows.
    low, deep, tall = 8, 16, 24                         # px: lower box 8 tall, 16 deep; the back one 24 tall, 16 deep
    dd = deep * ns                                      # drawn rows of 16 px of depth
    H = round(dd + tall + dd)
    alb = np.zeros((H, 16, 4), np.uint8)
    alb[..., 3] = 255
    nrm = np.zeros((H, 16, 4), np.uint8)
    dep = np.zeros((H, 16, 4), np.uint8)
    dep[..., 3] = 255
    rows = {}
    for Y in range(H):
        d = H - Y - 0.5
        if d < low:
            north, nn = 0.0, (0, -1, 0)
        elif d < low + dd:
            north, nn = d - low, (0, 0, 1)
        elif d < dd + tall:
            north, nn = dd, (0, -1, 0)
        else:
            north, nn = d - tall, (0, 0, 1)
        rows[Y] = (north / ns, nn)                      # world north
        nrm[Y, :, :3] = np.round((art_normal(np.array(nn, float)) * 0.5 + 0.5) * 255)
        dep[Y, :, 0] = min(round((north / LOOK.ppu + LOOK.north_zero) / LOOK.north_max * 255), 255)
        dep[Y, :, 2] = min(round(((dd if north < dd else 2 * dd) / LOOK.ppu + LOOK.north_zero) / LOOK.north_max * 255), 255)
    step = Sprite(alb, nrm, dep)
    e = np.radians(60)                                    # a step of 16 px shades 9.2 px: inside the 16 px top
    L = np.array([0, np.cos(e), np.sin(e)])               # from the north: the back box shades the lower top
    tuned, LOOK.self_steps = LOOK.self_steps, 32          # enough for this step, whatever the feature is tuned to today
    s = self_shadow(step, L)
    LOOK.self_steps = tuned
    lower_top = [Y for Y in range(H) if rows[Y][1] == (0, 0, 1) and rows[Y][0] < deep]
    shaded = [rows[Y][0] for Y in lower_top if s[Y, 8] < 0.5]
    want = (tall - low) / np.tan(e)                      # px of the lower top shaded from its back edge
    got = deep - min(shaded) if shaded else 0
    assert want < deep and abs(got - want) <= 1.5, (got, want)
    # a south-lit box: its top is open
    L = np.array([0, -0.5, 0.8660])
    assert self_shadow(sp, L)[2, 8] == 1.0


if __name__ == "__main__":
    demo()
