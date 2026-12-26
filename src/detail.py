"""The detail inside a solved form, from the paint: normals only, never depth.

painted() leans a pixel toward the sheet's painted light where its paint is brighter than its colour ramp around it
(shading(), ramp_blur(); the light fitted by shading_score.py, LIGHT when it can't be). edges() bevels every edge of
the paint: a change of colour ramp, or EDGE_STEPS ranks within one, tilts both sides toward it; a smaller step is
texture, a weaker 1 px groove. ramp_ids() is the ramp regions both read (and shading_score's r). picture_normal() turns
a world normal into the picture frame, encode() packs a solved frame into the face map's encoding (raycaster.save_faces).
"""

import functools

import numpy as np
from scipy import ndimage
from scipy.sparse.csgraph import connected_components

import raycaster

SHADE = 0.25        # how hard the painted light tilts a normal (1 = 45 deg per standard deviation of the paint's detail)
DETAIL = 1.0        # px: brightness is blurred this much first, so one stray pixel is no bump
AREA = 6.0          # px: ... and compared with its ramp this far around, so only local light and dark count
RAMP = 0.08         # chroma distance: paint further apart than this is another colour, not the same ramp in shade
FLAT_LUM = 2.0      # luminance levels: a sprite's detail spread is at least this, so near-flat paint is not blown up into bumps
EDGE = 0.25         # how hard an edge tilts a normal (the same scale as SHADE); one number for every sheet
EDGE_STEPS = 3      # ranks: paint of one ramp this many brightness ranks apart meets at an edge
EDGE_PX = 2         # px: an edge's tilt fades out over this many pixels in from it
TEXTURE = 0.125     # how hard a smaller step (1 .. EDGE_STEPS-1 ranks in one ramp) grooves its two pixels; no fade
JUMP = 3.0          # px north: neighbours further apart than this are a depth jump (a top face climbs 2 a row)
LUMA = np.array([0.299, 0.587, 0.114])
LIGHT = np.array([-1.0, 1.0]) / np.sqrt(2)    # picture (right, up): the painted sun when a sheet's can't be fitted (top-left)


def picture_normal(n):
    """World normal -> picture frame (right, up the picture, at the viewer)."""
    t = np.radians(raycaster.TILT_DEG)
    return np.stack([n[..., 0], n[..., 1] * np.sin(t) + n[..., 2] * np.cos(t),
                     -n[..., 1] * np.cos(t) + n[..., 2] * np.sin(t)], -1)


def ramp_blur(lum, chroma, alpha, sigma):
    """Gaussian blur of lum in which a pixel sees only paint of its own colour ramp: each neighbour weighs
    exp(-(chroma distance / RAMP)^2), so a berry on a leaf or moss on a stone is not part of the leaf's or
    stone's light. known limit: one numpy pass per offset, 2 sigma wide; fine at 224 px."""
    r = int(np.ceil(2 * sigma))
    h, w = lum.shape
    pad = lambda x: np.pad(x, [(r, r), (r, r)] + [(0, 0)] * (x.ndim - 2))
    L, C, A = pad(lum), pad(chroma), pad(alpha.astype(float))
    total, weight = np.zeros(lum.shape), np.zeros(lum.shape)
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            s = (slice(r + dy, r + dy + h), slice(r + dx, r + dx + w))
            k = A[s] * np.exp(-(dy * dy + dx * dx) / (2 * sigma * sigma)
                              - ((C[s] - chroma) ** 2).sum(-1) / (RAMP * RAMP))
            total += k * L[s]
            weight += k
    return total / np.maximum(weight, 1e-9)


def shading(rgb, alpha):
    """The paint's own light and dark, -2..2: how much brighter a pixel is than the paint of its ramp around
    it, in sprite-wide standard deviations. Flat colour and a change of colour read 0; a clump's lit side +. Worked out
    over the paint's box alone, and once for frames that repeat it (a still part of an animated prop)."""
    out = np.zeros(alpha.shape)
    if alpha.any():
        rows, cols = np.flatnonzero(alpha.any(1)), np.flatnonzero(alpha.any(0))
        box = slice(rows[0], rows[-1] + 1), slice(cols[0], cols[-1] + 1)
        out[box] = _shading(rgb[box].astype(float).tobytes(), alpha[box].tobytes(), alpha[box].shape)
    return out


@functools.lru_cache(maxsize=32)
def _shading(rgb, alpha, shape):
    rgb, alpha = np.frombuffer(rgb).reshape(*shape, 3), np.frombuffer(alpha, bool).reshape(shape)
    lum = rgb @ np.array([0.299, 0.587, 0.114])
    chroma = rgb / np.maximum(rgb.sum(-1, keepdims=True), 1e-6)       # colour with the brightness divided out
    detail = (ramp_blur(lum, chroma, alpha, DETAIL) - ramp_blur(lum, chroma, alpha, AREA)) * alpha
    spread = max(detail[alpha].std(), FLAT_LUM)
    return np.clip(detail / spread, -2.0, 2.0)


def painted(pic, rgb, alpha, light=LIGHT):
    """Picture normals tilted by the paint's light: brighter than its ramp around it leans toward light (the
    painted sun as a unit picture direction (right, up): the sheet's fitted one, shading_score.light2d, or LIGHT),
    darker away, fading out towards the rim. Geometry gives the form, paint the detail inside it; north and back
    are untouched, so shadows keep the geometry's outline. 3/4 sheets only: a plan sheet takes no paint detail."""
    lean = np.hypot(pic[..., 0], pic[..., 1])
    tilt = SHADE * shading(rgb, alpha) * (1 - lean)
    out = pic.copy()
    out[..., :2] += tilt[..., None] * np.asarray(light)
    out /= np.maximum(np.linalg.norm(out, axis=-1, keepdims=True), 1e-6)
    out[~alpha] = 0.0
    return out


def ramp_ids(rgb, alpha):
    """-> (ramp, rank), (H, W) int, -1 off the paint: each painted pixel's colour ramp (palette colours joined
    while their chroma, colour with brightness divided out, is within RAMP of a neighbour's: single linkage)
    and its colour's brightness rank in that ramp, 0 darkest."""
    ramp, rank = np.full(alpha.shape, -1), np.full(alpha.shape, -1)
    if not alpha.any():
        return ramp, rank
    cols, inv = np.unique(rgb[alpha], axis=0, return_inverse=True)
    chroma = cols / np.maximum(cols.sum(-1, keepdims=True), 1e-6)
    _, label = connected_components(np.linalg.norm(chroma[:, None] - chroma[None], axis=-1) < RAMP)
    lum = cols @ LUMA
    below = (label[:, None] == label[None]) & (lum[None] < lum[:, None])
    ramp[alpha], rank[alpha] = label[inv.ravel()], below.sum(1)[inv.ravel()]
    return ramp, rank


def edges(pic, rgb, alpha, north, steps=EDGE_STEPS, texture=TEXTURE):
    """Picture normals bevelled at every edge of the paint, EDGE strong at the edge and fading over EDGE_PX
    px: between neighbours of another ramp or EDGE_STEPS ranks apart in one, and at the silhouette. An edge
    pixel tilts toward the pixel across it: a groove on one face, a rounded corner between two, a rim falling
    away outside. The lower side of a depth jump (over JUMP px further north) keeps its normal: it sits under
    the higher side's rim. A smaller step within one ramp is texture: the same groove, TEXTURE strong, on its
    two pixels only. steps and texture are the sheet's own: an actor's (actor()) differ. north and back
    are untouched."""
    ramp, rank = ramp_ids(rgb, alpha)
    h, w = alpha.shape
    pad = lambda x, v: np.pad(x, 1, constant_values=v)
    R, K, A, N = pad(ramp, -1), pad(rank, -1), pad(alpha, False), pad(north, 0.0)
    tilt, grain = np.zeros((h, w, 2)), np.zeros((h, w, 2))
    for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        s = (slice(1 + dy, 1 + dy + h), slice(1 + dx, 1 + dx + w))
        step = np.abs(K[s] - rank)
        edge = alpha & (~A[s] | (R[s] != ramp) | (step >= steps))
        jump = A[s] & (north - N[s] > JUMP)
        tilt[edge & ~jump] += (dx, -dy)                                # picture (right, up)
        grain[alpha & ~edge & ~jump & (step > 0)] += (dx, -dy)
    unit = lambda t: t / np.maximum(np.linalg.norm(t, axis=-1, keepdims=True), 1e-9)
    out = pic.copy()
    out[..., :2] += texture * unit(grain)
    mark = (tilt != 0).any(-1)
    if mark.any():
        d, (r, c) = ndimage.distance_transform_edt(~mark, return_indices=True)
        same = (ramp == ramp[r, c]) & (np.abs(rank - rank[r, c]) < steps)    # no edge between it and its edge
        weight = np.clip(1 - d / EDGE_PX, 0, 1) * same * alpha
        out[..., :2] += EDGE * weight[..., None] * unit(tilt)[r, c]
    out /= np.maximum(np.linalg.norm(out, axis=-1, keepdims=True), 1e-6)
    out[~alpha] = 0.0
    return out


def encode(alpha, north, back, pic, body=None):
    """Solved maps -> (H, W, 5) uint8, the same as raycaster.Render.faces: the art normal and depth north in
    RGBA, the encoded back depth in the fifth channel. body (solve()'s cast): two more where it is finite, its axis's north
    (0 off it: plain depth) and its half depth: 1 to raycaster.REACH_MAX on a slice, raycaster.EMPTY on a row with none, 0
    on paint that a mesh casts for (NaN: `fronds` with `ribs`)."""
    t = np.radians(raycaster.TILT_DEG)                                     # art_normals tilts model -> picture; undo it
    normal = np.stack([pic[..., 0], (pic[..., 1] * np.sin(t) - pic[..., 2] * np.cos(t)) * raycaster.K,
                       pic[..., 1] * np.cos(t) + pic[..., 2] * np.sin(t)], -1)
    codes = [np.where(alpha, raycaster.north_code(back / raycaster.S), 0)]
    if body is not None:
        axis, half = np.isfinite(body[0]) & alpha, np.isfinite(body[1]) & alpha
        codes += [np.where(axis, raycaster.north_code(np.nan_to_num(body[0]) / raycaster.S), 0),
                  np.where(half, np.clip(np.round(np.nan_to_num(body[1]) / raycaster.S / raycaster.NORTH_MAX * 255), 1, raycaster.REACH_MAX), 0)]
        codes[-1] = np.where(alpha & (body[1] == 0), raycaster.EMPTY, codes[-1])
    codes = [c.astype(np.uint8) for c in codes]
    out = np.concatenate([raycaster.art_normals(normal, alpha, north / raycaster.S), np.stack(codes, -1)], -1)
    out[~alpha, :3] = 0                                                # art_normals packs a zero normal as grey
    return out


def demo():
    """Self-check: paint leans the sphere's normals (painted()), edges groove and rim (edges())."""
    import shapes                                                      # the sphere's normals; shapes never imports detail
    alpha = raycaster.sphere()
    mid = np.nonzero(alpha[:, 29])[0].max() - 14
    pic = picture_normal(shapes.shape(alpha)[2])
    rgb = np.zeros((60, 60, 3)) + (60, 140, 60)                       # a green sphere painted flat...
    rgb[mid - 2:mid + 3, 27:32] = (90, 200, 90)                        # ... a lit clump of the same ramp
    rgb[mid - 2:mid + 3, 15:20] = (150, 30, 30)                        # ... and a darker red berry
    lit_ = painted(pic, rgb, alpha)
    assert lit_[mid, 29, 0] < pic[mid, 29, 0] - 0.1 and lit_[mid, 29, 1] > pic[mid, 29, 1] + 0.1    # the clump leans top-left
    assert np.abs(lit_[mid, 17] - pic[mid, 17]).max() < 0.02           # the berry is colour, not shape
    assert np.abs(painted(pic, np.zeros((60, 60, 3)) + 100.0, alpha) - pic * alpha[..., None]).max() < 1e-9    # flat paint: geometry only
    # Edges on a flat 20 px square: red | blue is a groove (1, 1/2, 0 in from it), the silhouette a rim.
    sq, flat_ = np.ones((20, 20), bool), np.zeros((20, 20, 3)) + (0, 0, 1.0)
    rb = np.zeros((20, 20, 3)) + (200, 40, 40)
    rb[:, 10:] = (40, 40, 200)
    tilt = lambda k: k / np.hypot(1, k)                                # x of a flat normal tilted k sideways
    full = 0.9 * tilt(EDGE)                                            # a full-strength edge, within a tenth
    e = edges(flat_, rb, sq, np.zeros((20, 20)))
    assert e[10, 9, 0] > full and e[10, 10, 0] < -full and abs(e[10, 8, 0] - tilt(EDGE / 2)) < 0.01 \
        and (e[10, 7] == flat_[10, 7]).all()
    assert e[10, 0, 0] < -full and e[0, 5, 1] > full                    # the rim falls away outside
    grey = np.zeros((20, 20, 3)) + 60.0
    grey[:, 10:], grey[0, 0], grey[0, 1] = 140.0, 100.0, 120.0         # ranks 0 | 3: an edge
    assert edges(flat_, grey, sq, np.zeros((20, 20)))[10, 9, 0] > full
    grey[:, 10:] = 100.0                                               # ranks 0 | 1: texture, a weak 1 px groove
    e = edges(flat_, grey, sq, np.zeros((20, 20)))
    assert abs(e[10, 9, 0] - tilt(TEXTURE)) < 0.01 and abs(e[10, 10, 0] + tilt(TEXTURE)) < 0.01 \
        and (e[10, 8] == flat_[10, 8]).all()
    deep = np.zeros((20, 20))
    deep[:, 10:] = 10.0                                                # blue is 10 px further back: only red rounds
    e = edges(flat_, rb, sq, deep)
    assert e[10, 9, 0] > full and (e[10, 10] == flat_[10, 10]).all()
    two = np.full((8, 64, 4), (200, 40, 40, 255), np.uint8)                # a change of colour bevels (a plan sheet gets none: top_down.demo)
    two[:, 1::4] = (40, 40, 200, 255)
    assert edges(np.dstack([np.zeros((8, 64, 2)), np.ones((8, 64))]), two[..., :3].astype(float), two[..., 3] > 0,
                 np.zeros((8, 64)))[..., 0].any()


if __name__ == "__main__":
    demo()
