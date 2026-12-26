"""Shape recipes: a part's outline, and its marks, -> its front and back north and its normals.

inflate() is the Poisson film every recipe takes its section from. A recipe returns a solid (Solid): its sight() is a sightline through it, its see()
its pixels' front, back and light, all read off it. Lumps (Lump): hung(), a part over another's middle; mound(), a blob on its own footprint,
half an ellipsoid; footed(), a part on its declared `foot`; from_above(), a dome drawn from straight above. Still formulas that write maps: shape(), upright(), a stick or an upright;
body(): a marked solid or a `round`, one body on one axis; wall_planes() and boxes(): where the marked
walls, tops and logs stand; Upright: a closed solid even about an upright axis (axis_of()): Stack, a `trunk`, every drawn row a level slice, a trunk
carried on behind what covers it (behind()), Leaves, `tiers`, and Crown, a `crown`, whose slices are shaped by the leaves' lowest edge, and blocks.Block; Rod: a `log`, round about a line on the ground (cut_ends(), direction());
strands(): upright()'s section and that of `fronds` with `ribs`, round across every strand; Limbs: every other strand, a solid; ribbed(): the light of `fronds` with a line on each; stem(): the trunk of `branches`. Which recipe solves a part is solve.solve()'s choice (the marks; supports.py says what unmarked paint hangs on).
"""

from collections import namedtuple

import numpy as np
from scipy import ndimage, optimize, sparse
from scipy.sparse.csgraph import dijkstra
from scipy.sparse.linalg import spsolve

import masks
import raycaster

WALL_FIT = 1.0      # px: a wall's runs chain while their bottoms stay this close to one straight line
WALL_SNAP = 0.25    # a wall slope under this faces south: keeps hand-painted fronts square (crates, pillar)
STEP = 3.0          # px: a body's profile stepping more than this in one row is a ledge, not a slope
RAY = 1 / 16        # px: how finely body() steps along a pixel's ray
FLAT_FOOT = 0.8     # a wall whose lowest row is this much of its width stands on a flat foot: no log's cut end (cut_ends())
STUBBY = 1.4        # a log's paint less long for its width than this has no long axis to read (direction())
RIM_TILT = 0.9      # a body's wall leaning out over itself tilts down at most this times its arc (1 would face edge-on)
SLIVER = 2          # px: a wall no wider than this reads its north per column, its slope off the face beside it
CARD = 0.5          # px: half the depth of the thinnest solid
BALL = 1.05         # footed(): a footprint this many times narrower than the outline is a ball's contact, not a dome's equator
CROWN_DEEP, TRUNK_DEEP = 0.75, 1.0  # Stack: how deep a `crown` or `tiers` (a `trunk`) slice is for its width (a look; 1 casts 2.2 to 2.9 times a round's shadow)
SIGHT = 0.125       # px north between see()'s samples along a sightline
TWIG = 1.5          # px: half as thick as paint past its solid is (see())
EDGE = 1e-3         # px: a slice's half depth at its very edge; 0 is a row with no slice
FROND_FALL = 1.0    # a frond's two sides fall away from its rib this much a px out: 45 degrees (ribbed())
FROND_RIDGE = 1.5   # px out from its rib over which a frond turns from flat to that fall
PAD = 3             # px of air a Lump keeps round the canvas: its slope is read a px aside
SOFT = 0.6          # px: how far the film's own steps are smoothed before a lump's light is read off it
LEVEL_EDGE = 2      # rows: a lowest edge less deep than this is level; one row is all a pixel can be out by (Leaves)
NEAR = 8            # rows: how many of the nearest open ones say how wide a covered row is (behind())


def inflate(alpha, neumann=None, edge=False):
    """alpha (H, W) bool -> u: laplacian(u) = -1 on the paint, 0 off it. A film pushed up under a frame the
    shape of the sprite: lobes get their own smaller bulges, nooks pull thin. neumann (H, W) bool: pixels whose
    south edge is no edge (a part cut off where it stands): the film runs flat into it instead of down to 0.
    edge: the film reaches 0 on the paint's outline (pixel edges) instead of on the empty pixels beside it, so
    on a strip of n pixels sqrt(2u) is exactly the circle of radius n / 2 at the pixel centres."""
    rows, cols = np.nonzero(alpha)
    number = np.full(alpha.shape, -1)
    number[rows, cols] = np.arange(len(rows))
    p = np.pad(number, 1, constant_values=-1)
    here = number[alpha]
    i, j = [here], [here]
    for other in (p[2:, 1:-1], p[:-2, 1:-1], p[1:-1, 2:], p[1:-1, :-2]):
        on = other[alpha] >= 0
        i.append(here[on])
        j.append(other[alpha][on])
    mirror = neumann[alpha].astype(float) if neumann is not None else np.zeros(len(here))
    missing = 4 - (p[2:, 1:-1] >= 0)[alpha] - (p[:-2, 1:-1] >= 0)[alpha] - (p[1:-1, 2:] >= 0)[alpha] - (p[1:-1, :-2] >= 0)[alpha]
    diagonal = 4.0 - mirror + (missing - mirror if edge else 0)
    weights = np.concatenate([diagonal, -np.ones(sum(len(x) for x in i[1:]))])
    A = sparse.csr_matrix((weights, (np.concatenate(i), np.concatenate(j))), shape=(len(here), len(here)))
    u = np.zeros(alpha.shape)
    u[rows, cols] = spsolve(A, np.ones(len(here)))
    return u


def _egg(part, middle, sizes, hollow=None, gain=None, grounded=True):
    """The Lump an ellipsoid is through the camera: middle (x, north, up) px, up over the ground; sizes its half sizes (east, north,
    up). A point is drawn at north + up, so its silhouette is an oval hypot(b, c) half tall, and the sightline drawn
    r over its middle crosses it at north + r b^2 / (b^2 + c^2), as thick as the oval is there. The paint's film stands in for that
    thickness, so the outline is the paint's: on a true oval they are the same, elsewhere it follows the sprite. gain: the film's
    scale; None, its peak is the ellipsoid's.
    hollow (the `hollow` layer (H, W) bool, or None): on a part it is painted on, there and in the gaps, the surface is the
    ellipsoid's own: thin bars with gaps would each take their own depth from the film."""
    (x, north, up), (a, b, c) = middle, sizes
    drawn, X = _padded(part.shape)
    rise, tall = drawn - north - up, b * b + c * c
    exact = 1 - ((X - x) / a) ** 2 - rise ** 2 / tall                  # 1 in the silhouette's middle, 0 on its outline, under 0 past it
    film = inflate(np.pad(part, PAD))
    film *= max(exact[np.pad(part, PAD)].max(), 1e-3) / film.max() if gain is None else gain
    soft = ndimage.gaussian_filter(film, SOFT)
    if hollow is not None and (hollow & part).any():
        own = np.pad(hollow | ~part, PAD, constant_values=True)
        film, soft = np.where(own, exact, film), np.where(own, exact, soft)
    thick = (b * c) ** 2 / tall
    return Lump(north + rise * b * b / tall, film * thick, soft * thick, grounded)


def hung(alpha, over=None, hollow=None):
    """alpha (H, W) bool, a part that rests on something -> its Lump: a whole ellipsoid, its middle over `over` px north of the
    ground line. (With no `over`, one that touches the ground: shape().)
    Its half-width a is the drawing's, its half-depth b a * K (a footprint round in the model, K as deep in the world, as every prop
    solid is), and its half-height c what the drawn height leaves. The bounding box sets the tilt and the contact. It may
    reach under the ground, which solve() takes off and tells."""
    rows, cols = np.nonzero(alpha)
    a = (cols.max() - cols.min() + 1) / 2
    half = (rows.max() - rows.min() + 1) / 2
    b = a * raycaster.K if a * raycaster.K < half else half / np.sqrt(2)       # known limit: too flat for K leaves no height; it gets less depth instead
    c = np.sqrt(half * half - b * b)
    centre = len(alpha) - 1 - (rows.min() + rows.max()) / 2            # the shape's middle, drawn above the line
    contact = centre - c if over is None else over                     # its middle's north, where it touches what it is on
    return _egg(alpha, ((cols.min() + cols.max()) / 2, contact, centre - contact), (a, b, c), hollow,
                2 * (1 / a ** 2 + 1 / half ** 2), grounded=False)


def shape(alpha, over=None, hollow=None):
    """hung()'s depth and, for its light, the slope of that depth map -> (north px, back px, world normal (H, W, 3): east, north, up),
    all per pixel and relative to the ground line (the canvas's bottom row). North may be negative: south of the line.
    known limit: only what casts from another solid still takes its light from here, an actor (actors.py) and `fronds` with no
    `ribs`; it goes when both are lit from their own."""
    egg = hung(alpha, over, hollow)
    inner = (slice(PAD, -PAD),) * 2
    middle, reach = egg.middle[inner], np.sqrt(np.maximum(egg.chord[inner], 0))
    n = surface_normal(middle - reach)
    n[~alpha] = 0.0
    return np.where(alpha, middle - reach, 0.0), np.where(alpha, middle + reach, 0.0), n


def mound(alpha, hollow=None):
    """alpha (H, W) bool, a blob standing on its own -> its Lump: half an ellipsoid sitting on its
    footprint (its equator on the ground at the part's lowest row), fitted to the drawn height. A cast shadow
    shows height times 1 / tan(elevation), so a wrong guess should err low: a whole ellipsoid (hung()) floats its
    middle above the ground and stands back paint tall (a dome on a stalk under a low light).

    Half-width a from the width, half-depth b = a * K (a round footprint, as in hung()) unless the drawn height
    Hd is too short for it, then height c is what Hd leaves: the top of the dome draws at b + sqrt(b^2 + c^2).
    The drawing alone does not tell a low bush from a stone: a wide low one stands c = sqrt(tall) either way,
    and its `foot` (footed()) says which it is."""
    rows, cols = np.nonzero(alpha)
    a = (cols.max() - cols.min() + 1) / 2
    foot = len(alpha) - 1 - rows.max()                                 # the part's lowest row, drawn above the line
    tall = rows.max() - rows.min() + 1
    b = a * raycaster.K if tall >= 2 * a * raycaster.K + 1 else max((tall - 1) / 2, 0.5)
    c = np.sqrt(max((tall - b) ** 2 - b * b, 1.0))
    return _egg(alpha, ((cols.max() + cols.min()) / 2, foot + b, 0.0), (a, b, c), hollow)


def footed(part, foot, hollow=None):
    """An unmarked part standing on its declared footprint (part, foot (H, W) bool: the `foot` layer's object under
    it) -> its Lump: one ellipsoid cut by the ground. An outline does
    not hold a pose (a ball, a dome and a disc lying down draw one oval); the footprint does: on the ground drawn =
    north, so its rows are depth with no guess, centre nc, half-depth bd, half-width aw. With the outline's half-width
    W and top that fixes the ellipsoid. A footprint narrower than the outline (BALL) is a ball's contact, its equator
    above the ground: a = W, the cut at s = aw / a of the equator, b = bd / s, centre height c sqrt(1 - s^2). One as
    wide is a dome on its equator: a = aw, b = bd. c fits the drawn top either way (none left: it lies flat).
    A pixel stands at its
    lower edge (D = h - 1 - row, as mound()), the footprint's rows the same, so the lowest row sits on the ground.
    A lying round meets the ground in a strip, which no ellipsoid draws: a log takes the `log` mark, not a foot
    (with one its shadow fits half as well).
    part is only what stands on the foot: horns would widen and raise it, so a `bulk` mark leaves them out (solve._unmarked()).
    Paint drawn in front of the footprint (a skull's snout) lies on the ground there."""
    h = part.shape[0]
    rows, cols = np.nonzero(part)
    frows, fcols = np.nonzero(foot)
    nc = h - 1 - (frows.max() + frows.min()) / 2
    bd = (frows.max() - frows.min() + 1) / 2
    xc, aw = (fcols.max() + fcols.min()) / 2, (fcols.max() - fcols.min() + 1) / 2
    W = (cols.max() - cols.min() + 1) / 2
    top = h - 0.5 - rows.min()                                         # the top pixel's upper edge, on the same half-pixel
    if W > aw * BALL:
        a, s = W, aw / W
        b, lift = bd / s, np.sqrt(1 - s * s)
        c = _fit_height(lambda c: nc + c * lift + np.hypot(b, c), top, nc)
        return _egg(part, (xc, nc, c * lift), (a, b, c), hollow)
    c = _fit_height(lambda c: nc + np.hypot(bd, c), top, nc)
    return _egg(part, (xc, nc, 0.0), (aw, bd, c), hollow)


def from_above(shape, oval):
    """A dome drawn from straight above, on a canvas of that shape (oval (H, W) bool: its `dome` mark) -> its Lump. Seen from above an outline is the ground it stands on, so the mark's
    bounding oval is the dome's rim, 0 high, and its middle the top. The drawing holds no height: K as tall as half
    its width (5 px on a 20 px rib cage). Only the oval counts, not which pixels hold paint: ribs
    with gaps lie and are lit as the whole dome does there, and half a cage takes the full oval over empty canvas.
    A pixel z high stands at north = drawn - z, as everywhere (the engine has one projection, a plan sheet's too), so
    the solid leans south by its height: fine at a few px, wrong on anything tall, which nobody draws from above.
    Solid down to the ground under its drawn spot. Paint past the oval lies on the ground, facing up."""
    rows, cols = np.nonzero(oval)
    a, b = (np.ptp(cols) + 1) / 2, (np.ptp(rows) + 1) / 2
    drawn, X = _padded(shape)
    east, up = (X - (cols.max() + cols.min()) / 2) / a, (drawn - (shape[0] - 1 - (rows.max() + rows.min()) / 2)) / b
    z = raycaster.K * a * np.sqrt(np.maximum(1 - east ** 2 - up ** 2, 0.0))
    return Lump(drawn - z / 2, z * z / 4, z * z / 4)


def _fit_height(top_of, top, nc):
    """The ellipsoid height c whose drawn top top_of(c) (growing with c) is top; a sliver when even a flat one
    reaches past it."""
    lo = 1e-3
    return lo if top_of(lo) >= top else optimize.brentq(lambda c: top_of(c) - top, lo, abs(top) + abs(nc) + 1)


def _padded(shape):
    """A canvas with PAD px of air all round -> (how high each pixel is drawn, its column): what a Lump is worked out over."""
    Y, X = np.indices((shape[0] + 2 * PAD, shape[1] + 2 * PAD))
    return (shape[0] - 1 + PAD - Y).astype(float), X - PAD


def facing(slope):
    """A wall's slope (north px per px east) -> the way it faces, for messages."""
    return "S" if slope == 0 else ("SE" if slope < 1 else "E") if slope > 0 else ("SW" if slope > -1 else "W")


def surface_normal(m):
    """Front north m (H, W) px over the picture -> world normal (H, W, 3). The surface is (x, m, drawn - m);
    its tangents' cross product faces the camera."""
    d_row, d_x = np.gradient(m)
    d_drawn = -d_row
    n = np.stack([d_x, d_drawn - 1, d_drawn], -1)
    return n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-9)


def proportion(part):
    """How deep a round is for its width, and how deep its base runs: raycaster.K as deep as wide at the base oval's widest row (its
    own depth up), no deeper than the drawn height leaves."""
    rows, cols = np.nonzero(part)
    tall, span = np.ptp(rows) + 1, np.unique(rows)[::-1]
    left, right = (np.interp(np.arange(tall), rows.max() - span, f(cols, rows, span)) for f in (ndimage.minimum, ndimage.maximum))
    half, deep = (right - left + 1) / 2, 0.0
    for _ in range(tall):
        deep = max(min(raycaster.K * half[min(int(round(deep)), tall - 1)], (tall - 1) / 2), 0.5)
    return deep / half[min(int(round(deep)), tall - 1)], deep


def body(part, top=None, foot=None, base=0.0, axis=None):
    """An object standing on one upright axis (part (H, W) bool) -> (north, back, normal) over the canvas, the axis's
    north, the mask of its level paint. One body, and everything is read off it, so its cast, its self shadow and its
    shading agree: at every height its section is an oval as wide as the paint drawn there, all of one proportion.

    The oval's depth is the drawn one's: foot (H, W) bool, the object's declared footprint, gives its width, depth and
    middle (on the ground drawn = north, so its rows are depth); with none it is raycaster.K as deep as wide, and no
    deeper than the drawn height leaves. The axis stands at the middle of that oval, whose near edge is the lowest
    row, so the section at height z is drawn, at its widest, z + axis up. axis: the north of the body it is stacked
    on, shared. base: the height it stands at.
    top (H, W) bool, painted top faces: one reaching the summit closes the body with a flat lid, its middle on the
    axis; a lower one is a ledge, level with the body at its south edge. With no lid the body runs on behind what hides it.
    A ray through a pixel drawn D runs north n, up D - n; its first and last points inside are front and back, held
    at the height it stands on. A pixel the ovals miss (a tuft past the outline's rows) copies the nearest hit. Normals
    are the body's own (the oval across, the profile's slope up), so a held pixel cannot tilt one.
    known limit: every narrowing is read as height, so a disc lying flat stands as a dome; an envelope fit if one is drawn."""
    h = part.shape[0]
    top = np.zeros(part.shape, bool) if top is None else top & part
    rows, cols = np.nonzero(part)
    tall = rows.max() - rows.min() + 1
    ground = h - 1 - rows.max() - base                                 # the lowest row's north: n and z below are from there
    D = (rows.max() - np.indices(part.shape)[0]).astype(float)
    span = np.unique(rows)[::-1]
    left, right = (np.interp(np.arange(tall), rows.max() - span, f(cols, rows, span)) for f in (ndimage.minimum, ndimage.maximum))
    half, middle = (right - left + 1) / 2, (left + right) / 2
    if foot is not None:
        foot = foot & part.any(0)                                      # one foot under two objects: this one's share
        frows, fcols = np.nonzero(foot)
        deep = (np.ptp(frows) + 1) / 2
        at = rows.max() - frows.max() + deep
        ratio = deep / ((np.ptp(fcols) + 1) / 2)
    else:
        ratio, deep = proportion(part)
        at = deep
    floor = 0.0
    if axis is not None:
        at, floor = axis - ground, deep - (axis - ground)
    z_row = np.arange(tall) - at
    lid, ledges = np.inf, []
    cap, level = np.zeros(part.shape, bool), np.zeros(part.shape, bool)
    ids, count = ndimage.label(top)
    for k in range(1, count + 1):
        face = ids == k
        if face.sum() < masks.STRAY:
            continue
        level |= face
        if D[face].max() >= tall - 3:
            lid = (D[face].max() + D[face].min()) / 2 - at
            cap = cap | face
        else:
            ledges.append(face)
    half, middle = _profile(half), _profile(middle)
    grow, lean = _slope(half), _slope(middle)

    north, back, hit = np.zeros(part.shape), np.zeros(part.shape), np.zeros(part.shape, bool)
    normal = np.zeros(part.shape + (3,))
    n = np.arange(at - ratio * half.max() - 1, at + ratio * half.max() + 1, RAY)
    for row in span:
        xs = np.nonzero(part[row])[0]
        z = rows.max() - row - n
        zc = np.maximum(z, floor)
        a = np.interp(zc, z_row, half)
        u = (xs[:, None] - np.interp(zc, z_row, middle)) / a
        inside = (z <= lid) & (u ** 2 + ((n - at) / (ratio * a)) ** 2 <= 1)
        on = inside.any(1)
        first, last = inside.argmax(1), len(n) - 1 - inside[:, ::-1].argmax(1)
        reach = ratio * a * np.sqrt(np.maximum(1 - u ** 2, 0))          # the step hit, then the oval's own edge within that step
        at_row = np.arange(len(xs))
        north[row, xs] = np.clip(at - reach[at_row, first], n[first] - RAY, n[first])
        back[row, xs] = np.clip(at + reach[at_row, last], n[last], n[last] + RAY)
        hit[row, xs] = on
        u = np.clip(u[at_row, first], -1, 1)
        arc, zf = np.sqrt(1 - u * u), zc[first]
        up = np.maximum(-ratio * (np.interp(zf, z_row, grow) + u * np.interp(zf, z_row, lean)), -RIM_TILT * arc)
        normal[row, xs] = np.where((z[first] > lid - 1.5 * RAY)[:, None], (0.0, 0.0, 1.0), np.stack([ratio * u, -arc, up], -1))
    _, (r, c) = ndimage.distance_transform_edt(~hit, return_indices=True)
    north, back, normal = np.minimum(north[r, c], D), np.minimum(back[r, c], D), normal[r, c]
    north[cap] = D[cap] - lid
    for face in ledges:
        edge = face & ~np.roll(face, -1, 0)
        north[face] = D[face] - np.median((D - north)[edge])
    north = np.maximum(north, -max(ground, 0.0))                       # nothing stands south of the canvas's ground line
    normal[level] = (0.0, 0.0, 1.0)
    normal /= np.maximum(np.linalg.norm(normal, axis=-1, keepdims=True), 1e-9)
    back = np.maximum(back, north)
    return (np.where(part, north + ground, 0.0), np.where(part, back + ground, 0.0), np.where(part[..., None], normal, 0.0),
            at + ground, level)


def _profile(p):
    """A profile per drawn row, its pixel stairs smoothed out; a real step (over STEP) stays one."""
    out = p.copy()
    cuts = np.nonzero(np.abs(np.diff(p)) > STEP)[0] + 1
    for i, j in zip((0, *cuts), (*cuts, len(p))):
        out[i:j] = ndimage.gaussian_filter1d(p[i:j], 1.5, mode="nearest")
    return out


def _slope(p):
    """_profile()'s slope per row, level across a step: that is a ledge, not a lean."""
    d = np.diff(p)
    d = np.where(np.abs(d) > STEP, 0.0, d)
    return (np.r_[d[:1], d] + np.r_[d, d[-1:]]) / 2 if len(p) > 1 else np.zeros(1)


def cut_ends(log, walls):
    """The numbers of the walls (walls (H, W) int) that are the log's cut ends: at an end of the line through the two, meeting it
    along half its thickness or more, and round underneath: a wall with a flat foot is a box the log lies on (a chest's lid) or beside."""
    found = []
    for k in np.unique(walls[ndimage.binary_dilation(log, np.ones((3, 3))) & (walls > 0)]):
        end = walls == k
        rows, cols = np.nonzero(end)
        if np.ptp(cols[rows == rows.max()]) + 1 >= FLAT_FOOT * (np.ptp(cols) + 1):
            continue
        t = np.radians(masks.principal(log | end)[0])
        y, x = np.nonzero(log | end)
        along, across, on = x * np.cos(t) - y * np.sin(t), x * np.sin(t) + y * np.cos(t), end[y, x]
        at = (along[on].mean() - along.min()) / max(np.ptp(along), 1)
        meets = (ndimage.binary_dilation(end, np.ones((3, 3))) & log).sum()
        if abs(at - 0.5) > 0.2 and 2 * meets >= np.ptp(across[~on]):
            found.append(int(k))
    return found


def direction(log, ends):
    """Which way a log runs (log, ends (H, W) bool: its cut ends' paint) -> (degrees in the picture, whether the paint says so). One px
    north draws one px up, so the drawn direction is the one on the ground. It is the long axis of all its paint; a stubby one
    has none to speak of and runs from its cut end's middle to its own; with no cut end the long axis stands, a guess."""
    angle, aspect = masks.principal(log | ends)
    if aspect >= STUBBY:
        return angle, True
    if not ends.any():
        return angle, False
    (y0, x0), (y1, x1) = np.argwhere(ends).mean(0), np.argwhere(log & ~ends).mean(0)
    return float(np.degrees(np.arctan2(y0 - y1, x1 - x0)) % 180), True


def theil_sen(x, y):
    """Median of the pairwise slopes: a line through a ragged edge that one odd step can't tip."""
    i, j = np.triu_indices(len(x), 1)
    keep = x[j] != x[i]
    return float(np.median((y[j] - y[i])[keep] / (x[j] - x[i])[keep])) if keep.any() else 0.0


def wall_planes(face, open_below):
    """face (H, W) int: the wall layer's colour per pixel, 0 off a wall -> (plane number per pixel, 0 off a
    wall; {plane: (slope, sliver)}; notes). A wall is vertical, so its bottom edge is where it stands: a flat
    edge faces south, one rising east faces east-south. Each colour is one plane (patches_of); two faces that
    touch (a front and its side) are told apart by colour. A plane no wider than SLIVER beside a wider
    one is a side seen edge-on: its north is read per column, and its slope is the step from the face it turns
    off, since its own one or two columns say little. A wider plane's slope is its bottom edge's; an edge that is
    no straight line (two boxes in one patch) faces south. open_below (H, W) bool: where a column's lowest pixel shows the
    wall's true bottom (empty canvas, the ground line or a top under it); a hidden bottom doesn't count.
    slope: north px per px east."""
    h = face.shape[0]
    ids, count = masks.patches_of(face)
    width = {k: len(np.unique(np.nonzero(ids == k)[1])) for k in range(1, count + 1)}
    planes = [k for k in range(1, count + 1) if width.get(k, 0)]

    def bottoms(k):
        rows, cols = np.nonzero(ids == k)
        cs = np.unique(cols)
        lows = np.array([rows[cols == c].max() for c in cs])
        return cs, lows, h - 1 - lows

    info, notes = {}, []
    for k in planes:
        cs, lows, drawn = bottoms(k)
        slope, side = None, False
        if len(cs) <= SLIVER:
            for edge, outer in ((cs.min() - 1, cs.max()), (cs.max() + 1, cs.min())):
                if not 0 <= edge < face.shape[1]:
                    continue
                inner = cs.min() if edge < cs.min() else cs.max()
                rows = np.nonzero(ids[:, inner] == k)[0]
                touch = sorted({ids[r, edge] for r in rows} - {0, k})
                wide = [t for t in touch if len(bottoms(t)[0]) > SLIVER]
                if wide:
                    tc, _, td = bottoms(wide[0])
                    slope, side = (drawn[cs == outer][0] - td[tc == edge][0]) / (outer - edge), True
                    break
        if slope is None:                                              # a front, however narrow: its own bottom edge
            shown = np.array([open_below[low, c] for c, low in zip(cs, lows)])
            x, y = cs[shown].astype(float), drawn[shown].astype(float)
            slope = theil_sen(x, y) if len(x) > 1 else 0.0
            off = np.abs(y - slope * x - np.median(y - slope * x)).max() if len(x) > 1 else 0.0
            if off > 2 * WALL_FIT:
                bend = [(max(np.abs(np.polyval(np.polyfit(x[:i], y[:i], 1), x[:i]) - y[:i]).max(),
                             np.abs(np.polyval(np.polyfit(x[i:], y[i:], 1), x[i:]) - y[i:]).max()), i)
                        for i in range(3, len(x) - 2)]
                bend = min(bend) if bend else (np.inf, 0)
                notes.append(f"W wall {masks.bounds_text(ids == k)} " + (f"bends at x{int(x[bend[1]])}: two faces in one colour? paint the far one in another colour"
                             if bend[0] <= WALL_FIT else f"bottom edge is no straight line ({off:.0f} px off)") + "; it faces south")
                slope = 0.0
        info[k] = (0.0 if abs(slope) < WALL_SNAP else float(slope), side)
    return ids, info, notes


Placed = namedtuple("Placed", "north back world walls tops rounds logs owner caps rises rods slopes notes")
Placed.__doc__ = """boxes()'s answer. north, back (H, W) px and world (H, W, 3) normals; walls, tops, rounds, logs (H, W) int: the number
of the wall plane, top, round or log at each pixel, 0 on none; owner {top: the wall whose box it closes}, caps {top: the
round it closes}, a top on neither in none; rises {round: how high the marks under it stand}; rods [(a log's pixels, its Rod)]; slopes {wall: px its front runs north per px east}; notes."""


def boxes(face, top_colour, round_colour, log_colour, swatch, alpha, thick=0.0):
    """face, top_colour, round_colour, log_colour (H, W) int: each layer's colour per pixel, 0 off it (patches_of); swatch
    (H, W) north px, NaN unpainted (`stand`) -> Placed: every mark numbered and all but the rounds stood (a round stands on
    the middle of what carries it, which blocks.build() knows). Lowest wall first, so a box standing on another finds that
    top already solved, then the slivers and the logs (each a Rod, its cut ends (cut_ends()) with it).
    On a flat face drawn = north + height fixes the one the face leaves free, and
    a ray leaves through the box's floor or its back wall, whichever is first. thick: px every wall runs back north of its
    face at least (the wall layer's thick=): a card's depth, or a box's whose top hides under a lid; 0 as drawn."""
    h = face.shape[0]
    drawn = (h - 1 - np.indices(face.shape)[0]).astype(float)
    north, back, normal = np.zeros(face.shape), np.zeros(face.shape), np.zeros(face.shape + (3,))
    top = top_colour > 0
    tops, top_count = masks.patches_of(top_colour)
    drums, drum_count = masks.patches_of(round_colour)
    below = np.zeros(face.shape, bool)
    below[:-1] = ~alpha[1:] | top[1:]
    below[-1] = True
    walls, info, notes = wall_planes(face, below)
    wide = [k for k, (_, side) in info.items() if not side]

    # Each top meets its box's wall along the top's lowest row in each column; a top over an upright round is its cap.
    owner, meet, heights, bases, fars, caps = {}, {}, {}, {}, {}, {}
    for t in range(1, top_count + 1):
        rows, cols = np.nonzero(tops == t)
        under, edge, on = [], [], []
        for c in np.unique(cols):
            low = rows[cols == c].max()
            if low + 1 < h and walls[low + 1, c] in wide:
                under.append(walls[low + 1, c])
                edge.append((c, drawn[low, c]))
            elif low + 1 < h and drums[low + 1, c]:
                on.append(drums[low + 1, c])
        if len(on) > len(under):
            caps[t] = masks.most_common(on)
        elif under:
            owner[t] = masks.most_common(under)
            meet[t] = [e for e, u in zip(edge, under) if u == owner[t]]
        else:                                                          # no wall under it: on the ground here; solve() lifts it onto unmarked paint under it
            heights[t] = 0.0
            north[tops == t] = back[tops == t] = drawn[tops == t]

    def lowest(k):
        return np.nonzero(walls == k)[0].max()

    for k in sorted(wide, key=lowest, reverse=True):
        patch = walls == k
        rows, cols = np.nonzero(patch)
        slope = info[k][0]
        lows = {c: drawn[rows[cols == c].max(), 0] for c in np.unique(cols)}
        ref = min(lows, key=lambda c: (lows[c] - slope * c, c))         # the lowest point against the slope stands on its base
        painted = swatch[patch][~np.isnan(swatch[patch])]
        base = 0.0
        if painted.size:
            n0 = masks.most_common(painted)
            ref = int(np.median(cols[(swatch[patch] == n0)]))
        else:
            below_ = [tops[rows[cols == c].max() + 1, c] for c in np.unique(cols) if rows[cols == c].max() + 1 < h]
            under = [t for t in below_ if t in heights]
            base = heights[masks.most_common(under)] if 2 * len(under) >= len(np.unique(cols)) else 0.0
            n0 = lows[ref] - base
        north[patch] = n0 + slope * (cols - ref)
        normal[patch] = np.array([slope, -1.0, 0.0]) / np.hypot(slope, 1.0)
        far = north[patch].max() + thick                               # thick: the least depth, a card's or a box's whose top hides under a lid
        mine = [t for t, o in owner.items() if o == k]
        for t in mine:
            heights[t] = float(np.median([d - (n0 + slope * (c - ref)) for c, d in meet[t]]))
            north[tops == t] = drawn[tops == t] - heights[t]
            far = max(far, north[tops == t].max())
        for t in [None] + mine:
            region = patch if t is None else tops == t
            back[region] = np.maximum(np.minimum(drawn[region] - base, far), north[region])
        bases[k], fars[k] = base, far
        notes.append(f"wall {masks.bounds_text(patch)} s={slope:.2f} faces {facing(slope)} n0={n0:.1f}" + (f" on a top {base:.0f} up" if base else ""))

    def stands_on(patch, lows):
        """(base height, the wide wall it touches): the top under it, or else where that wall stands."""
        under = [tops[low + 1, c] for c, low in lows.items() if low + 1 < h and tops[low + 1, c] in heights]
        near = walls[ndimage.binary_dilation(patch, np.ones((3, 3))) & np.isin(walls, wide)]
        k = masks.most_common(near) if near.size else 0
        return heights[masks.most_common(under)] if under else bases.get(k, 0.0), k

    def column_lows(rows, cols):
        return {c: rows[cols == c].max() for c in np.unique(cols)}

    for k in (k for k, (_, side) in info.items() if side):
        patch = walls == k
        rows, cols = np.nonzero(patch)
        lows = column_lows(rows, cols)
        base, near = stands_on(patch, lows)
        painted = swatch[patch][~np.isnan(swatch[patch])]
        for c, low in lows.items():
            north[rows[cols == c], c] = masks.most_common(painted) if painted.size else drawn[low, c] - base
        back[patch] = np.maximum(np.minimum(drawn[patch] - base, fars.get(near, north[patch].max())), north[patch])
        slope = info[k][0]
        normal[patch] = np.array([slope, -1.0, 0.0]) / np.hypot(slope, 1.0)
        notes.append(f"wall sliver {masks.bounds_text(patch)} s={slope:.2f} faces {facing(slope)}")

    rises = {d: stands_on(drums == d, column_lows(*np.nonzero(drums == d)))[0] for d in range(1, drum_count + 1)}

    # Logs: each a Rod the way its paint runs, lying on what its lowest row lies on. A cut end is the log's, no wall.
    logs, log_count = masks.patches_of(log_colour)
    rods = []
    faces_ = walls.copy()
    for d in range(1, log_count + 1):
        patch = logs == d
        caps_ = cut_ends(patch, walls)
        ends = np.isin(walls, caps_)
        notes = [n for n in notes if not any(f"wall {masks.bounds_text(walls == k)} " in n or f"wall sliver {masks.bounds_text(walls == k)} " in n for k in caps_)]
        walls[ends] = 0
        whole = patch | ends
        rows, cols = np.nonzero(whole)
        base, _ = stands_on(whole, {c: rows.max() for c in np.unique(cols[rows == rows.max()])})
        angle, sure = direction(patch, ends)
        rod = Rod(whole, base, angle)
        n_, b_, w_ = rod.see(whole)
        rods.append((whole, rod))
        north[whole], back[whole], normal[whole], logs[ends] = n_[whole], b_[whole], w_[whole], d
        for k in caps_:                                                # its paint is the flat end, up to the rim
            end = ends & (faces_ == k)
            normal[end] = rod.facing(end)
        notes.append(f"log {masks.bounds_text(patch)} runs {angle:.0f} deg, {2 * rod.r(rod.a):.0f} to {2 * rod.r(rod.b):.0f} thick" + (f", {len(caps_)} cut end(s)" if caps_ else ""))
        if not sure:
            notes.append(f"warning this `log` {masks.bounds_text(patch)} is about as long as it is wide, so the way it runs ({angle:.0f} deg) is a guess: "
                         "paint its cut end as `wall`, or paint more of its length")
    normal[top & ~np.isin(tops, list(caps))] = (0.0, 0.0, 1.0)
    return Placed(north, back, normal, walls, tops, drums, logs, owner, caps, rises, rods, {k: slope for k, (slope, _) in info.items()}, notes)


def axis_of(part, r):
    """How far north of the ground line the axis of a standing part is: the middle of its lowest slice, the highest oval
    inside the paint (r times as tall as wide) whose south end is on the part's lowest row."""
    fine = 8                                                           # samples a px
    tall = max(int(round(fine / r)), 1)                                # rows stretched, so the oval is a circle
    m = np.pad(ndimage.binary_fill_holes(part), 1)
    inside = ndimage.distance_transform_edt(np.repeat(np.repeat(m, tall, 0), fine, 1)) / fine
    a = inside[np.arange(1, len(part) + 1) * tall + tall // 2].max(1)  # per row, the widest oval's half width
    drawn = len(part) - 1 - np.arange(len(part))
    low = drawn[part.any(1)].min()
    stands = (a > 0.4) & (drawn - r * a <= low + 1)
    return float(min(drawn[stands].max(), low + r * a.max())) if stands.any() else low + 0.5


class Solid:
    """What a mark builds: one closed body, which everything about its pixels is read off. A kind of it says norths() and holds(), or its
    own sight(); skin(x, n, z), under 0 inside, whose slope is its light; twig(), where paint that misses it stands; and `eye`, how
    far up in its pixel's row a sightline is taken."""
    eye = 0.0

    def sight(self, part, aside=0):
        """Looks through every pixel of part into it (lighting-solid-first.md, section 4): the sightline of a pixel drawn D up
        holds every point with north + height = D, none under the ground. aside: px east to look
        instead. -> (front, back, whether it hits) over the canvas: where it enters and where it last leaves."""
        Y, X = np.nonzero(part)
        D, n = len(part) - 1.0 - Y, self.norths()
        z = (D + self.eye)[:, None] - n
        x = np.broadcast_to(X[:, None] + float(aside), z.shape)
        hit = (z >= 0) & self.holds(x, n, z)
        front, back, on = np.zeros(part.shape), np.zeros(part.shape), np.zeros(part.shape, bool)
        front[part], back[part] = (np.minimum(n[i], D) for i in (hit.argmax(1), len(n) - 1 - hit[:, ::-1].argmax(1)))
        on[part] = hit.any(1)
        return front, back, on

    def see(self, part):
        """-> (front, back, world normal) over the canvas: sight(), and the slope of the skin
        where the sightline enters. Paint past the solid (a leaf tip, grass at the foot, a log's bark) is a twig TWIG px round where the
        solid says one stands."""
        Y, X = np.nonzero(part)
        D = (len(part) - 1 - Y).astype(float)
        f, b, on = (v[part] for v in self.sight(part))
        if not on.all():
            twig = self.twig(X, D)
            f, b = np.where(on, f, twig - TWIG), np.where(on, b, np.minimum(twig + TWIG, D))
        z = D + self.eye - f
        front, back, normal = np.zeros(part.shape), np.zeros(part.shape), np.zeros(part.shape + (3,))
        front[part], back[part] = f, b
        normal[part] = self.lit(X, f, z)
        return front, back, normal

    def lit(self, x, n, z):
        """The world normal (N, 3) of points on it: the slope of its skin there. One on the ground whose skin faces away from you is where
        the ground cuts it off: it stands upright, and a scrap that lies flat faces up."""
        slope = np.stack([self.skin(x + e, n + s, z + u) - self.skin(x - e, n - s, z - u) for e, s, u in np.eye(3)], -1)
        cut = (z < 0.5) & (slope[..., 2] < slope[..., 1])
        slope = seen(slope)                                            # the skin is smoother than the solid, so at a jag it can face away
        slope[cut, 2] = 0.0
        size = np.linalg.norm(slope, axis=-1, keepdims=True)
        return np.where(size < 0.5, (0.0, 0.0, 1.0), slope / np.maximum(size, 1e-9))


class Lump(Solid):
    """A body every sightline crosses once, the paint its outline: over a padded canvas (_padded()) the north of its middle on the
    sightline and the square of half its thickness there, at or under 0 past its outline; soft: that square, smoother, whose slope is the light.
    grounded: the ground cuts it off; else that is left to who stood it (solve()'s clamp, which tells).
    Its skin is (n - middle)^2 - thickness^2, whose slope is finite on the outline, where the depth map's own is not.
    `hollow` paint makes it a shell: the same skin, front and back, with air between (check_solids._slabs(); the caster draws no sides there, bake.HOLLOW)."""

    def __init__(self, middle, chord, soft, grounded=True):
        self.middle, self.chord, self.soft, self.grounded = middle, chord, soft, grounded

    def sight(self, part, aside=0):
        inner = (slice(PAD, -PAD), slice(PAD, -PAD))
        middle, half = (np.roll(v[inner], -aside, 1) for v in (self.middle, np.sqrt(np.maximum(self.chord, 0))))
        front, back = middle - half, middle + half
        if self.grounded:
            drawn = len(part) - 1.0 - np.indices(part.shape)[0]
            front, back = np.minimum(front, drawn), np.minimum(back, drawn)
        return np.where(part, front, 0.0), np.where(part, back, 0.0), part.copy()

    def skin(self, x, n, z):
        at = [len(self.middle) - 1 - PAD - (n + z), np.asarray(x, float) + PAD]
        middle, chord = (ndimage.map_coordinates(v, at, order=1, mode="nearest") for v in (self.middle, self.soft))
        return (n - middle) ** 2 - chord


class Sheet(Solid):
    """Paint lying flat: a `top` with no wall or round under it, on the ground (a lily pad, a slab), or `height` px up on other paint."""

    def __init__(self, height=0.0):
        self.height = height

    def sight(self, part, aside=0):
        at = np.maximum(len(part) - 1.0 - np.indices(part.shape)[0] - self.height, 0) * part
        return at, at.copy(), part.copy()

    def skin(self, x, n, z):
        return z - self.height


class Upright(Solid):
    """A closed solid even front to back about one upright axis, `axis` px north of the ground line: depth(x, z) -> how far it runs
    either side of it there, under 0 outside; deep: the most it does. A thing that stands slanted has an axis that runs with it:
    run, (W,) px how much further north than `axis` it is in each column, None where it does not."""
    run = None

    def at(self, x):
        """The axis at columns x."""
        if self.run is None:
            return np.broadcast_to(self.axis, np.shape(x))
        return self.axis + self.run[np.clip(np.round(x).astype(int), 0, len(self.run) - 1)]

    def norths(self):
        """The norths a sightline is stepped over, one sample on the axis, where a row meets its own slice."""
        k = np.ceil((self.deep + (0 if self.run is None else np.abs(self.run).max())) / SIGHT) + 1
        return self.axis + SIGHT * np.arange(-k, k + 1)

    def holds(self, x, n, z):
        """Whether a point is in it."""
        return self.depth(x, z) >= np.abs(n - self.at(x))

    def twig(self, x, drawn):
        """Where a pixel that misses it stands: on the axis, or on the ground where it is drawn."""
        return np.minimum(self.at(x), drawn)


class Rod(Solid):
    """A `log`: round about one level line that runs any way across the ground, at `base` px up. part: all its paint, its cut ends' too;
    angle: the way it runs, degrees in the picture (direction()). Across that line the outline is as wide as the paint, tapering
    straight (a hole or a stub moves neither edge); a circle r high draws r sqrt(1 + cos^2) either side of its middle, and its
    ends r |sin| past the line's own, since the view looks down on it at 45 degrees. A sightline's front and back hold all of it."""
    eye = 0.5                                                          # the middle of the pixel: a log is a few rows tall

    def __init__(self, part, base, angle):
        Y, X = np.nonzero(part)
        up = len(part) - 0.5 - Y
        self.base, self.c, self.s = base, np.cos(np.radians(angle)), np.sin(np.radians(angle))
        t, p = X * self.c + up * self.s, up * self.c - X * self.s
        steps = np.floor(t - t.min()).astype(int)
        ks = np.unique(steps)
        at, cut = t.min() + ks + 0.5, len(ks) // 5
        inner = slice(cut, len(ks) - cut) if len(ks) >= 5 else slice(None)

        def edge(v):
            lean = theil_sen(at[inner], v[inner])
            return np.array([lean, np.median(v[inner] - lean * at[inner])])
        low, high = edge(np.array(ndimage.minimum(p, steps, ks)) - 0.5), edge(np.array(ndimage.maximum(p, steps, ks)) + 0.5)
        self.middle, self.half = (low + high) / 2, (high - low) / 2 / np.sqrt(1 + self.c ** 2)
        a, b = t.min() - 0.5, t.max() + 0.5
        a, b = a + self.r(a) * abs(self.s), b - self.r(b) * abs(self.s)
        self.a, self.b = (a, b) if b - a > 1 else ((a + b - 1) / 2, (a + b + 1) / 2)
        n = np.array([self.line(e)[1] for e in (self.a, self.b)])
        self.span = n.min() - self.r(a) - self.r(b), n.max() + self.r(a) + self.r(b)

    def r(self, t):
        """Its radius at t along its line."""
        return np.maximum(np.polyval(self.half, t), CARD)

    def line(self, t):
        """(x, north) of its line at t."""
        m = np.polyval(self.middle, t)
        return t * self.c - m * self.s, t * self.s + m * self.c - self.base - self.r(t)

    def norths(self):
        return np.arange(self.span[0], self.span[1] + SIGHT, SIGHT)

    def skin(self, x, n, z):
        """How far a point is outside it, px: at or under 0 in it."""
        flat = x * self.c + n * self.s
        t = flat + self.base * self.s
        for _ in range(4):                                             # t runs along the drawn line, which lies base + r over the ground's
            r = self.r(np.clip(t, self.a, self.b))
            t = flat + (self.base + r) * self.s
        across = n * self.c - x * self.s - np.polyval(self.middle, t) + (self.base + r) * self.c
        return np.maximum(np.hypot(across, z - self.base - r) - r, np.maximum(self.a - t, t - self.b))

    def holds(self, x, n, z):
        return self.skin(x, n, z) <= 0

    def twig(self, x, drawn):
        """Where a pixel that misses it stands: where its sightline passes it closest."""
        n = self.norths()
        z = drawn[:, None] + self.eye - n
        return n[np.where(z >= 0, self.skin(x[:, None], n, z), np.inf).argmin(1)]

    def facing(self, end):
        """The way the flat end painted at `end` (H, W) bool faces: out along the line."""
        y, x = np.argwhere(end).mean(0)
        out = 1.0 if x * self.c + (len(end) - 0.5 - y) * self.s > (self.a + self.b) / 2 else -1.0
        return out * np.array([self.c, self.s, 0.0])


class Stack(Upright):
    """A `trunk` as a solid, turned as on a lathe: every drawn row a level slice at its own height, an oval as wide as the paint there
    and r times as deep, on one upright axis `axis` px north of the ground line (a tree from the side
    looks as from the front). outline: the paint it is read from, a trunk's behind what covers it too (behind()). closed: it
    ends at its top row; else something covers that end, and it runs on up inside that as far as its top row shows its front."""

    row = 0.0                                                          # its slices are the drawn rows (blocks.Block)

    def __init__(self, outline, r, axis, closed=True):
        rows = np.nonzero(outline.any(1))[0][::-1]
        ends = np.array([np.nonzero(outline[y])[0][[0, -1]] for y in rows], float)
        smooth = lambda v, px: ndimage.gaussian_filter1d(v, px, mode="nearest")
        self.r, self.axis = r, axis
        self.z = len(outline) - 1 - rows - axis                        # per slice, lowest first: its height
        self.mid, self.half = smooth(ends.mean(1), 1.0), smooth((ends[:, 1] - ends[:, 0] + 1) / 2, 1.0)
        self.even = smooth(self.half, 1.5)                             # the body less its outline's jags: what the light falls on
        self.low, self.high = self.z.min() - 0.5, self.z.max() + (0.5 if closed else r * self.half[-1] + 1)
        self.deep = r * self.half.max()                                # it reaches this far south and north of the axis

    def skin(self, x, n, z):
        """How far a point is outside the smooth body, px, whose slope is the normal. It has no underside: the view looks down on
        it, so no pixel shows one, and a slope taken over that edge darkened a thin cap's rim."""
        a, m = np.interp(z, self.z, self.even), np.interp(z, self.z, self.mid)
        return np.maximum(a * (np.hypot((x - m) / a, (n - self.axis) / (self.r * a)) - 1), z - self.high)

    def _oval(self, x, z):
        """Half the depth of the slice nearest height z at column x, 0 past its ends."""
        a, m = np.interp(z, self.z, self.half), np.interp(z, self.z, self.mid)
        return self.r * a * np.sqrt(np.maximum(1 - ((x - m) / a) ** 2, 0))

    def depth(self, x, z):
        """How far it runs either side of the axis at column x, height z; under 0 outside it (blocks.Block's)."""
        half = self._oval(x, z)
        return np.where((half > 0) & (z >= self.low) & (z <= self.high), half, -1.0)

    def reach(self, shape, grounded):
        """(H, W): how far the slice drawn at each pixel runs south and north of the axis, which the caster and the self
        shadow read (bake.LEVEL): a sightline's front and back cannot hold a body this deep. grounded: it stands on its
        lowest row, so no slice reaches under the ground there."""
        Y, X = np.indices(shape)
        drawn = (shape[0] - 1 - Y).astype(float)
        half = np.maximum(self._oval(X, drawn - self.axis), EDGE)
        return np.minimum(half, np.maximum(drawn, self.axis)) if grounded else half


class Leaves(Stack):
    """`tiers` as a solid: a Stack's rows, as wide and as deep, whose shape from above is drawn, not an oval. The camera looks down at 45 degrees, so
    the leaves' lowest edge, under their widest row, is the near side of their widest ring: laid down, even front to back, it is every slice's shape.
    An edge under LEVEL_EDGE rows deep shows no near side (a mushroom's cap): that one stays round.
    light: the solid its light is read off, the Stack: a step in the outline runs all the way round, whatever shape its slices are."""

    def __init__(self, outline, r, axis):
        super().__init__(outline, r, axis)
        rows, cols = np.nonzero(outline)
        whole = ndimage.binary_fill_holes(outline)[rows.min():rows.max() + 1, cols.min():cols.max() + 1]
        low = np.where(whole.any(0), len(whole) - 1 - whole[::-1].argmax(0), 0)        # each column's lowest paint
        under = low - whole.sum(1).argmax()                            # rows it hangs under the widest one
        near = ndimage.gaussian_filter1d(np.maximum(under + 1, 0.5), SOFT, mode="nearest")
        self.plan = np.pad(near / near.max(), 1) if under.max() >= LEVEL_EDGE else None      # how deep each column runs for the deepest, 0 past the ends
        self.light = Stack(outline, r, axis)

    def _oval(self, x, z):
        if self.plan is None:
            return super()._oval(x, z)
        a, m = np.interp(z, self.z, self.half), np.interp(z, self.z, self.mid)
        across = (x - m) / a                                           # -1 .. 1 over the slice, whose columns are the whole outline's, narrowed
        n = len(self.plan) - 2
        return self.r * a * np.where(np.abs(across) < 1, np.interp((across + 1) / 2 * n + 0.5, np.arange(n + 2), self.plan), 0)

    def see(self, part):
        front, back, _ = super().see(part)
        return front, back, self.light.see(part)[2]


class Crown(Leaves):
    """A `crown` as a solid: leaves in clumps. Leaves', but a clump at its outline is no ring round it: its light is a Lump's, blown up from the outline
    as a bush's, so a clump shapes the leaves beside it and nothing across the crown."""

    def __init__(self, outline, r, axis):
        super().__init__(outline, r, axis)
        rows, cols = np.nonzero(outline)
        west, east, top, low = cols.min(), cols.max(), rows.min(), rows.max()
        a, half = (east - west + 1) / 2, (low - top + 1) / 2
        b, c = half * np.array([r * a, half]) / np.hypot(r * a, half)  # the solid's own depth and height, to scale, drawn as tall as the paint
        self.light = _egg(outline, ((west + east) / 2, axis, len(outline) - 1 - (top + low) / 2 - axis), (a, b, c),
                          gain=2 * (1 / a ** 2 + 1 / half ** 2), grounded=False)


class Limbs(Upright):
    """The strands of a thing that forks (`branches` beside their stem, `fronds` round their trunk's top): each round, whatever way it runs, in the
    upright plane of the axis they share, every drawn row at its own height, as a Stack's. part: all the thing's paint, whose film (inflate()) says how thick
    a strand is, so one runs into its stem with no edge between; on: the pixels that are strands. Only what is drawn: no strand is made up at the
    front or the back."""

    row = 0.0

    def __init__(self, part, on, axis):
        film = 2 * inflate(np.pad(part, PAD), edge=True)
        self.axis, self.on = axis, np.pad(on, PAD)
        self.half, self.soft = np.sqrt(np.maximum(film, 0)), ndimage.gaussian_filter(film, SOFT)
        self.deep = self.half[self.on].max(initial=CARD)

    def depth(self, x, z):
        """Upright's: the strand drawn at column x on the row at height z."""
        h, w = self.on.shape
        row = np.clip(h - 1 - PAD - np.floor(z + self.axis + 0.5).astype(int), 0, h - 1)
        col = np.clip(np.floor(np.asarray(x) + 0.5).astype(int) + PAD, 0, w - 1)
        return np.where(self.on[row, col], self.half[row, col], -1.0)

    def skin(self, x, n, z):
        """As a Lump's: its slope is finite on the outline too."""
        at = [len(self.on) - 1 - PAD - (z + self.axis), np.asarray(x, float) + PAD]
        return (n - self.axis) ** 2 - ndimage.map_coordinates(self.soft, at, order=1, mode="nearest")

    def reach(self, shape, grounded):
        """Stack.reach()'s, EDGE off the strands."""
        inner = (slice(PAD, -PAD),) * 2
        half = np.maximum(np.where(self.on, self.half, 0)[inner], EDGE)
        drawn = (shape[0] - 1 - np.indices(shape)[0]).astype(float)
        return np.minimum(half, np.maximum(drawn, self.axis)) if grounded else half


def seen(normal):
    """World normals (..., 3) -> the same, unit length: what you see never faces away from you, one that would is turned edge-on."""
    away = np.minimum(normal[..., 2] - normal[..., 1], 0) / 2
    normal = normal + away[..., None] * np.array([0, 1, -1])
    return normal / np.maximum(np.linalg.norm(normal, axis=-1, keepdims=True), 1e-9)


def behind(part, paint):
    """A standing part carried on behind the paint drawn over it (paint (H, W) bool: everything drawn) -> (its whole
    outline, never past the paint; whether its top shows). A row's end beside other paint is hidden: the row is as wide as
    its NEAR nearest rows with both ends open, measured from the end that shows; with neither (or none of the row showing), its middle is on the line
    through its nearest rows'. With no open row at all it stays as painted."""
    other = np.pad(paint & ~part, 1)
    rows = np.arange(np.nonzero(part.any(1))[0][0], np.nonzero(part.any(1))[0][-1] + 1)
    top, seen = part[rows[0]], part[rows].any(1)
    shows = 2 * (other[rows[0], 1:-1] & top).sum() < top.sum()         # `other` is padded: row y here is the one above
    x0, x1 = part[rows].argmax(1), part.shape[1] - 1 - part[rows, ::-1].argmax(1)
    west, east = seen & ~other[rows + 1, x0], seen & ~other[rows + 1, x1 + 2]
    if not (west & east).any():
        return part.copy(), shows
    near = lambda y, on: np.nonzero(on)[0][np.argsort(np.abs(rows[on] - y), kind="stable")[:NEAR]]
    wide = np.array([np.median((x1 - x0)[near(y, west & east)]) for y in rows])
    a, b = np.where(west, x0, x1 - wide), np.where(east, x1, x0 + wide)
    for i in np.nonzero(~(west | east))[0]:
        k = near(rows[i], west | east)
        m = np.polyval(np.polyfit(rows[k], (a + b)[k] / 2, min(len(k) - 1, 1)), rows[i])
        a[i], b[i] = m - wide[i] / 2, m + wide[i] / 2
    a, b = np.where(seen, np.minimum(a, x0), a), np.where(seen, np.maximum(b, x1), b)
    whole, X = np.zeros(part.shape, bool), np.arange(part.shape[1])
    whole[rows] = (X >= np.floor(a + 0.5)[:, None]) & (X <= np.floor(b + 0.5)[:, None])
    return whole & paint, shows


def strands(part, plane, base, foot=None):
    """A part standing in the upright plane `plane` px north, round across every strand: the Poisson film is a round
    section across any strip whatever its direction (sqrt(2u) = sqrt(r^2 - x^2) on a strip of half-width r). foot: its
    pixels that stand on something, no edge there (Neumann); base: how high that is. -> (north, back) over the canvas."""
    drawn = (len(part) - 1 - np.indices(part.shape)[0]).astype(float)
    reach = raycaster.K * np.sqrt(2 * np.maximum(inflate(part, foot, edge=True), 0))
    north = plane - reach
    return north, np.maximum(np.minimum(drawn - base, plane + reach), north)


def _rib_line(mask):
    """One `ribs` colour's pixels -> its line as (x, y) canvas px in order from one end to the other, a point a pixel step."""
    rows, cols = np.nonzero(mask)
    at = np.stack([cols, rows], 1) + 0.5
    hops = ((at[:, None] - at) ** 2).sum(-1)                            # squared: many short hops beat one long one, so a gap is crossed once
    end = dijkstra(hops, indices=0).argmax()
    along = np.round(dijkstra(hops, indices=end)).astype(int)
    return np.array([at[along == k].mean(0) for k in np.unique(along)])


def rib_paths(ribs):
    """The lines of one thing's `ribs` ((H, W) int, a number a line, 0 none) -> ([its points from the middle to the tip], where they
    meet), canvas px. They meet in the middle: each starts at its end nearest the point the most of them end by."""
    lines = [_rib_line(ribs == k) for k in np.unique(ribs[ribs > 0])]
    ends = np.array([(line[0], line[-1]) for line in lines])                        # (lines, 2, xy)
    far = np.linalg.norm(ends.reshape(-1, 1, 1, 2) - ends, axis=-1).min(-1).sum(-1)
    middle = ends.reshape(-1, 2)[far.argmin()]
    lines = [line if np.linalg.norm(line[0] - middle) <= np.linalg.norm(line[-1] - middle) else line[::-1] for line in lines]
    return lines, np.mean([line[0] for line in lines], 0)


def ribbed(part, ribs):
    """Long leaves with a line drawn on each (`ribs`: (H, W) int, a colour a frond, 0 none) -> (how far north of their middle
    each pixel stands, its world normal), over the canvas. A pixel is the frond's whose line is nearest. Every frond is a roof: it
    follows its line (rib_paths()) out from the middle and its two sides fall away from it. How far north a line runs: a round crown's tips lie on a circle, which the 45 degree
    camera draws as one, a droop below the middle; the circle is fitted to the tips."""
    lines, middle = rib_paths(ribs)
    tips = (np.array([line[-1] for line in lines]) - middle) * (1, -1)              # east, drawn up
    (slope, _), *_ = np.linalg.lstsq(np.c_[2 * tips[:, 1], np.ones(len(tips))], (tips ** 2).sum(1), rcond=None)
    droop = max(-slope, 0.0)
    Y, X = np.indices(part.shape) + 0.5
    near, out, normal = np.full(part.shape, np.inf), np.zeros(part.shape), np.zeros(part.shape + (3,))
    for line, tip in zip(lines, tips):
        run = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
        t = np.linspace(0, run[-1], max(int(2 * run[-1]) + 1, 3))
        x, y = (ndimage.gaussian_filter1d(np.interp(t, run, line[:, k]), 3, mode="nearest") for k in (0, 1))
        north = t / max(run[-1], 1e-9) * (tip[1] + droop)
        ahead = np.gradient(np.stack([x, north, middle[1] - y - north], 1), axis=0)
        ahead /= np.maximum(np.linalg.norm(ahead, axis=1, keepdims=True), 1e-9)
        up = np.array([0, 0, 1.0]) - ahead[:, 2:] * ahead
        up /= np.maximum(np.linalg.norm(up, axis=1, keepdims=True), 1e-9)
        side = np.cross(ahead, up)
        drawn = np.stack([side[:, 0], -(side[:, 1] + side[:, 2])], 1)                # one px out to the side, as drawn
        away = np.stack([X[..., None] - x, Y[..., None] - y], -1)
        dist = np.linalg.norm(away, axis=-1)
        j = dist.argmin(-1)
        dist, away = (np.take_along_axis(v, i, a) for v, i, a in ((dist, j[..., None], -1), (away, j[..., None, None], -2)))
        px = (away[..., 0, :] * drawn[j]).sum(-1) / np.maximum((drawn[j] ** 2).sum(-1), 0.15)    # px out from the rib; a side seen edge-on tells little
        px = np.clip(px, -6, 6)
        mine = part & (dist[..., 0] < near)
        near[mine], out[mine] = dist[..., 0][mine], (north[j] + px * side[j][..., 1])[mine]
        normal[mine] = (up[j] + np.clip(px / FROND_RIDGE, -1, 1)[..., None] * FROND_FALL * side[j])[mine]
    return out, seen(normal)


def stem(part, axis):
    """The stem of a bare tree (`branches`) on its axis (axis_of()): from the foot up, on each row the strand it runs on into, the thickest where it forks
    -> (H, W) bool, the pixels within its half thickness of its middle, a sliver left beside it (under masks.STRAY px) with it, and
    all that is drawn under the axis's own row: its foot, no strand. One piece: its rows are level slices, so another blade's foot (a clump
    of grass) would fill the ground between the two."""
    thick = ndimage.distance_transform_edt(np.pad(part, 1))[1:-1, 1:-1]
    rows, middle, half, run, foot = np.nonzero(part.any(1))[0][::-1], {}, {}, None, None
    for y in rows:
        ids, count = ndimage.label(part[y])
        runs = [np.nonzero(ids == i)[0] for i in range(1, count + 1)]
        if run is not None:
            runs = [r for r in runs if r[0] <= run[-1] + 1 and r[-1] >= run[0] - 1]
        if not runs:
            break
        run = max(runs, key=lambda r: thick[y, r].max())
        most = run[thick[y, run] >= thick[y, run].max() - 0.01]
        at = most[np.argmin(np.abs(most - (most.mean() if y == rows[0] else middle[last])))]
        foot = at if foot is None else foot
        half[y] = thick[y, at]
        run = run[np.abs(run - at) <= half[y] + 1]
        middle[y], last = run.mean(), y
    ys = np.array(sorted(middle))
    mid, wide = (ndimage.gaussian_filter1d([v[y] for y in ys], 2, mode="nearest") for v in (middle, half))
    out = part & ((len(part) - 1 - np.indices(part.shape)[0]) < axis)
    out[ys] |= part[ys] & (np.abs(np.arange(part.shape[1]) - mid[:, None]) <= wide[:, None])
    slivers, count = ndimage.label(part & ~out, np.ones((3, 3)))
    for i in range(1, count + 1):
        if (slivers == i).sum() < masks.STRAY:
            out |= slivers == i
    pieces, _ = ndimage.label(out, np.ones((3, 3)))
    return pieces == pieces[rows[0], foot]


def upright(part, base):
    """A part standing in one upright plane (its axis's), every strand round (strands()): a trunk, a curved palm trunk
    and a bare tree's branches all come out as tubes, with no skeleton. The plane is where the lowest row's tube has
    its axis; that row stands on its base. -> (north, back, normal) over the canvas, the plane's north."""
    h = part.shape[0]
    low = np.nonzero(part)[0].max()
    foot = part & (np.indices(part.shape)[0] == low)
    plane = (h - 1 - low) - base + raycaster.K * foot.sum() / 2
    north, back = strands(part, plane, base, foot)
    return north, back, surface_normal(north), plane


def demo():
    """Self-check against the sphere worked by hand (raycaster.sphere()), and a log's rod."""
    import detail                                                      # the picture frame; detail never imports shapes
    alpha = raycaster.sphere()
    north, back, n = shape(alpha)
    rows = np.nonzero(alpha[:, 29])[0]
    low, top = rows.max(), rows.min()
    contact = (59 - 29.5) - 10
    at = lambda above: north[low - int(round(above)), 29] - contact    # north from the contact, drawn px above the lowest
    assert abs(at(0) + 8.85) < 1 and abs(at(4.1) + 10) < 1 and abs(at(14.1) + 7.07) < 1    # the lowest centre sits half a pixel in from the rim's -7.07
    assert abs(at(24.1)) < 1.5 and 4 < north[top, 29] - contact < 7.07    # south, back, then north; a pixel centre stops short of the rim's 7.07
    assert abs(back[low - 14, 29] - contact - 7.07) < 1                   # the ray leaves the far side: mirror of the entry at -7.07
    pic = detail.picture_normal(n)
    mid = low - 14
    assert pic[mid, 29, 2] > 0.95                                      # the camera-facing point faces the viewer
    assert pic[mid, 29 + 18, 0] > 0.6 and pic[mid, 29 - 18, 0] < -0.6  # the rim faces east / west
    assert pic[top, 29, 1] > 0.5 and pic[low, 29, 1] < -0.5            # the top faces up, the bottom down
    assert (back[alpha] >= north[alpha]).all() and (n[~alpha] == 0).all() and (north[~alpha] == 0).all()
    # Where the ground cuts a solid off, a pixel never takes the light of the part under it: upright, or up where it has no slope at all.
    class Under(Solid):
        def skin(self, x, n, z):
            return x * 0 - 5 * z - n * (x > 0)
    assert np.allclose(Under().lit(np.array([5.0, 5.0, -5.0]), np.zeros(3), np.array([0.0, 9.0, 0.0])),
                       [(0, -1, 0), (0, -np.sqrt(0.5), -np.sqrt(0.5)), (0, -1, 0)])
    # A band of rows 10..19 spans drawn 10 (row 19's lower edge) to 20 (row 10's upper edge): its middle at 15, so a log 5 / sqrt 2
    # round that lies east-west, its line that far south of 15. Its front and back are as far from that line, and it lies on the ground.
    band = np.zeros((30, 40), bool)
    band[10:20, 5:35] = True
    rod = Rod(band, 0.0, 0.0)
    r = 5 / np.sqrt(2)
    assert np.isclose(rod.r(20), r) and np.isclose(rod.line(20)[1], 15 - r) and np.isclose(rod.b - rod.a, 30), "the band's middle is on pixel edges"
    f, b, on = rod.sight(band)
    mid = [(f + b)[y, 20] / 2 for y in (14, 15)]
    assert on.all(where=band) and abs(np.mean(mid) - (15 - r)) < 0.3 and abs((b - f)[14, 20] - np.sqrt(2) * r) < 0.3
    # The same with a bite out of its top is as thick; a stubby one has no way to run, till its cut end says it.
    bite = band.copy()
    bite[10:15, 15:22] = False
    assert np.isclose(Rod(bite, 0.0, 0.0).r(20), r)
    stub, face = np.zeros((40, 40), bool), np.hypot(*(np.indices((40, 40)) - 25.5)) <= 6
    for y in range(18, 26):
        stub |= np.roll(face, y - 26, 0)
    stub &= ~face
    assert not direction(stub, face & False)[1] and direction(stub, face) == (90.0, True), direction(stub, face)
    box = np.zeros((40, 40), int)
    box[26:34, 16:36] = 2
    assert cut_ends(stub, face.astype(int)) == [1] and cut_ends(band, np.pad(box[26:34, 16:36], ((20, 2), (10, 10)))) == []
    # A wide low blob (krummholz): its outline alone stands it stone-low; a shallow foot stands it a bush, a foot as
    # deep as the paint leaves it lying flat. Nothing reaches under the ground, the back never in front.
    low_ = np.zeros((30, 60), bool)
    low_[4:29, 5:55] = True
    drawn = (29 - np.indices(low_.shape)[0]).astype(float)
    def foot_(rows):
        f = np.zeros(low_.shape, bool)
        f[rows, 5:55] = True
        return f
    height = lambda n: (drawn - n)[low_].max()
    bush, stone, bare = (thing.see(low_) for thing in (footed(low_, foot_(slice(26, 29))), footed(low_, foot_(slice(4, 29))), mound(low_)))
    assert height(bush[0]) > height(bare[0]) + 5 > height(stone[0]) + 5, (height(bush[0]), height(bare[0]), height(stone[0]))
    for n_, b_, _ in (bush, stone):
        assert (n_[low_] <= drawn[low_]).all() and (b_[low_] >= n_[low_]).all()
    # A ball on a small contact hangs its lowest front off the ground; on a footprint as wide as itself it is a dome
    # whose lowest row sits on the ground.
    Y, X = np.mgrid[:40, :40]
    ball = ((X - 19.5) / 15) ** 2 + ((Y - 22.5) / 16) ** 2 <= 1
    low, drawn = np.nonzero(ball)[0].max(), (39 - Y).astype(float)
    contact = (np.abs(X - 19.5) < 4) & (Y >= low - 3) & (Y <= low)
    wide = (np.abs(X - 19.5) < 15) & (Y >= low - 8) & (Y <= low)
    stood = lambda part, *foot: footed(part, *foot).see(part)
    assert (drawn - stood(ball, contact)[0])[low, 19] > 1 > 0.5 > (drawn - stood(ball, wide)[0])[low, 19]
    # The light is the slope of the body it casts with: the depth map's own inside it, and on the outline, where that one breaks off, facing
    # out. A snout drawn in front of the foot lies on the ground, and what is seen of it faces the viewer.
    plain, height = stood(ball, contact), lambda n: drawn - n
    turn = lambda p, q: np.degrees(np.arccos(np.clip((p * q).sum(-1), -1, 1)))
    inner = ndimage.binary_erosion(ball, iterations=3) & (plain[0] < drawn - 1)
    assert turn(plain[2], surface_normal(plain[0]))[inner].max() < 6 and np.allclose(np.linalg.norm(plain[2][ball], axis=-1), 1)
    west, east = plain[2][22, 5], plain[2][22, 34]
    assert west[0] < -0.7 < 0.7 < east[0] and np.allclose(west * (-1, 1, 1), east, atol=1e-6) and (plain[2] @ (0, -1, 1))[ball].min() > -1e-9
    snouted = ball | ((abs(X - 19.5) < 3) & (Y > low - 3) & (Y < 40))
    snout = stood(snouted, ball & (Y >= low - 8) & (Y <= low - 5))
    ahead = snouted & (Y == 39)
    assert np.array_equal(snout[0][ahead], drawn[ahead]) and (snout[2] @ (0, -1, 1))[ahead].min() > 0.3
    # A hollow ball of crossed twigs: every twig on one smooth ball, where the film stood each at its own depth.
    twigs = ball & ((np.indices(ball.shape)[0] % 5 < 2) | (np.indices(ball.shape)[1] % 5 < 2))
    cage, film = stood(twigs, contact, twigs), stood(twigs, contact)
    inner = twigs & ndimage.binary_erosion(ball, iterations=5)
    assert (cage[1] >= cage[0]).all()
    bump = lambda m: np.abs(np.diff(m, axis=1))[inner[:, 1:] & inner[:, :-1]].max()
    assert bump(cage[0]) < bump(film[0]), (bump(cage[0]), bump(film[0]))
    # The same twigs with no foot are one smooth ball too, and lit as one.
    lump = lambda hollow=None: mound(twigs, hollow).see(twigs)
    cage, film = lump(twigs), lump()
    assert all(np.array_equal(p, q) for p, q in zip(lump(~ball), film)), "`hollow` painted elsewhere changes nothing"
    turn = lambda w: np.linalg.norm(np.diff(w, axis=1), axis=-1)[inner[:, 1:] & inner[:, :-1]].max()
    assert bump(cage[0]) < bump(film[0]) and turn(cage[2]) < 0.5 * turn(film[2]), (bump(cage[0]), bump(film[0]), turn(cage[2]), turn(film[2]))
    # A dome from straight above, 30 wide and 32 long: its rim on the ground, its middle K * 15 up and facing up, its
    # sides facing out all round, the south one steeper: it leans that way by its height. Ribs with gaps stand and are lit as the whole dome there.
    n_, b_, w_ = from_above(ball.shape, ball).see(ball)
    assert abs(height(n_)[ball].max() - raycaster.K * 15) < 0.05 and height(n_)[22, 5] < 2 and (height(b_)[ball] == 0).all()
    assert w_[22, 19, 2] > 0.99 and w_[22, 5, 0] < -0.8 < 0.8 < w_[22, 34, 0] and w_[7, 19, 1] > 0.45 and w_[38, 19, 1] < -0.8
    ribs = ball & ((Y // 3) % 2 == 0)
    assert all(np.array_equal(p[ribs], q[ribs]) for p, q in zip((n_, b_, w_), from_above(ribs.shape, ball).see(ribs)))
    past = ball | (Y == 0)
    assert np.array_equal(from_above(ball.shape, ball).see(past)[2][0, 19], (0, 0, 1)), "paint past the oval lies on the ground, facing up"
    # body(): a block 20 wide drawn 30 tall, its painted top the upper 10 rows. No foot: K as deep, 5 each way round an
    # axis 5 north; the lid's middle on the axis, so it stands 20 up and level. A foot 6 deep makes it 3 and 3.
    block = np.zeros((40, 40), bool)
    block[10:40, 10:30] = True
    lid, drawn = block & (Y < 20), (39 - Y).astype(float)
    n_, b_, w_, axis, lvl = body(block, lid)
    assert axis == 5 and np.allclose((drawn - n_)[lid], 24.5 - 5) and (w_[lid] == (0, 0, 1)).all() and np.array_equal(lvl, lid)
    assert abs(n_[30, 19]) < 0.05 and abs(b_[25, 19] - 10) < 0.05 and w_[30, 19, 1] < -0.99 and w_[30, 10, 0] < -0.8 < 0.8 < w_[30, 29, 0]
    foot = block & (Y >= 34)
    n_, b_, _, axis, _ = body(block, lid, foot)
    assert axis == 3 and abs((b_ - n_)[25, 19] - 6) < 0.05, (axis, (b_ - n_)[25, 19])
    both = np.pad(foot[:, :30], ((0, 0), (0, 10)), constant_values=False) | (foot[:, ::-1] & (X > 30))
    assert np.array_equal(body(block, lid, both)[0], n_), "a foot shared with a neighbour: this object's columns only"
    # A post on a post shares its axis, and stands on the canvas's ground all the way: the front is one line up.
    low, high = block & (Y >= 25), block & (Y < 25) & (np.abs(X - 19.5) < 5)
    first = body(low)
    assert abs(body(high, axis=first[3])[0][15, 19] - (5 - 2.5)) < 0.05
    # Stack: a ball on a post is as deep from the side as drawn from the front (CROWN_DEEP of each row's width), on the
    # post's axis, and faces out at its sides; nothing under the ground, every pixel on its solid.
    Y, X = np.mgrid[:60, :50]
    drawn = (59 - Y).astype(float)
    crown, post = (X - 25) ** 2 + (Y - 20) ** 2 <= 15 ** 2, (abs(X - 25) <= 3) & (Y >= 35)
    post &= ~crown
    axis = axis_of(post, TRUNK_DEEP)
    assert 1 <= axis <= 4
    ball = Crown(crown, CROWN_DEEP, axis)
    ph, ch = Stack(post, TRUNK_DEEP, axis).reach(post.shape, True), ball.reach(crown.shape, False)
    (pn, pb, _), (cn, cb, cw) = Stack(post, TRUNK_DEEP, axis).see(post), ball.see(crown)
    assert abs(2 * ch[20, 25] - CROWN_DEEP * 31) < 1.5 and abs(2 * ph[45, 25] - TRUNK_DEEP * 7) < 1
    side = np.array([2 * ch[y][crown[y]].max() for y in range(8, 33)])
    front = np.array([np.ptp(np.nonzero(crown[y])[0]) + 1 for y in range(8, 33)])
    assert np.abs(side - CROWN_DEEP * front).max() < 2                 # the side view is the front view
    assert (cb >= cn)[crown].all() and (cn <= drawn)[crown].all() and (pn <= drawn)[post].all() and (pb <= drawn)[post].all()
    assert cw[20, 12, 0] < -0.5 < 0.5 < cw[20, 38, 0] and cw[20, 25, 1] < -0.5
    assert (cw[..., 2] - cw[..., 1])[crown].min() > -1e-9              # nothing seen faces away from the viewer
    jag = crown & ~((np.abs(Y - 26) < 2) & (np.abs(X - 25) > 9))       # nor under a deep notch in the outline
    for kind in (Stack, Crown):
        jw = kind(jag, CROWN_DEEP, axis).see(jag)[2]
        assert (jw[..., 2] - jw[..., 1])[jag].min() > -1e-9
    # A bump on one side of the outline: tiers carry it round as a ring, a crown keeps it there.
    bump = crown | ((X - 40) ** 2 + (Y - 20) ** 2 <= 4 ** 2)
    groove = [np.abs(np.diff((kind(bump, CROWN_DEEP, axis).see(bump)[2] - kind(crown, CROWN_DEEP, axis).see(crown)[2])[10:31, 22], axis=0)).max()
              for kind in (Leaves, Crown)]                             # what it changes in the light from a row to the next, by the middle
    assert groove[1] < 0.5 * groove[0], groove
    # A dent in the leaves' lowest edge is a dent in their front and back, one in their top is not; the light of tiers stays the lathe's.
    under, over = (crown & ~((np.abs(X - 25) < 3) & cut) for cut in (Y > 28, Y < 12))
    slices = lambda kind, leaves: kind(leaves, CROWN_DEEP, axis).reach(crown.shape, False)[20]
    for kind in (Leaves, Crown):
        assert slices(Stack, under)[25] > slices(Stack, under)[18] and slices(kind, under)[25] < slices(kind, under)[18] - 1
        assert slices(kind, over)[25] >= slices(kind, over)[18]
    assert np.array_equal(Leaves(under, CROWN_DEEP, axis).see(under)[2], Stack(under, CROWN_DEEP, axis).see(under)[2])
    cap = crown & (Y <= 21)                                            # a cap's edge is level: round from above
    assert np.array_equal(slices(Leaves, cap), slices(Stack, cap)) and Leaves(cap, CROWN_DEEP, axis).plan is None
    spike = crown | ((abs(Y - 20) <= 0) & (X > 25) & (X < 46))          # a leaf past the ball: a twig at the axis, never a copy
    sn, sb, _ = ball.see(spike)
    # A post whose top is covered ends too, where the last of its front shows, and looks the same as one that never did.
    capped, endless = Stack(post, TRUNK_DEEP, axis, closed=False), Stack(post, TRUNK_DEEP, axis, closed=False)
    endless.high = np.inf
    assert capped.high < 60 and all(np.array_equal(p, q) for p, q in zip(capped.see(post), endless.see(post)))
    assert sn[20, 45] == axis - TWIG and sb[20, 45] == axis + TWIG and np.array_equal(sn[crown], cn[crown])
    # behind(): a post 7 wide leaning 1 px in 10 behind a leaf, one end hidden, then both: its whole width, on its line, and
    # its top closed only where nothing covers it.
    lean = np.abs(X - 25 - (59 - Y) // 10) <= 3
    lean &= Y >= 10
    leaf = ((Y >= 20) & (Y < 25) & (X >= 28)) | ((Y >= 12) & (Y < 16))
    whole, shows = behind(lean & ~leaf, lean | leaf)
    assert shows and np.abs(whole.sum(1) - lean.sum(1)).max() <= 1 and (whole ^ lean).sum(1).max() <= 2, (whole ^ lean).sum(1)
    assert not behind(lean & (Y >= 16), lean | leaf)[1] and np.array_equal(behind(lean, lean)[0], lean)
    # ribbed(): three straight fronds, west, east and one hanging at the viewer, whichever end a line was begun from. The side ones stand in
    # the middle's plane, the hanging one comes south; a frond's upper side faces up and north, its lower one down and at the viewer.
    fan, ribs = np.zeros((60, 60), bool), np.zeros((60, 60), int)
    fan[26:33, 5:55], fan[30:52, 27:34] = True, True
    ribs[29, 6:29], ribs[29, 32:54], ribs[31:52, 30] = 1, 2, 3
    off, light = ribbed(fan, ribs)
    assert abs(off[29, 10]) < 1 and abs(off[29, 50]) < 1 and off[50, 30] < -15, (off[29, 10], off[29, 50], off[50, 30])
    assert light[27, 45, 1] > 0.3 and light[31, 45, 1] < -0.3 and np.allclose(light[27, 15], light[27, 45], atol=0.1)
    assert np.allclose(np.linalg.norm(light[fan], axis=1), 1) and (light[fan] @ (0, -1, 1) > -1e-9).all() and light[45, 28, 0] < -0.3 < 0.3 < light[45, 33, 0]
    # strands(): a strip 6 wide in the plane 5 north is 6 * K deep about it, and never under the ground.
    strip = np.zeros((30, 20), bool)
    strip[:, 7:13] = True
    n_, b_ = strands(strip, 5.0, 0.0)
    assert abs((b_ - n_)[10, 9] - 6 * raycaster.K) < 0.3 and abs((b_ + n_)[10, 9] - 10) < 1e-6 and b_[29, 9] <= max(n_[29, 9], 0)


if __name__ == "__main__":
    demo()
