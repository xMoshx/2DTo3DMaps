"""Marked blocks as closed solids, and what stands on what.

Every thing a `wall`, `top`, `round`, `log` or a `facet` on a wall draws is one solid, even front to back about one upright
axis (Block, or shapes.Stack for a `round`): at each column and height, how far it runs either side of that axis. build()
makes them from where shapes.boxes() stands the walls, tops and logs, stands the rounds on them, and looks every pixel through
into its own (shapes.Solid.sight()), which lights a lid and a `round` too (shapes.Solid.lit()); slices() writes what casts and shades itself, the body map's rows (bake.LEVEL).

What stands on a thing stands on its middle: a `round` moves there; a `wall` keeps the front its marks
give and gets a back as far behind that middle, so `thick=` is the depth of a wall that stands on nothing.
Walls that turn off one another where one is slanted, or a side seen edge-on, are one box, its front theirs in each column. A slanted one on nothing has an axis that
runs with it (shapes.Upright.run): it is as deep all along as its `top` is drawn, or as `thick=` says."""

import numpy as np
from scipy import ndimage

import masks
import shapes

TOUCH = np.ones((3, 3), bool)
ASIDE = 4           # px: how far aside a pixel its solid misses looks for its nearest surface


class Block(shapes.Upright):
    """A solid even front to back: axis, px north of the ground line; depth(x, z) -> how far it runs either side of the
    axis there, under 0 outside it; deep, the most it does; skin, shapes.Solid's, None where it is flat and its marks say which
    way it faces; row, where in a drawn row its slice is read, px up (a shapes.Stack's slices are the drawn rows themselves: 0)."""
    row = 0.5

    def __init__(self, axis, deep, depth, skin=None, run=None):
        self.axis, self.deep, self.depth, self.skin, self.run = axis, deep, depth, skin, run


def _ids(patches):
    return [int(k) for k in np.unique(patches) if k > 0]


def _over(p):
    """The pixels right above p's."""
    return np.pad(p, ((0, 1), (0, 0)))[1:]


def axes(things, own):
    """(H, W): the axis of the solid each pixel shows (own, build()'s), NaN on none."""
    x = np.arange(own.shape[1])
    lines = np.stack([t.at(x) for t in things] + [np.full(x.shape, np.nan)])
    return lines[own, x[None]]


def stands_tall(painted, north, axis, half, figure=False):
    """(H, W) bool: the slices whose upper edge casts as high as they stand. A pixel's slice is as high as its row is over its
    axis; a front with nothing drawn over it stands `half` higher, and with no `top` to hold that edge, grass would cast short. The top row of a
    round is no such front: seen from above it is under a px south of the axis (1.1: the maps hold quarters of a px). Nor is a figure's (H, W) bool."""
    open_ = np.r_[np.ones((1,) + painted.shape[1:], bool), ~painted[:-1]]
    return painted & open_ & (half >= 1) & (axis - north > 1.1) & (np.abs(axis - north - half) <= 0.5) & ~np.asarray(figure)


def _columns(x, width):
    return np.clip(np.round(x).astype(int), 0, width - 1)


def _box(front, axis, low, high, alpha):
    """From its front to as far behind its axis; front, axis, low, high (W,): those, and the heights it fills, in each column (high
    under low: none). A hole in the paint of its front is a hole through it."""
    h, w = alpha.shape
    half, middle = np.maximum(axis - front, shapes.CARD), float(np.median(axis[high >= low]))

    def depth(x, z):
        c = _columns(x, w)
        row = np.clip(h - 1 - np.floor(front[c] + z + 1e-6).astype(int), 0, h - 1)
        hole = ~alpha[row, c] & (z < high[c] - 1)
        return np.where((z >= low[c]) & (z <= high[c]) & ~hole, half[c], -1.0)
    return Block(middle, half[high >= low].max(), depth, run=axis - middle if np.ptp(axis) > 0 else None)


def _roof(axis, half, eave, ridge, foot, crest):
    """A hipped roof: `half` deep either side at its eave's height, a ridge over its axis; foot, crest (west, east): the
    columns its eave and its ridge span."""
    def depth(x, z):
        t = (z - eave) / (ridge - eave)
        c = np.clip(t, 0, 1)
        on = (t >= -0.5 / (ridge - eave)) & (t <= 1)
        on &= (x >= foot[0] + (crest[0] - foot[0]) * c - 0.5) & (x <= foot[1] + (crest[1] - foot[1]) * c + 0.5)
        return np.where(on, np.maximum(half * (1 - c), shapes.CARD), -1.0)
    return Block(axis, half, depth)


def _rim(box, half, low, high):
    """The top edge of a wall's box bevelled from both sides to its middle; half, low, high (W,): how deep it starts, from where to where
    in each column."""
    def depth(x, z):
        c = _columns(x, len(low))
        t = (z - low[c]) / np.maximum(high[c] - low[c], 0.5)
        return np.where((z >= low[c] - 0.5) & (t <= 1), np.maximum(half[c] * (1 - np.clip(t, 0, 1)), shapes.CARD), -1.0)
    return Block(box.axis, box.deep, depth, run=box.run)


def _lid(axis, half, low, tall, spans):
    """A half barrel lying on a box, as deep as it; spans (W,) bool: the columns it covers."""
    def depth(x, z):
        t = (z - low) / tall
        on = (t >= -0.5 / tall) & (t <= 1) & spans[_columns(x, len(spans))]
        return np.where(on, np.maximum(half * np.sqrt(np.maximum(1 - np.clip(t, 0, 1) ** 2, 0)), shapes.CARD), -1.0)

    def skin(x, n, z):
        return ((n - axis) / half) ** 2 + (np.maximum(z - low, 0) / tall) ** 2
    return Block(axis, half, depth, skin)


class _Build:
    """build()'s work: the solids made so far (things, own) and the steps that add to them, each once what may stand under
    it is there."""

    def __init__(self, alpha, placed, facet, swatch):
        self.alpha, self.placed, self.facet, self.swatch = alpha, placed, facet, swatch
        self.drawn = (len(alpha) - 1 - np.indices(alpha.shape)[0]).astype(float)
        self.things, self.notes, self.own = [], [], np.full(alpha.shape, -1)
        self.wall = np.where(facet > 0, 0, placed.walls)
        self.round = {r: (placed.rounds == r) | self.closing(placed.caps, r) for r in _ids(placed.rounds)}    # with its cap
        self.boxes = {}                                                # wall -> (its box's number, its walls, its front and height in each column)

    def closing(self, of, k):
        """The tops that close wall or round k; of: Placed's owner or caps."""
        return np.isin(self.placed.tops, [t for t, o in of.items() if o == k])

    def add(self, mask, thing, says=None):
        self.own[mask] = len(self.things)
        self.things.append(thing)
        if says:
            self.notes.append(f"{says} {masks.bounds_text(mask)} axis n={thing.axis:.1f} ({2 * thing.deep:.0f} deep)")

    def carrier(self, p):
        """The number of the solid p stands on: the one right under it, touching along half or more of the narrower of the
        two; None on the ground, or where it only brushes one."""
        h, axis = len(self.alpha), axes(self.things, self.own)
        cols = np.nonzero(p.any(0))[0]
        rows = h - p[::-1][:, cols].argmax(0)
        under = np.array([self.own[r, c] if r < h else -1 for r, c in zip(rows, cols)])
        on = under >= 0
        if not on.any():
            return None
        k = masks.most_common(under[on])
        wide = (axis[np.unique(rows[on])] == self.things[k].at(np.arange(axis.shape[1]))).any(0).sum()
        return k if 2 * on.sum() >= min(len(cols), wide) else None

    def stack(self, r, axis):
        return shapes.Stack(self.round[r], shapes.proportion(self.round[r])[0], axis)

    def standing_on(self, whole):
        """The rounds on top of whole, and those on top of them."""
        rounds, on = self.placed.rounds, []
        reach = whole
        while more := [r for r in _ids(rounds) if r not in on and (_over(reach) & (rounds == r)).any()]:
            on, reach = on + more, np.isin(rounds, on + more)
        return on

    def turned(self, k):
        """Wall k and the walls beside it that turn off it, one off another: one of the two is slanted, or a side seen edge-on, and their
        fronts meet, no further apart than a column of the steeper one takes them."""
        p, found = self.placed, [k]
        for a in found:
            for flip in (False, True):
                wall, north = (v[:, ::-1] if flip else v for v in (self.wall, p.north))
                beside = (wall[:, :-1] == a) & (wall[:, 1:] > 0) & (wall[:, 1:] != a)
                for b in _ids(np.where(beside, wall[:, 1:], 0)):
                    steep = max(abs(p.slopes[a]), abs(p.slopes[b]))
                    if b not in found and steep and np.median(np.abs(north[:, 1:] - north[:, :-1])[beside & (wall[:, 1:] == b)]) <= steep + 0.5:
                        found.append(b)
        return found

    def box(self, k):
        """Wall k, the walls that turn off it and the tops that close them."""
        (h, w), north, back = self.alpha.shape, self.placed.north, self.placed.back
        walls = self.turned(k)
        face = np.isin(self.wall, walls)
        whole = face | np.logical_or.reduce([self.closing(self.placed.owner, j) for j in walls])
        cols = np.nonzero(whole.any(0))[0]

        def line(part, of, how):
            """how(of) down each column of part, those between and past its columns as the ones beside them."""
            on = np.nonzero(part.any(0))[0]
            return np.interp(np.arange(w), on, [how(of[part[:, c], c]) for c in on])
        front, far = line(face, north, np.min), line(whole, np.maximum(north, back), np.max)
        flat = [j for j in walls if np.ptp(north[self.wall == j]) <= 0.5]
        near = front.min()
        if flat or len(walls) == 1 and not self.placed.slopes[k]:      # one axis, a flat wall's: as deep as what stands on it
            far = max([far.max()] + [near + 2 * self.stack(r, 0.0).deep for r in self.standing_on(whole)])
            axis = np.full(w, (near + far) / 2)
        else:
            axis = (front + far) / 2
        under = self.carrier(face)
        if under is not None and self.things[under].at(cols).max() - near >= 1:
            axis = self.things[under].at(np.arange(w))
        axis = np.maximum(axis, front + shapes.CARD)                   # a side that runs back past the middle: thin there
        height = np.where(whole, self.drawn - north, np.nan)
        low, high = np.full(w, np.inf), np.full(w, -1.0)
        down = 0.0 if under is not None else np.nanmin(height)         # what no solid carries (a banner's cloth) hangs: no lower than its paint
        for c in cols:
            low[c], high[c] = np.nanmin(height[:, c]), np.nanmax((height + face)[:, c])    # a front's top edge is a px over its top row
            r = np.nonzero(whole[:, c])[0].max() + 1
            if r < h and self.alpha[r, c]:
                low[c] = down                                          # on something: down into it, no gap between them
        for j in walls:
            self.boxes[j] = len(self.things), walls, front, high
        self.add(whole, _box(front, axis, low, high, self.alpha), "box")

    def roof(self, k, part):
        """The facets (part) on wall k's box, touching one another: a hipped roof when some close in from the sides, else its rim."""
        n, walls, front, _ = self.boxes[k]
        box, facets = self.things[n], _ids(self.facet * part)
        south = [j for j in facets if (_over(np.isin(self.wall, walls)) & (self.facet == j)).any()]
        sides = [j for j in facets if j not in south]
        if sides:
            self.hip(part, box, front.min(), south, sides)
        else:
            self.bevel(part, box, front, south)
        world = self.placed.world
        world[part] /= np.maximum(np.linalg.norm(world[part], axis=-1, keepdims=True), 1e-9)

    def hip(self, part, box, front, south, sides):
        drawn, world, cols = self.drawn, self.placed.world, np.indices(part.shape)[1]
        span = lambda p: np.nonzero(p.any(0))[0][[0, -1]].astype(float)
        eave, ridge = drawn[np.isin(self.facet, south) & part].min() - front, drawn[part].max() - box.axis
        foot, crest = span(part), span(part & (drawn == drawn[part].max()))
        self.add(part, _roof(box.axis, box.deep, eave, max(ridge, eave + 1), foot, crest), "roof")
        tall = max(ridge - eave, 1)
        for j in south:
            world[(self.facet == j) & part] = (0, -tall, box.deep)
        for j in sides:
            side = (self.facet == j) & part
            west = cols[side].mean() < foot.mean()
            world[side] = (-tall, 0, crest[0] - foot[0]) if west else (tall, 0, foot[1] - crest[1])

    def bevel(self, part, box, front, south):
        drawn, w = self.drawn, part.shape[1]
        low, high = np.full(w, np.inf), np.full(w, -1.0)
        axis = box.at(np.arange(w))
        half = np.maximum(axis - front, shapes.CARD)
        for c in np.nonzero(part.any(0))[0]:
            low[c] = drawn[part[:, c], c].min() - front[c]
            high[c] = max(drawn[part[:, c], c].max() + 1 - axis[c], low[c] + 0.5)
        self.add(part, _rim(box, half, low, high), "rim")
        for j in south:                                                # its plane: from the wall's front to its middle
            r, c = np.nonzero((self.facet == j) & part)
            foot = low[c] + front[c]
            goal = front[c] + half[c] * (drawn[r, c] - foot) / np.maximum(high[c] + axis[c] - foot, 1)
            (px, pd, _), *_ = np.linalg.lstsq(np.stack([c, drawn[r, c], np.ones(len(r))], 1).astype(float), goal, rcond=None)
            self.placed.world[r, c] = (px, pd - 1, pd)

    def lid(self, k):
        """Log k lying along a box: a half barrel as deep as it. On no box it stays the shapes.Rod it is."""
        log = self.placed.logs == k
        under = self.carrier(log)
        high = next((high for n, _, _, high in self.boxes.values() if n == under), None)
        if high is None:
            return
        box = self.things[under]
        low, wide = float(np.median(high[high >= 0])), log.sum(0)
        tall = max(self.drawn[log].max() + 0.5 - box.axis - low, 1.0)
        self.placed.world[log] = 0.0, 0.0, 1.0                         # far past its ends or its ridge: as its ridge
        self.add(log, _lid(box.axis, box.deep, low, tall, wide >= 0.5 * np.median(wide[wide > 0])), "lid")

    def stand(self, r):
        """Round r on its axis: the middle of what carries it; else where its lowest row stands, as high as the marks under it
        or, with `stand` painted, that far north."""
        p, part, whole = self.placed, self.placed.rounds == r, self.round[r]
        base, axis, how = p.rises[r], None, "stands"
        painted = self.swatch[part][~np.isnan(self.swatch[part])]
        if painted.size:
            base, how = self.drawn[part].min() - masks.most_common(painted), f"stand n={masks.most_common(painted):.0f}"
            if base < 0:
                self.notes.append(f"error `stand` puts this `round` {masks.bounds_text(part)} {-base:.0f} px under the ground: use a smaller swatch")
                base = 0.0
        elif (under := self.carrier(part)) is not None:
            axis, how = float(self.things[under].at(np.nonzero(part)[1].mean())), "on the middle of what carries it"
        north, back, world, axis, _ = shapes.body(whole, whole & ~part, base=base, axis=axis)
        p.north[whole], p.back[whole], p.world[whole] = north[whole], back[whole], world[whole]
        stack = self.stack(r, axis)
        self.ends(stack, r)
        self.add(whole, stack)
        self.notes.append(f"round {masks.bounds_text(part)} axis n={axis:.1f} ({how})")

    def ends(self, stack, r):
        """Where round r's solid stops: at its cap, on up behind what hides its top, down into what it stands on."""
        alpha, drawn, rounds, h = self.alpha, self.drawn, self.placed.rounds, len(self.alpha)
        whole, cap = self.round[r], self.round[r] & (rounds != r)
        rows = np.nonzero(whole.any(1))[0]
        first, last = whole[rows[0]], whole[rows[-1]]
        covered = lambda y: y > 0 and 2 * (alpha[y - 1] & first).sum() >= first.sum()
        if cap.any():
            stack.high = (drawn[cap].max() + drawn[cap].min()) / 2 - stack.axis
        elif covered(rows[0]):                                         # on up as far as what covers it
            y = rows[0] - 1
            hides = rounds[y][first & (rounds[y] > 0)]
            if hides.size:
                y = np.nonzero(rounds == masks.most_common(hides))[0].min()
            else:
                while covered(y):
                    y -= 1
            stack.high = max(h - 1 - y - stack.axis, stack.high)
        stands = rows[-1] + 1 < h and alpha[rows[-1] + 1][last].all()    # on something all along: down into it; a dial over its post is not
        stack.low = -np.inf if stands else drawn[whole].min() - stack.axis + stack.r * last.sum() / 2 - 0.5    # its lowest oval's near edge is its lowest row


def build(alpha, placed, facet, swatch):
    """alpha (H, W) bool; placed: where shapes.boxes() stands each mark; facet the patch number of each `facet` pixel, 0 off it;
    swatch as boxes(). Writes placed's north, back and (all but a box's) world in place on every pixel of a solid.
    -> (the solids, (H, W) which one a pixel shows, -1 none, notes)."""
    b = _Build(alpha, placed, facet, swatch)
    lowest_first = lambda ids: sorted(_ids(ids), key=lambda k: np.nonzero(ids == k)[0].max(), reverse=True)
    roofs, count = ndimage.label(facet > 0, TOUCH)                     # facets that touch are one roof
    on_wall = {g: masks.most_common(b.wall[1:][q[:-1]]) for g in range(1, count + 1) if (q := _over(b.wall > 0) & (roofs == g)).any()}
    for k in lowest_first(b.wall):
        if k not in b.boxes:                                           # else it turned off one before it
            b.box(k)
            b.own[np.isin(roofs, [g for g, j in on_wall.items() if j in b.boxes[k][1]])] = b.boxes[k][0]    # what stands on its roof stands on it
    for g, k in on_wall.items():
        b.roof(k, roofs == g)
    for k in _ids(placed.logs):
        b.lid(k)
    for r in lowest_first(placed.rounds):
        b.stand(r)
    for t, thing in enumerate(b.things):
        look(b.own == t, thing, b.drawn, placed)
    return b.things, b.own, b.notes


def look(part, thing, drawn, placed):
    """Writes in placed (its north, back, world and tops, (H, W) each) the front and back of every pixel of part, looked through into its solid, and the light of a solid with a skin but on its
    painted tops, which lie level. Paint just past the solid lies on the surface nearest it aside; further off it keeps what it had."""
    front, rear, on = thing.sight(part)
    left, x = part & ~on, np.indices(part.shape)[1].astype(float)
    for aside in (s * d for d in range(1, ASIDE + 1) for s in (1, -1)):
        if not left.any():
            break
        f, _, hit = thing.sight(left, aside)
        front[hit], rear[hit], x[hit] = f[hit], np.minimum(f[hit] + 1, drawn[hit]), x[hit] + aside
        on, left = on | hit, left & ~hit
    placed.north[on], placed.back[on] = front[on], np.maximum(rear, front)[on]
    if thing.skin is not None:
        curved = on & (placed.tops == 0)
        placed.world[curved] = thing.lit(x[curved], front[curved], (drawn - front)[curved])


def slices(alpha, things, own, north, back, cast):
    """What casts and shades itself: cast (solve()'s) filled in place wherever it is NaN and a solid has a say. A pixel holds
    the slice drawn on its row, axis + height up: its own solid's; else the deepest there; and with none, its own axis and half
    depth 0, an empty row it still marches its solid from. Paint with no solid of its own takes the slice of one it lies on,
    whose surface it then never sinks under (north, back in place). Standing over one, on its axis (a gnomon on its dial), it is
    slices too and runs down into it through the empty rows between; clear of them all it stays plain depth."""
    h = len(alpha)
    Y, X = np.indices(alpha.shape)
    drawn = (h - 1 - Y).astype(float)
    axes = np.stack([t.at(X) for t in things])
    deep = np.stack([t.depth(X.astype(float), np.maximum(drawn - axis, 0.0) + t.row) for t, axis in zip(things, axes)])
    free = alpha & np.isnan(cast[0])
    mine = np.where(own >= 0, np.take_along_axis(deep, np.maximum(own, 0)[None], 0)[0], -1.0)
    lies = (north <= axes + deep) & (back >= axes - deep - 0.5)
    other = np.where((own >= 0) | lies, deep, -1.0)
    pick = np.where(mine > 0, own, np.where(other.max(0) > 0, other.argmax(0), own))
    filled = free & (pick >= 0)
    axis = np.take_along_axis(axes, np.maximum(pick, 0)[None], 0)[0]
    half = np.maximum(np.take_along_axis(deep, np.maximum(pick, 0)[None], 0)[0], 0.0)
    cast[0][filled], cast[1][filled] = axis[filled], np.minimum(half, np.maximum(drawn, axis))[filled]
    for t, thing in enumerate(things):
        on = filled & (own < 0) & (pick == t)
        if on.any():
            front, rear, hit = thing.sight(on)
            north[hit], back[hit] = np.minimum(north, front)[hit], np.maximum(back, rear)[hit]
    empty = filled & (cast[1] == 0)
    loose, count = ndimage.label(free & ~filled & (own < 0), TOUCH)
    for i in range(1, count + 1):
        part = loose == i
        on = empty & np.pad(part, ((1, 0), (0, 0)))[:-1]               # the empty rows right under it
        if not on.any() or abs(np.median((north + back)[part]) / 2 - (axis_ := float(np.median(cast[0][on])))) > 1:
            continue
        cast[0][part], cast[1][part] = axis_, np.maximum((back - north)[part] / 2, shapes.CARD)
        for y, x in zip(*np.nonzero(on)):
            while y < h and empty[y, x] and cast[0][y, x] == axis_:
                cast[1][y, x] = cast[1][y - 1, x]
                y += 1


def demo():
    """Self-check: a stack of two boxes, a hipped roof, a lid and a post with a dial, worked by hand."""
    import solve

    def solved(alpha, **marks):
        north, back, _, kind, notes, _, _, cast = solve.solve(alpha, masks.marks_of(alpha.shape, **marks))
        return north, back, kind, cast, notes

    # A box 10 wide, 8 tall, 6 deep with a second one, 6 wide, whose front stands 1 behind its front: both on axis 3 (the
    # top's 6 rows run 0..5, so its middle is 2.5), the upper one 1..4, the far top corner as whole as the near one.
    a = np.zeros((30, 16), bool)
    a[16:22, 3:13] = a[22:30, 3:13] = a[11:21, 5:11] = True
    lower, lid, upper = np.zeros_like(a), np.zeros_like(a), np.zeros_like(a)
    lower[22:30, 3:13], upper[11:21, 5:11] = True, True
    lid[16:22, 3:13] = True
    lid &= ~upper
    north, back, _, cast, _ = solved(a, wall=lower + 2 * upper, top=lid)
    assert np.allclose(cast[0][a], 2.5) and np.allclose(cast[1][24:27, 4], 2.5)
    assert np.allclose(north[lower], 0) and np.allclose(north[upper], 1) and np.allclose(cast[1][12, 6], 1.5)
    assert cast[1][19, 3] == 2.5 and (cast[1][16:19, 3] == 0).all(), "the box is 8 tall: over that its rows are empty"

    # thick= is the depth of a wall that stands on nothing; a hole in it is a hole.
    a = np.zeros((20, 12), bool)
    a[4:20, 2:10] = True
    a[10:13, 5:7] = False
    marks = masks.marks_of(a.shape, wall=a)
    marks["thick"] = 6.0
    cast = solve.solve(a, marks)[7]
    assert np.allclose(cast[0][a], 3) and cast[1][15, 3] == 3 and cast[1][8, 5] == 0, "row 8 holds the slice 8 up: in the hole"

    # A cloth hung on a pole (`stand`) stops at its own lowest row: torn paint under it is not in a slab down to the ground.
    a = np.zeros((40, 16), bool)
    cloth, pole = np.zeros_like(a), np.zeros_like(a)
    cloth[4:12, 2:12] = pole[12:40, 7:9] = a[12:20, 2:5] = True
    marks = masks.marks_of(a.shape, wall=cloth, round=pole, swatch=np.where(cloth, 2.0, np.nan))
    marks["thick"] = 4.0
    cast = solve.solve(a | cloth | pole, marks)[7]
    assert cast[1][8, 3] == 2 and not (cast[1][16:20, 2:5] > 0).any(), cast[1][:20, 3]

    # A roof on it: eave at the wall's front, ridge over its middle, both slopes even; a chest's lid is as deep as its box.
    a = np.zeros((40, 24), bool)
    face, front, sides = np.zeros_like(a), np.zeros_like(a), np.zeros_like(a)
    face[24:40, 4:20] = True
    for y in range(12, 24):
        front[y, 4 + (23 - y) // 2:20 - (23 - y) // 2] = True
    sides[12:24, 4:20] = ~front[12:24, 4:20]
    marks = masks.marks_of(a.shape, wall=face, facet=front + 2 * (sides & (np.indices(a.shape)[1] < 12)) + 3 * (sides & (np.indices(a.shape)[1] >= 12)))
    marks["thick"] = 8.0
    north, _, world, _, _, _, _, cast = solve.solve(face | front | sides, marks)
    assert np.allclose(cast[0][face | front], 4) and north[23, 12] < 0.5 and 3 < north[12, 12] <= 4
    assert world[18, 12, 1] < 0 < world[18, 12, 2] and world[18, 4, 0] < 0 < world[18, 19, 0]
    deep = cast[1][12:20, 12]
    assert (np.diff(deep) >= 0).all() and deep[0] <= 1.5, "it narrows to its ridge"
    lid = np.zeros_like(a)
    lid[18:24, 4:20] = True
    marks = masks.marks_of(a.shape, wall=face, log=lid)
    marks["thick"] = 8.0
    north, _, world, _, _, _, _, cast = solve.solve(face | lid, marks)
    assert np.allclose(cast[0][face | lid], 4) and cast[1][19, 10] > 2 and cast[1][36, 10] == 4
    # Its light is the slope of that half barrel, 4 deep either side and 5.5 - 4 = 1.5 tall over the wall's 16: up / south there.
    n, z = north[20, 10], 39 - 20 - north[20, 10] - 16
    assert abs(world[20, 10, 2] / -world[20, 10, 1] - (z / 1.5 ** 2) / ((4 - n) / 4 ** 2)) < 0.01, (world[20, 10], n, z)

    # A thin cap on its stem is lit as the dome you see: no pixel takes the light of its underside, which this view never shows.
    a = np.zeros((30, 20), bool)
    cap, stem = np.zeros_like(a), np.zeros_like(a)
    for y, half in zip(range(10, 15), (3, 5, 6, 7, 8)):
        cap[y, 10 - half:10 + half] = True
    stem[15:28, 8:12] = True
    world = solve.solve(cap | stem, masks.marks_of(a.shape, round=cap + 2 * stem))[2]
    assert (world[cap][:, 2] > 0.1).all(), world[cap][:, 2].min()

    # A dial on a post on a box: one axis, the box as deep as the dial.
    a = np.zeros((40, 20), bool)
    box, post, dial = np.zeros_like(a), np.zeros_like(a), np.zeros_like(a)
    box[32:40, 2:18] = post[16:32, 7:13] = dial[10:16, 3:17] = True
    ledge = np.zeros_like(a)
    ledge[28:32, 2:18] = True
    ledge &= ~post
    cast = solve.solve(box | post | dial | ledge, masks.marks_of(a.shape, wall=box, top=ledge, round=post + 2 * dial))[7]
    on = np.isfinite(cast[0])
    assert np.ptp(cast[0][on]) < 1e-6 and on[box | post | dial].all(), np.unique(cast[0][on])
    assert cast[1][36, 9] >= cast[1][13, 9] - 0.5, "the box is no thinner than the dial it carries"
    # Unmarked paint standing on it (a gnomon) goes down into it: no empty row between.
    top = np.zeros_like(a)
    top[10:16, 3:17] = True
    dial[10:16], dial[16:20, 3:17], blade = False, True, np.zeros_like(a)
    post &= ~dial
    blade[4:10, 9:11] = True
    cast = solve.solve(box | post | dial | ledge | top | blade, masks.marks_of(a.shape, wall=box, top=ledge + 2 * top, round=post + 2 * dial))[7]
    assert (cast[1][4:20, 9] > 0).all() and cast[1][10, 4] == 0, cast[1][:20, 9]


if __name__ == "__main__":
    demo()
