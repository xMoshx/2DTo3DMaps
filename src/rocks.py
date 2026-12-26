"""Cut rocks: the `facet`s on unmarked paint as one closed solid.

Every `facet` is one flat side. The sides meet at the painted edges, stand on the ground at their foot, and close the back as they
do the front; a `top` is the lid, level from front to back and free to climb sideways with the paint. How far the rock runs
either side of its upright axis is the least of its sides there, so it is a blocks.Block, and no more than its width there
allows in its foot's proportion, so one drawn to a point ends in one. Paint left with no `facet` is round (shapes.Stack) and the
sides cut into it. Light: each side's own, the lid's straight up, the round's its slope."""

import numpy as np
from scipy import ndimage

import blocks
import masks
import shapes
import sorting

# What the fit of the sides holds to, and how much each px of it counts (_sides()).
EDGE = 3.0      # two sides meet where the paint changes from one to the other
BASE = 4.0      # a side's lowest px stand on the ground
LID = 3.0       # a side ends at the lid's height where the two touch
RIM = 0.7       # at the outline a side meets its own back, on the axis
HOLD = 1.0      # the surface of the closed body under it (shapes.body()): how much it leans. Weaker, a crystal thins to a card
ORDER = 0.5     # no side stands in front of the one painted there
ROUNDS, STEP = 40, 0.6      # of the fit, and how far each goes
STEEP = 0.9     # px north a px up the picture: a side past 1 faces north
TOP = -2        # _sides(): the lid's px
FEW = 3         # px: a plane needs that many; under it the paint goes with the side beside it


def cut(whole, facets, lid, foot=None):
    """whole (H, W) bool: a rock's paint; facets (H, W): the number of the side painted at each pixel, 0 none; lid (H, W) bool: its
    `top`, or none; foot (H, W) bool or None. -> (the solid, north, back, world, note); north and back are its body's, for the
    paint the solid misses. Unmarked paint is round, but a slip under sorting.SPECK px goes with the side nearest it."""
    north, back, _, axis, _ = shapes.body(whole, lid, foot)
    drawn, x = (len(whole) - 1 - np.indices(whole.shape)[0]).astype(float), np.indices(whole.shape)[1].astype(float)
    numbers = np.where(whole & ~lid, facets, 0)
    ids = [k for k in np.unique(numbers[numbers > 0]) if (numbers == k).sum() >= FEW]
    side = np.full(whole.shape, -1)
    for i, k in enumerate(ids):
        side[numbers == k] = i
    bare = whole & ~lid & (side < 0)
    if ids and bare.sum() < sorting.SPECK:
        _, (r, c) = ndimage.distance_transform_edt(side < 0, return_indices=True)
        side[bare], bare = side[r, c][bare], np.zeros_like(bare)
    side[lid] = TOP
    climb = _climb(lid, drawn - axis) if lid.any() else None
    planes = _sides(side, whole, climb, axis, north, drawn, x) if ids else np.zeros((0, 3))
    if foot is not None and (foot := foot & whole.any(0)).any():
        deep, wide = (np.ptp(v) + 1 for v in np.nonzero(foot))
        proportion = deep / wide
    else:
        proportion = shapes.proportion(whole)[0]
    round_ = shapes.Stack(whole, proportion, axis) if bare.any() else None
    solid = _block(whole, axis, planes, climb, proportion, round_)
    faces = np.stack([planes[:, 0], planes[:, 1] - 1, planes[:, 1]], -1)
    world = np.zeros(whole.shape + (3,))
    world[side >= 0] = (faces / np.linalg.norm(faces, axis=-1, keepdims=True))[side[side >= 0]]
    world[lid] = 0.0, 0.0, 1.0
    if round_ is not None:
        world[bare] = round_.see(bare)[2][bare]
    return solid, north, back, world, f"rock {masks.where(whole)} {len(ids)} sides, axis n={axis:.1f} ({2 * solid.deep:.0f} deep)"


def _climb(lid, up):
    """The lid's height over the ground, a line along x (np.polyval()): the middle row of each column lies over the axis; up (H, W):
    each pixel's height if it does."""
    cols = np.nonzero(lid.any(0))[0]
    middle = [(up[lid[:, c], c].max() + up[lid[:, c], c].min()) / 2 for c in cols]
    return np.polyfit(cols, middle, min(1, len(cols) - 1), w=np.sqrt(lid.sum(0)[cols]))


def _sides(side, whole, climb, axis, north, drawn, x):
    """The planes (sides, 3): over the picture, a side's north is east x + up drawn + at. side (H, W): which side is painted at each
    pixel, TOP the lid, -1 none. Least squares over the px of the terms at the top of the module; ORDER asks only where it is
    broken, so it is taken again each round (a convex problem: it settles)."""
    h, w = side.shape
    count = side.max() + 1

    def of(k, x_, d):
        rows = np.zeros((len(k), count, 3))
        rows[np.arange(len(k)), k] = np.stack([x_, d, np.ones(len(k))], -1)
        return rows.reshape(len(k), 3 * count)

    terms = []
    for dy, dx in ((0, 1), (1, 0)):
        a, b = side[:h - dy, :w - dx], side[dy:, dx:]
        x_, d = (x + dx / 2)[:h - dy, :w - dx], (drawn - dy / 2)[:h - dy, :w - dx]
        on = (a >= 0) & (b >= 0) & (a != b)
        terms.append((of(a[on], x_[on], d[on]) - of(b[on], x_[on], d[on]), np.zeros(on.sum()), EDGE))
        for one, other in ((a, b), (b, a)):
            on = (one >= 0) & (other == TOP)
            if on.any():
                terms.append((of(one[on], x_[on], d[on]), d[on] - np.polyval(climb, x_[on]), LID))
    painted, around = side >= 0, np.pad(whole, 1)
    base = painted & (drawn == np.where(whole, drawn, np.inf).min(0)) & (drawn < axis)
    rim = painted & ~base & ~(around[1:-1, :-2] & around[1:-1, 2:] & around[:-2, 1:-1])
    for on, goal, weight in ((base, drawn, BASE), (rim, np.full(side.shape, axis), RIM), (painted, north, HOLD)):
        terms.append((of(side[on], x[on], drawn[on]), goal[on], weight))
    rows, goals = np.concatenate([r * k for r, _, k in terms]), np.concatenate([g * k for _, g, k in terms])
    square, right = rows.T @ rows, rows.T @ goals

    mine, x_, d = side[painted], x[painted], drawn[painted]
    at = np.stack([x_, d, np.ones(len(d))], -1)
    planes = np.linalg.lstsq(square, right, rcond=None)[0]
    for _ in range(ROUNDS):
        reach = at @ planes.reshape(-1, 3).T
        px, ahead = np.nonzero(reach > reach[np.arange(len(mine)), mine][:, None] + 1e-9)
        broken = (of(ahead, x_[px], d[px]) - of(mine[px], x_[px], d[px])) * ORDER
        step = np.linalg.lstsq(square + broken.T @ broken, right, rcond=None)[0] - planes
        planes = planes + STEP * step
        if np.abs(step).max() < 1e-3:
            break
    planes = planes.reshape(-1, 3)
    planes[:, 1] = np.minimum(planes[:, 1], STEEP)
    return planes


def _block(whole, axis, planes, climb, proportion, round_):
    """The solid; round_: the shapes.Stack its sides cut into, or None."""
    h, w = whole.shape
    ends = np.array([np.nonzero(row)[0][[0, -1]] if row.any() else (w, -1) for row in whole[::-1]], float)    # by drawn height
    low, high = ends[:, 0] - 0.5, ends[:, 1] + 0.5
    half = ndimage.gaussian_filter1d(np.maximum(high - low, 0) / 2, 1.0, mode="nearest")

    def depth(x, z):
        row = np.clip(np.floor(z + axis + 1e-6).astype(int), 0, h - 1)
        on = (x >= low[row]) & (x <= high[row]) & (z >= -0.5)
        if climb is not None:
            on &= z <= np.polyval(climb, x) + 0.25
        deep = proportion * half[row] if round_ is None else round_.depth(x, z)
        for east, up, at in planes:
            deep = np.minimum(deep, axis - (east * x + up * z + at) / (1 - up))
        return np.where(on, np.maximum(deep, shapes.CARD), -1.0)
    x, z = np.meshgrid(np.arange(w, dtype=float), np.arange(0.0, h))
    return blocks.Block(axis, max(float(depth(x, z).max()), shapes.CARD), depth)


def demo():
    """Self-check: a block with a corner to the viewer and a gable, both drawn from planes worked by hand."""
    # A post, its corner to the viewer: sides north = 6 -+ (x - 20) / 2, axis 10, so 4 deep either side where they meet, and drawn from 6 up
    # to 30 at the corner. Lid at 20 up: drawn 26 to 34 at the corner, a point at its ends (x 12, x 28: north 10).
    h, w = 45, 40
    up, x = (h - 1 - np.indices((h, w))[0]).astype(float), np.indices((h, w))[1].astype(float)
    front = 6 + np.abs(x - 20) / 2
    lid = (np.abs(up - 30) <= 10 - front) & (front <= 10)
    faces = (up >= front) & (up < front + 20) & (front <= 10) & ~lid
    facets = np.where(faces, np.where(x < 20, 1, 2), 0)
    foot = (np.abs(up - 10) <= 10 - front) & (front <= 10)
    solid, _, _, world, _ = cut(faces | lid, facets, lid, foot)
    assert abs(solid.axis - 10) < 0.6 and abs(solid.deep - 4) < 0.8, (solid.axis, solid.deep)
    want = np.array([-0.5, -1, 0]) / np.sqrt(1.25)
    assert world[h - 1 - 20, 15] @ want > np.cos(np.radians(8)) and world[h - 1 - 20, 25] @ (want * (-1, 1, 1)) > np.cos(np.radians(8))
    assert tuple(world[h - 1 - 30, 20]) == (0, 0, 1)
    see, rear, on = solid.sight(faces | lid)
    assert on[faces].mean() > 0.95 and np.abs(see - front)[faces & on].mean() < 0.5, np.abs(see - front)[faces & on].mean()
    assert np.allclose((see + rear)[h - 1 - 20, 18] / 2, solid.axis, atol=2), "as far behind its axis as before it"
    assert (solid.depth(np.array([20.0, 20.0]), np.array([19.0, 21.5])) > 0).tolist() == [True, False], "the lid shuts it 20 up"
    # Drawn to a point it ends in one, though neither side says so: as deep as its width there allows.
    spire = (up >= 4) & (np.abs(x - 20) <= np.minimum(6, (40 - up) / 2)) & (up < 40)
    solid, *_ = cut(spire, np.where(spire, np.where(x < 20, 1, 2), 0), np.zeros_like(spire))
    at = lambda z: solid.depth(np.array([20.0]), np.array([z]))[0]
    assert at(33.0 - solid.axis) < 0.75 * at(10.0) and at(38.0 - solid.axis) <= 1, (at(33.0 - solid.axis), at(10.0))
    # One side cut into an unmarked stone: flat there, round over the rest.
    ball = np.hypot(up - 20, x - 20) <= 12
    chip = ball & (x > 24)
    solid, _, _, world, _ = cut(ball, chip.astype(int), np.zeros_like(ball))
    plain, _, _, all_round, _ = cut(ball, np.zeros(ball.shape, int), np.zeros_like(ball))
    assert np.ptp(world[chip], axis=0).max() < 1e-9 and np.allclose(world[ball & ~chip], all_round[ball & ~chip])
    assert solid.depth(np.array([14.0]), np.array([8.0])) == plain.depth(np.array([14.0]), np.array([8.0])) and solid.deep > 3
    print("rocks.py demo ok")


if __name__ == "__main__":
    demo()
