"""A top-down sheet's form (one with a hidden `plan` layer: blood, scratches, the terrain): shape from height,
colour from paint.

plan_map(): a frame's normals from its heights alone (height_normals()), a tile atlas's tile ringed by its world
neighbour's 1 px edge (apron()); decode_heights(): a Height layer's swatches -> heights; tones_of(): a tile atlas's
water palette (its TONES layer); spread_of(): where each of its tiles grows (its SPREAD layer). face_maps.py reads the sheet's plan layers (plan_marks(), plan_heights(),
the Unit's tile and variety, plan_tones()).
"""

import numpy as np

LEANS = (0.0, -np.sqrt(0.5), np.sqrt(0.5))     # facing the viewer, 45 degrees up: what leans on a wall's foot

# The top-down kind, a sheet with a hidden `plan` layer: baked into one
# format so tile atlases and lying sprites share one convention. <sheet>_height.png: R = HEIGHT_ZERO + the pixel's
# height in art px (signed), G B 0. Its normal is that height's slope (PLAN_NORMAL_GAIN per px of rise) and nothing
# else: the paint gives colour only.
HEIGHT_ZERO = 128
PLAN_NORMAL_GAIN = 2.25

# A tile atlas (`tile=`) is a dual-grid corner set: a tile's column is its corner bitmask, these bits for its top-left,
# top-right, bottom-left and bottom-right corner, and a row is one variant. Tiles that share a corner pair share their
# 1 px edge there (the art's rule), so a tile's world neighbour is known 1 px deep (apron()).
TILE_CORNERS = (1, 2, 4, 8)

# A tile atlas's water palette: the hidden `tones` layer's swatches, one px each, left to right on the first pixel
# row of a water row's column-0 tile (no corner wet, so never drawn), baked to <sheet>_tones.png (one pixel row per atlas
# row, these columns; clear on rows with no swatch). Named for what a water shader draws with them; the sheet marks no water.
TONE_SLOTS = ("deep", "water", "sky", "shallow", "lap", "glint", "mirror_dark", "mirror_mid")
TONES = "tones"     # a tile atlas's hidden water palette layer: plan_tones()

# A tile atlas's hidden `Spread` layer: where a tile that grows over another shows, one grey per pixel, for an engine that
# blends its ground from the tiles by a world noise. Black grows first, the lightest grey last; white, and what is
# not painted, never (NEVER). What a grey stands for on a tile that lies underneath is the engine's to say.
SPREAD = "Spread"
NEVER = 255


def decode_heights(paint, drawn, palette):
    """A Height layer's canvas (H, W, 4) -> each drawn pixel's height in art px (H, W), unpainted 0 (the ground).
    A colour off the palette stops: a silent 0 would fill a pit or flatten a step."""
    h = np.zeros(paint.shape[:2], np.float32)
    for y, x in zip(*np.nonzero((paint[..., 3] > 0) & drawn)):
        v = palette.get(tuple(int(c) for c in paint[y, x, :3]))
        if v is None:
            raise ValueError(f"Height ({x}, {y}): {tuple(paint[y, x, :3])} is not a height.gpl swatch")
        h[y, x] = v
    return h


def tones_of(paint, tile):
    """plan_tones' read of the `tones` layer's pixels (H, W, 4)."""
    n, rows = len(TONE_SLOTS), paint.shape[0] // tile
    spots = np.zeros(paint.shape[:2], bool)
    spots[np.arange(rows) * tile, :n] = True
    stray = (paint[..., 3] > 0) & ~spots
    if stray.any():
        y, x = np.argwhere(stray)[0]
        raise ValueError(f"`{TONES}` ({x}, {y}): a swatch off a row's first {n} px, read by nothing")
    out = np.zeros((rows, n, 4), np.uint8)
    for r in range(rows):
        line = paint[r * tile, :n]
        if not line[:, 3].any():
            continue
        if (line[:, 3] < 255).any():
            missing = [TONE_SLOTS[i] for i in np.nonzero(line[:, 3] < 255)[0]]
            raise ValueError(f"`{TONES}` row {r}: no opaque swatch for {', '.join(missing)}")
        out[r] = line
    return out


def spread_of(paint):
    """plan_spread's read of the `Spread` layer (H, W, 4) -> (H, W) uint8: its grey, NEVER where nothing is painted."""
    on = paint[..., 3] > 0
    off = on & ((paint[..., 0] != paint[..., 1]) | (paint[..., 1] != paint[..., 2]))
    if off.any():
        y, x = np.argwhere(off)[0]
        raise ValueError(f"`{SPREAD}` ({x}, {y}): {tuple(int(c) for c in paint[y, x, :3])} is not a grey")
    return np.where(on, paint[..., 0], NEVER).astype(np.uint8)


def face_tiles(wall, tile):
    """wall (H, W) bool, a tile atlas's `wall` marks -> (H, W) bool: every pixel of a tile that holds a wall face."""
    h, w = wall.shape
    held = wall.reshape(h // tile, tile, w // tile, tile).any(axis=(1, 3))
    return held.repeat(tile, 0).repeat(tile, 1)


def on_the_face(h, top, tile, variety, wall_height):
    """Heights (H, W) of a tile atlas -> the same, with no wall top standing south of the face under it. A face hangs half a
    tile below its top's middle line, so a lip drawn over it, or raised right above it, would stand px in front of it, and a
    height field holds no overhang: it would be a pillar there, shading the face behind it. Such a pixel takes the height that
    puts it on the face's line. top (H, W) bool: the wall tops; a half tile has a face when its upper corner is wall and its lower
    one is not (TILE_CORNERS); variety rows are no corner tiles."""
    tl, tr, bl, br = TILE_CORNERS
    row, col = np.indices(h.shape)
    corners, right = col // tile, col % tile >= tile // 2
    faced = np.where(right, (corners & tr > 0) & (corners & br == 0), (corners & tl > 0) & (corners & bl == 0))
    faced &= top & ~np.isin(row // tile, list(variety))
    return np.where(faced, np.minimum(h, wall_height + tile // 2 - 1 - row % tile), h)


def height_normals(h, stands=None):
    """Heights (H, W) art px -> unit normals (H, W, 3), x right y up: each pixel's slope (central differences,
    clamped at the canvas edge) at PLAN_NORMAL_GAIN. Level ground faces straight up.
    stands (H, W) bool or None: a wall's pixels. Its sides are upright, so the ground beside it does not slope up to it: a
    pixel off the wall takes a wall neighbour as level with itself. The wall's own edge still rounds off."""
    p = np.pad(h.astype(float), 1, mode="edge")
    s = np.zeros(p.shape, bool) if stands is None else np.pad(stands, 1, mode="edge")
    g, inner = PLAN_NORMAL_GAIN, (slice(1, -1), slice(1, -1))
    beside = lambda *at: np.where(s[at] & ~s[inner], p[inner], p[at])
    dx = (beside(slice(1, -1), slice(2, None)) - beside(slice(1, -1), slice(None, -2))) * 0.5
    dy = (beside(slice(2, None), slice(1, -1)) - beside(slice(None, -2), slice(1, -1))) * 0.5     # image y runs down, so y up is +dy here
    n = np.stack([-dx * g, dy * g, np.ones_like(dx)], -1)
    return n / np.linalg.norm(n, axis=-1, keepdims=True)


def plan_map(frame, heights=None, tile=None, variety=frozenset(), wall=None, top=None):
    """A frame lying on the floor (H, W, 4) uint8 -> its face map (H, W, 4), normals only: its height's form and
    nothing else (shape from height, colour from paint; the paint is
    drawn lit, so form read back from it lit every speck twice). Up-facing without heights. The ground is drawn
    in plan, so the normals are packed as they are, with no turn through the camera;
    alpha 1 is north 0. With tile (a tile atlas): a mesh lays any tile beside any other whose corners meet it, so
    a tile's world neighbour is known only 1 px deep (apron). Each tile's heights are sloped in their apron, so a
    border pixel's slope reads the real neighbour's height (a wall-top rim). variety: rows of variants
    (the Unit's variety); wall (H, W) bool: face pixels (plan_marks()), the vertical plane (0, -1, 0) facing south, not
    their height's slope (a face's height falls a px per px south, which would read as 45 degrees); top (H, W) bool: a wall's
    top. What a face tile draws with no mark (grass, a drift) leans on the wall's foot: it faces the viewer, half up, half south."""
    alpha = frame[..., 3] > 0
    n = np.broadcast_to(np.array((0.0, 0.0, 1.0)), alpha.shape + (3,)).copy()
    if heights is not None and not tile:
        n = height_normals(heights)
    elif heights is not None:
        h, w = frame.shape[:2]
        if h % tile or w != 16 * tile:
            raise ValueError(f"a {w}x{h} canvas is not rows of 16 {tile} px tiles, one per corner bitmask")
        s = tile + 2
        bare = None if wall is None else wall.reshape(h // tile, tile, 16, tile).any(axis=(1, 3))
        if bare is not None:                      # a row of faces keeps no corner rule (on a real one 59-69 of 96 edges differ)
            variety = variety | {r for r in range(h // tile) if bare[r].any()}
        stands = np.zeros((h, w), bool) if top is None else top
        ringed = height_normals(apron(heights, tile, variety, bare), apron(stands, tile, variety, bare))
        n = ringed.reshape(h // tile, s, 16, s, 3)[:, 1:-1, :, 1:-1].reshape(h, w, 3)
    if wall is not None:
        if tile:
            n[face_tiles(wall, tile)] = LEANS
        n[wall] = (0.0, -1.0, 0.0)
    out = np.zeros(alpha.shape + (4,), np.uint8)
    out[alpha, :3] = np.round((n[alpha] * 0.5 + 0.5) * 255).clip(0, 255)
    out[alpha, 3] = 1
    return out


def apron(x, tile, variety=frozenset(), bare=None):
    """A tile atlas (H, W[, C]) -> each tile in its own (tile + 2) px cell, ringed by the 1 px edge of the tile its
    world neighbour on that side would show: same row, the first column whose corners meet its own
    (TILE_CORNERS). Every tile that shares that corner pair shares that edge, so any one is the real
    neighbour. known limit: a neighbour of another variant row differs by noise only (site floor: 0.7 of 255 luma).
    On a variety row (variety) a tile's column is no corner mask and any variant lies beside any, so its ring is its
    own edge again (measured on a laid floor, a row's mean edge drew lines). A bare tile (bare
    (rows, 16) bool: it holds a wall face) gets no ring: a face's form is its plane, its detail reads only itself."""
    tl, tr, bl, br = TILE_CORNERS
    t = lambda r, m: x[r * tile:(r + 1) * tile, m * tile:(m + 1) * tile]
    s = tile + 2
    out = np.zeros((x.shape[0] // tile * s, 16 * s) + x.shape[2:], x.dtype)
    for r in range(x.shape[0] // tile):
        beside = lambda *want: t(r, next(n for n in range(1, 16) if all(bool(n & b) == on for b, on in want)))
        for m in range(16):
            on = lambda b: bool(m & b)
            c = out[r * s:(r + 1) * s, m * s:(m + 1) * s]
            c[1:-1, 1:-1] = t(r, m)
            if bare is not None and bare[r, m]:
                continue
            if r in variety:
                c[:] = np.pad(t(r, m), ((1, 1), (1, 1)) + ((0, 0),) * (x.ndim - 2), mode="edge")
                continue
            c[1:-1, -1] = beside((tl, on(tr)), (bl, on(br)))[:, 0]
            c[1:-1, 0] = beside((tr, on(tl)), (br, on(bl)))[:, -1]
            c[0, 1:-1] = beside((bl, on(tl)), (br, on(tr)))[-1]
            c[-1, 1:-1] = beside((tl, on(bl)), (tr, on(br)))[0]
            c[0, 0], c[0, -1] = beside((br, on(tl)))[-1, -1], beside((bl, on(tr)))[-1, 0]
            c[-1, 0], c[-1, -1] = beside((tr, on(bl)))[0, -1], beside((tl, on(br)))[0, 0]
    return out


def demo():
    """Self-check: floor sheets (shape from height, colour from paint), tile atlases' rims, heights and tones."""
    # On the floor: shape from height, colour from paint (P1). Without heights all paint faces straight up, rim and
    # specks too (the paint never shapes it); north is 0, off the paint is empty.
    decal = np.zeros((16, 16, 4), np.uint8)
    decal[2:14, 2:14] = (120, 120, 120, 255)
    decal[4:12:2, 4:12:3] = (230, 230, 230, 255)                          # bright specks: once embossed, now flat
    lying_map = plan_map(decal)
    on = decal[..., 3] > 0
    assert (np.abs(lying_map[on][:, :2].astype(int) - 127.5) <= 0.5).all() and (lying_map[on][:, 2] == 255).all()
    assert (lying_map[0, 0] == 0).all() and (lying_map[on, 3] == 1).all()
    assert plan_map(np.zeros((4, 4, 4), np.uint8)).sum() == 0
    # Height form under the paint: no heights is the plane above; a pit's west wall faces east
    # (into the pit), its south wall north; level ground faces up; a height off the palette stops.
    assert (plan_map(decal, np.zeros((16, 16))) == lying_map).all()
    pit = np.zeros((16, 16), np.float32)
    pit[6:10, 6:10] = -2
    n = height_normals(pit)
    assert n[8, 6, 0] > 0.3 and n[9, 8, 1] > 0.3 and np.allclose(n[0, 0], (0, 0, 1))
    sunk = plan_map(decal, pit)
    assert sunk[8, 6, 0] > lying_map[8, 6, 0] + 30 and (sunk[8, 12] == lying_map[8, 12]).all()
    # A tile atlas (a column per corner bitmask, a row per variant): each tile is ringed by the edge of a tile of
    # its row whose corners meet its own on that side, and plain paint faces straight up to its border (no rim).
    tl, tr, bl, br = TILE_CORNERS
    ring = apron(np.arange(64)[None] // 4 + 16 * (np.arange(8)[:, None] // 4), 4)
    meet = lambda m, n, *pairs: all(bool(m & a) == bool(n & b) for a, b in pairs)    # m's corner a is n's corner b
    for r in range(2):
        for m in range(16):
            c = ring[r * 6:(r + 1) * 6, m * 6:(m + 1) * 6]
            assert (c[1:-1, 1:-1] == m + 16 * r).all() and (c // 16 == r).all()
            assert meet(m, c[1, -1] % 16, (tr, tl), (br, bl)) and meet(m, c[1, 0] % 16, (tl, tr), (bl, br))
            assert meet(m, c[0, 1] % 16, (tl, bl), (tr, br)) and meet(m, c[-1, 1] % 16, (bl, tl), (br, tr))
            assert meet(m, c[0, 0] % 16, (tl, br)) and meet(m, c[-1, -1] % 16, (br, tl))
    plain = plan_map(np.full((8, 64, 4), (120, 120, 120, 255), np.uint8), np.zeros((8, 64), np.float32), tile=4)
    assert np.abs(plain[..., :2].astype(int) - 127.5).max() <= 0.5 and (plain[..., 2] == 255).all()
    two = np.full((8, 64, 4), (200, 40, 40, 255), np.uint8)                # a change of colour: detail.edges() would bevel it
    two[:, 1::4] = (40, 40, 200, 255)
    for flat2 in (plan_map(two, tile=4), plan_map(two, np.zeros((8, 64), np.float32), tile=4)):    # ... a plan sheet gets none
        assert np.abs(flat2[..., :2].astype(int) - 127.5).max() <= 0.5
    rim = np.zeros((8, 64), np.float32)                                    # a wall top (row 0, column 15: all corners on)
    rim[:4, 60:64] = 32                                                    # ... every tile it can meet is level ground
    tops = plan_map(np.full((8, 64, 4), 120, np.uint8), rim, tile=4)
    assert tops[1, 60, 0] < 100 and tops[1, 63, 0] > 155 and tops[0, 61, 1] > 155 and tops[3, 61, 1] < 100    # W E N S rims
    assert (np.abs(tops[1:3, 61:63, :2].astype(int) - 127.5) <= 0.5).all()                                # its middle is level
    ledge = np.where(np.arange(8) < 4, 32.0, 0.0) * np.ones((8, 1))        # the ground beside a wall is ground up to its foot
    n = height_normals(ledge, ledge > 0)
    assert n[4, 3, 0] > 0.9 and (n[:, 4:] == (0, 0, 1)).all() and height_normals(ledge)[4, 4, 0] > 0.9    # its own edge still rounds
    ids = np.repeat(np.repeat(np.arange(32).reshape(2, 16), 4, 0), 4, 1)   # every tile its own value
    ids[:, 1::4] += 100                                                    # ... its edge columns another
    kinds = apron(ids, 4, frozenset({1}), np.eye(2, 16, 3, bool))
    own = lambda r, m: kinds[r * 6:(r + 1) * 6, m * 6:(m + 1) * 6]
    assert (own(1, 5) == np.pad(ids[4:8, 20:24], 1, mode="edge")).all()   # a variety row: its own edge again
    assert (own(0, 3)[0] == 0).all() and (own(0, 3)[:, 0] == 0).all()     # a bare (face) tile: no ring
    assert own(0, 5)[1, -1] != own(0, 5)[1, -2]                            # a mask row still borrows the neighbour's
    grey = np.full((8, 64, 4), (120, 120, 120, 255), np.uint8)
    wall = np.zeros((8, 64), bool)
    wall[:4, :8] = True                                                    # two face tiles; their height falls south
    fall = np.where(wall, 3 - np.arange(8)[:, None] % 4, 0).astype(np.float32)
    faced = plan_map(grey, fall, tile=4, wall=wall).astype(int)
    assert (np.abs(faced[wall][:, [0, 2]] - 127.5) <= 0.5).all() and (faced[wall][:, 1] <= 1).all()   # straight south
    assert (np.abs(faced[~wall][:, :2] - 127.5) <= 0.5).all()             # the floor beside them still faces up
    wall[2:4, 1] = False                                                   # grass over the face's foot: it leans on it
    assert np.allclose(plan_map(grey, fall, tile=4, wall=wall)[2:4, 1, :3] / 127.5 - 1, LEANS, atol=0.01)
    assert face_tiles(wall, 4)[:4, :8].all() and face_tiles(wall, 4).sum() == 32
    lip = np.zeros((8, 64), np.float32)                                    # corner tile 3 (both upper corners): its lip a px over the face
    lip[:3, 12:16] = 4
    put = on_the_face(lip, lip > 0, 4, {1}, 4)
    assert (put[:3, 12:16] == [[4], [4], [3]]).all() and (put[3:] == 0).all()          # row 1 stands at 2 - 4, row 2 at 1 - 3: one line
    lip[1, 13] = 6                                                         # raised: it would stand 2 px south of the face
    assert on_the_face(lip, lip > 0, 4, {1}, 4)[1, 13] == 4 and on_the_face(lip, lip > 0, 4, {0}, 4)[1, 13] == 6
    swatch = np.zeros((4, 4, 4), np.uint8)
    swatch[1, 1] = (10, 20, 30, 255)
    drawn = np.ones((4, 4), bool)
    assert decode_heights(swatch, drawn, {(10, 20, 30): -3})[1, 1] == -3
    assert not decode_heights(swatch, ~drawn, {}).any()                 # off the paint is never read
    try:
        decode_heights(swatch, drawn, {})
        raise AssertionError("an off-palette height passed")
    except ValueError:
        pass
    # Spread: a grey is itself, nothing painted is NEVER, a colour stops.
    grown = np.zeros((2, 2, 4), np.uint8)
    grown[0, 0], grown[0, 1] = (0, 0, 0, 255), (90, 90, 90, 255)
    assert spread_of(grown).tolist() == [[0, 90], [NEVER, NEVER]]
    grown[1, 1] = (90, 91, 90, 255)
    try:
        spread_of(grown)
        raise AssertionError("a colour on Spread passed")
    except ValueError:
        pass
    # Tones: a 2-row atlas of 4 px tiles; row 1 holds the palette, row 0 none.
    n = len(TONE_SLOTS)
    paint = np.zeros((8, 16 * 4, 4), np.uint8)
    paint[4, :n] = (9, 9, 9, 255)
    out = tones_of(paint, 4)
    assert not out[0].any() and (out[1] == (9, 9, 9, 255)).all()
    for y, x in ((5, 0), (4, n)):                                   # off the strip: read by nothing
        stray = paint.copy()
        stray[y, x] = (1, 1, 1, 255)
        try:
            tones_of(stray, 4)
            raise AssertionError("a stray swatch passed")
        except ValueError:
            pass
    paint[4, 0, 3] = 0                                              # a water row missing a swatch
    try:
        tones_of(paint, 4)
        raise AssertionError("a missing swatch passed")
    except ValueError:
        pass


if __name__ == "__main__":
    demo()
