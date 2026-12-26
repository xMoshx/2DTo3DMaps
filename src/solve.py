"""The solve: a frame's parts -> one solid (solve()), and a unit's frames clip by clip (solve_clip(), the one frame
loop, whoever solves).

solve() runs a frame's steps in order over one _Maps: _boxes() (walls, tops, rounds and logs as solids), _levels() (trees),
_branches(), _unmarked() (lumps, `foot`s), _tops_on_paint(), _specks() and _facets(); absorb() and nearest() fill the marks'
slips first. It keeps every pixel at or above the ground, reporting what it took off as cut. stand_at() moves a north= part
after it, held the same way. KINDS names what solved a pixel.
"""

import numpy as np
from scipy import ndimage

import aseprite
import blocks
import masks
import check_solids
import facets
import shapes
import raycaster
import supports

FLOAT = 4           # px: an unmarked part whose foot is this far above the frame's lowest paint hangs off the nearest solved part
BEHIND = 4.0        # px: a thing on the ground whose front is this far behind the back of what it touches is told (far_behind())
TOUCH = 3           # px: ... touching it along at least this many of its own pixels
KINDS = ("none", "wall", "top", "round", "facet", "lump", "attached", "foot", "dome", "trunk", "crown", "fronds", "log",
         "branches", "smoke", "body", "tiers")     # what solved a pixel ("lump": unmarked paint, "body" on a character; "smoke": a part whose group says so)
# Who decided a pixel's kind: the artist's mark (a mark layer, absorb()'s strays and enclosed paint, a facet, a
# `foot`), a declaration (a data layer or token covering the part; none yet), or no mark at all (a lump, one
# hung on what it touches; a clip's hold of them; a speck copies its neighbour's).
BOXED = ("wall", "top", "round", "log")    # the forms shapes.boxes() stands and blocks.build() makes solids
SOURCES = ("none", "mark", "declared", "guessed")
MARK, GUESSED = SOURCES.index("mark"), SOURCES.index("guessed")


def absorb(alpha, *forms):
    """Form masks in masks.FORMS order -> the same masks with the slips filled, one form per pixel (the first that
    covers it, masks.TIE_BREAK): a piece of a form under STRAY px and unmarked paint with paint on every side each
    become the form they touch most. A slip takes the nearest colour (nearest()), so a slip touching its own colour's
    object stays part of it."""
    face = np.zeros(alpha.shape, int)
    for code, mask in reversed(list(enumerate(forms, 1))):
        face[mask & alpha] = code

    def join(patch):
        ring = ndimage.binary_dilation(patch) & ~patch & (face > 0)
        if ring.any():
            face[patch] = masks.most_common(face[ring])

    for code in range(1, len(forms) + 1):
        patches, count = ndimage.label(face == code)
        for p in range(1, count + 1):
            if (patches == p).sum() < masks.STRAY:
                join(patches == p)
    rest, count = ndimage.label(alpha & (face == 0))
    for r in range(1, count + 1):
        if not (ndimage.binary_dilation(rest == r) & ~alpha).any():
            join(rest == r)
    return [face == code for code in range(1, len(forms) + 1)]


def things_of(found, colours):
    """The things one form's pixels are (found (H, W) bool, absorb()'s), a colour one thing -> a mask each."""
    ids, count = masks.patches_of(np.where(found, nearest(colours), 0))
    return [ids == k for k in range(1, count + 1)]


def nearest(colours):
    """Every pixel takes the colour of the nearest marked one: a slip filled in takes the face around it."""
    if not colours.any():
        return colours
    _, (r, c) = ndimage.distance_transform_edt(colours == 0, return_indices=True)
    return colours[r, c]


class _Maps:
    """A frame's solve as it fills up: north, back, world, kind, source, cast (solve()'s answer), patches (H, W) int the
    number of the thing at each pixel, 0 on none, notes; drawn (H, W): each pixel's height over the canvas's foot; things:
    the solids (shapes.Solid) its pixels are read off, shows (H, W) which of them each shows, -1 where a formula still
    wrote the maps itself; hollow (H, W) bool: the paint that is a shell, nothing between its front and its back."""

    def __init__(self, alpha):
        self.alpha, self.drawn = alpha, len(alpha) - 1 - np.indices(alpha.shape)[0]
        self.north, self.back, self.world = np.zeros(alpha.shape), np.zeros(alpha.shape), np.zeros(alpha.shape + (3,))
        self.kind, self.patches, self.source = (np.zeros(alpha.shape, int) for _ in range(3))
        self.cast, self.notes, self.hollow = None, [], np.zeros(alpha.shape, bool)
        self.things, self.shows = [], np.full(alpha.shape, -1)

    def put(self, mask, north, back, world, kind, source=GUESSED):
        """One thing solved: mask its pixels, the maps over the whole canvas."""
        self.north[mask], self.back[mask], self.world[mask] = north[mask], back[mask], world[mask]
        self.kind[mask], self.source[mask], self.patches[mask] = KINDS.index(kind), source, self.patches.max() + 1
        self.shows[mask] = -1

    def stand(self, mask, thing, kind, source=GUESSED):
        """One thing solved as a solid: its pixels are looked through into it."""
        self.put(mask, *thing.see(mask), kind, source)
        self.show(mask, thing)

    def show(self, mask, thing):
        self.shows[mask] = len(self.things)
        self.things.append(thing)

    def solved_as(self, kind):
        return self.kind == KINDS.index(kind)

    def solved(self):
        """-> solve()'s tuple, nothing under the ground (solve()'s ground clamp)."""
        alpha, drawn = self.alpha, self.drawn
        cut = np.where(alpha, np.maximum(self.north - drawn, 0), 0)
        north = np.where(alpha, np.minimum(self.north, drawn), self.north)
        back = np.where(alpha, np.maximum(np.minimum(self.back, drawn), north), self.back)
        return north, back, self.world, self.kind, self.notes, cut, self.source, self.cast

    def casts(self):
        """The cast to write in, made at the first solid of the frame."""
        if self.cast is None:
            self.cast = np.full((2,) + self.alpha.shape, np.nan)
        return self.cast


def solve(alpha, marks=None, decide=None, data=None):
    """fill()'s answer: (north, back, world normal, kind, notes, cut, source, cast): per pixel, kind the KINDS index of what solved it,
    notes one line per marked thing, cut how far north the ground clamp below took off
    (0 where nothing broke it), and source the SOURCES index of who decided the kind.
    marks: marks_of(...), or None.

    cast: what casts and shades itself, (2, H, W) the axis's north and each pixel's slice's half depth (0 an empty row) where a
    solid stands: a `trunk`, a `crown`, `tiers`, `branches`, `fronds`, a block (blocks.py). Paint a mesh casts for (`fronds` with `ribs`, shadow_mesh.py) has the
    axis and no half depth (in front of the trunk, its slice). NaN elsewhere; None on a frame with none of them.

    The BOXED marks are solved first, with the facets on their walls, then masks.LEVELS: each `trunk` a stack of level
    slices (shapes.Stack) on its lowest row, each `crown` (shapes.Crown) and `tiers` (shapes.Leaves) the same on the axis of the trunk it touches most (else the
    nearest; with none, its own), each `fronds` round strands standing on that axis (shapes.Limbs); then each `branches` colour, a stem and such
    strands, on the ground or where its `stand` says. The rest of the paint splits
    into 8-connected parts, solved lowest first: a part resting on a solved patch, or leaning on one at its side,
    hangs on it, its middle over that patch's; one standing on its own is a lump (shapes.mound()).
    Nothing measures the paint to pick another form: a mark says it. A part standing on a `foot`
    (feet_of()) skips all of that: its footprint says its depth (shapes.footed()), and with a `bulk` only the paint
    under that stands on it, the rest hangs on its middle, each piece a lump; so does one under a `dome`, drawn
    from straight above (shapes.from_above()). Specks with no such mark, under SPECK px copy the solve of the paint nearest
    them.

    Nothing reaches under the ground: whatever a stage wrote, every painted pixel leaves with north and back
    at most its drawn height (height >= 0) and back >= north. solve() holds it for every stage inside it, so a
    copy (a speck) or a fit (a flat plane) needn't know it; stand_at(), the one step that moves a solve after it (a
    north= part), holds it again the same way. Both hold it loudly: what they took off comes back as `cut`,
    which check_marks reports as under the ground, so a stage that broke the rule is still seen.

    decide: None, or decide(part, (how, over)) -> (how, over), asked for each unmarked 8-connected part with the
    solve's own choice: first ("speck" | "part", None), then for a part ("attached", over) | ("lump", None):
    hang or stand. What it returns is solved (solve_clip(): one decision per part per clip). A forced "attached" with
    no support sits over the `over` it returns.
    data: the frame's hidden data layers {name: RGBA (H, W, 4)} (the Unit's data, one frame of each), or None: the
    `foot`, `bulk`, `dome`, `hollow` and `ribs` layers are read here."""
    return fill(alpha, marks, decide, data).solved()


def fill(alpha, marks=None, decide=None, data=None, body=None):
    """solve()'s steps -> the _Maps they filled, its solids with it (check_solids.py). body: what paint with no mark on it is, in a lump's place
    (actors.figures()): body(part, the middle of the marked thing it rests on or None) -> [(mask, its shapes.Upright, with its slices' `half`)]."""
    m = _Maps(alpha)
    marks = masks.marks_of(alpha.shape) if marks is None else marks
    facet_ids, _ = masks.patches_of(np.where(alpha, marks[masks.FACET], 0))
    things, own, tops, rods = [], np.full(alpha.shape, -1), np.zeros(alpha.shape, int), np.zeros(alpha.shape, bool)
    if any(marks[n].any() for n in masks.FORMS):
        found = dict(zip(masks.FORMS, absorb(alpha, *(marks[n] > 0 for n in masks.FORMS))))
        if any(found[n].any() for n in BOXED):
            things, own, tops, rods = _boxes(m, found, marks, facet_ids)
        levels = [found[n] for n in masks.LEVELS]
        if any(f.any() for f in levels):
            _levels(m, dict(zip(masks.LEVELS, _join_specks(alpha & (m.kind == 0), levels))), marks, data)
        if found[masks.BRANCHES].any():
            _branches(m, found[masks.BRANCHES], marks)
    marked = m.kind > 0
    specks = _unmarked(m, tops, np.where(m.solved_as("facet"), 0, facet_ids), things, own, decide, data, body)
    _tops_on_paint(m, marked)
    _specks(m, specks)
    _facets(m, facet_ids)
    if things:
        blocks.slices(alpha & ~rods, things, own, m.north, m.back, m.casts())    # a rod is whole in its front and back
    m.notes += far_behind(alpha, m.north, m.back, m.kind, m.patches, marks["swatch"]) + check_solids.mismatch_note(m)
    return m


def smoke(alpha):
    """A `smoke` part's frame -> solve()'s tuple: all its paint is one column, every strand of it round on one upright axis
    (shapes.upright()), on its lowest row. A gap between two puffs is air in the column: puffs stood each on its own row would
    stand apart in depth, and the smoke's shadow jump whenever a gap opens or closes."""
    m = _Maps(alpha)
    if alpha.any():
        north, back, world, axis = shapes.upright(alpha, 0.0)
        m.put(alpha, north, back, world, "smoke", MARK)
        m.notes.append(f"smoke {masks.bounds_text(alpha)} one column, axis n={axis:.1f}")
    return m.solved()


def _boxes(m, found, marks, facet_ids):
    """solve()'s BOXED marks: where each stands (shapes.boxes()), then the solids they and the facets on their walls are
    (blocks.build()). -> (the solids, (H, W) which one a pixel shows, (H, W) each top's number, (H, W) bool the logs that lie
    on their own, shapes.Rod)."""
    colours = (np.where(found[n], nearest(marks[n]), 0) for n in BOXED)
    placed = shapes.boxes(*colours, marks["swatch"], m.alpha, marks["thick"] or 0.0)
    things, own, told = blocks.build(m.alpha, placed, facet_ids, marks["swatch"])
    m.north, m.back, m.world, m.patches = placed.north, placed.back, placed.world, placed.walls.copy()
    m.notes += placed.notes + told
    for ids in (placed.tops, placed.rounds, placed.logs):
        m.patches[ids > 0] = ids[ids > 0] + m.patches.max()
    for n in BOXED:
        m.kind[found[n]] = KINDS.index(n)
    on_wall = np.where(own >= 0, facet_ids, 0)                            # a roof, a rim: solved with its wall
    m.kind[on_wall > 0] = KINDS.index("facet")
    for j in np.unique(on_wall[on_wall > 0]):
        m.patches[on_wall == j] = m.patches.max() + 1
    m.source[m.kind > 0] = MARK
    for t, thing in enumerate(things):
        m.show(own == t, thing)
    flat = np.isin(placed.tops, [t for t in np.unique(placed.tops[placed.tops > 0]) if t not in placed.owner and t not in placed.caps])
    if flat.any():
        m.show(flat, shapes.Sheet())
    for whole, rod in placed.rods:
        if (own[whole] < 0).all():                                     # else the lid of a box
            m.show(whole, rod)
    return things, own, placed.tops, (placed.logs > 0) & (own < 0)


def _unmarked(m, tops, facet_ids, things, own, decide, data, body=None):
    """solve()'s unmarked paint, a part at a time, lowest first: on its `foot`, under its `dome`, hung on what it rests on,
    or standing on its own. tops, facet_ids (H, W): the marked tops' and facets' numbers; things, own: the solids so far and (H, W)
    which one a pixel shows, a cut rock added to them in place; body: fill()'s. -> its specks, left for _specks()."""
    alpha, patches = m.alpha, m.patches
    rest, count = ndimage.label(alpha & (m.kind == 0), np.ones((3, 3)))
    tops = np.where(m.solved_as("top"), tops, 0)
    resting = {t: who for t in np.unique(tops[tops > 0]) if (who := under_top(tops == t, rest))}    # the marked tops resting on unmarked paint
    footing, lint = feet_of(alpha, rest, data)
    hollow = data[masks.HOLLOW][..., 3] > 0 if data and masks.HOLLOW in data else None
    if hollow is not None:
        m.hollow = hollow & alpha
    m.notes += lint
    parts = [rest == r for r in range(1, count + 1)]
    small = [body is None and p.sum() < supports.SPECK and rest[p].max() not in footing for p in parts]    # a mark is read whatever its paint's size
    if decide is not None:
        small = [decide(p, ("speck" if s else "part", None))[0] == "speck" for p, s in zip(parts, small)]
    specks = [p for p, s in zip(parts, small) if s]
    parts = sorted((p for p, s in zip(parts, small) if not s), key=lambda p: (-np.nonzero(p)[0].max(), np.nonzero(p)[1].min()))

    def stand(part, kind, source, foot=None):
        """A part the artist marked hard faces on as one body with them: a cut rock (facets.py) where it has a `facet`, else, under a
        `top` alone, shapes.body(). The tops stay tops. -> False, nothing solved, on a part with neither."""
        lid = np.isin(tops, [t for t, who in resting.items() if who == rest[part].max()])
        whole = part | lid
        faceted = whole & (facet_ids > 0)                                 # a facet lies over a `top` too
        lid &= ~faceted
        if not lid.any() and not faceted.any():
            return False
        if faceted.any():
            rock, n, b, w, said = facets.cut(whole, np.where(whole, facet_ids, 0), lid, foot)
        else:
            n, b, w, _, _ = shapes.body(whole, lid, foot)
        m.put(part, n, b, w, kind, source)
        m.north[whole], m.back[whole], m.shows[whole] = n[whole], b[whole], -1
        if faceted.any():
            m.world[faceted], m.kind[faceted], m.source[faceted] = w[faceted], KINDS.index("facet"), MARK
            blocks.look(whole, rock, m.drawn, m)
            own[whole] = len(things)
            things.append(rock)
            m.show(whole, rock)
            m.notes.append(said)
        if lid.any():
            m.notes.append(f"top {masks.bounds_text(lid)} on the paint under it, one body with it")
        return True

    def figure(part, over):
        for mask, thing in body(part, over):
            m.stand(mask, thing, "body")
            m.casts()[:, mask] = np.where(mask, thing.axis, 0)[mask], thing.half[mask]

    def hang(part, over):
        m.stand(part, shapes.hung(part, over, hollow), "attached")
        m.notes.append(f"attached {masks.bounds_text(part)} over n={over:.1f}")

    for part in parts:
        foot, bulk, dome = footing.get(rest[part].max(), (None, None, None))
        if dome is not None:
            m.stand(part, shapes.from_above(part.shape, dome), "dome", MARK)
            m.notes.append(f"dome from above {masks.bounds_text(part)} under {masks.bounds_text(dome)}")
            continue
        if foot is not None:
            mass = part if bulk is None else bulk
            if not stand(mass, "foot", MARK, foot):
                m.stand(mass, shapes.footed(mass, foot, hollow), "foot", MARK)
            m.notes.append(f"foot {masks.bounds_text(mass)} on {masks.bounds_text(foot)}")
            pieces, count = ndimage.label(part & ~mass, np.ones((3, 3)))    # what sticks out of its `bulk`
            for piece in (pieces == i for i in range(1, count + 1)):
                if piece.sum() < supports.SPECK:
                    specks.append(piece)
                else:
                    hang(piece, (m.drawn[foot].min() + m.drawn[foot].max()) / 2)
            continue
        if body is not None:                                           # a figure's pieces stand on its own axis, never on one another
            patches = np.where(m.solved_as("body"), 0, m.patches)
        u = supports.support_of(part, patches)
        if not u and m.drawn[part].min() - m.drawn[alpha].min() > FLOAT and patches.any():    # it hangs in the air: off the solved paint nearest it
            _, (r, c) = ndimage.distance_transform_edt(patches == 0, return_indices=True)
            u = masks.most_common(patches[r[part], c[part]])
        over = None
        if u:
            on, axes = patches == u, blocks.axes(things, own)
            over = np.nanmedian(axes[on]) if np.isfinite(axes[on]).any() else (m.north[on].min() + m.back[on].max()) / 2
        how = "attached" if u else "lump"
        if decide is not None:
            how, given = decide(part, (how, over))
            over = (over if u else given) if how == "attached" else None
        if over is None and body is not None and stand(part, "body", GUESSED):
            continue
        if body is not None:
            figure(part, over)
        elif over is not None:
            hang(part, over)
        else:
            if not stand(part, "lump", GUESSED):
                m.stand(part, shapes.mound(part, hollow), "lump")
            m.notes.append(f"lump {masks.bounds_text(part)}")
    return specks


def _tops_on_paint(m, marked):
    """A top boxes() left on the ground over unmarked paint rests on that paint, as on a wall: its south edge at the north of
    the paint under it."""
    drawn, h = m.drawn, len(m.alpha)
    for t in np.unique(m.patches[m.solved_as("top")]):
        top = (m.patches == t) & m.solved_as("top")
        if not np.allclose(m.north[top], drawn[top]):
            continue                                                   # on its wall, or a cap
        rows, cols = np.nonzero(top)
        lows = [(rows[cols == c].max(), c) for c in np.unique(cols)]
        under = [(r, c) for r, c in lows if r + 1 < h and m.kind[r + 1, c] > 0 and not marked[r + 1, c]]
        if 2 * len(under) < len(lows):
            continue
        lift = float(np.median([drawn[r, c] - m.north[r + 1, c] for r, c in under]))
        m.north[top] = m.back[top] = drawn[top] - lift
        m.show(top, shapes.Sheet(lift))
        m.notes.append(f"top {masks.bounds_text(top)} on the paint under it, {lift:.0f} up [guessed]")


def _specks(m, specks):
    """Unmarked paint too small to be a thing copies the solve of the paint nearest it; with none, each is a lump."""
    solved = m.kind > 0
    if not solved.any():
        for speck in specks:
            m.stand(speck, shapes.mound(speck), "lump")
    elif specks:
        _, (r, c) = ndimage.distance_transform_edt(~solved, return_indices=True)
        on = np.logical_or.reduce(specks)
        for v in (m.north, m.back, m.world, m.kind, m.source):
            v[on] = v[r, c][on]
        m.shows[on] = -1
        if m.cast is not None:
            m.cast[:, on] = m.cast[:, r, c][:, on]


def _facets(m, facet_ids):
    """A facet over other marked paint is a plane fitted to the surface solved under it, so it leans as that does; facet_ids (H, W): its
    number at each pixel. On a wall or on unmarked paint it is a solid's, solved already (blocks.py, facets.py).
    known limit: that fit's lean size comes from the inflation, not true geometry."""
    north, back = m.north, m.back
    ids = np.where(m.solved_as("facet"), 0, facet_ids)
    for k in np.unique(ids[ids > 0]):
        patch = ids == k
        if patch.sum() < 3:                                            # a plane needs three points
            continue
        rows, cols = np.nonzero(patch)
        at, deep = np.stack([cols, m.drawn[patch], np.ones(len(rows))], 1), back[patch]
        (ax, ad, a0), *_ = np.linalg.lstsq(at, north[patch], rcond=None)
        north[patch] = at @ np.array([ax, ad, a0])
        back[patch] = np.maximum(deep, north[patch])
        n = np.array([ax, ad - 1, ad])
        m.world[patch], m.kind[patch], m.source[patch] = n / np.linalg.norm(n), KINDS.index("facet"), MARK
        m.notes.append(f"facet {masks.bounds_text(patch)} on the surface under it, north {ax:+.2f}/px east {ad:+.2f}/px up")


# far_behind()'s words: unmarked paint shows as what it is, never as a mark name.
SHOWN = {"lump": "lump", "attached": "lump", "body": "figure"}
# The place mark each kind on the ground takes.
FIX = {k: "paint `stand` on it" for k in ("wall", "round", "trunk", "branches", "crown", "tiers", "fronds")}
FIX.update(lump="paint a `foot` under it")


def far_behind(alpha, north, back, kind, patches, swatch):
    """A thing on nothing stands on the ground at its lowest row, which puts a sign drawn on a post far behind
    the post. -> one warning per thing that stands there with no `stand` and a place mark to fix it (FIX: what
    each kind takes) and touches another thing along TOUCH px or more, its front (the middle north of the touching
    pixels) over BEHIND px behind that thing's back there. A `log`, `top`, `facet` or `dome` is left out: it takes no
    `stand`; an attached lump hangs on what it touches, so it is never on the ground for this."""
    drawn = len(alpha) - 1 - np.indices(alpha.shape)[0]
    name = lambda m: SHOWN.get(KINDS[masks.most_common(kind[m])], f"`{KINDS[masks.most_common(kind[m])]}`")
    fix = {SHOWN.get(k, f"`{k}`"): v for k, v in FIX.items()}
    near = lambda m: ndimage.binary_dilation(m, np.ones((3, 3), bool))
    out = []
    for p in np.unique(patches[alpha & (patches > 0)]):
        me = (patches == p) & alpha
        who = name(me)
        if who not in fix or (~np.isnan(swatch[me])).any() or (drawn - north)[me].min() > 0.5:
            continue
        ring = near(me) & ~me & alpha & (patches > 0)
        for q in np.unique(patches[ring]):
            other = (patches == q) & alpha
            mine, theirs = me & near(other), other & near(me)
            if mine.sum() < TOUCH:
                continue
            gap = np.median(north[mine]) - np.median(back[theirs])
            if gap > BEHIND:
                x = int(np.median(np.nonzero(mine)[1]))
                out.append(f"warning this {who} {masks.bounds_text(me)} touches the {name(other)} at x {x}, but stands on the ground "
                           f"{gap:.0f} px behind it: {fix[who]}, the place you meant, or the place it has now if that is right")
    return out


def _stood(m, swatch, thing, name):
    """Where a `stand` swatch on a thing puts its lowest row, against the ground under it -> (how far north that moves
    it, 0 or less, its note's words). A north past the row's drawn height is under the ground: an error, held on the ground."""
    low, painted = float(m.drawn[thing].min()), swatch[thing][~np.isnan(swatch[thing])]
    if not painted.size:
        return 0.0, "on the ground"
    at = masks.most_common(painted)
    if at > low:
        m.notes.append(f"error `stand` puts this `{name}` {masks.bounds_text(thing)} {at - low:g} px under the ground: "
                       f"its lowest row is drawn {low:g} px up, so `stand` goes up to {low:g}")
        at = low
    return at - low, f"stand n={at:g}"


def _branches(m, found, marks):
    """solve()'s `branches`: each colour (one thing) a stem, the same solid a `trunk` is (shapes.stem(), shapes.Stack), and the round
    strands beside it (shapes.Limbs) on that stem's axis, its lowest row on the ground, or at the north a `stand` swatch on it says (north past
    its drawn height is under the ground: an error, held on the ground).
    known limit: it stands on the ground or its `stand`, never on a mark under it; add that when a
    sheet draws branches growing from a solved part."""
    cast = m.casts()
    for strand in things_of(found, marks[masks.BRANCHES]):
        shift, how = _stood(m, marks["swatch"], strand, "branches")
        axis = shapes.axis_of(strand, shapes.TRUNK_DEEP) + shift
        trunk = shapes.stem(strand, axis)
        limbs = strand & ~trunk
        solids = [(trunk, shapes.Stack(trunk, shapes.TRUNK_DEEP, axis))] + ([(limbs, shapes.Limbs(strand, limbs, axis))] if limbs.any() else [])
        maps = np.zeros(m.north.shape), np.zeros(m.north.shape), np.zeros(m.world.shape)
        for own, thing in solids:
            for all_, its in zip(maps, thing.see(own)):
                all_[own] = its[own]
        m.put(strand, *maps, "branches", MARK)                         # one thing: one patch
        cast[0][strand] = axis
        for own, thing in solids:
            m.show(own, thing)
            cast[1][own] = thing.reach(strand.shape, shift == 0)[own]
        m.notes.append(f"branches {masks.bounds_text(strand)} axis n={axis:.1f} ({how})")


def _join_specks(free, levels):
    """Unmarked paint (free) in pieces under supports.SPECK px joins the mark of levels it touches most, before they are
    solved, so a few px under a trunk stand it on its lowest row. known limit: the boxes' specks
    still copy the solve beside them (the nearest pixel's, so the same face as joining it nearly always); join them here
    too when a speck between two marks takes the wrong one."""
    code = np.zeros(free.shape, int)
    for k, m in enumerate(levels, 1):
        code[m] = k
    pieces, count = ndimage.label(free & (code == 0), np.ones((3, 3)))
    for r in range(1, count + 1):
        piece = pieces == r
        if piece.sum() >= supports.SPECK:
            continue
        ring = ndimage.binary_dilation(piece, np.ones((3, 3))) & ~piece & (code > 0)
        if ring.any():
            code[piece] = masks.most_common(code[ring])
    return [code == k for k in range(1, len(levels) + 1)]


def _levels(m, found, marks, data=None):
    """solve()'s masks.LEVELS: found {mark: its pixels, slips filled (absorb())}, one colour one thing. A `trunk`, `crown` or `tiers` is a closed solid (shapes.Stack, Crown, Leaves) its pixels
    are looked through into (shapes.Solid.see()); a trunk is whole behind what covers it (shapes.behind()). `fronds` are round strands in the upright plane of their
    trunk's axis (shapes.Limbs); with a line of the `ribs` layer on each, every frond stands and is lit on its
    own (shapes.ribbed()), and a mesh casts for it (shadow_mesh.arch()); where they cross the trunk they lie on its
    front, and the body there is the trunk's. A trunk, and a crown or fronds with none, stands on the ground or where its
    `stand` says (_stood())."""
    body = m.casts()

    trunks, axes, solids = things_of(found["trunk"], marks["trunk"]), [], []             # solids: (the trunk's whole outline, its solid, its reach) each
    for t in trunks:
        shift, how = _stood(m, marks["swatch"], t, "trunk")
        axis = shapes.axis_of(t, shapes.TRUNK_DEEP) + shift
        whole, shows = shapes.behind(t, m.alpha)
        stack = shapes.Stack(whole, shapes.TRUNK_DEEP, axis, shows)
        reach = stack.reach(t.shape, shift == 0)
        m.stand(t, stack, "trunk", MARK)
        body[0][t], body[1][t] = axis, reach[t]
        axes.append(axis)
        solids.append((whole, stack, reach))
        m.notes.append(f"trunk {masks.bounds_text(t)} level slices, axis n={axis:.1f} ({how})")

    def trunk_of(thing):
        """The trunk a crown or fronds hangs on: the one it touches most, else the nearest; None with no trunk."""
        if not trunks:
            return None
        ring = ndimage.binary_dilation(thing, np.ones((3, 3))) & ~thing
        touch = [(ring & t).sum() for t in trunks]
        if max(touch):
            return int(np.argmax(touch))
        far = [ndimage.distance_transform_edt(~t)[thing].min() for t in trunks]
        return int(np.argmin(far))

    for name in ("crown", "tiers", "fronds"):
        for thing in things_of(found[name], marks[name]):
            k = trunk_of(thing)
            shift, on = _stood(m, marks["swatch"], thing, name) if k is None else (0.0, f"on the trunk {masks.bounds_text(trunks[k])}")
            if name != "fronds":
                axis = shapes.axis_of(thing, shapes.CROWN_DEEP) + shift if k is None else axes[k]
                stack = (shapes.Crown if name == "crown" else shapes.Leaves)(thing, shapes.CROWN_DEEP, axis)
                on += "" if stack.plan is not None else ", its lowest edge level: round from above"
                m.stand(thing, stack, name, MARK)
                body[1][thing] = stack.reach(thing.shape, k is None and shift == 0)[thing]
            else:
                axis = shapes.axis_of(thing, shapes.TRUNK_DEEP) + shift if k is None else axes[k]
                lines = masks.rib_lines((data or {}).get(masks.RIBS), thing)
                own = None
                if lines.any():                                        # every frond in its own place, as thick as its strand
                    (n, b), (off, w) = shapes.strands(thing, axis, -shift), shapes.ribbed(thing, lines)
                    n, b = n + off, b + off
                else:
                    own = shapes.Limbs(thing, thing, axis)
                    n, b, w = own.see(thing)
                    body[1][thing] = own.reach(thing.shape, k is None and shift == 0)[thing]
                if k is not None:
                    whole, stack, reach = solids[k]
                    over = thing & whole
                    scraps, count = ndimage.label(thing & ~over, np.ones((3, 3)))      # one px past the trunk: the trunk's too
                    beside = ndimage.binary_dilation(over)
                    for i in range(1, count + 1):
                        if (scraps == i).sum() < masks.STRAY and (beside & (scraps == i)).any():
                            over |= scraps == i
                    front, rear, _ = stack.see(over)
                    n, b = np.where(over, np.minimum(n, front - (b - n)), n), np.where(over, rear, b)
                    body[1][over] = reach[over]
                m.put(thing, n, b, w, name, MARK)
                if own is not None:
                    m.show(thing, own)
            body[0][thing] = axis
            m.notes.append(f"{name} {masks.bounds_text(thing)} {on}, axis n={axis:.1f}")


def under_top(top, parts):
    """The label in parts of the paint most of a top's south edge rests on, 0 when most of it rests on none."""
    rows, cols = np.nonzero(top)
    lows = [(rows[cols == c].max() + 1, c) for c in np.unique(cols)]
    under = np.array([parts[r, c] if r < len(parts) else 0 for r, c in lows])
    return int(masks.most_common(under[under > 0])) if 2 * (under > 0).sum() >= len(lows) else 0


def feet_of(alpha, parts, data):
    """The frame's `foot`, `bulk` and `dome` layers (data, as solve() takes it) -> ({part label in `parts`: (its foot
    mask, its bulk mask, its dome mask), None where it has none}, lint notes). One colour is one object, but a foot drawn in pieces
    under several parts is each one's own piece (a cluster of crystals). A foot belongs to the part its paint
    stands on: each foot pixel looks up its column to the lowest paint at or above it (a footprint's front shows
    below a ball, its back hides behind the paint). One part stands on one foot, so when several land under one
    part it keeps the southmost (its own: nearest its front) and the others belong to the paint behind it, looked
    up again through that part (a cactus standing behind another, its foot hidden by the front one's paint). A foot
    under no paint, or under marked paint (a shape mark already says its depth), is an error; feet left under one
    part with no part behind them a warning, the largest read. A bulk and a dome are drawn over their
    part's paint, on marked paint an error. A bulk is its painted pixels and needs a foot; a dome is the whole mark, empty
    canvas too, and is its own foot."""
    def ids_of(name):
        layer = (data or {}).get(name)
        return masks.colour_ids(layer) if layer is not None else np.zeros(alpha.shape, np.int64)

    def owner_of(foot, through):
        """The part the foot stands on, the parts in `through` seen through: -1 no paint, 0 marked paint."""
        paint = alpha & ~np.isin(parts, list(through))
        rows = np.where(paint, np.indices(alpha.shape)[0], -1)
        above = np.maximum.accumulate(rows, axis=0)                    # per pixel, the lowest painted row at or above it
        owner = np.where(above >= 0, parts[np.maximum(above, 0), np.indices(alpha.shape)[1]], -1)
        return masks.most_common(owner[foot])

    ids, feet = ids_of(masks.FOOT), {}
    for obj in np.unique(ids[ids > 0]):
        pieces, count = ndimage.label(ids == obj, np.ones((3, 3)))
        under = {j: owner_of(pieces == j, ()) for j in range(1, count + 1)}
        things = {who for who in under.values() if who > 0}
        if len(things) > 1:
            feet.update({(obj, who): np.isin(pieces, [j for j in under if under[j] == who]) for who in things})
        else:
            feet[obj, 0] = ids == obj
    through = {obj: set() for obj in feet}
    moved = True
    while moved:
        moved, found = False, {}
        for obj, foot in feet.items():
            found.setdefault(owner_of(foot, through[obj]), []).append(obj)
        for who, objs in found.items():
            if who <= 0 or len(objs) < 2:
                continue
            front = max(objs, key=lambda o: np.nonzero(feet[o])[0].max())  # the southmost foot is the part's own
            for obj in objs:
                if obj != front and owner_of(feet[obj], through[obj] | {who}) > 0:
                    through[obj].add(who)
                    moved = True
    notes = []
    for who, objs in found.items():
        for obj in objs:
            if who < 0:
                notes.append(f"error this `foot` {masks.bounds_text(feet[obj])} has no lump above it: move it under the lump")
            elif who == 0:
                notes.append(f"error this `foot` {masks.bounds_text(feet[obj])} is under marked paint, whose mark already says its depth: remove one")
        if who > 0 and len(objs) > 1:
            notes.append(f"warning {len(objs)} `foot` colours under one lump {masks.bounds_text(parts == who)}; the biggest is used. One "
                         f"colour for one thing, or part the lumps by a row of empty pixels")
    found = {who: [feet[o] for o in objs] for who, objs in found.items() if who > 0}
    over = {}
    for name in (masks.BULK, masks.DOME):
        ids = ids_of(name)
        over[name] = {}
        for obj in np.unique(ids[(ids > 0) & alpha]):
            mark = ids == obj
            who = masks.most_common(parts[mark & alpha])
            if who <= 0:
                notes.append(f"error this `{name}` {masks.bounds_text(mark)} is on marked paint, whose mark already says its form: remove one")
            elif name == masks.BULK and who not in found:
                notes.append(f"error this `bulk` {masks.bounds_text(mark)} needs a `foot`: it is the part of a lump that stands on one")
            else:
                over[name].setdefault(who, []).append(mark if name == masks.DOME else mark & (parts == who))
        for who, marks_ in over[name].items():
            if len(marks_) > 1:
                notes.append(f"warning {len(marks_)} `{name}` colours on one lump {masks.bounds_text(parts == who)}; the biggest is used. One "
                             f"colour for one thing")
    for who in found.keys() & over[masks.DOME].keys():
        notes.append(f"error this `foot` {masks.bounds_text(max(found[who], key=np.sum))} is under a `dome`, which is its own foot: remove one")
    largest = lambda marks_: max(marks_, key=np.sum) if marks_ else None
    return {who: tuple(largest(d.get(who)) for d in (found, over[masks.BULK], over[masks.DOME]))
            for who in found.keys() | over[masks.DOME].keys()}, notes


def stand_at(alpha, solved, north):
    """A part with no foot (group token north=<px>: smoke rising from the middle of a fire, a hanging lantern) ->
    solve()'s tuple moved north as one piece until it rises from `north` px behind the ground line: the frontmost
    pixel of its lowest row (where it leaves the fire, the tip of a column on its axis) stands there, so its height
    is its drawn height less north and its shadow starts where it rises from, not under its own lowest pixel.
    Rows above may widen south of north, as smoke widens round its axis (rows that widen south past the ground line are
    clipped by a prop's map: encode()). The solve's front..back thickness and normals
    stay: the part casts as thick as it was solved and shades with its form (a sheet flattened to one north cast
    nothing at a low sun). Held at its drawn height as solve() holds every pixel, the
    excess reported as cut (the lint's under-the-ground)."""
    front, back, world, kind, notes, _, source, body = solved
    drawn = (alpha.shape[0] - 1 - np.indices(alpha.shape)[0]).astype(np.float32)
    shift = stand_shift(alpha, front, north)
    front, back = np.where(alpha, front + shift, 0), np.where(alpha, back + shift, 0)
    cut = np.where(alpha, np.maximum(front - drawn, 0), 0).astype(np.float32)
    front = np.where(alpha, np.minimum(front, drawn), 0)
    back = np.where(alpha, np.maximum(np.minimum(back, drawn), front), 0)
    if body is not None:                                               # its axis moves with it
        body = np.stack([body[0] + shift, body[1]])
    return (front.astype(np.float32), back.astype(np.float32), world, kind,
            notes + [f"upright at north {north} px (solve moved {shift:+.1f})"], cut, source, body)


def stand_shift(alpha, front, north):
    """stand_at()'s move of one frame: how far north its solve goes so the frontmost pixel of its lowest row stands
    at `north` (0 for an empty frame). A solve's depth plus this is its stood depth."""
    if not alpha.any():
        return 0.0
    low = np.nonzero(alpha)[0].max()
    return north - front[low][alpha[low]].min()


def solve_clip(alphas, marks, clips=None, data=None, north=None, rises=False):
    """A unit's frames -> solve()'s tuple per frame, a north= part stood at its north (stand_at()): the one owner of
    the frame loop. clips, data, north, rises: the Unit's (sheet_reader.read(); rises its `smoke`); clips None,
    the frames are one looping clip; data None, it has no data layers (each frame's solve() gets that frame's). A
    `smoke` part's frames are smoke()'s, one column each: it has no parts, so nothing below is decided for it.

    One decision per part per clip, so a part does not change what solves it from frame to frame (a sign that
    hangs on its post in one frame and is a lump in the next jumps its shadow). Every frame is solved as it stands and
    its choices recorded (solve()'s decide: speck or part, then attached | lump). A part is
    tracked through the clip by mutual best overlap with the next frame's parts (each the other's most overlapped;
    a wisp touching the next frame's plume is not the plume), the last frame to the first when the clip loops. A
    track takes its members' most common choice; a frame where a part chose otherwise is solved again with every
    part held to its track's. Its geometry stays its own, and solve()'s ground clamp and the per-frame stand_at()
    too: the clamp pins a north= part's foot to its lowest drawn row each frame, and only a shift per frame cancels
    that. A part held to `attached` with nothing under it sits over its track's median support, taken in stood
    depth (solve depth + stand_shift()), so it stands where its neighbours stand.
    known limit: a tie goes to the earliest frame (reeds' oasis: a 9 px speck held as a part); a vote weighted by
    the parts' size replaces it when a tie moves a map that matters."""
    north_at = north
    data = [{name: frames[t] for name, frames in (data or {}).items()} for t in range(len(alphas))]
    solved = [smoke(a) if rises else None for a in alphas]
    for clip, loops in [] if rises else clips or [(list(range(len(alphas))), True)]:
        if len(clip) == 1:
            solved[clip[0]] = solve(alphas[clip[0]], marks[clip[0]], data=data[clip[0]])
            continue
        logs = [{} for _ in clip]
        first = [solve(alphas[t], marks[t], decide=_recorder(log), data=data[t]) for t, log in zip(clip, logs)]
        shifts = [0.0 if north_at is None else stand_shift(alphas[t], s[0], north_at) for t, s in zip(clip, first)]
        held, redo = _clip_decisions(logs, shifts, loops)
        for i, t in enumerate(clip):
            solved[t] = solve(alphas[t], marks[t], decide=_holder(held, i, shifts[i]), data=data[t]) if i in redo else first[i]
    if north_at is not None:
        solved = [stand_at(a, s, north_at) for a, s in zip(alphas, solved)]
    if any(s[7] is not None for s in solved):                          # one strip a sheet: a frame with no solid casts as drawn
        solved = [s if s[7] is not None else (*s[:7], np.full((2,) + a.shape, np.nan)) for a, s in zip(alphas, solved)]
    return solved


def _part_key(part):
    """A part's identity inside one frame: its first pixel and its size (the parts of one frame share no pixel)."""
    return int(np.argmax(part)), int(part.sum())


def _recorder(log):
    """solve()'s decide that changes nothing: log[part key] = (mask, the solve's own choices for it)."""
    def decide(part, own):
        log.setdefault(_part_key(part), (part, []))[1].append(own)
        return own
    return decide


def _holder(held, frame, shift):
    """solve()'s decide holding frame's parts to their track's choice; a track's support comes back in this frame's
    solve depth (less its stand shift). known limit: that is the first solve's shift; a re-solve that moves the lowest
    row's front makes stand_at() shift by another amount, leaving the held part that far off its track's median
    (no sheet today: every north= part is light or smoke, and neither is held). Re-solving with the new shift until it
    holds replaces this if the gap shows."""
    def decide(part, own):
        level, how, over = held[(frame, _part_key(part))]
        if own[0] in ("speck", "part"):
            return level, None
        return how, over - shift if how == "attached" else None
    return decide


def _majority(values):
    """The most common of values; a tie goes to the first (values in frame order)."""
    return max(values, key=values.count)


def _clip_decisions(logs, shifts, loops):
    """One clip's recorded choices (per frame, _recorder's log) -> ({(frame, part key): (level, how, over)} its
    track's choice for every part, the frames where a part chose otherwise). over: the track's median support in
    stood depth when it is attached, else None."""
    parent = {(t, k): (t, k) for t, log in enumerate(logs) for k in log}

    def root(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for t, u in aseprite.pairs(len(logs), loops):
        a, b = list(logs[t]), list(logs[u])
        if not a or not b:
            continue
        overlap = np.array([[int((logs[t][i][0] & logs[u][j][0]).sum()) for j in b] for i in a])
        for i, j in aseprite.best_overlaps(overlap):
            parent[root((t, a[i]))] = root((u, b[j]))
    tracks = {}
    for x in sorted(parent):
        tracks.setdefault(root(x), []).append(x)
    held, redo = {}, set()
    for track in tracks.values():
        chose = [logs[t][k][1] for t, k in track]                        # [(level, None), (how, over) for a part]
        level = _majority([c[0][0] for c in chose])
        how = over = None
        if level == "part":
            how = _majority([c[1][0] for c in chose if len(c) > 1])
            if how == "attached":
                over = float(np.median([c[1][1] + shifts[t] for (t, _), c in zip(track, chose)
                                        if len(c) > 1 and c[1][0] == "attached"]))
        for (t, k), c in zip(track, chose):
            held[(t, k)] = level, how, over
            if c[0][0] != level or (level == "part" and c[1][0] != how):
                redo.add(t)
    return held, redo


def demo():
    """Self-check: stand_at(), solve_clip()'s held decisions, boxes, rounds and logs worked by hand or ray cast,
    unmarked parts as lumps, branches, roots as logs, flat patches and stacked drums; the paint makes no faces."""
    sheet = np.zeros((10, 4), bool)
    sheet[2:10, 1:3] = True                                            # its lowest row drawn at height 0
    z = np.zeros(sheet.shape, np.float32)
    front, back_, _, _, _, cut_, *_ = stand_at(sheet, (z, z, np.zeros(sheet.shape + (3,)), z, [], z, z, None), 2.0)
    assert (front[2:8, 1:3] == 2).all() and (back_ == front).all() and not front[~sheet].any()   # a zero-thickness input stays at one north
    assert front[9, 1] == 0 and cut_[9, 1] == 2 and front[8, 1] == 1 and cut_[8, 1] == 1        # held at its drawn height
    tall = np.zeros((20, 4), bool)
    tall[2:15, 1:3] = True                                             # floating: drawn 17 down to 5
    zt = np.zeros(tall.shape, np.float32)
    solved_front = np.where(tall, 3.0, 0).astype(np.float32)
    solved_front[10, 1:3] = 1.0                                        # a row above the lowest widens south of it
    thick = np.where(tall, 2.5, 0).astype(np.float32)
    front, back_, _, _, _, cut_, *_ = stand_at(tall, (solved_front, solved_front + thick, np.zeros(tall.shape + (3,)), zt, [], zt, zt, None), 2.0)
    assert (front[14, 1:3] == 2).all() and (front[2:10, 1:3] == 2).all() and (front[10, 1:3] == 0).all()   # rises from north
    assert np.allclose((back_ - front)[tall], 2.5) and not cut_.any() and not front[~tall].any()          # moved as one: thickness kept
    assert not stand_at(zt > 0, (zt, zt, np.zeros(tall.shape + (3,)), zt, [], zt, zt, None), 2.0)[0].any()    # an empty frame stays empty
    # solve_clip(): one decision per part per clip. A bar that hangs on a wall in two frames and, the wall gone, would
    # stand as a lump in the third is held hanging there, over its track's support; alone (a frame in no tag) each
    # frame solves as solve() does.
    bar, box = np.zeros((24, 20), bool), np.zeros((24, 20), bool)
    bar[4:18, 9:12] = True
    box[18:24, 4:16] = True
    walled = masks.marks_of(bar.shape, wall=box, thick=4.0)
    frames, marks_ = [bar | box, bar, bar | box], [walled, None, walled]
    alone = [solve(a, m) for a, m in zip(frames, marks_)]
    assert [KINDS[k[bar].max()] for k in (s_[3] for s_ in alone)] == ["attached", "lump", "attached"], [s_[4] for s_ in alone]
    held = solve_clip(frames, marks_)
    assert KINDS[held[1][3][bar].min()] == KINDS[held[1][3][bar].max()] == "attached", held[1][4]
    assert all(np.array_equal(held[t][0], alone[t][0]) for t in (0, 2))                     # agreeing frames are not solved again
    apart = solve_clip(frames, marks_, [([t], False) for t in range(3)])
    assert all(np.array_equal(x[0], y[0]) and np.array_equal(x[3], y[3]) for x, y in zip(apart, alone))
    stood = solve_clip(frames, marks_, north=2)                                       # per frame stand_at, after the hold
    assert np.array_equal(stood[0][0], stand_at(frames[0], alone[0], 2)[0]) and KINDS[stood[1][3][bar].max()] == "attached"
    assert stand_shift(bar, alone[1][0], 2) == 2 - alone[1][0][17][bar[17]].min() and stand_shift(bar & False, alone[1][0], 2) == 0
    # `smoke`: two puffs with a gap between them stand on one axis at `north=`, where the same paint stands with the gap filled.
    puffs, joined = np.zeros((24, 20), bool), np.zeros((24, 20), bool)
    joined[4:18, 9:12] = puffs[4:12, 9:12] = puffs[15:18, 9:12] = True
    (gap, whole, none_), first = solve_clip([puffs, joined, puffs & False], [None] * 3, north=2, rises=True), solve(puffs)
    assert (gap[3][puffs] == KINDS.index("smoke")).all() and np.abs(gap[0] - whole[0])[puffs].max() < 0.5 and not none_[0].any()
    assert np.isclose(gap[0][17, 9:12].min(), 2) and np.ptp(gap[0][puffs]) < 0.5 and np.ptp(first[0][puffs]) > 5, gap[4]
    lone = solve(bar, decide=lambda part, own: ("attached", 3.0) if own[0] != "part" else own)   # decide's hold, no support
    assert KINDS[lone[3][bar].max()] == "attached" and "over n=3.0" in lone[4][0], lone[4]
    assert all(np.array_equal(x, y) for x, y in zip(solve(bar, decide=lambda part, own: own)[:4], alone[1][:4]))
    def solved(alpha, m):
        """solve with (front, top, swatch, left, right, round), all the walls in one `wall` layer -> (north, back,
        world, marked). front and top may be colour numbers: one colour is one object."""
        f, t, sw, l, r, d = m
        north, back, world, kind, *_ = solve(alpha, masks.marks_of(alpha.shape, wall=np.where(f > 0, f, np.where(l, 3, np.where(r, 4, 0))), top=t, swatch=sw, round=d))
        return north, back, world, np.isin(kind, [KINDS.index(k) for k in ("wall", "top", "round", "log", "facet")])

    # Boxes worked by hand: 20 wide, front 16 rows on the ground, top 8 rows.
    alpha, front, top = [np.zeros((60, 60), bool) for _ in range(3)]
    front[44:60, 20:40], top[36:44, 20:40] = True, True
    alpha[36:60, 20:40] = True
    none = np.full((60, 60), np.nan)
    empty = np.zeros((60, 60), bool)
    north, back, world, flat = solved(alpha, (front, top, none, empty, empty, empty))
    assert north[59, 30] == 0 and north[44, 30] == 0 and north[43, 30] == 0 and north[36, 30] == 7
    assert back[59, 30] == 0 and back[50, 30] == 7 and back[36, 30] == 7       # out the floor, then the back wall
    assert tuple(world[50, 30]) == (0, -1, 0) and tuple(world[40, 30]) == (0, 0, 1) and flat[alpha].all()
    # The same front alone is a card: thin as drawn, or with thick=4 a slab whose back runs 4 px north, cut by the
    # floor below 4 px up (a ray from a pixel drawn d up meets the ground d north).
    card = lambda t: solve(front, masks.marks_of(front.shape, wall=front, thick=t))[:2]
    (n0, b0), (n4, b4) = card(0.0), card(4.0)
    assert not n0[front].any() and b0[front].max() == 1 and not n4[front].any()    # a card is a px thick
    assert b4[59, 30] == 0 and b4[57, 30] == 2 and b4[55, 30] == 4 and b4[44, 30] == 4
    # A second front lands on that top: base 16 up, so north = drawn 21 - 16. Another box: another colour.
    front, top = front.astype(int), top.astype(int)
    front[30:39, 25:35], top[26:30, 25:35] = 2, 2
    top[36:39, 25:35] = 0                                               # top beats wall: the lower top stops under it
    alpha[26:36, 25:35] = True
    north, back, _, _ = solved(alpha, (front, top, none, empty, empty, empty))
    assert north[38, 30] == 5 and north[26, 30] == 8 and back[38, 30] == 8     # it runs down into the box it stands on
    assert north[43, 22] == 0 and north[36, 22] == 7                           # the box below is unchanged
    # One swatch moves the whole front, and its top follows.
    swatch = none.copy()
    swatch[31, 30] = 9.0
    north, back, _, _ = solved(alpha, (front, top, swatch, empty, empty, empty))
    assert north[31, 30] == 9 and north[38, 30] == 9 and north[26, 30] == 12 and back[38, 30] == 12
    # Several: the most common wins.
    swatch[30:36, 25:35] = 3.0
    north, back, _, _ = solved(alpha, (front, top, swatch, empty, empty, empty))
    assert north[31, 30] == 3 and north[38, 30] == 3 and north[26, 30] == 6 and back[38, 30] == 6
    # Side faces, in the wall layer in colours of their own: their bottoms step back 2 a column, so they read their
    # north per column from their lowest pixel and face the way they turn off the front.
    left, right = empty.copy(), empty.copy()
    left[44:58, 19], left[44:56, 18] = True, True
    right[44:58, 40], right[44:56, 41] = True, True
    alpha |= left | right
    north, back, world, flat = solved(alpha, (front, top, none, left, right, empty))
    assert north[50, 19] == 2 and north[50, 18] == 4 and north[50, 40] == 2 and north[50, 41] == 4 and flat[50, 19] and flat[50, 41]
    assert np.allclose(world[50, 18], np.array([-2, -1, 0]) / np.sqrt(5)) and np.allclose(world[50, 41], np.array([2, -1, 0]) / np.sqrt(5))
    assert tuple(world[50, 30]) == (0, -1, 0) and north[50, 20] == 0
    # A side standing on a known top starts from that height: drawn 24 - 16.
    side = empty.copy()                                                # a side of its own: its own colour
    side[28:36, 35] = True
    alpha[28:36, 35] = True
    assert solved(alpha, (front, top, none, left, side, empty))[0][30, 35] == 8
    alpha[28:36, 35] = False
    # Unmarked paint beside the box is a solid of its own.
    alpha[50:60, 45:55] = True
    north, back, world, flat = solved(alpha, (front, top, none, left, right, empty))
    assert not flat[55, 50] and world[55, 50, 2] != 0 and (back[alpha] >= north[alpha]).all()
    # A hole in a face and a stray pixel of another face both join the face around them; that solid does not.
    holed, stray = front.copy(), top.copy()
    holed[50, 30] = holed[52, 35] = 0
    stray[52, 35] = 3
    north, _, world, flat = solved(alpha, (holed, stray, none, left, right, empty))
    assert flat[50, 30] and north[50, 30] == 0 and tuple(world[50, 30]) == (0, -1, 0) and tuple(world[52, 35]) == (0, -1, 0)
    assert not flat[55, 50]
    # A cylinder worked by hand on a plinth: plinth front 10 rows, so its top is 10 up. Round 20 wide on rows 10-44,
    # its cap painted on rows 10-19: radius 10, circles 5 deep. The plinth is as deep as the drum, 10, so the drum stands on
    # its middle, 5 (blocks.py); its cap 39.5 up: the middle of its rows (drawn 49 to 40) over the axis. Sampled an 8th apart.
    alpha, front, top, drum = [np.zeros((60, 60), bool) for _ in range(4)]
    alpha[10:60, 10:50] = True
    alpha[10:40, 10:20] = alpha[10:40, 40:50] = False
    front[50:60, 10:50], top[40:50, 10:50], drum[10:45, 20:40], top[10:20, 20:40] = True, True, True, True
    top[40:45, 20:40] = False
    top = top.astype(int)
    top[10:20, 20:40] = 2                                              # the cap is another object than the plinth's top
    north, back, world, flat = solved(alpha, (front, top, none, empty, empty, drum))
    arc = lambda c: np.sqrt(1 - ((c + 0.5 - 30) / 10) ** 2)
    drawn_at = lambda row: 59 - row
    near = lambda a, b: abs(a - b) <= shapes.SIGHT
    assert near(north[44, 30], 0) and near(north[30, 20], 5 * (1 - arc(20)))
    assert near(north[15, 30], 44 - 39.5) and near(north[10, 30], 9.5)             # the cap, its middle on the axis
    assert near(back[30, 30], 5 * (1 + arc(30))) and near(back[44, 30], 10)                      # its back wall, down into the plinth too
    c = np.arange(20, 40)                                              # lit all round as its circle, in the world K as deep as wide
    wall = np.stack([(c + 0.5 - 30) / 10 * raycaster.K, -arc(c), 0 * c], -1)
    assert ((world[30, c] * wall).sum(-1) / np.linalg.norm(wall, axis=-1) > np.cos(np.radians(2))).all()
    assert tuple(world[15, 30]) == (0, 0, 1) and flat[30, 30]
    assert north[42, 15] == drawn_at(42) - 10                                                   # the plinth's top beside it holds 10
    # The same drum with its lowest row pinched to 10 wide (the base circle's near half) stands the same.
    drum[44, 20:25] = drum[44, 35:40] = alpha[44, 20:25] = alpha[44, 35:40] = False
    assert np.isclose(solved(alpha, (front, top, none, empty, empty, drum))[0][44, 30], north[44, 30])
    # A cone 10 north (its lowest row is drawn 10 up), radius 1 at row 10 growing 1 every 2 rows to 20 at row 48: its
    # radius grows 1 in 2 down the drawing, and the world's circle is K as deep, so its wall tilts up K in 2. Its base
    # circle is widest as far up as it is deep: 8 up, 16 wide each way, so the axis is 18 north. At row 30 (19 above the
    # lowest) the front n north of it meets a radius a: n = 8 - a / 2, a = 20.25 - (19 - n + 8) / 2, so n = 3.7.
    alpha = np.zeros((60, 60), bool)
    for row in range(10, 50):
        half = min(1 + (row - 10) // 2, 20)
        alpha[row, 30 - half:30 + half] = True
    north, back, world, flat = solved(alpha, (empty, empty, none, empty, empty, alpha))
    assert abs(north[49, 30] - 10) < 0.15 and np.isclose(north[30, 30], 13.7, atol=0.15), (north[49, 30], north[30, 30])
    assert abs(world[30, 30, 2] / -world[30, 30, 1] - 0.5 * raycaster.K) < 0.03
    # A canopy on a trunk: radius 5, circles 2.5 deep, so the axis is 2.5 north. The canopy's middle sits over it and
    # the trunk's hidden top reads as wall. A solid beside them rests on nothing and stays on the ground.
    alpha, drum = [np.zeros((60, 60), bool) for _ in range(2)]
    canopy, sack = alpha.copy(), alpha.copy()
    drum[40:60, 25:35], canopy[10:40, 15:45], sack[50:60, 50:58] = True, True, True
    alpha = drum | canopy | sack
    north, back, world, flat = solved(alpha, (empty, empty, none, empty, empty, drum))
    clear = canopy & ~drum.any(0)                                       # beside the drum, which runs on up inside it
    assert all(np.allclose(got[clear], want[clear], atol=0.01) for got, want in zip((north, back), shapes.hung(canopy, 2.5).see(canopy)))
    assert np.allclose(north[sack], shapes.mound(sack).see(sack)[0][sack])
    assert world[40, 30, 1] < -0.9 and world[40, 30, 2] == 0 and not flat[20, 30]
    # Rounds against the ray caster: a standing drum comes back within a degree or so of its modelled normals; a cone
    # tilts up as much on average, though its pixel-stepped outline (smoothed by 1 px) makes each row wobble.
    for r0, r1 in ((0.5, 0.5), (0.6, 0.3)):
        R = raycaster.Render(64, 80, ox=32)
        R.add(raycaster.Frustum(0, 0.6, 0, 1.5, r0, r1, lambda h: ("x", 1)))
        R.draw()
        alpha = R.which >= 0
        up = R.normal[..., 2] > 0.9
        north, back, world, kind, notes, *_ = solve(alpha, masks.marks_of(alpha.shape, round=alpha & ~up, top=up))
        true = R.normal * np.array([1, 1 / raycaster.K, 1])
        true /= np.maximum(np.linalg.norm(true, axis=-1, keepdims=True), 1e-9)
        inner = ndimage.binary_erosion(alpha & ~up, iterations=3)
        angle = np.degrees(np.arccos(np.clip((world[inner] * true[inner]).sum(-1), -1, 1)))
        assert np.median(angle) < (1.5 if r0 == r1 else 5) and abs(world[inner, 2].mean() - true[inner, 2].mean()) < 0.03, (r0, r1, np.median(angle))
        assert np.abs(north[inner] - R.north[inner] * raycaster.S).mean() < 1.0
    # A log 7 round and 36 long lying any way across the ground, traced by hand (what the engine's view sees: north + height =
    # drawn): with its near end marked its way is read back within 3 degrees, front and back within a pixel (mean), its end flat.
    row, col = np.indices((90, 80))
    for yaw in (0, 20, 50, 90, 130):
        c, s_ = np.cos(np.radians(yaw)), np.sin(np.radians(yaw))
        n = np.arange(-10, 80, 0.25)
        z, east, north_ = 89.5 - row[..., None] - n, col[..., None] - 40.5, n - 35.0
        along = east * c + north_ * s_
        hit = (z >= 0) & (np.abs(along) <= 18) & ((north_ * c - east * s_) ** 2 + (z - 7) ** 2 <= 49)
        alpha, first, last = hit.any(-1), n[hit.argmax(-1)], n[len(n) - 1 - hit[..., ::-1].argmax(-1)]
        end = alpha & (np.take_along_axis(along, hit.argmax(-1)[..., None], -1)[..., 0] < -17.7) & (s_ > 0)
        north, back, world, kind, notes, _, source, cast = solve(alpha, masks.marks_of(alpha.shape, log=alpha & ~end, wall=end))
        assert (source[alpha] == MARK).all() and (source[~alpha] == 0).all(), "a marked log is the mark's"
        told = float(notes[0].split("runs ")[1].split()[0])
        assert notes[0].startswith("log") and min(abs(told - yaw), 180 - abs(told - yaw)) <= 3 and len(notes) == 1, (yaw, notes)
        assert np.abs(north - first)[alpha].mean() < 1 and np.abs(back - last)[alpha].mean() < 1, (yaw, np.abs(north - first)[alpha].mean())
        assert set(np.unique(kind[alpha])) <= {KINDS.index("log"), KINDS.index("wall")} and cast is None and (back[alpha] >= north[alpha]).all()
        assert not end.any() or np.allclose(world[end], np.array([-c, -s_, 0]), atol=0.06), (yaw, world[end][0])
    # One as long as it is wide, no end marked: told, never guessed in silence.
    ball = (row - 60) ** 2 + (col - 40) ** 2 <= 64
    assert any(n.startswith("warning this `log`") and "cut end" in n for n in solve(ball, masks.marks_of(ball.shape, log=ball))[4])
    # The yaw-0 log unmarked: a lump all the same (nothing measures the outline for a form); the mark says it lies.
    R = raycaster.Render(96, 64, ox=48)
    R.add(raycaster.Log((-0.8, 0.6, 0.25), (1.0, 0.0, 0.0), 1.6, 0.25, lambda h: ("x", 1)))
    R.draw()
    alpha = R.which >= 0
    north, back, world, kind, notes, _, source, _ = solve(alpha)
    assert (source[alpha] == GUESSED).all() and notes[0].startswith("lump") and (kind[alpha] == KINDS.index("lump")).all(), notes
    # No marks. (a) One lump is a mound (bush, drybush, krummholz), its depth and its light
    # (solve() never sees the paint: dark paint is shade, not depth); it never reaches
    # under the ground, and it stands lower than hung()'s floating ellipsoid.
    Y, X = np.mgrid[:60, :60]
    disc = ((X - 29.5) / 22) ** 2 + ((Y - 35.5) / 18) ** 2 <= 1
    got, was, dome = solve(disc), shapes.hung(disc).see(disc), shapes.mound(disc).see(disc)
    drawn = (59 - Y).astype(float)
    assert all(np.array_equal(p, q) for p, q in zip(got[:3], dome)) and "lump" in got[4][0]
    assert (got[1][disc] >= got[0][disc]).all() and (got[0][disc] <= drawn[disc]).all()
    assert (drawn - got[0])[disc].max() < (drawn - was[0])[disc].max(), "the mound is no lower than the ellipsoid"
    # A `foot` reaches the part through solve_clip() (each frame its own) and solve(): the part is no plain lump,
    # stands as shapes.footed() says and is the artist's (source mark). A foot under no paint is an error, two under
    # one part a warning.
    def layer_(*masks_):
        out = np.zeros(disc.shape + (4,), np.uint8)
        for i, m in enumerate(masks_):
            out[m] = (10 * (i + 1), 0, 0, 255)
        return out
    foot_ = disc & (Y >= 48)
    want = shapes.footed(disc, foot_).see(disc)
    clipped = solve_clip([disc], [None], data={masks.FOOT: [layer_(foot_)]})
    for got_ in (solve(disc, data={masks.FOOT: layer_(foot_)}), clipped[0]):
        assert all(np.array_equal(g, w) for g, w in zip(got_[:3], want)) and got_[4][0].startswith("foot")
        assert (got_[3][disc] == KINDS.index("foot")).all() and (got_[6][disc] == MARK).all()
    stray = np.zeros(disc.shape, bool)
    stray[:5, :5] = True
    notes_ = solve(disc, data={masks.FOOT: layer_(foot_ & (X < 29), foot_ & (X >= 29), stray)})[4]
    assert any(n.startswith("error this `foot`") and "no lump above" in n for n in notes_) and any(n.startswith("warning 2 `foot`") for n in notes_), notes_
    # A part standing behind another, its foot hidden by the front one's paint: the front keeps its southmost foot,
    # the hidden one goes through it to the part behind, which stands on it (no warning).
    front_ = (((X - 32) / 14.0) ** 2 + ((Y - 46) / 10.0) ** 2 <= 1)
    back_ = (((X - 32) / 6.0) ** 2 + ((Y - 26) / 6.0) ** 2 <= 1) & (Y <= 30)
    hidden = (((X - 32) / 5.0) ** 2 + ((Y - 40) / 2.0) ** 2 <= 1)
    pair = solve(front_ | back_, data={masks.FOOT: layer_(front_ & (Y >= 54), hidden)})
    assert not any(n.startswith(("W", "E")) for n in pair[4]) and sum(n.startswith("foot") for n in pair[4]) == 2, pair[4]
    assert np.median(pair[0][back_]) > np.median(pair[0][front_]) + 8, "the back part stands on its hidden foot, behind"
    # A `bulk` keeps the horns out of the footed solid: the disc solves as it does alone, each horn is a lump hung on the
    # foot's middle, solid front to back, a crumb copies its neighbour. With no foot it is an error.
    horned = disc | ((Y >= 14) & (Y <= 24) & ((X <= 9) | (X >= 50))) | ((Y == 16) & (X == 29))
    bulky = solve(horned, data={masks.FOOT: layer_(foot_), masks.BULK: layer_(disc)})
    assert all(np.array_equal(g[disc], w[disc]) for g, w in zip(bulky[:3], want)), "the bulk is the disc alone"
    horn = horned & (X <= 9) & ~disc
    assert (bulky[3][horn] == KINDS.index("attached")).all() and (bulky[1] - bulky[0])[horn].max() > 2, bulky[4]
    assert abs(np.mean((bulky[0] + bulky[1])[horn]) / 2 - (59 - (48 + 53) / 2)) < 2 and bulky[3][16, 29] == KINDS.index("foot"), bulky[4]
    assert any(n.startswith("error this `bulk`") and "needs a `foot`" in n for n in solve(disc, data={masks.BULK: layer_(disc)})[4])
    # A `foot` under paint smaller than a speck is read all the same.
    chip = np.zeros(disc.shape, bool)
    chip[50:53, 4:6] = True
    assert solve(disc | chip, data={masks.FOOT: layer_(chip & (Y > 50))})[3][51, 4] == KINDS.index("foot")
    # A `dome`: its oval is the whole mark, empty canvas too; on marked paint, or over a `foot`, an error.
    half_ = disc & (X >= 29)
    got_, want = solve(half_, data={masks.DOME: layer_(disc)}), shapes.from_above(half_.shape, disc).see(half_)
    assert all(np.array_equal(g, w) for g, w in zip(got_[:3], want)) and got_[4][0].startswith("dome from above")
    assert (got_[3][half_] == KINDS.index("dome")).all() and (got_[6][half_] == MARK).all()
    assert any(n.startswith("error this `dome`") for n in solve(disc, masks.marks_of(disc.shape, wall=disc), data={masks.DOME: layer_(disc)})[4])
    assert any(n.startswith("error this `foot`") and "`dome`" in n for n in solve(disc, data={masks.FOOT: layer_(foot_), masks.DOME: layer_(disc)})[4])
    caged, want = solve(disc, data={masks.FOOT: layer_(foot_), masks.HOLLOW: layer_(disc)}), shapes.footed(disc, foot_, disc).see(disc)
    assert np.array_equal(caged[0], want[0]) and np.array_equal(caged[1], want[1]), "a `hollow` layer reaches footed()"
    caged, want = solve(disc, data={masks.HOLLOW: layer_(disc)}), shapes.mound(disc, disc).see(disc)
    assert np.array_equal(caged[0], want[0]) and np.array_equal(caged[2], want[2]), "... and a lump with no `foot`"
    # Nothing under the ground, whichever stage wrote it: a speck below the mound copies its north, a flat plane
    # fitted over the mound's grounded foot runs on past it; solve() holds both at their drawn height, and
    # reports what it took off (the lint's evidence): the speck's cut, nothing where the mound held.
    speck = disc.copy()
    speck[58, 29] = True
    foot = disc & (Y >= 44)
    for alpha_, marks_ in ((speck, None), (disc, masks.marks_of(disc.shape, facet=foot))):
        north_, back_ = solve(alpha_, marks_)[:2]
        assert (north_[alpha_] <= drawn[alpha_]).all() and (back_[alpha_] <= drawn[alpha_]).all() and (back_ >= north_).all()
    held = solve(speck)
    assert held[0][58, 29] == 1.0 and held[5][58, 29] > 0 and not held[5][disc].any()
    # (b) A trunk under a canopy, unmarked, is one lump: nothing splits it at a neck; `trunk` and
    # `crown` say what it is.
    trunk, canopy = np.zeros((90, 80), bool), np.zeros((90, 80), bool)
    trunk[60:90, 35:45] = True
    canopy[:] = ((np.mgrid[:90, :80][1] - 39.5) / 30) ** 2 + ((np.mgrid[:90, :80][0] - 35.5) / 25) ** 2 <= 1
    tree = trunk | canopy
    free = solve(tree)
    assert len(free[4]) == 1 and free[4][0].startswith("lump") and (free[3][tree] == KINDS.index("lump")).all(), free[4]
    # (b2) The LEVELS: a crown hangs on the trunk's axis as level slices, a speck inside it joins it, paint off the marks
    # keeps its own solve with no body; fronds stand on that axis, round strands (shapes.Limbs).
    speck_ = tree & (np.mgrid[:90, :80][0] == 30) & (abs(np.mgrid[:90, :80][1] - 40) <= 1)
    rock = np.zeros_like(tree)
    rock[80:90, 0:20] = True
    leveled = solve(tree | rock, masks.marks_of(tree.shape, trunk=trunk & ~canopy, crown=canopy & ~speck_))
    k, b = leveled[3], leveled[7]
    assert (k[trunk & ~canopy] == KINDS.index("trunk")).all() and (k[canopy] == KINDS.index("crown")).all(), leveled[4]
    assert np.ptp(b[0][tree]) == 0 and np.isnan(b[:, rock]).all() and k[85, 5] != KINDS.index("crown")
    assert b[1][35, 40] > 0.6 * shapes.CROWN_DEEP * 60 / 2 and (leveled[1] >= leveled[0])[tree].all()
    fan = canopy & (np.mgrid[:90, :80][1] % 4 == 1)
    palm_ = solve(fan | (trunk & ~canopy), masks.marks_of(tree.shape, trunk=trunk & ~canopy, fronds=fan))
    assert (palm_[3][fan] == KINDS.index("fronds")).all() and (palm_[7][1][fan] > 0).all() and np.ptp(palm_[7][0][fan]) == 0
    assert np.isfinite(palm_[7][1][trunk & ~canopy]).all() and solve(tree)[7] is None
    assert np.allclose((palm_[0] + palm_[1])[fan] / 2, palm_[7][0][fan][0], atol=0.2)                 # they stand on the trunk's axis
    # A frond hanging across the trunk hides half of it: the trunk's slices keep their width behind it, there the body is
    # the trunk's, and the frond lies on its front.
    hang = trunk & ~canopy & (np.indices(trunk.shape)[1] >= 40) & (np.indices(trunk.shape)[0] < 75)
    shown = trunk & ~canopy & ~hang
    crossed = solve(fan | trunk, masks.marks_of(tree.shape, trunk=shown, fronds=(fan | hang) & ~shown))
    assert np.allclose(crossed[7][1][trunk & ~canopy], palm_[7][1][trunk & ~canopy], atol=0.6), "the trunk keeps its width"
    past = hang | (np.indices(trunk.shape)[1] == 45) & (abs(np.indices(trunk.shape)[0] - 70) < 1)    # a px of it past the trunk is no frond of its own
    slip = solve(fan | trunk | past, masks.marks_of(tree.shape, trunk=shown, fronds=(fan | past) & ~shown))
    assert abs(slip[7][1][70, 45] - slip[7][1][70, 44]) < 3 and (slip[7][1][hang] == crossed[7][1][hang]).all()
    # A line on each frond lights and places it on its own, and a mesh casts for it. A slip of a line is none.
    lines = np.zeros(tree.shape + (4,), np.uint8)
    lines[36, 41:66], lines[36, 14:39], lines[36:55, 40] = (255, 0, 0, 255), (0, 255, 0, 255), (0, 0, 255, 255)
    whole = masks.marks_of(tree.shape, trunk=trunk & ~canopy, fronds=canopy)
    plain, own_ = solve(tree, whole), solve(tree, whole, data={masks.RIBS: lines})
    assert np.array_equal(own_[7][0], plain[7][0], equal_nan=True) and np.isnan(own_[7][1][canopy]).all() and own_[0][54, 40] < plain[7][0][54, 40] - 8 and own_[2][34, 55, 1] > 0 > own_[2][39, 55, 1]
    lines[...] = 0
    lines[36, 41:43] = 255
    assert np.array_equal(solve(tree, whole, data={masks.RIBS: lines})[2], plain[2])
    assert (crossed[3][hang] == KINDS.index("fronds")).all() and (crossed[0][hang] < palm_[0][hang] + 0.01).all()
    # (c) A straight strip marked `branches` is the solid a `trunk` of the same width is (away from its rounded top).
    strip_ = np.zeros((60, 40), bool)
    strip_[10:60, 15:25] = True
    twig, drum_ = solve(strip_, masks.marks_of(strip_.shape, branches=strip_)), solve(strip_, masks.marks_of(strip_.shape, trunk=strip_))
    body = strip_ & (np.indices(strip_.shape)[0] >= 25)
    assert twig[3][30, 20] == KINDS.index("branches") and np.abs(twig[0] - drum_[0])[body].mean() < 0.3, np.abs(twig[0] - drum_[0])[body].mean()
    # (d) Forked `branches` (a trunk, a branch leaving it at 45 degrees) stand on one axis: the trunk its solid, the
    # branch a round strand in its plane, 3 px across the row and 2 thick; `stand` moves them north.
    fork = np.zeros((60, 60), bool)
    fork[4:60, 10:14] = True
    for r in range(20, 34):
        fork[r, 14 + (33 - r):17 + (33 - r)] = True
    north, back, world, kind, notes, *_ = solve(fork, masks.marks_of(fork.shape, branches=fork))
    held, off = _[-1], fork & (np.indices(fork.shape)[1] > 16)
    mid = ((north + back) / 2)[off]
    assert notes[0].startswith("branches") and "on the ground" in notes[0] and np.abs(mid - held[0][off]).max() < 0.5, (notes, mid)
    assert 0.3 < held[1][off].min() and held[1][off].max() < 1.6 and held[1][40, 12] > 1.5 and np.ptp(held[0][fork]) == 0, held[1][40]
    sw = np.full(fork.shape, np.nan)
    sw[40, 11] = -2.0                                                  # its lowest row is drawn 0 up: -2 stands it 2 px in front, 3 under the ground
    moved = solve(fork, masks.marks_of(fork.shape, branches=fork, swatch=sw))
    assert not any(n.startswith("error") for n in moved[4]) and abs(moved[0][57][fork[57]].min() - (north[57][fork[57]].min() - 2)) < 0.1, moved[4]
    sw[40, 11] = 3.0
    assert any(n.startswith("error `stand` puts this `branches`") for n in solve(fork, masks.marks_of(fork.shape, branches=fork, swatch=sw))[4])
    # Three blades a few px apart, one colour: each as thin as it is drawn, down to its foot, no ground filled between them.
    blades = np.zeros((16, 16), bool)
    blades[6:, 3], blades[8:, 7], blades[12:, 12] = True, True, True
    half = solve(blades, masks.marks_of(blades.shape, branches=blades))[-1][1]
    assert half[blades].max() < 1, half[blades].max()

    # (e) A stump's roots, `log`s: two strips running out low on each side of a marked trunk and the moss strip
    # across its foot, one colour each. They lie on the ground, each its own way, nothing under it.
    trunk, skirt = np.zeros((40, 60), bool), np.zeros((40, 60), int)
    trunk[10:38, 22:38] = True
    skirt[38:40, 22:38] = 3
    for c in range(12):
        skirt[33 + c // 3:38 + c // 3, 21 - c] = 1
        skirt[33 + c // 3:38 + c // 3, 38 + c] = 2
    skirt[trunk] = 0
    north, back, world, kind, notes, cut_, *_ = solve(trunk | (skirt > 0), masks.marks_of(trunk.shape, round=trunk, log=skirt))
    on = skirt > 0
    assert (kind[on] == KINDS.index("log")).all() and not cut_[on].any(), notes
    assert np.median(world[skirt == 1, 0]) * np.median(world[skirt == 2, 0]) < 0, "each root faces its own way"

    # One `foot` colour in two pieces, a stone over each: both stand on their own piece, as they would on two colours.
    pair, feet_, two = np.zeros(disc.shape, bool), np.zeros(disc.shape, bool), np.zeros(disc.shape + (4,), np.uint8)
    for x in (5, 35):
        pair[15:36, x:x + 20], feet_[28:36, x:x + 20] = True, True
    two[feet_] = 200, 60, 60, 255
    two[:, 30:][feet_[:, 30:]] = 60, 60, 200, 255
    one_, both = (solve(pair, data={masks.FOOT: layer}) for layer in (layer_(feet_), two))
    assert np.allclose(one_[0], both[0]) and [n for n in one_[4] if n.startswith("foot")] == [n for n in both[4] if n.startswith("foot")] != [], one_[4]

    # A facet takes one normal, on the plane through the surface there. The mark says the part is a hard solid (facets.py),
    # so the rest of it is as round as shapes.body(), no longer the guessed mound, and all of it casts from one closed solid.
    patch = np.zeros(disc.shape, bool)
    patch[25:35, 30:42] = True
    hard, faceted = shapes.body(disc)[0], solve(disc, masks.marks_of(disc.shape, facet=patch))
    assert np.ptp(faceted[2][patch], axis=0).max() < 1e-9 and abs(faceted[0][patch].mean() - hard[patch].mean()) < 0.5
    assert (faceted[3][patch] == KINDS.index("facet")).all() and np.abs(faceted[0] - hard)[~patch].mean() < 0.1
    assert np.isfinite(faceted[7][0][disc]).all()

    # A facet on a `wall` bevels its top edge: lowest row at the wall's front, highest over its middle (thick=6: 3 in), one
    # plane, the wall under it untouched. 10 rows over 3 px of depth rise 7: it faces south and a little up.
    slab, rim_ = np.zeros((40, 30), bool), np.zeros((40, 30), bool)
    slab[10:38, 5:25], rim_[10:20, 5:25] = True, True
    n_, b_, w_, k_, notes_, *_ = solve(slab, masks.marks_of(slab.shape, wall=slab, facet=rim_, thick=6.0))
    front_ = n_[20, 15]
    assert abs(n_[19, 15] - front_) < 0.5 and abs(n_[10, 15] - (front_ + 3)) <= 0.5, notes_
    assert 0.3 < w_[12, 15][2] < 0.5 and w_[12, 15][1] < 0 and (k_[rim_] == KINDS.index("facet")).all(), w_[12, 15]
    assert any(t.startswith("rim") for t in notes_) and np.allclose(w_[20:38, 15], w_[30, 15])

    # A drum on a drum, in two colours of `round`: the upper one, painted off-centre, shares the lower one's axis.
    alpha = np.zeros((60, 60), bool)
    lower, upper = alpha.copy(), alpha.copy()
    lower[40:60, 20:40], upper[25:40, 23:41] = True, True
    north, back, world, kind, notes, *_ = solve(lower | upper, masks.marks_of(alpha.shape, round=lower * 1 + upper * 2))
    lows = [float(n.split("axis n=")[1].split()[0]) for n in notes if "axis n=" in n]
    assert len(lows) == 2 and lows[0] == lows[1] and "on the middle" in notes[1], notes
    alpha = np.zeros((30, 24), bool)
    alpha[2:28, 2:22] = True
    rows = np.indices(alpha.shape)[0]
    # A top over unmarked paint rests on that paint, its south edge at the north under it, not sunk to the ground.
    north, _, _, kind, notes, *_ = solve(alpha, masks.marks_of(alpha.shape, top=alpha & (rows < 10)))
    lift = 29 - 9 - north[9, 12]
    assert kind[5, 12] == KINDS.index("top") and lift > 2 and abs(north[9, 12] - north[10, 12]) < 1.5, (lift, north[9:11, 12], notes)
    assert any(n.startswith("top ") and "on the paint under it" in n for n in notes), notes

    # A box yawed 30 and 45 degrees, drawn by the ray caster: its front's bottom edge rises east at K * tan(yaw),
    # its side's falls; both walls come back facing the way they were modelled. (Under about 27 degrees the front
    # snaps square: WALL_SNAP.)
    for yaw in np.radians([30, 45]):
        u, v = np.array([np.cos(yaw), np.sin(yaw), 0]), np.array([-np.sin(yaw), np.cos(yaw), 0])
        R = raycaster.Render(80, 64, ox=40)
        R.add(raycaster.Convex([(tuple(u), 0.6), (tuple(-u), 0.6), (tuple(v), 1.3), (tuple(-v), -0.7), ((0, 0, 1), 0.8), ((0, 0, -1), 0.0)], lambda h: ("x", 1)))
        R.draw()
        alpha = R.which >= 0
        up = R.normal[..., 2] > 0.5
        side = R.normal[..., 0] < -0.6
        north, back, world, kind, notes, *_ = solve(alpha, masks.marks_of(alpha.shape, wall=np.where(alpha & ~up, np.where(side, 2, 1), 0), top=up))
        notes = sorted(notes, key=lambda n: "SE" not in n)
        true = R.normal * np.array([1, 1 / raycaster.K, 1])
        true /= np.maximum(np.linalg.norm(true, axis=-1, keepdims=True), 1e-9)
        assert abs(float(notes[0].split("s=")[1].split()[0]) - raycaster.K * np.tan(yaw)) < 0.1, notes
        for face in (R.normal[..., 1] < -0.6, R.normal[..., 0] < -0.6):   # the front (facing south-east), the side (south-west)
            inner = ndimage.binary_erosion(face & alpha & ~up, iterations=2)
            angle = np.degrees(np.arccos(np.clip((world[inner] * true[inner]).sum(-1), -1, 1)))
            assert angle.max() < 5, angle.max()
            assert np.abs(north[inner] - R.north[inner] * raycaster.S).mean() < 1.0

    # `stand` on a round, a trunk, and a crown or tiers with no trunk: its lowest row (drawn 5 up) stands that far north, so 3 lifts
    # it 2 px; north of its drawn height it would be under the ground, an error. Fronds with no trunk: their axis moves as far.
    post, sign = np.zeros((50, 40), bool), np.zeros((50, 40), bool)
    post[20:50, 18:22] = True
    sign[8:20, 10:30] = True
    low = 49 - np.nonzero(sign)[0].max()                               # the sign's lowest row is drawn 30 up
    raised = post & (np.indices(post.shape)[0] < 45)
    for form in ("round", "trunk", "crown", "tiers"):
        for at, wrong in ((3.0, False), (7.0, True)):
            sw = np.full(post.shape, np.nan)
            sw[30, 19] = at
            n, *_, notes, _, _, _ = solve(raised, masks.marks_of(post.shape, **{form: raised}, swatch=sw))
            assert any(x.startswith("error `stand` puts this") for x in notes) == wrong, (form, at, notes)
            assert wrong or abs(n[44][raised[44]].min() - at) < 0.6, (form, n[44][raised[44]])
    axis = []
    for at in (5.0, 3.0):
        sw = np.full(post.shape, np.nan)
        sw[30, 19] = at
        axis.append(solve(raised, masks.marks_of(post.shape, fronds=raised, swatch=sw))[7][0][raised][0])
    assert abs(axis[1] - axis[0] + 2) < 1e-6, axis
    # The sign drawn over its post stands on the ground 30 px behind it: told, and quiet once `stand` places it.
    m = masks.marks_of(post.shape, round=post, wall=sign, top=np.zeros_like(post))
    told = [x for x in solve(post | sign, m)[4] if x.startswith("warning this `wall`")]
    assert len(told) == 1 and "`round`" in told[0], told
    m["swatch"][12, 20] = 2.0
    assert not [x for x in solve(post | sign, m)[4] if x.startswith("warning")] and low == 30
    # Every kind far_behind() can tell has a real name and its own fix (bug 5 of the pipeline review: `branches` was
    # called a lump and told to paint a `foot`).
    assert set(FIX) <= set(KINDS) and set(SHOWN) <= set(KINDS)
    m = masks.marks_of(post.shape, round=post, branches=sign)
    told = [x for x in solve(post | sign, m)[4] if x.startswith("warning this")]
    assert len(told) == 1 and told[0].startswith("warning this `branches`") and "paint `stand`" in told[0], told


if __name__ == "__main__":
    demo()
