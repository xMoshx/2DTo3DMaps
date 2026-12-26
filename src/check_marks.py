"""Lint for the face-map marks: finds marks the solver would read wrong. Read-only, it only reports.

    python 2DTo3DMaps marks <sheet>     # or --all; exits non-zero on any E

Two audiences. ERROR and WARNING are the artist's: each says what to change in the
sheet, and bake.py reports them at every bake until fixed. E (the map comes out wrong), W (often
wrong) and I (info) stay on the command line: the solver's own measurements, which no mark fixes. A solver fault
(FAULT) is an ERROR too, so a broken map never ships silently, but it says the fault is the pipeline's.
Every message carries the frame and a pixel position (x0-x1,y0-y1 canvas px) so the spot can be found. Layer names and
tokens are not checked here: sheet_reader.read() refuses a sheet whose names nobody reads, before any solve.
"""
import numpy as np
from scipy import ndimage

import detail
import masks
import raycaster
import solve

ERROR, WARNING = "error", "warning"             # the artist's messages (module docstring)
FAULT = "2DTo3DMaps fault, not your marks (please report it): "
ARTIST = (ERROR, WARNING)
FRAME_MARKS = (masks.FOOT, masks.BULK, masks.DOME, masks.HOLLOW, masks.RIBS)    # data marks a frame can forget, besides the shapes
JUMP = 6.0                                      # px: a north step this big between neighbours is a wrong mark more often than a ledge
SMALL = 6                                       # px: a patch this small that survived the stray rule is usually a slip
SPIKE = 2.0                                     # px: a pixel this far north of its same-kind neighbours' median is noise
ELLIPSE = 0.7                                  # IoU with its fitted ellipse under which a cap is no circle


def ellipse_iou(mask):
    """IoU of a mask with the ellipse of its second moments: 1 for a painted ellipse, about 0.8 for a rectangle."""
    rows, cols = np.nonzero(mask)
    if len(rows) < 5:
        return 0.0
    cov = np.cov(np.stack([cols, rows]).astype(float)) + np.eye(2) / 12
    mean = np.array([cols.mean(), rows.mean()])
    Y, X = np.indices(mask.shape)
    d = np.stack([X - mean[0], Y - mean[1]], -1)
    inside = np.einsum("...i,ij,...j->...", d, np.linalg.inv(cov), d) <= 4.0
    return (inside & mask).sum() / max((inside | mask).sum(), 1)


def check_sheet(painted, marks, solved, data=None):
    """painted: the Unit's frames; marks: its marks; data: its data layers (sheet_reader.read); solved: solve() per frame.
    -> [(level, frame or None, message)], frame counted from 0."""
    out = []
    alphas = [f[..., 3] > 0 for f in painted]
    data = data or {}
    has = {n: [m is not None and (m[n] > 0).any() for m in marks] for n in masks.SHAPES if any(m is not None for m in marks)}
    has.update({n: [(f[..., 3] > 0).any() for f in data[n]] for n in FRAME_MARKS if n in data})
    for n, on in has.items():
        for j in (j for j, h in enumerate(on) if not h):
            twins = [i for i, h in enumerate(on) if h and (alphas[i] & alphas[j]).sum() >= 0.8 * (alphas[i] | alphas[j]).sum()]
            if twins:
                out.append((WARNING, j, f"`{n}` is in frame {twins[0] + 1}, not in this one, and the frames look alike: paint it, or leave it if you mean it"))

    for i, (alpha, m) in enumerate(zip(alphas, marks)):
        for n in masks.LEVELS if m is not None and masks.HOLLOW in data else ():
            both = (data[masks.HOLLOW][i][..., 3] > 0) & (m[n] > 0) & alpha
            if both.any():
                out.append((ERROR, i, f"`hollow` {masks.bounds_text(both)} is on a `{n}`, which takes none: remove it there"))
    for i, (alpha, m, lines) in enumerate(zip(alphas, marks, data.get(masks.RIBS, ()))):
        colours, fronds = masks.colour_ids(lines), alpha & (m is not None and m["fronds"] > 0)
        for c in np.unique(colours[colours > 0]):
            if ((colours == c) & fronds).sum() < masks.STRAY:
                out.append((ERROR, i, f"this `ribs` line {masks.bounds_text(colours == c)} has under {masks.STRAY} px on `fronds`, so it is not read: draw it along a frond, or remove it"))
    for i, (alpha, m, s) in enumerate(zip(alphas, marks, solved)):
        if alpha.any():                                                # a character's frame may be all light
            out += [(level, i, msg) for level, msg in check_frame(alpha, m, *s[:6])]
    return out


def frames_text(frames):
    """Frame indices (from 0) -> how a message names them, counted from 1: "frame 3", "frames 1-3", "frames 1, 3"."""
    f = sorted(i + 1 for i in frames)
    if len(f) == 1:
        return f"frame {f[0]}"
    return f"frames {f[0]}-{f[-1]}" if f == list(range(f[0], f[-1] + 1)) else "frames " + ", ".join(map(str, f))


def artist_messages(part, msgs):
    """A unit's check_sheet() messages -> the artist's [(level, text)]: the same text on many frames one line, which
    starts with the part and the frames (the sheet is the caller's to name)."""
    by = {}
    for level, frame, msg in msgs:
        if level in ARTIST:
            by.setdefault((level, msg), []).append(frame)
    out = []
    for (level, msg), frames in by.items():
        where = [part] if part else []
        if None not in frames:
            where.append(frames_text(frames))
        out.append((level, ": ".join(where + [msg])))
    return out


def summary(alphas, solved):
    """What the solve made of a unit, frame by frame, in the solver's own words: "frames 1-3 trunk + crown". The artist
    reads it to check the form is the one meant; bake.py shows it when it changes."""
    descs = []
    for a, s in zip(alphas, solved):
        descs.append(" + ".join(solve.KINDS[k] for k in sorted(set(np.unique(s[3][a]).tolist()) - {0})) or "nothing")
    runs = []
    for i, d in enumerate(descs):
        if runs and runs[-1][1] == d:
            runs[-1][0].append(i)
        else:
            runs.append(([i], d))
    return "; ".join(f"{frames_text(f)} {d}" for f, d in runs)


def check_frame(alpha, m, north, back, world, kind, notes, cut):
    """One frame -> [(level, message)]. cut: what solve()'s ground clamp took off north (its report)."""
    out = [next(((lv, note[len(lv) + 1:]) for lv in (ERROR, WARNING, "E", "W") if note.startswith(lv + " ")), ("I", note)) for note in notes]
    if m is not None:
        out += check_marks(alpha, m)
    a = alpha
    if (back[a] < north[a] - 1e-6).any():
        out.append((ERROR, FAULT + f"{(back < north - 1e-6)[a].sum()} px with the back in front of the front {masks.bounds_text(a & (back < north - 1e-6))}"))
    away = a & (detail.picture_normal(world)[..., 2] < -1e-6)
    if away.any():
        out.append((ERROR, FAULT + f"{away.sum()} px whose normal faces away from the camera {masks.bounds_text(away)}"))
    for axis in (0, 1):
        step = np.abs(np.diff(north, axis=axis))
        both = a[1:] & a[:-1] if axis == 0 else a[:, 1:] & a[:, :-1]
        same = kind[1:] == kind[:-1] if axis == 0 else kind[:, 1:] == kind[:, :-1]
        for inside, what in ((True, "inside one kind"), (False, "across a seam")):
            jump = both & (step > JUMP) & (same == inside)
            if jump.any():
                out.append(("W", f"{jump.sum()} north steps over {JUMP:.0f} px {what} {masks.bounds_text(jump)} (largest {step[jump].max():.1f})"))
    under = a & (cut > 1e-6)                                           # solved under the ground, before solve() clamped it
    if under.any():
        out.append(("E", f"{under.sum()} px under the ground (height below 0) {masks.bounds_text(under)}"))
    spike = a & (np.abs(north - same_kind_median(north, kind, a)) > SPIKE)
    if spike.any():
        out.append(("W", f"{spike.sum()} px off their neighbours' north by over {SPIKE:.0f} px (noise) {masks.bounds_text(spike)}"))
    south = (north[a] < 0).mean()
    top = north[a].max()
    out.append(("I", f"{south:.0%} south of the ground line (stored signed); north {north[a].min():.1f} .. {top:.1f} px"))
    if top > solid_max():                                              # E: a clipped north is a seam the casters draw as a floating strip (palm, 2026-12-09)
        out.append((ERROR, FAULT + f"north reaches {top:.0f} px, past the encoding's {solid_max():.0f}: clipped {masks.bounds_text(a & (north > solid_max()))}"))
    return out


def same_kind_median(north, kind, alpha):
    """Per pixel, the median north of its 8 neighbours painted and of its kind; its own north where it has none."""
    h, w = north.shape
    pad = lambda v, fill: np.pad(v, 1, constant_values=fill)
    n, k, a = pad(north.astype(float), 0.0), pad(kind, -1), pad(alpha, False)
    stack = []
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy or dx:
                win = (slice(1 + dy, 1 + dy + h), slice(1 + dx, 1 + dx + w))
                stack.append(np.where(a[win] & (k[win] == kind), n[win], np.nan))
    stack = np.stack(stack)
    lone = np.isnan(stack).all(0)
    stack[:, lone] = north[lone]
    return np.nanmedian(stack, axis=0)


def solid_max():
    return (raycaster.NORTH_MAX - raycaster.NORTH_ZERO) * raycaster.S


def check_marks(alpha, m):
    out = []
    shapes = {n: (wall_mask(m) if n == "wall" else m[n] > 0) for n in masks.SHAPES}
    for n, lost in m.get("lost", {}).items():                         # sheet_reader._marks: the mark is read on the paint only
        if lost.any():
            out.append((WARNING, f"a `{n}` colour {masks.bounds_text(lost)} has no paint under it, so it marks nothing: move it onto the paint, or remove it"))
    names = list(shapes)
    for i, p in enumerate(names):
        for q in names[i + 1:]:
            both = shapes[p] & shapes[q] & alpha
            if both.any():
                out.append(("W", f"{both.sum()} px in both `{p}` and `{q}` {masks.bounds_text(both)}: {masks.TIE_BREAK}"))
    for n, mask in shapes.items():
        ids, count = masks.patches_of(np.where(mask & alpha, m[n], 0))     # one colour is one object, pieces and all
        for k in range(1, count + 1):
            size = (ids == k).sum()
            if size < masks.STRAY:
                out.append(("I", f"`{n}` colour on {size} px {masks.bounds_text(ids == k)} is a stray: it joins the face around it"))
            elif size <= SMALL:
                out.append(("W", f"`{n}` colour on only {size} px {masks.bounds_text(ids == k)}: a slip?"))

    wall, top, curved = (wall_mask(m), (m["top"] > 0) & alpha, ((m["round"] > 0) | (m["log"] > 0)) & alpha)
    h = alpha.shape[0]
    tops, count = ndimage.label(top)
    for t in range(1, count + 1):
        patch = tops == t
        rows, cols = np.nonzero(patch)
        under = [(wall | curved)[rows[cols == c].max() + 1, c] for c in np.unique(cols) if rows[cols == c].max() + 1 < h]
        paint = [(alpha & ~top)[rows[cols == c].max() + 1, c] for c in np.unique(cols) if rows[cols == c].max() + 1 < h]
        if not any(under) and 2 * sum(paint) < len(np.unique(cols)):    # on unmarked paint it rests on it (solve)
            out.append(("W", f"`top` {masks.bounds_text(patch)} has no `wall`, `round`, `log` or paint under it: it reads as lying flat on the ground"))
        elif curved.any() and sum(under) and np.mean([curved[rows[cols == c].max() + 1, c] for c in np.unique(cols) if rows[cols == c].max() + 1 < h]) > 0.5:
            if ellipse_iou(patch) < ELLIPSE:
                out.append(("W", f"`top` {masks.bounds_text(patch)} caps a `round` but is no ellipse (IoU {ellipse_iou(patch):.2f}): is the cap painted whole?"))
        elif len(np.unique(rows)) >= 3 and ellipse_iou(patch) > 0.9:
            out.append(("W", f"`top` {masks.bounds_text(patch)} on a `wall` is an ellipse (IoU {ellipse_iou(patch):.2f}): did you mean `round` under it?"))
    walls, count = ndimage.label(wall & ~top)          # where both are painted `top` wins (masks.TIE_BREAK): its wall is under it
    for k in range(1, count + 1):
        patch = walls == k
        rows, cols = np.nonzero(patch)
        above = [top[rows[cols == c].min() - 1, c] for c in np.unique(cols) if rows[cols == c].min() > 0]
        capping = (ndimage.binary_dilation(patch, np.ones((3, 3))) & curved).any()    # a round's end cap is a disc
        if not any(above) and not capping and m["thick"] is None and patch.sum() / len(np.unique(rows)) >= 6:
            out.append((WARNING, f"this `wall` {masks.bounds_text(patch)} has no `top` and no thick=: it is a sheet of paper and casts a line when the sun is "
                                 "beside it. Paint its `top`, or write thick=<px> on the layer (thick=0 says you mean paper)"))

    if (~np.isnan(m["swatch"])).any() or m.get("depth_off", np.zeros(1, bool)).any():
        off = m.get("depth_off", np.zeros(alpha.shape, bool))
        if off.any():
            out.append((ERROR, f"this `stand` colour is not in depth.gpl {masks.bounds_text(off)} ({off.sum()} px, ignored): repaint it with a swatch"))
        takes = wall | (m["round"] > 0) | (m["trunk"] > 0) | (m[masks.BRANCHES] > 0)
        if not (m["trunk"] > 0).any():                                  # with a trunk they hang on it, and stand where it does
            takes |= (m["crown"] > 0) | (m["tiers"] > 0) | (m["fronds"] > 0)
        stray = ~np.isnan(m["swatch"]) & alpha & ~takes                 # off the paint it is cropped, as every mark
        if stray.any():
            on = [n for n in masks.SHAPES if ((m[n] > 0) & stray).any()] or ["unmarked paint"]
            out.append((ERROR, f"`stand` {masks.bounds_text(stray)} on {', '.join(f'`{n}`' if n in masks.SHAPES else n for n in on)} is not read: "
                               "it goes on a `wall`, `round`, `trunk` or `branches`, or on a `crown`, `tiers` or `fronds` with no `trunk`; a lump takes a `foot`"))

    marked = np.zeros(alpha.shape, bool)
    for mask in shapes.values():
        marked |= mask
    rest, count = ndimage.label(alpha & ~marked)
    for r in range(1, count + 1):
        if not (ndimage.binary_dilation(rest == r) & ~alpha).any():
            out.append(("I", f"unmarked paint {masks.bounds_text(rest == r)} ({(rest == r).sum()} px) is enclosed by marks: it joins the face it touches most"))
    return out


def wall_mask(m):
    return m["wall"] > 0


def demo():
    """A synthetic sheet with one of each slip gives exactly those messages."""
    H = 40
    alpha = np.zeros((H, 40), bool)
    alpha[10:40, 5:35] = True
    wall, top, curved = (np.zeros((H, 40), bool) for _ in range(3))
    wall[25:40, 5:20] = True
    top[18:25, 5:20] = True
    curved[25:30, 25:28] = curved[30:35, 28:31] = True                 # two pieces of one colour: one object, no slip
    floating = np.zeros((H, 40), bool)
    floating[12:15, 24:34] = True                                      # a top over nothing
    alpha[15:17, 24:34] = False
    m = masks.marks_of(alpha.shape, wall=wall, top=top | floating, round=curved)
    m["round"][27, 10] = 1                                             # overlap with the wall
    m["lost"] = {"top": np.zeros(alpha.shape, bool)}
    m["lost"]["top"][2:5, 30:34] = True                                # a colour off the paint (sheet_reader._marks)
    msgs = check_marks(alpha, m)
    assert any(l == WARNING and "has no paint under it" in s for l, s in msgs), msgs
    assert not any("`round`" in s and ("slip" in s or "stray" in s) for l, s in msgs), msgs
    assert any(l == "W" and "in both" in s for l, s in msgs), msgs
    assert any(l == "W" and "lying flat on the ground" in s and "x24-33" in s for l, s in msgs), msgs
    frame = np.dstack([np.zeros((H, 40, 3), np.uint8), alpha * 255])   # a crown in frames 1 and 2 of three alike: forgotten in 3
    crowned = [masks.marks_of(alpha.shape, crown=alpha)] * 2 + [masks.marks_of(alpha.shape)]
    sheet = check_sheet([frame] * 3, crowned, [], {})
    assert [(l, f) for l, f, s in sheet if "`crown`" in s] == [(WARNING, 2)], sheet
    told_ = [(l, f) for l, f, s in check_sheet([frame] * 3, crowned, [], {masks.HOLLOW: [frame] * 3}) if "`hollow`" in s]
    assert told_ == [(ERROR, 0), (ERROR, 1)], told_                    # on the crown, not where the paint is unmarked
    line = frame * (np.indices(alpha.shape)[0] == 20)[..., None].astype(np.uint8)    # a `ribs` line on `fronds` is read, on a crown not
    ribbed = lambda **on: [l for l, f, s in check_sheet([frame], [masks.marks_of(alpha.shape, **on)], [], {masks.RIBS: [line]}) if "`ribs`" in s]
    assert ribbed(fronds=alpha) == [] and ribbed(crown=alpha) == [ERROR]
    card = masks.marks_of(alpha.shape, wall=alpha)
    card["thick"] = None                                               # no thick= on the layer: paper, told
    assert [s for l, s in check_marks(alpha, card) if l == WARNING and "sheet of paper" in s]
    card["thick"] = 0.0                                                # thick=0: paper, meant
    assert not [s for l, s in check_marks(alpha, card) if "sheet of paper" in s]
    capped = masks.marks_of(alpha.shape, wall=alpha, top=alpha & (np.indices(alpha.shape)[0] < 14))
    capped["thick"] = None                                             # `top` painted over the wall's upper rows: it has a top (the portal)
    assert not [s for l, s in check_marks(alpha, capped) if "sheet of paper" in s]
    lid = masks.marks_of(alpha.shape, top=alpha)                       # `stand` on a top: not read, an error; off the paint: cropped
    lid["swatch"][np.nonzero(alpha)[0][0], np.nonzero(alpha)[1][0]] = 3.0
    assert [s for l, s in check_marks(alpha, lid) if l == ERROR and s.startswith("`stand`") and "`top`" in s]
    for tree, wrong in (({}, False), ({"trunk": alpha & (np.indices(alpha.shape)[0] > 24)}, True)):    # on a crown: its trunk's, if it has one
        leafy = masks.marks_of(alpha.shape, crown=alpha & (np.indices(alpha.shape)[0] <= 24), **tree)
        leafy["swatch"][np.nonzero(alpha)[0][0], np.nonzero(alpha)[1][0]] = 3.0
        assert bool([s for l, s in check_marks(alpha, leafy) if l == ERROR and s.startswith("`stand`")]) == wrong
    lid["swatch"][:] = np.nan
    lid["swatch"][~alpha] = 3.0
    assert not [s for l, s in check_marks(alpha, lid) if s.startswith("`stand`")]
    assert frames_text([0]) == "frame 1" and frames_text([0, 1, 2]) == "frames 1-3" and frames_text([0, 2]) == "frames 1, 3"
    assert artist_messages("smoke", [(ERROR, 0, "x"), (ERROR, 1, "x"), ("E", 0, "y"), (WARNING, None, "z")]) == [(ERROR, "smoke: frames 1-2: x"), (WARNING, "smoke: z")]
    one = (None, None, None, np.where(alpha, solve.KINDS.index("lump"), 0), [], None, None, None)
    palm = (None, None, None, np.where(alpha, solve.KINDS.index("trunk"), 0), [], None, None, None)
    palm[3][:20] = np.where(alpha[:20], solve.KINDS.index("fronds"), 0)
    assert summary([alpha] * 3, [one, one, palm]) == "frames 1-2 lump; frame 3 trunk + fronds"
    # a clean wall (north 0) with one spike and one point sunk under the ground
    north = np.zeros((H, 40))
    north[20, 15] = 5.0                                                # spike: its neighbours sit at 0
    north[38, 30] = 4.0                                                # drawn 1 px up, 4 north: height -3
    kind = np.where(alpha, solve.KINDS.index("wall"), 0)
    world = np.broadcast_to(np.array([0.0, -1.0, 0.0]), (H, 40, 3))
    cut = np.maximum(north - (H - 1 - np.indices((H, 40))[0]), 0)      # what solve() would report clamping
    msgs = check_frame(alpha, None, north, north.copy(), world, kind, [], cut)
    assert [s for l, s in msgs if l == "E" and "under the ground" in s and "1 px" in s], msgs
    assert [s for l, s in msgs if l == "W" and "noise" in s and "2 px" in s], msgs
