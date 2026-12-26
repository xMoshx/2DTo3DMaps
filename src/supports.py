"""What an unmarked part hangs on: support_of(), rests_on(). A piece under SPECK px copies the solve beside it."""

import numpy as np
from scipy import ndimage

import masks

SPECK = 12          # px: an unmarked piece this small (a tuft, a pebble) copies the solve of the paint nearest it


def rests_on(part, patches):
    """The patch most of part's bottom edge rests on, or 0 when it rests on none. Paint reaching as low as a
    patch stands in front of it, not on it."""
    rows, cols = np.nonzero(part)
    lows = [rows[cols == c].max() for c in np.unique(cols)]
    below = [patches[low + 1, c] for low, c in zip(lows, np.unique(cols)) if low + 1 < part.shape[0] and patches[low + 1, c]]
    below = [p for p in below if np.nonzero(patches == p)[0].max() > rows.max()]
    return masks.most_common(below) if below else 0


def support_of(part, patches):
    """The patch an unmarked part leans on, or 0: the one most of its bottom edge rests on, else the one it touches
    at the side without reaching as low (a saguaro's arm, a palm's crown on its trunk). Paint reaching as low as a
    patch stands in front of it, not on it."""
    found = rests_on(part, patches)
    if found:
        return found
    low = np.nonzero(part)[0].max()
    near = patches[ndimage.binary_dilation(part, np.ones((3, 3))) & ~part & (patches > 0)]
    near = [p for p in near if np.nonzero(patches == p)[0].max() > low]
    return masks.most_common(near) if near else 0


def demo():
    """Self-check: a part rests on what most of its bottom edge is over, leans on what it touches at the side only when it
    ends higher, and paint reaching as low as a patch stands in front of it."""
    patches, part = np.zeros((20, 20), int), np.zeros((20, 20), bool)
    patches[10:18, 4:10] = 1
    over, side, front = part.copy(), part.copy(), part.copy()
    over[4:10, 5:9] = side[6:14, 10:13] = front[12:19, 10:13] = True
    assert [support_of(p, patches) for p in (over, side, front)] == [1, 1, 0] and rests_on(side, patches) == 0


if __name__ == "__main__":
    demo()
