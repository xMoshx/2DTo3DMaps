"""Score for inferred face maps: how much of the paint's own shading the solved form explains.
Read-only, it only reports; infer_faces.run() calls it, --diff and --review show it.

The paint is split into ramp regions (detail.ramp_ids) (8-connected paint of one colour ramp, at least MIN px). The sheet's
painted light is fitted by least squares over every frame (one painter, one light): inside each region,
luminance minus its mean = (form normal minus its mean) . v. The score r is the correlation of that fit, 0..1:
0 = the form explains none of the shading inside the ramps, 1 = all of it. Only the form is scored: the final
normals carry the paint's light already (detail.painted), so they would grade their own answer.

The light is fitted, not fixed: older art predates the pixel-artist's top-left rule. Only lights above the
ground are allowed (no sun is under it): when the best fit falls below, the best one on the horizon is taken
and the sheet is flagged CLAMPED (the art or the form disagrees with any sun). The same light drives
detail.painted() through light2d(). ponytail: boxes have 2-3 normal directions, so their fitted light is
loose and the clamp can fire for that alone.
"""
import numpy as np
from scipy import ndimage

import detail
import solid

MIN = 20        # px: a ramp region this big is scored; smaller ones are specks
DROP = 0.05     # a sheet whose score falls more than this below the snapshot's warns in --diff
FLAT_2D = 0.1   # a fitted light whose picture-plane part is under this (straight from the viewer) has no direction
LUMA = detail.LUMA


def centred(rgb, alpha, pic):
    """-> (normals (N, 3), luminance (N,)) of every scored region's pixels, each minus its region's mean."""
    lum, ramp = rgb @ LUMA, detail.ramp_ids(rgb, alpha)[0]
    xs, ys = [], []
    for r in range(ramp.max() + 1):
        region, n = ndimage.label(ramp == r, np.ones((3, 3)))
        for k in range(1, n + 1):
            m = region == k
            if m.sum() >= MIN:
                xs.append(pic[m] - pic[m].mean(0))
                ys.append(lum[m] - lum[m].mean())
    return (np.concatenate(xs), np.concatenate(ys)) if xs else (np.zeros((0, 3)), np.zeros(0))


def up_axis():
    """The picture-frame vector u with u . v = v's world up component (inverse of picture_normal)."""
    t = np.radians(solid.TILT_DEG)
    return np.array([0.0, np.cos(t), np.sin(t)])


def world_up(v):
    """Picture-frame direction (right, up, at the viewer) -> its world up component."""
    return float(up_axis() @ v)


def fit_light(X, y):
    """Least-squares light v with luminance ~ X . v and world_up(v) >= 0 -> (v, clamped). One linear
    inequality on a convex fit: the answer is the free one, or else the best on the boundary up(v) = 0."""
    v = np.linalg.lstsq(X, y, rcond=None)[0]
    if world_up(v) >= 0:
        return v, False
    u = up_axis()
    B = np.stack([np.array([1.0, 0.0, 0.0]), np.cross(u, [1.0, 0.0, 0.0])], 1)    # the horizon plane
    return B @ np.linalg.lstsq(X @ B, y, rcond=None)[0], True


def score(frames):
    """frames: [(rgb (H, W, 3) float, alpha (H, W) bool, picture form normals (H, W, 3))] of one sheet ->
    {"r": 0..1 or None (nothing to score), "light": unit picture-frame light or None, "clamped": bool, "px": int}."""
    parts = [centred(*f) for f in frames]
    X = np.concatenate([p[0] for p in parts])
    y = np.concatenate([p[1] for p in parts])
    if len(y) < MIN or y.std() < 1e-6 or np.abs(X).max() < 1e-6:
        return {"r": None, "light": None, "clamped": False, "px": len(y)}
    v, clamped = fit_light(X, y)
    fit = X @ v
    r = float(np.corrcoef(fit, y)[0, 1]) if fit.std() > 1e-9 else 0.0
    light = v / max(np.linalg.norm(v), 1e-12)
    return {"r": r, "light": light, "clamped": clamped, "px": len(y)}


def light2d(s, fixed):
    """A score's light as the picture direction painted() leans toward (unit (right, up)); fixed when there
    is nothing to fit or the light comes straight from the viewer."""
    if s is None or s["light"] is None or np.hypot(*s["light"][:2]) < FLAT_2D:
        return fixed
    return s["light"][:2] / np.hypot(*s["light"][:2])


def label(s):
    """One score as text, e.g. "0.41 light 104 deg" (picture angle, 90 = from the top, 180 = from the left)."""
    if s is None or s["r"] is None:
        return "n/a"
    ang = np.degrees(np.arctan2(s["light"][1], s["light"][0]))
    return f"{s['r']:.2f} light {ang:+.0f} deg" + (" CLAMPED" if s["clamped"] else "")


def demo():
    """A ball shaded by a known light gives that light back with r ~ 1; a ball lit from below the ground gets
    a light on the horizon, flagged; flat paint scores n/a."""
    H = W = 41
    yy, xx = np.mgrid[:H, :W]
    x, up = (xx - 20) / 18.0, (20 - yy) / 18.0
    alpha = x * x + up * up < 1
    pic = np.zeros((H, W, 3))
    pic[alpha] = np.stack([x[alpha], up[alpha], np.sqrt(1 - x[alpha] ** 2 - up[alpha] ** 2)], -1)
    for light, below in (((-0.5, 0.5, 0.7), False), ((0.2, -0.8, 0.5), True)):
        L = np.array(light) / np.linalg.norm(light)
        rgb = np.zeros((H, W, 3))
        rgb[alpha] = (60 + 120 * np.clip(pic[alpha] @ L, 0, 1))[:, None] * np.array([1.0, 0.8, 0.6])
        s = score([(rgb, alpha, pic)])
        assert s["clamped"] == below and world_up(s["light"]) > -1e-9, (light, s)
        if below:   # the best sun on the horizon still lights it from the right and the front
            assert s["light"][0] > 0 and s["light"][2] > 0 and abs(world_up(s["light"])) < 1e-9, s
        else:
            assert s["r"] > 0.9 and s["light"] @ L > 0.9, (light, s)
    assert np.allclose(light2d(score([(rgb, alpha, pic)]), None), s["light"][:2] / np.hypot(*s["light"][:2]))
    flat = np.where(alpha[..., None], 100.0, 0.0) * np.ones(3)
    assert score([(flat, alpha, pic)])["r"] is None
    print("score_faces demo: ok")


if __name__ == "__main__":
    demo()
