# SPDX-License-Identifier: AGPL-3.0-only
"""Check residual enamel against the current lip curve after restoration."""

import cv2
import numpy as np

from .expression import _CURVES, _grid
from .profile_render import _smoothstep as ease


def _scan(image, x, y):
    scale = len(image) // 128
    _, v = _grid(15, 9, 1)
    u = np.broadcast_to(x, v.shape)
    strip = cv2.remap(image, (u + .5) * scale - .5, (y + v - 6.5) * scale - .5, cv2.INTER_LINEAR)
    green = strip[:, :, 1].astype(np.float32)
    warmth = strip[:, :, 2] - green
    peak = green[4:11].argmax(0) + 4
    cols = np.arange(9)
    light = green[peak, cols] - np.maximum(green[peak - 4, cols], green[peak + 4, cols])
    return green, warmth, light, peak


def closed_contact(face, crop, live):
    """Keep teeth from flashing as the second mouth corner comes into view."""
    if not isinstance(live, np.ndarray) or live.shape != (478, 2):
        return face
    # Use only the nine interior samples. A partially hidden corner
    # can fold over itself. Never extrapolate into the cheek.
    upper, lower = (live[k][1:-1] for k in _CURVES[2])
    mid = np.float32(.5 * (upper + lower))
    x, y = mid.T
    width = x[-1] - x[0]
    gap = lower[:, 1] - upper[:, 1]
    if (not np.isfinite(mid).all()
            or not (13 < width < 36 and 28 < x[0] < x[-1] < 100 and 78 < y.min() <= y.max() < 106)
            or np.min(np.diff(x)) < .25 or np.ptp(y) > 6 or gap.min() < -.65 or gap.max() >= 1.8):
        return face

    # The mesh alone cannot reliably distinguish closed lips from a
    # small speech opening. Veto real teeth, a deep cavity or an occluder.
    green, warm, bright, _ = _scan(crop, x, y)
    centre = green[4:11]
    if (warm[4:11].min() < 10 or bright.max() >= 10 or centre.min() < 40
            or np.any(centre.min(0) < .50 * green.max(0))):
        return face
    bright_live = float(bright.max())
    low = centre.min(0)
    depth = np.minimum(green[2:4].mean(0), green[-4:-2].mean(0)) - low
    if np.count_nonzero(depth > 8) < 5:
        return face
    # Require a continuous pale band bounded by warmer lip surfaces,
    # registered to the current seam. A single bright spot is not a tooth.
    green, warm, bright, peak = _scan(face, x, y)
    cols = np.arange(9)
    light = green[peak, cols]
    flank = np.minimum(warm[peak - 4, cols], warm[peak + 4, cols])
    support = ease((bright - 9) / 13) * ease((flank - 7) / 7)
    support *= ease((30 - warm[peak, cols]) / 12) * ease((235 - light) / 20)
    support *= ease((2.9 - abs(peak - 7)) / 1.4)
    confidence = np.minimum(np.minimum(support[:-2], support[1:-1]), support[2:]).max()
    weight = float(confidence * ease((1.8 - gap.max()) / .65) * ease((10 - bright_live) / 5))
    if weight < .04:
        return face
    offset = float(np.average(peak - 7, weights=support))
    move = 2.3 + 1.05 * float(ease((bright.max() - 25) / 24))
    return _contact(face, x, y, offset, move, weight)


def _contact(face, x, y, offset, move, weight):
    # Sample the two surfaces already present in the render. Only
    # coordinates and confidence come from the camera.
    z = len(face) // 128
    x0, y0 = round(float((x[0] + x[-1]) * .5)) - 26, round(float(y.mean())) - 17
    box = np.s_[y0*z:(y0+34)*z, x0*z:(x0+52)*z]
    patch = face[box]
    xx, yy = _grid(34, 52, z)
    axis = xx[0] + x0
    line = np.interp(axis, x, y).astype(np.float32)
    distance = np.minimum(axis - x[0], x[-1] - axis)
    along = ease((distance + 3) / 6)
    v = yy + y0 - line
    amt = along * ease((11 - abs(v)) / 8) * weight

    # One inverse warp through a steep step can still sample the
    # old teeth exactly at contact. Crossfade two separate surfaces.
    def surface(side):
        step = amt * (offset + move * side)
        return cv2.remap(patch, (xx + .5) * z - .5, (yy + step + .5) * z - .5,
                         cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)

    above, below = surface(-1), surface(1)
    mixed = above + (below - above) * ease(.5 + v * .56)[..., None]
    pressure = np.exp(-1.8 * v**2) * amt
    mixed *= (1 - .11 * pressure)[..., None]
    # The raised end of a smile may extend beyond the visible crease.
    # Taper a dark lobe only between two brighter, warm surfaces.
    tip = ease((6 - distance) / 8) * ease((distance + 7) / 3)
    tip = tip * ease((7 - abs(v)) / 3) * weight
    rows = (line[None, :] - y0 + .5) * z - .5

    def sample(side):
        return cv2.remap(patch, (xx[:1] + .5) * z - .5, rows + side * (7*z),
                         cv2.INTER_LINEAR).astype(np.float32)

    top, bottom = sample(-1), sample(1)
    skin = np.minimum(top[..., 2] - top[..., 1], bottom[..., 2] - bottom[..., 1])
    tip *= ease((skin - 6) / 12) * ease((mixed[..., 2] - mixed[..., 1] - 4) / 9)
    tip *= ease((np.minimum(top[..., 1], bottom[..., 1]) - mixed[..., 1] + 3) / 11)
    tip *= 1 - .50 * ease((distance + 3) / 4) * np.exp(-.68 * v**2)
    mixed += .75 * tip[..., None] * np.clip(.5 * (top + bottom) - mixed, -8, 46)
    out = face.copy()
    out[box] = np.rint(mixed)
    return out
