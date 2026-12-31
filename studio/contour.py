# SPDX-License-Identifier: AGPL-3.0-only
"""Coverage and motion-compensated shading near a turning face."""

from functools import lru_cache

import cv2
import numpy as np

from .profile_render import _smoothstep as ease

_DILATE = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
_GRID = np.moveaxis(np.indices((64, 64), dtype=np.float32)[::-1], 0, -1)


def _front_weight(points):
    if points is None:
        return 0.
    span = points[1, 0] - points[0, 0]
    turn = abs(points[2, 0] - points[:2, 0].mean())
    return float(ease((span - 26) / 6) * ease((13 - turn) / 5))


def follow_front(toned, crop, mask, basic, points):
    """Blend a wider border only where both faces have compatible texture."""
    strength = _front_weight(points)
    if not strength:
        return mask
    live = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    gray = cv2.cvtColor(toned, cv2.COLOR_BGR2GRAY)
    shade = cv2.subtract(live, gray, dtype=cv2.CV_32F)
    error = cv2.cvtColor(cv2.absdiff(crop, toned), cv2.COLOR_BGR2GRAY)
    distance = cv2.blur(error.astype(np.float32), (7, 7))
    high = cv2.absdiff(live, cv2.GaussianBlur(live, (9, 9), 2))
    guard = ease((12 - cv2.blur(high.astype(np.float32), (5, 5))) / 7)
    # Respect any earlier rollback and continue it outwards.
    veto = cv2.dilate(cv2.subtract(basic, mask), _DILATE)
    reliability = ease((42 - distance) / 20) * guard * ease((16 - veto.astype(np.float32)) / 16)
    y = np.arange(128, dtype=np.float32)[:, None]
    shadow = abs(cv2.blur(shade, (5, 5)))
    limit = 32 - 13 * ease((40 - y) / 12)
    reliability *= ease((limit - shadow) / 12)
    margin = ease((y - 2) / 10) * ease((125 - y) / 10)
    # Leave a little more live texture where a real hairline moves
    # across the edge during a nod.
    margin *= .80 + .20 * ease((y - 25) / 30)
    # Brow tips can appear and disappear under hair or fingers. Keep
    # their original blend even when the adjoining cheek is reliable.
    offset = abs(np.arange(128, dtype=np.float32) - 63.5)
    temple = ease((offset - 15) / 12) * ease((41 - offset) / 11)
    margin = margin * (1 - temple * ease((y - 20) / 12) * ease((54 - y) / 11))
    outer = cv2.dilate(np.minimum(basic, mask), _DILATE)
    # A turn can already cover more than the basic oval. Count
    # only the remaining room so the uint8 sum cannot wrap to black.
    gain = cv2.subtract(outer, mask) * margin * ease(outer.astype(np.float32) / 20)
    gate = cv2.GaussianBlur(reliability, (9, 9), 2.)
    gain *= np.minimum(gate, reliability * 2)
    gain *= ease((48 - error.astype(np.float32)) / 22)
    gain /= np.sqrt(1 + (gain * distance / (255 * 14)) ** 2)
    return np.rint(mask + np.float32(strength) * gain).astype(np.uint8)


def _pose(points):
    if points is None:
        return 0, 0.
    span = points[1, 0] - points[0, 0]
    shift = points[2, 0] - points[:2, 0].mean()
    if not (9 < span < 37 and abs(shift) > 6):
        return 0, 0.
    strength = ease((37 - span) / 10) * ease((abs(shift) - 6) / 6)
    strength *= ease((span - 9) / 2)
    strength *= ease((points[:2, 1].min() - 43) / 6)
    return (1 if shift > 0 else -1), np.float32(strength)


@lru_cache(maxsize=1)
def _upper_band():
    y, x = np.indices((68, 128), dtype=np.float32)
    return ease((y - 4) / 11) * ease((68 - y) / 19) * ease((58 - abs(x - 64)) / 14)


def upper_transition(toned, crop, mask, basic, points):
    """Keep the upper outline of the generated face where both textures agree."""
    if points is None:
        return mask
    # An already retracted boundary (hair, glasses, a sharp edge) is a
    # veto. Never bridge such a gap just because its neighbours are skin.
    part = mask[:68]
    outer = cv2.dilate(mask[:76], _DILATE)[:68]
    veto = cv2.dilate(cv2.subtract(basic[:72], mask[:72]), None, iterations=4)[:68]
    live, model = crop[:76], toned[:76]
    error = cv2.cvtColor(cv2.absdiff(model, live), cv2.COLOR_BGR2GRAY).astype(np.float32)
    distance = cv2.GaussianBlur(error, (9, 9), 2.1)[:68]
    delta = cv2.cvtColor(cv2.subtract(model, live, dtype=cv2.CV_32F), cv2.COLOR_BGR2GRAY)
    detail = cv2.blur(abs(delta - cv2.GaussianBlur(delta, (11, 11), 2.5)), (7, 7))[:68]
    shade = cv2.GaussianBlur(delta, (7, 7), 1.6)[:68]
    support = ease((18 - veto.astype(np.float32)) / 17) * ease((38 - distance) / 23)
    support *= ease((11 - detail) / 7) * ease((30 + shade) / 17) * ease((37 - shade) / 20)
    # A strong isolated strand can vanish in a local average. Taper the
    # actual pixel too, without spreading a new edge across the temple.
    support *= ease((52 - error[:68]) / 22)
    gain = cv2.subtract(outer, part) * _upper_band()
    gain *= np.minimum(1.9 * support, cv2.GaussianBlur(support, (13, 13), 3.))
    gain *= ease((distance - .25) / 2.5)
    gain /= np.sqrt(1 + (gain * distance / (255 * 7))**2)
    # Even a complete withdrawal can be below the absolute veto threshold
    # in the faint outer fringe. Keep zero transparent and taper down to
    # it without a one-level toggle between zero and a full dilation.
    gain = np.minimum(gain, part * np.float32(4))
    out = mask.copy()
    out[:68] = cv2.add(part, gain, dtype=cv2.CV_8U)
    return out


@lru_cache(maxsize=2)
def _zones(side):
    y, x = np.indices((128, 128), dtype=np.float32)
    u = (64 - x) * side
    # Separate brow and jaw bands leave the temple transition in place.
    brow = ease((53 - u) / 12) * ease((u + 24) / 10) * ease((y - 8) / 10) * ease((57 - y) / 10)
    jaw = ease((y - 59) / 19) * ease((u + 8) / 16) * ease((124 - y) / 8) * ease((60 - u) / 13)
    fringe = ease((u - np.maximum(13, y - 11)) / 5) * ease((49 - y) / 7) * ease((y - 8) / 7)
    ear = ease((u - 34) / 12) * ease((y - 30) / 12) * ease((78 - y) / 13)
    orbital = ease((y - 23) / 13) * ease((82 - y) / 17) * ease((54 - u) / 14) * ease((30 + u) / 17)
    # Stop before the top of the brows even with a very dark reference.
    top = ease((32 - y) / 6) * ease((y - 8) / 5) * ease((u + 24) / 6)
    return brow + jaw, ease((abs(u) - 25) / 12), top, fringe, ear, orbital


def _outward(field, side):
    """A strand can end the extension but cannot leave a hole in the cheek."""
    scan = field[:, 64::-1] if side > 0 else field[:, 64:]
    np.maximum.accumulate(scan, axis=1, out=scan)
    return cv2.GaussianBlur(field, (7, 7), 1.6)


def follow_turn(toned, crop, mask, basic, points):
    """Preserve brow and jaw shading as the foreshortened cheek narrows."""
    side, strength = _pose(points)
    if not strength:
        return mask
    reach, margin, top, fringe, ear, _ = _zones(side)
    live = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    model = cv2.cvtColor(toned, cv2.COLOR_BGR2GRAY)
    difference = cv2.subtract(live, model, dtype=cv2.CV_32F)
    high = difference - cv2.GaussianBlur(difference, (15, 15), 3.)
    error = cv2.GaussianBlur(np.abs(high), (11, 11), 2.5)
    diff = cv2.GaussianBlur(difference, (7, 7), 1.1)
    # Compare with the adjacent forehead. Preserve real shadows and
    # reject an extra slanted hairline over an otherwise smooth forehead.
    smooth = cv2.GaussianBlur(live, (7, 7), 1.1).astype(np.float32)
    near = np.clip(np.arange(128) + 10 * side, 0, 127)
    extra = ease((diff - 12) / 15) * ease((diff - diff[:, near] - 7) / 13)
    extra *= ease((22 - abs(smooth - smooth[:, near])) / 12)
    hair = _outward(cv2.dilate(fringe * extra, None), side) * fringe

    # Allow compatible skin only, limiting the added luminance even as
    # a rapid turn moves facial landmarks across the transition.
    distance = cv2.cvtColor(cv2.absdiff(crop, toned), cv2.COLOR_BGR2GRAY)
    local = cv2.GaussianBlur(distance.astype(np.float32), (9, 9), 1.9)
    support = ease((51 - local) / 26) * ease((local - .5) / 2)
    support *= 1 - ease((error - 4) / 6) * margin
    support *= 1 - ease((diff - 14) / 17) * top
    expanded = cv2.dilate(mask, _DILATE)
    gain = cv2.subtract(expanded, mask) * reach * support
    gain /= np.sqrt(1 + (gain * local / (255 * 17))**2)
    out = mask + strength * gain
    # At the ear only roll back the extra cheek coverage. This keeps the
    # original face intact even if a lock of hair moves rapidly behind it.
    energy = error * error
    guard = _outward(ear * energy / (energy + 2.5**2), side)
    out -= np.maximum(0, out - basic) * (.35 * strength) * guard
    out *= 1 - .45 * strength * hair
    # Limit the added shadow where a new hairline crosses the forehead.
    dark = np.maximum(0, out * diff / 255 - 5)
    out *= 1 - strength * top * (1 - 1 / np.sqrt(1 + (dark / 9)**2))
    return np.rint(out).astype(np.uint8)


def orbital_detail(face, points):
    """Retain the generated upper face relief without importing live skin."""
    side, strength = _pose(points)
    if not strength:
        return face
    zone = _zones(side)[-1]
    gray = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (128, 128), interpolation=cv2.INTER_AREA).astype(np.float32)
    contrast = small - cv2.GaussianBlur(small, (19, 19), 3.4)
    # Strong brow contrast needs little extra relief.
    spread = float(cv2.meanStdDev(small[31:62, 31:96])[1][0, 0])
    weight = .12 + .38 * ease((29 - spread) / 6)
    amount = np.clip(contrast, -19, 19) * zone * np.float32(weight * strength)
    if len(face) != 128:
        amount = cv2.resize(amount, gray.shape[::-1], interpolation=cv2.INTER_LINEAR)
    return cv2.add(face, cv2.merge((amount,) * 3), dtype=cv2.CV_8U)


def _reduce(image):
    return cv2.resize(image.astype(np.float32), (64, 64), interpolation=cv2.INTER_AREA)


def _track(live, prior, history):
    """Align the previous brightness difference using only camera motion."""
    mid = np.s_[15:49, 14:50]
    change = live[mid] - prior[mid]
    if abs(change.mean()) > 8 or np.abs(change).mean() > 19:
        return None

    def flow(a, b):
        return cv2.calcOpticalFlowFarneback(a, b, None, .5, 2, 13, 3, 5, 1.1, 0)

    offset = flow(live, prior)
    where = _GRID + offset

    def warp(image):
        return cv2.remap(image, where, None, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)

    # Do not propagate across an unreliable round trip, moving eyelid,
    # change of expression or newly visible edge of the face.
    error = np.linalg.norm(offset + warp(flow(prior, live)), axis=2)
    speed = np.linalg.norm(offset, axis=2)
    support = ease((1.75 - error) / 1.42) * ease((7 - speed) / 3)
    residual = abs(live - warp(prior))
    local = cv2.blur(residual, (3, 3))
    support *= ease((15 - residual) / 10) * ease((12 - local) / 8)
    support *= np.min(np.minimum(where, 63 - where), axis=2) >= 1
    # A blink can drag the flow field down over a still cheek. Where the
    # aligned camera pixels agree without that motion, sample the shading
    # closer to its original position. Never revive a rejected track.
    raw = abs(live - prior)
    fixed = cv2.blur(raw, (3, 3))
    above = cv2.blur(raw, (9, 8), anchor=(4, 7))
    quiet = ease((9 - fixed) / 6) * ease((speed - .1) / .6)
    quiet *= ease((local + .8 - .70 * fixed) / 2)
    quiet *= ease((abs(offset[..., 1]) - .25) / .6)
    quiet *= ease((_GRID[..., 1] - 24) / 5) * ease((40 - _GRID[..., 1]) / 6)
    quiet *= ease((above - 3) / 7)
    where -= quiet[..., None] * offset
    return support, warp(history)


def _adjust(tracked, shade):
    if tracked is None:
        return None
    support, matched = tracked
    delta = matched - shade
    support = support * ease((24 - abs(delta)) / 13)
    return support * cv2.GaussianBlur(delta, (3, 3), .38)


def _follow(live, prior, history, shade):
    return _adjust(_track(live, prior, history), shade)


@lru_cache(maxsize=1)
def _front_band():
    # Match the soft oval on the 64px motion grid. Keep the centre
    # independent of edge motion and of the previous expression.
    x, y = _GRID.transpose(2, 0, 1)
    radius = ((x - 31.75) / 22.5) ** 2 + ((y - 31.75) / 28) ** 2
    # A quick blink must not carry the previous lid's shadow with it.
    eyes = ((abs(x - 31.75) - 9.) / 8) ** 2 + ((y - 25.5) / 6.) ** 2
    return ease((radius - .10) / .24) * ease((eyes - .62) / .75)


@lru_cache(maxsize=1)
def _upper_motion():
    x, y = _GRID.transpose(2, 0, 1)
    rim = ease((abs(x - 31.75) + np.maximum(0, 20 - y) - 11) / 9)
    return ease((32 - y) / 9) * ease((y - 1) / 8) * rim


def _weights(points, previous):
    side, strength = _pose(points)
    front = _front_weight(points)
    if not strength and not front:
        return None
    if previous is None or previous.contour_shade is None:
        return 0., 0.
    last_side, last_strength = _pose(previous.rendered)
    front = min(front, _front_weight(previous.rendered))
    same_side = strength * last_strength if side == last_side else 0.
    return same_side, front


def prepare(gray, points, previous):
    """Compute the camera motion before the current blend mask is known."""
    weights = _weights(points, previous)
    if not weights or not any(weights):
        return None
    try:
        return _track(_reduce(gray), _reduce(previous.gray), previous.contour_shade)
    except cv2.error:
        return None


_PENDING = object()


def steady(face, gray, mask, points, previous, *, prepared=_PENDING):
    """Damp only the extra luma visible through the moving blend boundary."""
    weights = _weights(points, previous)
    if weights is None:
        return face, None
    live = _reduce(gray)
    alpha = _reduce(mask) / 255
    shade = (_reduce(cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)) - live) * alpha
    same_side, front = weights
    if not same_side and not front:
        return face, shade
    try:
        if prepared is _PENDING:
            change = _follow(live, _reduce(previous.gray), previous.contour_shade, shade)
        else:
            change = _adjust(prepared, shade)
    except cv2.error:
        return face, shade
    if change is None or not np.isfinite(change).all():
        return face, shade
    # Limit feedback in transparent regions. The stored difference cannot
    # drift more than five levels from the current frame, even on a long pan.
    amount = .58 * same_side
    if front:
        # Share the flow check when a frontal pose turns towards profile.
        # Never add both corrections to the same pixel.
        amount = np.maximum(amount, .78 * front * _front_band())
    # Keep a moving blend boundary from introducing a second brightness
    # change. Use only the already verified same-side camera flow.
    band = max(front, same_side) * _upper_motion()
    amount = np.maximum(amount, .96 * band)
    bias = amount * change / np.maximum(.55 - .32 * band, alpha)
    bias = np.clip(bias, -5, 5)
    if np.max(abs(bias)) < .4:
        return face, shade
    shift = cv2.resize(bias, face.shape[1::-1], interpolation=cv2.INTER_LINEAR)
    adjusted = cv2.add(face, cv2.merge((shift,) * 3), dtype=cv2.CV_8U)
    return adjusted, shade + bias * alpha
