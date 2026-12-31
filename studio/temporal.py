# SPDX-License-Identifier: AGPL-3.0-only
"""Limit fluctuations of the brightness adjustment on a moving face."""

from __future__ import annotations

import cv2
import numpy as np


# Track a sparse grid on the unedited 128px crop. Each brightness sample
# represents a 2x2 area. Keep no generated image or colour channels.
_AREA = np.s_[20:108, 20:108]
_N = 44
_AXIS = np.arange(_N, dtype=np.float32)
_XY = np.stack(np.meshgrid(_AXIS, _AXIS), axis=2)
_POINTS = (2 * _XY[::2, ::2] + 21.5).reshape(-1, 1, 2)
_LK = dict(winSize=(13, 13), maxLevel=1, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, .01))


def _track(current, prior):
    # Backward warping follows a pan without delaying the features. Check
    # the return trip, including disocclusions on the far side of a turn.
    prev, ok, error = cv2.calcOpticalFlowPyrLK(current, prior, _POINTS, None, **_LK)
    # LK leaves error values undefined for failed tracks. Do not perform
    # arithmetic on them or pass invalid locations to the return trip.
    good = (ok > 0) & np.isfinite(prev).all(axis=2) & np.isfinite(error)
    prev = np.where(good[..., None], prev, _POINTS)
    error = np.where(good, error, 14)
    back, valid, _ = cv2.calcOpticalFlowPyrLK(prior, current, prev, None, **_LK)
    distance = np.linalg.norm(np.where(valid[..., None] > 0, back, _POINTS) - _POINTS, axis=2)
    valid = good & (valid > 0) & (distance < 1) & (error < 14)
    if np.count_nonzero(valid) < 120:
        return None
    confidence = np.where(valid, np.clip((1 - distance) / .8, 0, 1)
                          * np.clip((14 - error) / 10, 0, 1), 0)
    delta = np.where(valid[..., None], prev - _POINTS, 0).reshape(22, 22, 2)
    offset = cv2.resize(delta, (_N, _N))
    confidence = cv2.resize(confidence.reshape(22, 22), (_N, _N))
    confidence *= np.clip((12 - np.max(abs(offset), axis=2)) / 5, 0, 1)
    where = _XY + offset * .5
    confidence *= np.clip(np.minimum(where, _N - 1 - where).min(2) / 2, 0, 1)
    return where, confidence


def _mean(gray):
    return cv2.resize(gray[_AREA].astype(np.float32), (_N, _N), interpolation=cv2.INTER_AREA)


def _blur(field):
    return cv2.GaussianBlur(field, (0, 0), 1.5)


def prepare(gray, previous):
    """Track this crop independently of synthesis. A rejected match is final."""
    if previous is None or previous.tone is None:
        return None
    prior = previous.gray
    # The rigid tracker has already compensated camera exposure for
    # geometry. Do not apply the old tone adjustment on a light change.
    center = np.s_[36:100, 32:96]
    if previous.rigid > .75 and abs(cv2.mean(gray[center])[0] - cv2.mean(prior[center])[0]) >= .5:
        return None
    motion = cv2.mean(cv2.absdiff(gray[_AREA], prior[_AREA]))[0]
    if motion > 22:
        return None
    try:
        warp = _track(gray, prior)
    except cv2.error:
        return None
    if warp is None:
        return None
    where, confidence = warp
    light = _mean(gray)
    prior_light = _mean(prior)
    before = cv2.remap(prior_light, where, None, cv2.INTER_CUBIC)
    residual = abs(before - light)
    confidence *= np.clip((16 - residual) / 11, 0, 1)
    past = prior_light + previous.tone
    matched = cv2.remap(past, where, None, cv2.INTER_CUBIC)
    return motion, confidence, residual, past, matched, before - light, prior_light - light


_PENDING = object()


def stabilize(face, gray, previous, *, turn=0., prepared=_PENDING):
    """Adjust the current image only. A lost match starts a new history."""
    scale = face.shape[0] // 128
    generated = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
    if scale != 1:
        generated = cv2.resize(generated, (128, 128), interpolation=cv2.INTER_AREA)
    current = _mean(generated)
    # Remember a difference, not a second picture. Retain the full 44 px
    # bandwidth until after motion compensation. Smoothing before the warp
    # would give moving shadows and facial features the same history.
    field = current - _mean(gray)
    if prepared is _PENDING:
        prepared = prepare(gray, previous)
    if prepared is None:
        return face, field
    motion, confidence, residual, past, matched, offset, shift = prepared
    drop = matched - current
    change = drop - offset
    confidence = confidence * np.clip((32 - abs(change)) / 16, 0, 1)

    # Broad illumination follows the input. Only damp the change added
    # by synthesis. Smooth the gain as well to avoid visible grid edges.
    coarse = _blur(change)
    diffuse = _blur(.78 * confidence * np.clip(coarse, -10, 10))

    # Fine detail is measured on the generated face itself. For nearly
    # stationary regions, favour the aligned position over small, noisy
    # flow vectors. A pan or a real blink removes that preference.
    still = np.clip(1 - cv2.blur(abs(shift), (3, 3)) / 14, 0, 1)
    delta = drop + .6 * still * (past - matched)
    detail = delta - _blur(delta)
    support = confidence * np.clip((18 - abs(detail)) / 10, 0, 1)
    active = np.clip((_blur(abs(change)) - .4) / 1.25, 0, 1)
    correction = diffuse + .4 * active * support * detail
    # The spatial kernel can cross an opening lip or closing eyelid.
    # Reject unreliable cells again before updating the history.
    safe = np.clip((24 - residual) / 8, 0, 1) * np.minimum(1, 4 * confidence)
    field += np.clip(safe * correction, -7, 7)

    # On a turn the double blur above can leave a moving shadow behind
    # the cheekbone. Use a shorter filter on well tracked surfaces, and
    # release it on a blink, a moving lip or a poor match. Keep it out of
    # the history so turning back to the camera restores frontal tone.
    sharpening = .1
    if turn > 0:
        stable = np.clip((confidence-.45)/.45, 0, 1) * np.clip((9-residual)/6, 0, 1)
        stable *= turn * np.clip((18-abs(change))/9, 0, 1) * np.clip((abs(change)-1.5)/4, 0, 1)
        local = _blur(.91 * confidence * np.clip(.3*coarse + .7*change, -10, 10))
        correction += stable * (local - diffuse + .30 * active * support * detail)
        sharpening = .1 - .05*stable
    move = min(1., max(0., (motion - .48) / .85))
    contrast = current - cv2.GaussianBlur(current, (0, 0), 3.45)
    correction += move * np.minimum(1, 3 * support) * active * np.clip(sharpening * contrast, -1, 3)
    correction *= safe
    if np.max(abs(correction)) <= .5:
        return face, field
    # Equal offsets leave colour and fine current-frame detail intact.
    side = 88 * scale
    bias = cv2.resize(correction, (side, side), interpolation=cv2.INTER_CUBIC)
    bias = np.rint(np.clip(bias, -7, 7)).astype(np.int16)
    result = face.copy()
    tile = result[20 * scale:108 * scale, 20 * scale:108 * scale]
    cv2.add(tile, cv2.merge((bias, bias, bias)), dst=tile, dtype=cv2.CV_8U)
    return result, field
