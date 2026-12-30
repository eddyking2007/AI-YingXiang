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


def stabilize(face, gray, previous):
    """Adjust the current image only. A lost match starts a new history."""
    scale = face.shape[0] // 128
    generated = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
    if scale != 1:
        generated = cv2.resize(generated, (128, 128), interpolation=cv2.INTER_AREA)
    light = _mean(gray)
    # Follow broad tone changes, not the original subject's fine features.
    # Filtering just the final bias would leave a high-frequency history
    # that can reappear on a turn as a second set of brows or lip edges.
    field = cv2.GaussianBlur(_mean(generated) - light, (0, 0), 1.6)
    if previous is None or previous.tone is None:
        return face, field
    prior = previous.gray
    # The rigid tracker has already compensated camera exposure for
    # geometry. Do not apply the old tone adjustment on a light change.
    center = np.s_[36:100, 32:96]
    if previous.rigid > .75 and abs(cv2.mean(gray[center])[0] - cv2.mean(prior[center])[0]) >= .5:
        return face, field
    if cv2.mean(cv2.absdiff(gray[_AREA], prior[_AREA]))[0] > 22:
        return face, field
    try:
        warp = _track(gray, prior)
    except cv2.error:
        return face, field
    if warp is None:
        return face, field
    where, confidence = warp
    # A good track near a blinking eye is not enough. Fade out any
    # correction wherever the original itself changes after alignment.
    before = cv2.remap(_mean(prior), where, None, cv2.INTER_CUBIC)
    residual = abs(before - light)
    confidence *= np.clip((16 - residual) / 11, 0, 1)
    predicted = cv2.remap(previous.tone, where, None, cv2.INTER_CUBIC)
    change = predicted - field
    confidence *= np.clip((32 - abs(change)) / 16, 0, 1)
    correction = .72 * confidence * np.clip(change, -10, 10)
    # A moving boundary needs a wider transition to avoid projecting
    # flickering track confidence onto the current face.
    still = np.clip(1 - cv2.blur(residual, (5, 5)) / 1.5, 0, 1)
    smooth = cv2.GaussianBlur(correction, (0, 0), 1.55)
    correction = smooth + still * (correction - smooth)
    # Reject large local input changes again after spatial filtering.
    # A static cheek next to an opening mouth must not light up the gap.
    correction *= np.clip((24 - residual) / 8, 0, 1)
    field += correction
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
