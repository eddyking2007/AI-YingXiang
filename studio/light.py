# SPDX-License-Identifier: AGPL-3.0-only
"""Protect colour estimation when a turned cheek moves out of sight."""

import numpy as np

from .profile_render import _smoothstep as ease


def _exterior(strip):
    """A continuous path from outside, distinct from the centre of this row."""
    row = strip.astype(np.float32)
    outside = row[:, :10].mean(axis=1, keepdims=True)
    distance = np.abs(row - outside).max(axis=2)
    extent = np.maximum.accumulate(distance, axis=1)
    contrast = np.abs(row[:, -6:].mean(axis=1, keepdims=True) - outside).max(axis=2)
    # The valid-sample check drops a pixel as soon as any channel leaves
    # [6, 249]. Even a moderately different wall can reach this boundary.
    clipped = ease((np.abs(row - 127.5).max(axis=2) - 101.5) / 20)
    boundary = np.maximum(ease((contrast - 14) / 21), clipped * ease(contrast / 14))
    return ease((22 - extent) / 15) * boundary


def profile_weights(face, crop, delta, weights, profile):
    """Exclude a background mismatch from the far cheek's light samples."""
    if profile is None:
        return weights
    span = profile[1, 0] - profile[0, 0]
    tip = profile[2, 0]
    yaw = tip - profile[:2, 0].mean()
    if not (0 < span < 26 and abs(yaw) > 8):
        return weights
    pose = ease(span / 6) * ease((26 - span) / 10) * ease((abs(yaw) - 8) / 6)
    pose *= ease((min(profile[:2, 1]) - 43) / 6)
    if not pose:
        return weights

    # Work from the exterior towards the nose in both orientations.
    # A wall in either image makes the pair unsuitable for skin sampling.
    step = -1 if yaw > 0 else 1
    if step < 0:
        tip = 127 - tip
    box = np.s_[58:85, 12:62]
    outside = np.maximum(_exterior(crop[:, ::step][box]), _exterior(face[:, ::step][box]))
    distance = tip - np.arange(12, 62, dtype=np.float32)
    outside *= ease(distance / 3)
    outside *= ease((np.abs(delta[:, ::step][box]).max(axis=2) - 6) / 14)
    if not outside.any():
        return weights
    result = weights.copy()
    result[:, ::step][box] *= 1 - np.float32(pose) * outside
    return result
