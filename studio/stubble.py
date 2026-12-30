# SPDX-License-Identifier: AGPL-3.0-only
"""Recover light stubble when a dense live beard overwhelms the generator."""

from typing import NamedTuple

import cv2
import numpy as np

from .expression import _OUTER_LIPS, _beard_samples, ease


class Shading(NamedTuple):
    edges: np.ndarray
    contrast: np.ndarray
    confidence: float
    detail: np.ndarray


def _skin(sides, x):
    a, b = sides
    return a + (b - a) * np.clip((x - 42) / 45, 0, 1)[:, :, None]


def _curves(edges, x):
    return [np.interp(x, *line.T).astype(np.float32) for line in edges]


def reference(crop, points, photo, matrix):
    """Extract signed skin differences once, after the photo geometry check."""
    samples = _beard_samples(crop, points)
    if samples is None:
        return None
    ratios, sides = samples
    # Look for shading above both corners and across the upper lip.
    # A single dark smile crease or a clean cheek is insufficient.
    confidence = ease((.86 - ratios[1].max()) / .11) * ease((.89 - ratios[:2].max()) / .07)
    edges = points[np.asarray(_OUTER_LIPS)]
    if confidence < .02 or np.diff(edges[:, :, 0], axis=1).min() <= .10:
        return None
    x = np.arange(26, 102, dtype=np.float32)[None, :]
    y = np.arange(70, 118, dtype=np.float32)[:, None]
    top, bottom = _curves(edges, x)
    outside = np.maximum(np.maximum(top - y, y - bottom),
                         np.maximum(edges[0, 0, 0] - x, x - edges[0, -1, 0]))
    tone = crop[70:118, 26:102] - _skin(sides, x)
    tone *= ease((outside - .2) / 1.15)[:, :, None]
    low = cv2.GaussianBlur(tone, (5, 5), .70)
    contrast = np.clip(low, -56, 12) + .65 * np.clip(tone - low, -25, 25)

    # Recover the fine band omitted by the 128px crop. Keep the same pixel
    # centres and discard the photo's mouth opening, lip edge and nose.
    forward = matrix * 3
    forward[:, 2] += [1 - 26 * 3, 1 - 70 * 3]
    patch = cv2.warpAffine(photo, forward, (228, 144))
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY).astype(np.float32)
    high = gray - cv2.GaussianBlur(gray, (9, 9), 1.42)
    keep = ease((outside - .95) / 1.4) * ease((y - points[2, 1] - 1) / 3)
    detail = np.clip(high, -21, 21) * cv2.resize(keep, (228, 144))
    return Shading(edges, contrast, float(confidence), detail)


def _placement(points, previous):
    edges = points[np.asarray(_OUTER_LIPS)]
    left, right = edges[0, [0, -1], 0]
    if (not 38 < left < right < 90 or not 18 < right - left < 44
            or np.diff(edges[:, :, 0], axis=1).min() <= .1):
        return None
    # Dampen only subpixel changes on a continuous track. A large
    # expression change immediately takes its geometry from this frame.
    if previous is not None:
        jump = np.max(np.abs(edges - previous))
        edges += (previous - edges) * np.float32(.83 * ease((1.4 - jump) / 1.1))
    return edges


def restore(face, points, live, guide, weight, previous=None):
    """Called only on validated, unoccluded faces with a strong beard mismatch."""
    gap = max(abs(p[14, 1] - p[13, 1]) for p in (live, points))
    strength = weight * guide.confidence * ease((2.4 - gap) / 1.6)
    if strength < .02:
        return None
    edges = _placement(points, previous)
    if edges is None:
        return None
    left, right = edges[0, [0, -1], 0]
    x = np.arange(30, 98, dtype=np.float32)[None, :]
    y = np.arange(74, 114, dtype=np.float32)[:, None]
    u = (x - left) / (right - left)
    start, end = guide.edges[0, [0, -1], 0]
    sx = start + u * (end - start)
    top, bottom = _curves(edges, x)
    high, low = _curves(guide.edges, sx)
    # Interpolate the two vertical displacements through the seam. A hard
    # switch here makes the texture jump as a corner crosses a pixel row.
    transition = ease((y - top + 1) / np.maximum(bottom - top + 2, 2))
    sy = y + (high - top) + transition * ((low - bottom) - (high - top))
    dx, dy = np.broadcast_to(sx - 26, sy.shape), sy - 70
    delta = cv2.remap(guide.contrast, dx, dy, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)

    scale = len(face) // 128
    patch = face[74*scale:114*scale, 30*scale:98*scale]
    small = cv2.resize(patch, (68, 40), interpolation=cv2.INTER_AREA) if scale > 1 else patch
    sides = np.float32([cv2.mean(face[65*scale:75*scale, i*scale:(i+12)*scale])[:3] for i in (36, 81)])
    skin = _skin(sides, x)
    light = cv2.cvtColor(skin, cv2.COLOR_BGR2GRAY)
    target = skin + delta * np.clip(light / 147, .40, 1.0)[:, :, None]
    outer = np.maximum(top - y, y - bottom)
    side = np.abs(u - .5)
    mask = ease((y - points[2, 1] - 1 + np.clip(side - .16, 0, .29) * 8) / 4)
    mask *= ease((15 - outer) / 7) * ease((1.06 - side) / .39)
    mask *= ease((np.maximum(outer, (side - .5) * 24) + 1.7) / 3)
    mask *= ease((np.abs(y - .5 * (top + bottom)) - .25) / 1.6 + (side - .46) * 4)
    mask *= ease(np.minimum(x - 30, 97 - x) / 5) * ease(np.minimum(y - 74, 113 - y) / 5)
    lift = np.clip(target - small, -13, 45) * mask[:, :, None] * np.float32(strength * .71)

    # Separately limit the blue-grey cast on a closed lip. Do not warm
    # highlights, dark creases, or lips already redder than their cheek.
    edge = ease((.63 - side) / .15) * ease((2.4 - outer) / 3.5)
    red = (skin[:, :, 2] - skin[:, :, 1]) - (small[:, :, 2].astype(np.float32) - small[:, :, 1])
    shade = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY) / np.maximum(1, light)
    fade = ease((shade - .28) / .20) * ease((.98 - shade) / .21)
    lift[:, :, 2] += np.clip(red, 0, 30) * np.float32(strength * .68) * fade * edge
    if scale > 1:
        size = (68 * scale, 40 * scale)
        lift = cv2.resize(lift, size, interpolation=cv2.INTER_LINEAR)
        coords = cv2.merge((3 * dx + 1, 3 * dy + 1))
        micro = cv2.remap(guide.detail, cv2.resize(coords, size), None, cv2.INTER_LINEAR)
        detail = micro * cv2.resize(mask, size) * np.float32(strength * .49)
        lift += cv2.cvtColor(detail, cv2.COLOR_GRAY2BGR)
    cv2.add(patch, lift, dst=patch, dtype=cv2.CV_8U)
    return edges
