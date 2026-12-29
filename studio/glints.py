# SPDX-License-Identifier: AGPL-3.0-only
"""Attenuate narrow bright seams in generated skin, before expression warping."""

import cv2
import numpy as np


def _seams(ridge, scale):
    # A thin seam spans several rows, often diagonally. Require a bright
    # core but grow along its fainter ends. Skip spots and broad highlights.
    floor, full = (18, 31) if scale == 1 else (23, 43)
    if ridge.max() <= floor:
        return None
    count, labels, boxes, _ = cv2.connectedComponentsWithStats(cv2.compare(ridge, 7, cv2.CMP_GT))
    gain = np.zeros(count, np.float32)
    for i, (x, y, w, h, area) in enumerate(boxes[1:], 1):
        if not 3 * scale <= h <= 12 * scale or w > 10 * scale or area > h * 3.2 * scale:
            continue
        box = np.s_[y:y + h, x:x + w]
        segment = cv2.compare(labels[box], i, cv2.CMP_EQ)
        peak = cv2.minMaxLoc(ridge[box], mask=segment)[1]
        if peak <= floor:
            continue
        moments = cv2.moments(segment, binaryImage=True)
        a, b, c = moments['mu20'], moments['mu02'], moments['mu11']
        # Orientation-independent elongation from the two principal moments.
        if (a - b)**2 + 4 * c**2 < 0.15 * (a + b)**2:
            continue
        gain[i] = 0.96 * min(1, (peak - floor) / (full - floor))
    return gain[labels] if gain.any() else None


def remove_glints(face, generated, anchors):
    """Return the untouched array unless a line is localised on generated skin."""
    if generated is None or anchors is None or face.shape not in ((128, 128, 3), (512, 512, 3)):
        return face
    if (generated.shape != (478, 2) or np.shape(anchors) != (5, 2)
            or not np.isfinite(generated).all() or not np.isfinite(anchors).all()):
        return face
    tip, base, lip, left, right = generated[[1, 2, 0, 61, 291]]
    if not (54 < tip[0] < 74 and 66 < tip[1] < 79 and 2 < base[1] - tip[1] < 9
            and 4 < lip[1] - base[1] < 14 and 17 < right[0] - left[0] < 46
            and abs(lip[0] - base[0]) < 6 and abs(base[0] - tip[0]) < 5
            and np.max(abs(generated[[1, 61, 291]] - anchors[2:])) < 8):
        return face

    scale = len(face) // 128
    box = np.s_[64 * scale:92 * scale, 30 * scale:98 * scale]
    patch = face[box]
    # Horizontal opening measures a local peak against both shoulders,
    # ignoring a plain edge or a change in exposure.
    kernel = np.ones((1, 4 * scale + 1), np.uint8)
    ridge = cv2.morphologyEx(cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY), cv2.MORPH_TOPHAT, kernel)
    x = (np.arange(patch.shape[1], dtype=np.float32) + 0.5) / scale + 29.5
    y = (np.arange(patch.shape[0], dtype=np.float32)[:, None] + 0.5) / scale + 63.5
    # Between the base of the nose and the top lip, or along the two
    # folds outside the nose. Never enter the oral cavity or the eyes.
    dx = abs(x - tip[0]) - 0.48 * (y - tip[1])
    skin = (abs(x - (base[0] + lip[0]) * 0.5) < 5.5) & (y > base[1] + 0.6) & (y < lip[1] + 0.8)
    skin |= (dx > 14) & (dx < 24) & (y > tip[1] - 5) & (y < min(tip[1] + 11, lip[1] - 1))
    ridge[~skin] = 0
    mask = _seams(ridge, scale)
    if mask is None:
        return face

    # Soften the repair inside the selected skin only. Use the generated
    # neighbours as the colour estimate, not a fixed skin tone.
    u, v, w, h = cv2.boundingRect((mask > 0).astype(np.uint8))
    pad = 5 * scale
    roi = np.s_[max(0, v - pad):v + h + pad, max(0, u - pad):u + w + pad]
    alpha = cv2.dilate(mask[roi], np.ones((scale | 1, scale | 1), np.uint8))
    alpha = cv2.GaussianBlur(alpha, (0, 0), 0.45 * scale)
    alpha[~skin[roi]] = 0
    region = patch[roi]
    base_color = cv2.morphologyEx(region, cv2.MORPH_OPEN, kernel)
    excess = cv2.subtract(region, cv2.GaussianBlur(base_color, (0, 0), 0.7 * scale))
    result = face.copy()
    result[box][roi] = cv2.subtract(region, excess * alpha[:, :, None], dtype=cv2.CV_8U)
    return result
