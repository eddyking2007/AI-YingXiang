# SPDX-License-Identifier: AGPL-3.0-only
"""Limit a second, generated hairline above a near-frontal face."""

import cv2
import numpy as np

from .profile_render import _smoothstep as ease


def protect(toned, crop, mask, anchors):
    """Retreat the top of the matte when only the model adds a dark band."""
    if anchors is None:
        return mask
    span = anchors[1, 0] - anchors[0, 0]
    ceiling = min(31., float(anchors[:2, 1].min()) - 20)
    # Overlap the profile correction as it takes over at 27..18.
    # A gap in the two ramps makes the hairline pulse mid-turn.
    if not (span > 18 and ceiling > 25):
        return mask
    box = np.s_[10:33, 30:98]
    camera = cv2.cvtColor(crop[box], cv2.COLOR_BGR2GRAY)
    model = cv2.cvtColor(toned[box], cv2.COLOR_BGR2GRAY)
    dark = cv2.subtract(camera, model, dtype=cv2.CV_32F)
    if dark[:14].max() <= 13:
        return mask

    # Measure contrast relative to the same column of skin nine rows
    # lower. The camera must lack this edge, and the model must return
    # to matching skin. A thin stroke or a uniform tint is insufficient.
    delta = cv2.blur(dark, (5, 3))
    base = cv2.blur(model.astype(np.float32), (5, 3))
    top, below = delta[6:13], delta[15:22]
    rise = base[15:22] - base[6:13]
    evidence = np.minimum(top - 12, np.minimum(top - below - 13, rise - 12))
    evidence = np.clip(evidence / 20, 0, 1)
    evidence *= ease((26 - abs(below)) / 12)
    evidence *= ease((20 - abs(rise + below - top)) / 12)
    evidence *= ease((delta[3:10] - 5) / 11)
    support = cv2.blur(evidence, (19, 3), borderType=cv2.BORDER_CONSTANT).max(axis=0, keepdims=True)
    if support.max() <= .24:
        return mask

    # A wide, soft rollback keeps gaps between strands from flickering.
    band = cv2.dilate(ease((support - .24) / .65), np.ones((1, 41), np.uint8))
    band = cv2.GaussianBlur(band, (19, 1), 3.)
    x = np.arange(68, dtype=np.float32) - 33.5
    y = np.arange(10, 31, dtype=np.float32)[:, None]
    fade = band * ease((34 - abs(x)) / 8) * ease((ceiling - y) / 5)

    # Stop each column before a raised eyebrow in either image.
    def fall(img):
        return cv2.subtract(img[9:17], img[13:21], dtype=cv2.CV_32F)

    # Require horizontal support for a generated brow. A single dark
    # strand can otherwise switch a column back on for one frame.
    step = cv2.dilate(np.maximum(fall(camera), cv2.blur(fall(model), (9, 1))), None)
    fade[13:] *= 1 - ease((np.maximum.accumulate(step, axis=0) - 8) / 14)
    gate = ease((span - 18) / 3) * ease((ceiling - 25) / 4)
    out = mask.copy()
    out[10:31, 30:98] = np.rint(mask[10:31, 30:98] * (1 - .98 * gate * fade))
    return out
