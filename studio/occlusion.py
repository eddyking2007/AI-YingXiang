"""Protect large, nearly uniform foreground objects in aligned face coordinates.

An estimated silhouette plus a single solid colour can reconstruct a card.
No live face pixel is pasted into a generated eye or mouth. An ambiguous
large obstruction stops output instead of drawing features over the object.
"""

import cv2
import numpy as np


class ObscuredFace(ValueError):
    """An obstruction or a patch of clipped light crosses facial features."""


def _panel(crop, spread):
    # Compression can split a large, otherwise flat occluder into unrelated
    # components. Recheck the dominant colour near each covered feature.
    flat = cv2.inRange(spread, (0, 0, 0), (6, 6, 6))
    if cv2.countNonZero(flat[42:103, 34:95]) < 490:
        return False
    # At extreme exposure, clipped or quantized skin can look like a
    # monochrome panel. Require a reliable dynamic range for this pass.
    if not 45 < sum(cv2.mean(crop)[:3]) / 3 < 210:
        return False
    sampled = []
    for y, x in ((51, 62), (93, 64), (71, 62)):
        piece = np.s_[y - 4:y + 5, x - 4:x + 5]
        if cv2.countNonZero(flat[piece]) < 44:
            continue
        tone = np.rint(cv2.mean(crop[piece], mask=flat[piece])[:3])
        if any(np.max(np.abs(prev - tone)) <= 5 for prev in sampled):
            continue
        sampled.append(tone)
        close = cv2.inRange(crop, tuple(tone - 8), tuple(tone + 8))
        close = cv2.morphologyEx(close, cv2.MORPH_OPEN, None, iterations=2)
        _, labels, stats, _ = cv2.connectedComponentsWithStats(close)
        label = int(labels[y, x])
        if not label or not 520 <= stats[label, 4] <= 13500:
            continue
        obj = cv2.compare(labels, label, cv2.CMP_EQ)
        eyes = cv2.countNonZero(obj[42:61, 34:95])
        nose = cv2.countNonZero(obj[62:80, 51:78])
        lips = cv2.countNonZero(obj[84:102, 42:86])
        if not (eyes > 820 or (lips > 690 and np.ptp(tone) < 30)
                or (nose > 135 and (lips > 435 or (eyes > 140 and lips > 130)))):
            continue
        _, (a, b), _ = cv2.minAreaRect(cv2.findNonZero(obj))
        if stats[label, 4] < 0.75 * (a + 1) * (b + 1):
            continue
        ring = cv2.dilate(obj, None, iterations=6) - cv2.dilate(obj, None, iterations=2)
        near = cv2.inRange(crop, tuple(tone - 25), tuple(tone + 25))
        if cv2.countNonZero(ring & near) < 0.65 * cv2.countNonZero(ring):
            return True
    return False


def _blocked(crop, spread):
    """Look for crisp objects crossing entire features, including tall narrow strips.

    A loose flatness threshold can join a large panel to hair/background and
    hide its shape. Use stricter local texture for this pass. Never render it.
    """
    strict = cv2.inRange(spread, (0, 0, 0), (3, 3, 3))

    def critical(mask):
        eyes = cv2.countNonZero(mask[42:61, 34:95])
        if eyes >= 780:
            return True
        nose = cv2.countNonZero(mask[62:80, 51:78])
        lips = cv2.countNonZero(mask[84:102, 42:86])
        return nose >= 145 and (lips >= 420 or (eyes >= 140 and lips >= 130))

    if not critical(strict):
        return False
    _, labels, stats, _ = cv2.connectedComponentsWithStats(strict)
    for label in np.flatnonzero(stats[1:, 4] >= 550) + 1:
        area = stats[label, 4]
        if area > 13500:
            continue
        obj = cv2.compare(labels, int(label), cv2.CMP_EQ)
        if not critical(obj):
            continue
        _, (a, b), _ = cv2.minAreaRect(cv2.findNonZero(obj))
        if area < 0.78 * (a + 1) * (b + 1):
            continue
        tone = np.rint(cv2.mean(crop, mask=obj)[:3])
        near = cv2.inRange(crop, tuple(tone - 8), tuple(tone + 8))
        if cv2.countNonZero(obj & near) < 0.94 * area:
            continue
        ring = cv2.dilate(obj, None, iterations=5) - cv2.dilate(obj, None, iterations=2)
        same = cv2.inRange(crop, tuple(tone - 30), tuple(tone + 30))
        if cv2.countNonZero(ring & same) < 0.70 * cv2.countNonZero(ring):
            return True
    return False


def foreground(crop, alpha):
    """Classify only uniform shapes extending from outside the facial mask."""
    spread = cv2.dilate(crop, None) - cv2.erode(crop, None)
    if _blocked(crop, spread) or _panel(crop, spread):
        raise ObscuredFace("面部遮挡过多，请移开遮挡物")
    flat = cv2.inRange(spread, (0, 0, 0), (10, 10, 10))
    core = np.s_[42:103, 34:95]
    if cv2.countNonZero(flat[core]) < 65:
        return None
    _, labels, stats, _ = cv2.connectedComponentsWithStats(flat)
    candidate = None
    for label in np.flatnonzero(stats[1:, 4] >= 140) + 1:
        _, _, width, height, area = stats[label]
        if width < 14 or height < 7 or area > 4800:
            continue
        obj = cv2.compare(labels, int(label), cv2.CMP_EQ)
        if (cv2.countNonZero(obj[core]) < 65
                or cv2.countNonZero(obj & cv2.inRange(alpha, 0, 32)) < 20
                or cv2.countNonZero(obj & cv2.inRange(alpha, 245, 255)) < 60):
            continue
        eyes = cv2.countNonZero(obj[42:61, 34:95])
        lips = cv2.countNonZero(obj[84:102, 42:86])
        nose = cv2.countNonZero(obj[62:80, 51:78])
        if max(eyes, lips) < 70:
            continue
        tone = np.rint(cv2.mean(crop, mask=obj)[:3])

        def similar(tolerance):
            return cv2.inRange(crop, tuple(tone - tolerance), tuple(tone + tolerance))

        if cv2.countNonZero(obj & similar(8)) < 0.92 * area:
            continue
        # Demand a distinct perimeter. Ordinary flat skin or clipped highlights
        # often merge with surrounding pixels, especially in dim rooms.
        ring = cv2.dilate(obj, None, iterations=5) - cv2.dilate(obj, None, iterations=2)
        if cv2.countNonZero(ring & similar(38)) > 0.72 * cv2.countNonZero(ring):
            continue
        _, (a, b), _ = cv2.minAreaRect(cv2.findNonZero(obj))
        fill = area / ((a + 1) * (b + 1))
        blue, green, red = tone
        cool = max(blue, green) - red > 55 and np.ptp(tone) > 65
        neutral = abs(red - blue) < 35 and abs(green - blue) < 26
        if (cool and nose > 115 and lips > 200) or (
            neutral and fill >= 0.78 and (lips > 465 or (eyes > 100 and lips > 70))
        ):
            raise ObscuredFace("面部遮挡过多，请移开遮挡物")
        if cool and fill >= 0.62:
            if candidate is not None:
                raise ValueError("面部有多个遮挡物，请移开遮挡物")
            candidate = similar(22) & cv2.dilate(obj, None, iterations=4), tone
    return candidate


def draw_foreground(face, candidate):
    matte, colour = candidate
    size = (face.shape[1], face.shape[0])
    mask = cv2.resize(matte, size, interpolation=cv2.INTER_LINEAR)
    delta = cv2.subtract(tuple(colour), face, dtype=cv2.CV_32F)
    change = cv2.multiply(delta, cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR), scale=1 / 255, dtype=cv2.CV_32F)
    return cv2.add(face, change, dtype=cv2.CV_8U)
