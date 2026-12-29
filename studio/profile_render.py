"""Current-frame rendering helpers for foreshortened faces."""

import cv2
import numpy as np


def _smoothstep(x):
    t = np.clip(x, 0, 1)
    return t * t * (3 - 2 * t)


def _profile_lip(face, crop, anchors):
    """Reduce bright gaps at the silhouette of a visibly closed profile lip.

    The camera sets confidence only. The corrective colour comes from the
    current generated lip, never the person's face or a preceding frame.
    """
    eye_span = anchors[1, 0] - anchors[0, 0]
    shift = anchors[2, 0] - anchors[:2, 0].mean()
    if eye_span >= 20 or abs(shift) <= 10:
        return face
    pose = _smoothstep((20 - eye_span) / 7) * _smoothstep((abs(shift) - 10) / 4)
    inward = -1 if shift > 0 else 1
    x, y = anchors[4 if shift > 0 else 3]
    if not (38 < x < 91 and 81 < y < 103):
        return face
    x0, y0 = round(x - 14), round(y - 10)
    v, u = np.indices((20, 28), dtype=np.float32)
    u = (u + x0 - x) * inward
    v = v + y0 - y

    def colour(patch):
        light = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY).astype(np.float32)
        redness = patch[:, :, 2].astype(np.float32) - patch[:, :, 1]
        return light, redness

    # Use only a continuous band of lip colour, without a dark cavity
    # or a desaturated tooth. Ambiguous, open or shadowed mouths pass unchanged.
    light, red = colour(crop[y0:y0 + 20, x0:x0 + 28])
    core = (abs(u) < 3.8) & (abs(v) < 2.7)
    above = (abs(u) < 3.8) & (abs(v + 7) < 1.8)
    relative = light[core] / max(light[above].mean(), 1)
    confidence = _smoothstep((red[core].mean() - red[above].mean() - 1) / 5)
    confidence *= _smoothstep((red[core].min() - 8) / 10)
    confidence *= _smoothstep((relative.min() - 0.30) / 0.24) * _smoothstep((relative.mean() - 0.45) / 0.18)
    if confidence < 0.02:
        return face

    scale = face.shape[0] // 128
    box = np.s_[y0 * scale:(y0 + 20) * scale, x0 * scale:(x0 + 28) * scale]
    patch = face[box]
    support = _smoothstep((u + 9.5) / 3) * _smoothstep((2.5 - u) / 4)
    support *= _smoothstep((5 - abs(v)) / 2.5) * _smoothstep((red - 12) / 18)
    field = cv2.resize(support, (28 * scale, 20 * scale))
    # Read each row's neighbouring generated colour just inside the lip.
    a, b = sorted(round((x - x0 + inward * i) * scale) for i in (1.2, 4.5))
    ref = patch[:, a:b].mean(axis=1, keepdims=True, dtype=np.float32)
    kernel = 2 * scale + 1
    ref = cv2.GaussianBlur(ref, (1, kernel), scale * 0.55)
    gray, tint = colour(patch)
    desired, warmth = colour(ref)
    gain = field * np.float32(pose * confidence) * _smoothstep((gray - desired + 5) / 26)
    gain *= _smoothstep((warmth - tint + 6) / 15)
    gain = cv2.GaussianBlur(gain, (kernel, kernel), scale * 0.44)
    if gain.max() < 0.01:
        return face
    result = face.copy()
    result[box] = cv2.add(patch, gain[:, :, None] * np.clip(ref - patch, -66, 30) * 0.94, dtype=cv2.CV_8U)
    return result


def _profile_edge(face, crop, anchors):
    """Stop the hidden brow extending onto an even background in full profile."""
    span = anchors[1, 0] - anchors[0, 0]
    yaw = anchors[2, 0] - anchors[:2, 0].mean()
    if span >= 18 or abs(yaw) <= 10:
        return face
    pose = _smoothstep((18 - span) / 6) * _smoothstep((abs(yaw) - 10) / 4)
    # Read from the exterior towards the hidden eye. Stop as soon as
    # the camera no longer sees a contiguous area of uniform background.
    side = -1 if yaw > 0 else 1
    x, y = anchors[int(yaw > 0)]
    x = x if side > 0 else 127 - x
    left, top = round(x) - 20, round(y) - 21
    if not (0 <= left <= 100 and 0 <= top <= 92):
        return face
    original = crop[:, ::side][top:top + 36, left:left + 28].astype(np.float32)
    delta = np.max(np.abs(original - original[:, :10].mean(axis=1, keepdims=True)), axis=2)
    extent = np.maximum.accumulate(delta, axis=1)
    v, u = np.indices(delta.shape, dtype=np.float32)
    limit = _smoothstep((20 - extent) / 13) * _smoothstep((v - 2) / 6) * _smoothstep((34 - v) / 6)
    limit *= _smoothstep((u - 8) / 5) * _smoothstep((25 - u) / 4)
    mask = cv2.GaussianBlur(limit, (3, 3), 0.6)
    if mask.max() < 0.02:
        return face
    scale = len(face) // 128
    result = face.copy()
    patch = result[:, ::side][top * scale:(top + 36) * scale, left * scale:(left + 28) * scale]
    # Extend the generated exterior colour, never reveal input eye pixels.
    shade = patch[:, :10 * scale].mean(axis=1, keepdims=True, dtype=np.float32)
    weight = cv2.resize(mask, (28 * scale, 36 * scale)) * np.float32(pose)
    patch[:] = cv2.add(patch, weight[:, :, None] * (shade - patch), dtype=cv2.CV_8U)
    return result
