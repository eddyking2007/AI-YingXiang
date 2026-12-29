"""Per-stream registration. No past video pixels are ever composited."""

from __future__ import annotations

from dataclasses import dataclass, field
import time

import cv2
import numpy as np


def side_view(p: np.ndarray) -> bool:
    """Validate a foreshortened face in centred, aligned 128-space.

    A frontal template penalizes yaw twice: the apparent eye/mouth widths
    shrink and the nose moves sideways. Only accept that specific pattern.
    Reject collapsed, crossed or vertically scrambled landmarks.
    """
    eye, lip = p[1] - p[0], p[4] - p[3]
    eyes, lips = (p[0] + p[1]) / 2, (p[3] + p[4]) / 2
    nx, ny = p[2]
    return bool(
        9 <= eye[0] <= 24 and 6 <= lip[0] <= 21
        and abs(eye[1]) < eye[0] * 0.35 and abs(lip[1]) < lip[0] * 0.45
        and 0.42 < lip[0] / eye[0] < 1.15
        and 34 < lips[1] - eyes[1] < 48 and abs(eyes[0] - lips[0]) < 5
        and 9 < abs(nx) < 18 and abs(ny) < 7 and 12 < ny - eyes[1] < 28
        and eye @ lip > 0.9 * np.linalg.norm(eye) * np.linalg.norm(lip)
        and nx * eyes[0] < 0 and nx * lips[0] < 0
    )


_REGION = np.zeros((128, 128), np.uint8)
cv2.ellipse(_REGION, (64, 66), (32, 38), 0, 0, 360, 255, -1)
_LK = dict(winSize=(15, 15), maxLevel=1,
           criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 12, 0.01))


def _registration(old, new):
    # Both images are aligned independently against the current detections.
    # The remaining displacement is small even during rapid panning.
    pts = cv2.goodFeaturesToTrack(old, 64, 0.012, 5, mask=_REGION, blockSize=5)
    if pts is None or len(pts) < 10:
        return None
    dst, ok, error = cv2.calcOpticalFlowPyrLK(old, new, pts, None, **_LK)
    back, valid, _ = cv2.calcOpticalFlowPyrLK(new, old, dst, None, **_LK)
    consistent = np.max(np.abs(back - pts), axis=2) < 0.4
    use = (consistent & (ok > 0) & (valid > 0) & (error < 13)).ravel()
    if use.sum() < max(9, len(pts) * 0.55):
        return None
    # Robust 2D similarity, without shearing the face to fit a blink or lip.
    a = pts[use, 0]
    b = dst[use, 0]
    weights = np.ones((len(a), 1), np.float32)
    for _ in range(3):
        weights /= weights.sum()
        ac, bc = (a * weights).sum(axis=0), (b * weights).sum(axis=0)
        x, y = a - ac, b - bc
        spread = (x * x * weights).sum()
        if spread < 125:
            return None
        scale = (x * y * weights).sum() / spread
        skew = (x[:, 0] * y[:, 1] - x[:, 1] * y[:, 0]) @ weights[:, 0] / spread
        linear = np.array([[scale, -skew], [skew, scale]])
        deviation = np.linalg.norm(x @ linear.T - y, axis=1)
        weights = 1 / (1 + (deviation[:, None] / 0.5) ** 2)
    scatter = float(np.median(deviation))
    if not scatter < 0.85:
        return None
    flow = np.column_stack((linear, bc - linear @ ac))
    # The nose and eyes can still match perfectly while the mouth snaps
    # open. Measure residual lip motion after compensating for head motion.
    lips = flow.copy()
    lips[:, 2] += linear @ (43, 83)
    moved = cv2.warpAffine(new, lips, (42, 20), flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR)
    lip_error = cv2.mean(cv2.absdiff(old[83:103, 43:85], moved))[0]
    return flow, scatter, lip_error


@dataclass
class Registration:
    """Keep only the preceding successful 128px grey crop and geometry."""
    gray: np.ndarray
    anchors: np.ndarray
    shape: tuple
    stamp: float
    residual: tuple[np.ndarray, float] | None = None
    gain: float | None = None
    lid_gaps: list[float] = field(default_factory=list)

    @classmethod
    def remember(cls, crop, points, matrix, shape):
        anchors = points @ matrix[:, :2].T + matrix[:, 2]
        return cls(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), anchors, shape, time.monotonic())

    def current(self, shape):
        return shape == self.shape and time.monotonic() - self.stamp <= 0.45

    def recent_gaps(self, anchors, shape):
        # A landmark switch or a new pose can change apparent aperture even
        # with both eyes open. Do not apply the other view's blink.
        if not self.lid_gaps or not self.current(shape):
            return []
        if np.max(np.linalg.norm(self.anchors - anchors, axis=1)) >= 3:
            return []
        return self.lid_gaps.copy()

    def refine(self, crop, points, matrix, shape):
        if not self.current(shape):
            return None
        anchors = points @ matrix[:, :2].T + matrix[:, 2]
        change = np.max(np.linalg.norm(anchors - self.anchors, axis=1))
        if change >= 4:
            return None
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        try:
            result = _registration(self.gray, gray)
        except cv2.error:
            return None
        if result is None:
            return None
        flow, scatter, lip_error = result
        # Fit the correction in face coordinates, never smooth absolute
        # screen positions. A fast translation therefore has no EMA lag.
        shift = self.anchors @ flow[:, :2].T + flow[:, 2] - self.anchors
        excursion = np.max(np.linalg.norm(shift, axis=1))
        # A coherent displacement with unchanged geometry is often a switch
        # between detector anchors. Give it a wider stable region than a
        # changing expression or an inconsistent set of optical flow tracks.
        uncertainty = max((excursion / 3.0) ** 4, (change / 4.0) ** 3,
                          (scatter / 0.85) ** 3, (lip_error / 15) ** 3)
        # An abrupt change in the estimated roll moves the mouth and the
        # eyes in opposite directions. Such a rotation can exceed the
        # translation limit even when local tracks agree across the face.
        # Follow the measured motion only when the fit and lips agree.
        rotation = np.clip((abs(flow[1, 0]) - .02) / .04, 0., 1.) ** 2
        if rotation:
            risk = max((excursion / 5.) ** 4, (change / 4.) ** 3,
                       (scatter / .79) ** 3, (lip_error / 8.) ** 3)
            uncertainty = min(uncertainty, 1 - rotation * (1 - risk))
        if not uncertainty < 1:
            return None
        # In a frontal view a coherent flow corrects detector-grid changes
        # very well. With foreshortening or non-rigid motion retain more of
        # this frame's independent measurement to limit accumulated drift.
        front = min(1.0, max(0.0, (10.0 - abs(anchors[2, 0] - 64)) / 4))
        steady = max(0.0, 1 - max(scatter / 0.36, lip_error / 5) ** 2)
        gain = (0.94 + 0.055 * front * steady) * (1 - uncertainty) ** 2
        transform = np.eye(2, 3) * (1 - gain) + gain * flow
        inverse = cv2.invertAffineTransform(transform)
        refined = inverse[:, :2] @ matrix
        refined[:, 2] += inverse[:, 2]
        return refined
