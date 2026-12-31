"""Check the current frame for secondary faces and verify difficult profiles."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from math import gcd
import os

import cv2
import numpy as np


# The 720p/1080p to 416x234 live detector scale permits six equal
# strips. Leave the smaller pool alone on machines with fewer cores.
_RESIZE_STRIPS = 6 if (os.cpu_count() or 1) >= 8 else 3


_FIELDS = ContextVar("profile_fields", default=None)


@contextmanager
def _one_alignment():
    """Only synchronous vetoes of this one captured image can share proposals."""
    fields = []
    token = _FIELDS.set(fields)
    try:
        yield
    finally:
        fields.clear()
        _FIELDS.reset(token)


def _reduce(frame, width, height, workers):
    """Use disjoint strips only when their edges coincide in both images."""
    h, w = frame.shape[:2]
    steps = gcd(h, height)
    if (workers is None or h < 720 or steps < 2
            or (w % width == 0 and h % height == 0)):
        return cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
    result = np.empty((height, width, 3), np.uint8)
    parts = min(steps, _RESIZE_STRIPS)

    def strip(image, i):
        unit = image.shape[0] // steps
        span = slice((i * steps // parts) * unit, ((i + 1) * steps // parts) * unit)
        return image[span]

    def resize(i):
        dst = strip(result, i)
        cv2.resize(strip(frame, i), dst.shape[1::-1], dst=dst, interpolation=cv2.INTER_AREA)

    tasks = [workers.submit(resize, i) for i in range(parts - 1)]
    resize(parts - 1)
    for task in tasks:
        task.result()
    return result


def _profile(p):
    if p.shape != (5, 2) or not np.isfinite(p).all():
        return None
    eyes = (p[0] + p[1]) * 0.5
    lips = (p[3] + p[4]) * 0.5
    axis = lips - eyes
    height = np.linalg.norm(axis)
    if height < 24:
        return None
    vertical = axis / height
    across = np.array([vertical[1], -vertical[0]])
    eye = (p[1] - p[0]) / height
    mouth = (p[4] - p[3]) / height
    nose = (p[2] - eyes) / height
    if not (0.10 < eye @ across < 0.6 and 0.075 < mouth @ across < 0.55
            and abs(eye @ vertical) < 0.14 and abs(mouth @ vertical) < 0.14
            and 0.24 < abs(nose @ across) < 0.58
            and 0.25 < nose @ vertical < 0.72):
        return None
    # Nose on image-left means the right eye/lip in the image are visible.
    return height, int(nose @ across < 0)


def agree(primary, other):
    """Both observations must be consistent before the ordinary 128px gate."""
    first, second = _profile(primary), _profile(other)
    if first is None or second is None or first[1] != second[1]:
        return None
    height, visible = first
    if not 0.85 < second[0] / height < 1.15:
        return None
    delta = np.linalg.norm(primary - other, axis=1) / height
    if (delta.max() > 0.23 or delta[visible] > 0.12
            or delta[2] > 0.17 or delta[3 + visible] > 0.20):
        return None
    return (primary + other) * np.float32(0.5)


def lower_clearance(points, shape, height, *, hint=False):
    """An upright, narrow profile with only the chin near the bottom edge."""
    h, w = shape[:2]
    x, y = points.T
    # Three quarters of the eye-to-mouth span leaves about 30 pixels
    # below the lips in the aligned crop. Keep the full margin elsewhere.
    # The narrow-eye and size checks also require the independent
    # foreground and small-background tests in _live_alignment.
    # For the coarse hint, count the last pixel to its outer edge.
    # Independent refinement must still clear its centre.
    bottom = h - 1 - y.max() + (.5 if hint else 0)
    return (min(x.min(), w - 1 - x.max(), y.min()) >= height
            and y[3:].mean() - y[:2].mean() >= .85 * height
            and bottom >= .75 * height
            and np.linalg.norm(points[1] - points[0]) < .4 * height
            and height * 512 >= 32 * max(w, h))


def lower_hint(shape, points, axis, height, side):
    """Recognise an ordered but subpixel lip pair in the live detector."""
    pixel = max(shape[:2]) / side
    if (height < max(48, 32 * max(shape[:2]) / 448)
            or shape[0] - 1 - points[:, 1].max() >= height
            or not lower_clearance(points, shape, height)):
        return False
    down = axis / height
    across = np.array([down[1], -down[0]])
    eye, lip = points[1] - points[0], points[4] - points[3]
    nose = (points[2] - points[:2].mean(0)) / height
    return (pixel <= eye @ across <= 2 * pixel and 0 < lip @ across <= pixel
            and abs(eye @ down) < pixel and abs(lip @ down) < pixel
            and .24 < abs(nose @ across) < .58 and .25 < nose @ down < .72)


def _lower_eye_weight(shape, primary, gate, agreed):
    """Request a second sample only for a foreshortened lower inset."""
    h, w = shape[:2]
    height, _ = gate
    if (height * 448 < 32 * max(w, h) or h - 1 - primary[:, 1].max() >= height
            or not lower_clearance(primary, shape, height)):
        return 0.
    fit = _profile(agreed)
    if fit is None or not lower_clearance(agreed, shape, fit[0]):
        return 0.
    # The template has about 41 pixels between eyes and lips. Fade out
    # over the last pixel before ordinary side-view eye separation.
    span = np.linalg.norm(agreed[1] - agreed[0]) * 41 / fit[0]
    return float(np.clip(9 - span, 0, 1))


def covered_feature(crop, anchors):
    """Find a small, flat panel crossing the visible eye, nose or lip."""
    near = int(anchors[2, 0] < anchors[:2, 0].mean())
    lip = anchors[3 + near]
    probes = [anchors[near], anchors[2], lip]
    # A covered corner can be pushed just beyond the object's sharp edge.
    # Probe up to two pixels towards the mouth, staying on the visible
    # side even in profile. Keep the same size, fill and contrast checks.
    inward = anchors[4 - near] - lip
    probes.append(lip + inward * (2 / max(8., np.linalg.norm(inward))))
    for point in probes:
        # A landmark can fall on the interpolated edge of the object.
        # Allow one pixel of uncertainty without crossing a sharp edge.
        patch = cv2.getRectSubPix(crop, (45, 45), tuple(point))
        centre = patch[22, 22].astype(float)
        for u, v in ((22, 22), (21, 22), (23, 22), (22, 21), (22, 23)):
            tone = patch[v, u].astype(float)
            if np.max(np.abs(tone - centre)) > 20:
                continue
            core = patch[v-4:v+5, u-4:u+5]
            lo, hi = tuple(tone - 5), tuple(tone + 5)
            similar = cv2.inRange(core, lo, hi)
            if cv2.countNonZero(similar) * 2 > similar.size:
                break
        else:
            continue
        # Require a distinct, enclosed object. Flat shadows, a dark frame
        # border and a uniform exposure change can all pass the core test.
        flat = cv2.morphologyEx(cv2.inRange(patch, lo, hi), cv2.MORPH_OPEN, None)
        _, labels, stats, _ = cv2.connectedComponentsWithStats(flat)
        label = int(labels[v, u])
        if not label:
            continue
        x, y, w, h, area = stats[label]
        if x == 0 or y == 0 or x + w == 45 or y + h == 45:
            continue
        obj = cv2.compare(labels, label, cv2.CMP_EQ)
        _, (a, b), _ = cv2.minAreaRect(cv2.findNonZero(obj))
        if min(a, b) < 8 or area < .80 * (a + 1) * (b + 1):
            continue
        ring = cv2.dilate(obj, None, iterations=5) - cv2.dilate(obj, None, iterations=2)
        similar = cv2.inRange(patch, tuple(tone - 20), tuple(tone + 20))
        if cv2.countNonZero(similar & ring) < .5 * cv2.countNonZero(ring):
            return True
    return False


def _far_side_conflict(shape, primary, gate, first, second):
    """Both strong observations agree on the visible side but widen the hidden one."""
    height, visible = gate
    h, w = shape[:2]
    gap = np.minimum(primary, np.array([w - 1, h - 1]) - primary).min()
    if (height * 448 < 36 * max(h, w) or not .45 * height <= gap < height
            or np.linalg.norm(primary[1] - primary[0]) > .25 * height):
        return False
    near = [visible, 2, 3 + visible]
    far = [1 - visible, 4 - visible]
    delta = np.linalg.norm(np.stack((first, second)) - primary, axis=2) / height
    return (delta[:, far].max() > .23
            and (delta[:, near].max(axis=0) < [.10, .15, .12]).all()
            and np.linalg.norm(first[near] - second[near], axis=1).max() < .08 * height)


def _inside_proposal(row, center, half, zoom):
    # Require all five features in the proposed window, allowing half
    # a pixel of rounding on the primary detector's input grid.
    landmarks = row[4:14].reshape(5, 2)
    if (np.abs(landmarks - center) > half + .5 * zoom).any():
        return False
    start, size = row[:2], row[2:4]
    overlap = np.minimum(start + size, center + half) - np.maximum(start, center - half)
    area = np.maximum(overlap, 0).prod()
    return area > .30 * (size.prod() + 4 * half.prod() - area)


def _alternate_window(frame, scores, valid, lo, hi, i, scale, offset):
    # Several weak detections of the same blank surface can outrank a
    # real small face. Check texture only for disjoint windows, with a
    # fixed budget even in a noisy frame. Texture never vetoes a frame.
    candidates = np.flatnonzero(valid & ((lo >= hi[i]) | (hi <= lo[i])).any(1))
    if not candidates.size:
        return None
    shortlist = candidates[np.argsort(-scores[candidates])[:16]]

    def detail(j):
        x0, y0 = ((lo[j] - offset) / scale).astype(int)
        x1, y1 = ((hi[j] - offset) / scale).astype(int)
        roi = frame[y0:y1, x0:x1]
        if not roi.size:
            return 0.
        return scores[j] * cv2.meanStdDev(roi)[1].mean()

    # An extra inference needs a clear advantage over the first window.
    best, pick = 2 * detail(i), None
    for j in shortlist:
        value = detail(j)
        if value > best:
            best, pick = value, j
    return pick


class _NoseBoundary(ValueError):
    """One strong face, but the nose misses its side by at most one sample."""


def _flat_window(frame, row, ratio):
    """Only nominate an inconsistent, nearly textureless weak box for review."""
    x, y, w, h = row[:4]
    if row[14] >= .02 or min(w, h) < 16 or h < 24:
        return False
    points = row[4:14].reshape(5, 2) - (x, y)
    # Eye and nose measurements in the box, a lip well below it.
    if ((points[:3] < 0).any() or (points[:3] > (w, h)).any()
            or points[3:, 1].max() <= 1.1 * h):
        return False
    left, top = np.floor(row[:2] / ratio).astype(int)
    right, bottom = np.ceil((row[:2] + row[2:4]) / ratio).astype(int)
    if left < 0 or top < 0 or right > frame.shape[1] or bottom > frame.shape[0]:
        return False
    patch = frame[top:bottom, left:right]
    return (patch.min() > 3 and patch.max() < 252
            and cv2.meanStdDev(patch)[1].max() <= 4
            and np.ptp(patch, axis=(0, 1)).max() <= 20)


class ProfileCheck:
    """One auxiliary detector per video worker. Each pass sets its input size."""

    def __init__(self, path):
        self.detector = cv2.FaceDetectorYN.create(
            str(path), "", (384, 224), score_threshold=0.60, nms_threshold=0.30, top_k=64
        )

    def confirm(self, frame, primary, *, workers=None, inset=False, mirrored_inset=False):
        if not isinstance(primary, np.ndarray):
            return None
        gate = _profile(primary)
        if gate is None:
            return None
        h, w = frame.shape[:2]
        if (primary < 0).any() or (primary >= [w, h]).any():
            return None
        result, pair = self._sample_pair(frame, primary, gate, workers, detail=False, inset=inset,
                                         mirrored_inset=mirrored_inset)
        if (not inset or pair is None or result is not None
                or not _far_side_conflict(frame.shape, primary, gate, *pair)):
            return result
        # Both full-field live detections and both auxiliary observations
        # found one strong face. Resolve only a far-side disagreement at
        # higher resolution. Never blend the rejected coordinates.
        return self._sample_pair(frame, primary, gate, workers, detail=True)[0]

    def confirm_lower(self, frame, primary, first, second, height, visible, *, workers=None):
        """A collapsed hint may veto an estimate but never move its landmarks."""
        center = agree(first, second)
        if center is None or np.linalg.norm(first - second, axis=1).max() > .08 * height:
            return None
        gate = _profile(center)
        if gate is None or gate[1] != visible:
            return None
        for hint in (first, second, center):
            if not lower_clearance(hint, frame.shape, _profile(hint)[0]):
                return None
        points, _ = self._sample_pair(frame, center, gate, workers, detail=False,
                                      inset=True, compact=True)
        if points is None or np.linalg.norm(points[1] - points[0]) < 10:
            return None
        delta = np.linalg.norm(points - primary, axis=1)
        if (delta.max() > .16 * height or delta[visible] > .12 * height
                or any(agree(hint, points) is None for hint in (first, second))):
            return None
        return points

    def reject_distant(self, frame, outputs, side, points, scale, offset):
        """Confirm a separate small face without changing primary landmarks."""
        # Inspect one- to four-cell proposals on SCRFD's finest grid.
        # Weak scores only nominate windows. Leave the live threshold and
        # the landmark average unchanged, even for a weak duplicate.
        stride = 8
        scores = outputs[0].ravel()
        idx = np.flatnonzero((scores >= .01) & (scores < .45))
        if not idx.size:
            return
        y, x = np.divmod(idx // 2, side // stride)
        anchors = np.column_stack((x, y)).astype(np.float32) * stride
        bounds = outputs[3].reshape(-1, 4)[idx] * stride
        lo, hi = anchors - bounds[:, :2], anchors + bounds[:, 2:]
        span = (hi - lo).max(axis=1)
        pad = max(np.linalg.norm(points[3:].mean(0) - points[:2].mean(0)),
                  np.linalg.norm(points[1] - points[0]))
        away = ((lo > points.max(0) + pad) | (hi < points.min(0) - pad)).any(axis=1)
        limit = offset + np.array(frame.shape[1::-1]) * scale
        valid = (away & (lo >= offset).all(1) & (hi <= limit).all(1)
                 & (hi > lo).all(1) & (span >= stride) & (span <= 4 * stride))
        if not valid.any():
            return

        def inspect_window(i):
            """Return False only if the detector saw no face at all."""
            zoom = 64 / span[i]
            middle = (lo[i] + hi[i]) / 2
            matrix = np.column_stack((np.eye(2) * (zoom * scale), 64 - (middle - offset) * zoom))
            patch = cv2.warpAffine(frame, matrix, (128, 128), borderMode=cv2.BORDER_REPLICATE)
            self.detector.setInputSize((128, 128))
            _, rows = self.detector.detect(patch)
            if rows is None:
                return False
            for row in rows:
                if not np.isfinite(row).all():
                    raise ValueError("背景人脸检测结果无效")
                if row[14] < .60:
                    continue
                if _inside_proposal(row, 64, (hi[i] - lo[i]) * (.5 * zoom), zoom):
                    raise ValueError("检测到多张人脸，请保持单人入镜")
                # On a very small face one anchor can cut off a feature.
                # Only a strong confirmation may use another whole box
                # around the same centre. Never combine partial boxes.
                if row[14] >= .82:
                    nearby = valid & (lo <= middle).all(1) & (hi >= middle).all(1)
                    nearby[i] = False
                    for j in np.flatnonzero(nearby):
                        center = 64 + ((lo[j] + hi[j]) / 2 - middle) * zoom
                        if _inside_proposal(row, center, (hi[j] - lo[j]) * (.5 * zoom), zoom):
                            raise ValueError("检测到多张人脸，请保持单人入镜")
            return True

        first = np.argmax(np.where(valid, scores[idx], 0))
        if not inspect_window(first):
            second = _alternate_window(frame, scores[idx], valid, lo, hi, first, scale, offset)
            if second is not None:
                inspect_window(second)

    def refine_return(self, frame, primary, shifted, coarse, inset, *, workers=None,
                      both_insets=False, lower=False):
        """Resolve two confirmed current-frame views that failed ordinary alignment."""
        gate = _profile(primary)
        if gate is None or agree(primary, inset) is None:
            return None
        consensus = agree(coarse, inset)
        if consensus is None:
            return None
        height, visible = gate
        h, w = frame.shape[:2]
        gap = np.minimum(primary, [w - 1, h - 1] - primary).min()
        # The lower-edge CPU path has already screened the original hint.
        # Check the shifted view against the ordinary chin margin too.
        if lower and (not both_insets or not lower_clearance(primary, frame.shape, height)):
            return None
        if (gap >= 1.5 * height or (not lower and gap < height)
                or height * 448 < 32 * max(w, h)):
            return None
        # Two valid inset phases provide a stable scale. Check the complete
        # field at the intermediate 32-sample grid before combining them.
        # If the live hints agree to the same precision as the detail
        # pair, centre the grid on both confirmed phases. This avoids a
        # phase-dependent shift in the visible eye during a small pan.
        anchor = primary
        if (both_insets and agree(primary, shifted) is not None
                and np.linalg.norm(primary - shifted, axis=1).max() <= .06 * height):
            anchor = consensus
        if lower and anchor is not consensus:
            return None
        result, pair = self._sample_pair(frame, anchor, gate, workers, detail=True, midscale=both_insets)
        if (pair is not None and anchor is consensus
                and (result is None or any(agree(primary, p) is None for p in pair))
                and height * 448 > 32 * max(w, h)
                and np.linalg.norm(pair[0] - pair[1], axis=1).max() <= .06 * height
                and agree(*pair) is not None and any(agree(anchor, p) is not None for p in pair)):
            # Two strong observations at 32 samples can straddle the
            # visible-eye limit. Keep the rejected pair as a veto only.
            # Require denser full-field measurements consistent with
            # both camera hints, both confirmed insets and all four views.
            # A denser image centred on the same feature cell can repeat
            # its subpixel bias. Move the dense view by half a sample
            # across the eyes. Only offset the other axis as well when
            # both first measurements agree with the central anchor.
            phase = (16., 16. if result is not None else 15.5)
            result, dense = self._sample_pair(frame, anchor, gate, workers, detail=True,
                                              detail_phase=phase)
            if result is None or dense is None:
                return None
            if any(agree(hint, p) is None for hint in (primary, shifted, coarse, inset) for p in dense):
                return None
            views = np.stack((*pair, *dense))
            if np.linalg.norm(views[:, None] - views, axis=-1).max() > .06 * height:
                return None
            pair = dense
        if result is None or pair is None:
            return None
        if anchor is not primary and any(agree(primary, p) is None for p in pair):
            return None
        detail = agree(*pair)
        fine = agree(coarse, detail) if detail is not None else None
        points = agree(fine, inset) if fine is not None else None
        if (points is None or np.linalg.norm(points[1] - points[0]) < 10
                or agree(points, detail) is None or agree(points, coarse) is None):
            return None
        if both_insets:
            # Neither inset phase should outweigh the other. Keep the
            # original agreement tests above and verify the new mean too.
            points = (coarse + inset + detail) / 3
        estimates = [points]
        if both_insets and _profile(shifted) is None:
            # With no usable full-view profile, weight eye separation
            # by squared sampling density (two 28 grids and one 32).
            # Keep the midpoint, nose and lips fixed. Check both fits.
            eyes = ((coarse[:2] + inset[:2]) * 28**2 + detail[:2] * 32**2) / (2 * 28**2 + 32**2)
            change = ((eyes[1] - eyes[0]) - (points[1] - points[0])) * .5
            points = points.copy()
            points[0] -= change
            points[1] += change
            estimates.append(points)
        for estimate in estimates:
            if both_insets and (np.linalg.norm(estimate[1] - estimate[0]) < 10
                                or any(agree(estimate, p) is None for p in (coarse, inset, detail))):
                return None
            for hint in (primary, shifted):
                error = np.linalg.norm(estimate - hint, axis=1) / height
                if error.max() > .16 or error[visible] > .12:
                    return None
        self.reject_multiple(frame, workers=workers, returning=points[2])
        if both_insets:
            # An isolated small background face can fall between detector
            # cells at 768. Require a single face at a second scale too.
            self.reject_multiple(frame, workers=workers, returning=points[2], max_side=640)
        return points

    def _confirm_single(self, frame, first, suspect, ratio, threshold, workers):
        """Require the same strong face and no separate boxes in a denser full view."""
        if first[14] < .8:
            return False
        h, w = frame.shape[:2]
        scale = 960 / max(h, w)
        size = (round(w * scale), round(h * scale))
        # Low contrast can also conceal a real person. Expand the contrast
        # in a four-face-wide window. Even a weak proposal here vetoes.
        center = (suspect[:2] + suspect[2:4] / 2) / ratio
        zoom = 48 * ratio / max(suspect[2:4])
        if (center < 96 / zoom).any() or (center + 96 / zoom >= [w, h]).any():
            return False
        matrix = np.column_stack((np.eye(2) * zoom, 96 - center * zoom))
        patch = cv2.warpAffine(frame, matrix, (192, 192))
        contrast = cv2.equalizeHist(cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY))
        try:
            self.detector.setScoreThreshold(.01)
            self.detector.setInputSize((192, 192))
            _, local = self.detector.detect(cv2.cvtColor(contrast, cv2.COLOR_GRAY2BGR))
            if local is not None:
                return False
            self.detector.setInputSize(size)
            _, rows = self.detector.detect(_reduce(frame, *size, workers))
        finally:
            self.detector.setScoreThreshold(threshold)
        if rows is None or not np.isfinite(rows).all():
            return False
        strong = rows[rows[:, 14] >= threshold]
        if len(strong) != 1 or strong[0, 14] < .8:
            return False
        x, y, w, h = strong[0, :4]
        delta = strong[0, 4:14] - first[4:14] * (scale / ratio)
        if np.linalg.norm(delta.reshape(5, 2), axis=1).max() > .10 * max(w, h):
            return False
        return all(u < x + w and x < u + a and v < y + h and y < v + b
                   for u, v, a, b in rows[:, :4])

    def _field_rows(self, frame, size, workers, threshold):
        # The return fit and the later small-face veto can examine the
        # exact same full view. Reuse the low-threshold observations only.
        # Never reuse the decision, or a mirrored, rotated or other grid.
        fields = _FIELDS.get()
        if fields is not None:
            for source, detector, dims, pool, rows in fields:
                if source is frame and detector is self.detector and dims == size and pool is workers:
                    return rows
        image = _reduce(frame, *size, workers)
        self.detector.setInputSize(size)
        try:
            self.detector.setScoreThreshold(.01)
            _, rows = self.detector.detect(image)
        finally:
            self.detector.setScoreThreshold(threshold)
        if fields is not None and rows is not None:
            fields.append((frame, self.detector, size, workers, rows.copy()))
        return rows

    def reject_multiple(self, frame, *, workers=None, returning=None, max_side=768, small_background=False):
        """Veto a distant second face without accepting any new location."""
        h, w = frame.shape[:2]
        ratio = min(1., max_side / max(h, w))
        size = (max(1, round(w * ratio)), max(1, round(h * ratio)))
        if returning is not None or small_background:
            # An ordinary edge profile only needs a veto for a second
            # person. A recovered profile also needs a positive match
            # at its proposed nose. Neither path changes the live threshold.
            threshold = self.detector.getScoreThreshold()
            rows = self._field_rows(frame, size, workers, threshold)
            if rows is None and returning is None:
                return
            if rows is None or not np.isfinite(rows).all():
                raise ValueError("未能确认单人入镜")
            # A pair of separated high-scoring boxes can both fall just
            # short of the usual threshold. Veto even if neither qualifies
            # to supply landmarks. Overlapping proposals may be one face.
            plausible = rows[rows[:, 14] >= .8 * threshold, :4]
            if len(plausible) > 1:
                starts = plausible[:, :2]
                ends = starts + plausible[:, 2:]
                if np.any(starts.max(0) >= ends.min(0)):
                    raise ValueError("请保持单人入镜")
            strong = rows[rows[:, 14] >= threshold]
            if returning is None and not len(strong):
                return
            if len(strong) != 1:
                raise ValueError("请保持单人入镜")
            x, y, bw, bh = strong[0, :4]
            suspect = None
            for row in rows:
                u, v, a, b = row[:4]
                if u < x + bw and x < u + a and v < y + bh and y < v + b:
                    continue
                # A small background face can cross the four-cell limit
                # after blending into dark hair. Include one more grid cell
                # only at twice the weak proposal threshold.
                span = max(a, b)
                if small_background and 32 < span <= 40 and row[14] >= .02:
                    raise ValueError("请保持单人入镜")
                if 8 <= span <= 32:
                    if (small_background and returning is None and max_side == 768
                            and max(h, w) >= 960 and suspect is None
                            and _flat_window(frame, row, ratio)):
                        suspect = row
                        continue
                    raise ValueError("请保持单人入镜")
            if suspect is not None and not self._confirm_single(
                    frame, strong[0], suspect, ratio, threshold, workers):
                raise ValueError("请保持单人入镜")
            if returning is None:
                return
            nx, ny = returning * ratio
            if not (x <= nx <= x + bw and y <= ny <= y + bh):
                # A profile nose can land a fraction of a pixel beyond
                # either side. Still reject it. Only distinguish this
                # boundary case after ruling out a second face above.
                if x - 1 <= nx <= x + bw + 1 and y <= ny <= y + bh:
                    raise _NoseBoundary("侧脸位置不稳定，请稍微转向镜头")
                raise ValueError("侧脸位置不稳定，请稍微转向镜头")
            return
        image = _reduce(frame, *size, workers)
        self.detector.setInputSize(size)
        _, rows = self.detector.detect(image)
        if rows is not None and len(rows) > 1:
            raise ValueError("检测到多张人脸，请保持单人入镜")

    def _sample_pair(self, frame, primary, gate, workers, *, detail, midscale=False,
                     detail_phase=15.5, inset=False, compact=False, mirrored_inset=False):
        h, w = frame.shape[:2]
        # Normalize the eye-to-mouth distance for the independent detector.
        # Keep the full camera field, including possible additional people.
        # A full-width 448 px view can undersample a smaller profile.
        # For the intermediate scale use only the extra field resolution
        # needed to retain 32 samples. Never change the measured height.
        if midscale:
            resize = min(1.0, 32 / gate[0], 512 / max(w, h))
        elif detail:
            # On an extreme turn the inset landmarks can measure taller
            # than the first live estimate. Keep both at or below the
            # 36-sample target so the near eye stays on a consistent
            # grid. Agreement checks still use the original gate.
            observed = np.linalg.norm(primary[3:].mean(0) - primary[:2].mean(0))
            resize = min(1.0, 36 / max(gate[0], observed), 448 / max(w, h))
        else:
            resize = min(1.0, 28 / gate[0], 448 / max(w, h))
        size = (round(w * resize), round(h * resize))
        if min(size) < 32:
            return None, None
        small = _reduce(frame, *size, workers)
        ratio = np.float32(size) / np.float32((w, h))
        pts = (primary + 0.5) * ratio - 0.5
        anchor = pts[[0, 1, 3, 4]].mean(axis=0)
        # Estimate roll mainly from eye/lip midpoints. The apparent horizontal
        # distances are unreliable in profile, so give them a smaller weight.
        direction = pts[3:].mean(axis=0) - pts[:2].mean(axis=0)
        horizontal = (pts[1] - pts[0]) + (pts[4] - pts[3])
        axis = direction + 0.2 * np.float32([-horizontal[1], horizontal[0]])
        vertical = axis / np.linalg.norm(axis)
        across = np.float32([vertical[1], -vertical[0]])
        mirror = not gate[1]
        basis = np.stack([-across if mirror else across, vertical]).astype(np.float32)
        # Hold the face at a consistent location within YuNet's feature grid.
        # Pad to include all four rotated frame corners, never crop to a face.
        sw, sh = size
        corners = np.float32([[0, 0], [sw - 1, 0], [sw - 1, sh - 1], [0, sh - 1]])
        rotated = (corners - anchor) @ basis.T
        phase = np.float32(detail_phase) if detail else 23.5
        origin = np.ceil((-rotated.min(axis=0) - phase) / 32) * 32 + phase
        dims = tuple(map(int, np.ceil((rotated.max(axis=0) + origin + 1) / 32) * 32))
        matrix = np.column_stack((basis, origin - basis @ anchor))
        aligned = cv2.warpAffine(small, matrix, dims, flags=cv2.INTER_LINEAR)
        self.detector.setInputSize(dims)
        first = self._observe(aligned, origin, basis, anchor, size, mirror, ratio)
        if first is None:
            return None, None
        agreed = agree(primary, first)
        if compact and agreed is None:
            return None, None
        weight = 0.
        if agreed is not None and not detail:
            if inset and max(size) > 320:
                weight = _lower_eye_weight(frame.shape, primary, gate, agreed)
            if not weight and not compact:
                # A second person can move the estimate just beyond
                # the eye-width correction band. Keep the full-field
                # veto on this ordinary lower-edge fit as well.
                if (inset and h - 1 - primary[:, 1].max() < gate[0]
                        and lower_clearance(primary, frame.shape, gate[0])):
                    self.reject_multiple(frame, workers=workers, small_background=True)
                return agreed, None
        # Boundary case: both detectors found one strong face in this frame
        # but landmarks disagree. Check the SAME field at a second sampling
        # phase. Never retry a miss, weak confidence, or a multi-person frame.
        matrix[:, 2] += basis @ (0.5 * (ratio - 1))
        matrix[:, :2] *= ratio
        matrix *= 2
        matrix[:, 2] += 0.5
        supersampled = cv2.warpAffine(frame, matrix, (dims[0] * 2, dims[1] * 2))
        alt = cv2.resize(supersampled, dims, interpolation=cv2.INTER_AREA)
        second = self._observe(alt, origin, basis, anchor, size, mirror, ratio)
        if second is None:
            return None, None
        if weight or compact:
            # At large yaw the 320px inset sees just a few samples
            # between the eyes. Use both agreeing full-field views to
            # refine the separation, never the midpoint, nose or lips.
            if (agree(primary, second) is None or agree(first, second) is None
                    or np.linalg.norm(first - second, axis=1).max() > .06 * gate[0]
                    or not all(lower_clearance(p, frame.shape, _profile(p)[0])
                               for p in (first, second))):
                return None, None
            density = max(size) ** 2
            eyes = ((primary[:2] * 320**2 + (first[:2] + second[:2]) * density)
                    / (320**2 + 2 * density))
            change = ((eyes[1] - eyes[0]) - (agreed[1] - agreed[0])) * (.5 * weight)
            points = agreed.copy()
            points[0] -= change
            points[1] += change
            if (any(agree(p, points) is None for p in (primary, first, second, agreed))
                    or not lower_clearance(points, frame.shape, _profile(points)[0])):
                return None, None
            # The inset faces left. On a mirrored profile the coarse
            # nose can project beyond both independent estimates. When
            # they agree horizontally within half an inset pixel, and
            # both resolve that outward bias, check the nose in the
            # inset direction. Limit each axis of this box check to the
            # pair's tolerance. Choose before testing any box. Keep
            # the original full-field eye and background checks as vetoes.
            view, nose = frame, points[2]
            half_pixel = max(w, h) / (2 * 320)
            outward = (mirrored_inset and abs(first[2, 0] - second[2, 0]) <= half_pixel
                       and primary[2, 0] - max(first[2, 0], second[2, 0]) > half_pixel
                       and all(np.max(np.abs(primary[2] - p[2])) <= .06 * gate[0]
                               for p in (first, second)))
            if not gate[1] and (compact or outward):
                view = cv2.flip(frame, 1)
                nose = np.float32([w - 1 - nose[0], nose[1]])
            for side in (704, 768):
                if view is not frame:
                    self.reject_multiple(frame, workers=workers, returning=points[0],
                                         max_side=side, small_background=True)
                self.reject_multiple(view, workers=workers, returning=nose,
                                     max_side=side, small_background=True)
            return points, None
        # The first path area-reduces and then rotates the image. If
        # de-rolling spans at least one sample, double interpolation can
        # blur the near eye. Recheck only a precision failure between
        # strong observations which already agree on the same profile.
        # Keep the boundary conflict path at its original two attempts.
        limit = 0.06 * gate[0]
        if (detail and not midscale and abs(direction[0]) >= 1
                and np.linalg.norm(first - second, axis=1).max() > limit
                and np.minimum(primary, [w - 1, h - 1] - primary).min() >= 1.5 * gate[0]
                and agree(first, second) is not None
                and (_profile(primary) is None
                     or (agreed is not None and agree(primary, second) is not None))):
            # Keep the supersampled result and the entire field. The
            # replacement must also agree with the first observation.
            rotation = np.column_stack((basis, origin - basis @ anchor))
            sharp = cv2.warpAffine(small, rotation, dims, flags=cv2.INTER_CUBIC)
            refined = self._observe(sharp, origin, basis, anchor, size, mirror, ratio)
            if refined is None or agree(first, refined) is None:
                return None, None
            first, agreed = refined, agree(primary, refined)
        # Detail requires *both* independent samples to pass the original
        # profile checks and the usual between-sample stability threshold.
        if ((detail and agreed is None)
                or np.linalg.norm(first - second, axis=1).max() > limit):
            return None, (first, second)
        return agree(primary, second), (first, second)

    def _observe(self, aligned, origin, basis, anchor, size, mirror, ratio):
        _, rows = self.detector.detect(aligned)
        if rows is not None and len(rows) > 1:
            raise ValueError("检测到多张人脸，请保持单人入镜")
        if (rows is None or rows.shape != (1, 15)
                or not np.isfinite(rows).all() or rows[0, 14] < 0.82):
            return None
        points = (rows[0, 4:14].reshape(5, 2) - origin) @ basis + anchor
        if (points < 0).any() or (points >= size).any():
            return None
        if mirror:
            points = points[[1, 0, 2, 4, 3]]
        return (points + 0.5) / ratio - 0.5
