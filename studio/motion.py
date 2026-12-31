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


def match_exposure(old, gray):
    """Compare aligned crops under a small common exposure change, for tracking only."""
    area = np.s_[36:100, 32:96]
    before, now = cv2.mean(old[area])[0], cv2.mean(gray[area])[0]
    change = abs(before - now)
    if min(before, now) < 50 or not 1.25 <= change <= min(7.5, .055 * now):
        return gray
    # A single average would mistake a blink, a shadow covering one cheek,
    # or a turn into the light for a uniform gain change. Check 16 regions.
    ratio = before / now
    a = cv2.resize(old[area], (4, 4), interpolation=cv2.INTER_AREA)
    b = cv2.resize(gray[area], (4, 4), interpolation=cv2.INTER_AREA)
    error = np.abs(a - ratio * b.astype(np.float32))
    if np.median(error) > 1.45 or error.max() > 5:
        return gray
    return cv2.convertScaleAbs(gray, alpha=ratio)


def _motion_trials(old):
    """Share one set of tracking points among this frame's exposure trials."""
    pts = cv2.goodFeaturesToTrack(old, 64, 0.012, 5, mask=_REGION, blockSize=5)
    checked = []

    def fit(new):
        # Different gain estimates can round to the same 8-bit crop.
        # Reuse a failed fit too, but never after even one pixel changes.
        for image, result in checked:
            if image is new or np.array_equal(image, new):
                return result
        result = _registration(old, new, pts)
        checked.append((new, result))
        return result

    return fit


def _registration(old, new, pts):
    # Both images are aligned independently against the current detections.
    # The remaining displacement is small even during rapid panning.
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


def _rigid_support(old, new, flow, scatter, lip_error, change):
    """Check whether one motion predicts both eyes, the nose and the lips."""
    if lip_error >= 1.14 or scatter >= .58:
        return 0.
    patch = flow.copy()
    patch[:, 2] += flow[:, :2] @ (31, 40)
    moved = cv2.warpAffine(new, patch, (66, 43), flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR)
    diff = cv2.absdiff(moved, old[40:83, 31:97])
    # Do not dilute a blink by averaging it with the entire face. Large
    # illumination changes are also a reason to trust fresh landmarks.
    worst = max(lip_error, cv2.mean(diff[:24, :33])[0], cv2.mean(diff[:24, 33:])[0],
                cv2.mean(diff[24:, 14:-14])[0])
    # On a foreshortened face, even a mild zoom can move corner tracks
    # across half a pixel. Only tolerate this when all four patches agree.
    t = max(0., min((1.14 - worst) / .35, (.58 - scatter) / .16, (4 - change) / .15, 1.))
    return float(t * t * (3 - 2 * t))


def _aligned_exposure(old, new, change, *, profile=False, fit=None):
    """Estimate a small gain *after* aligning two nearly rigid observations.

    A detector grid change can move a bright cheek across the boundaries
    of the 16 blocks in match_exposure. The initial ratio below is just
    a search hint. Only use it if the moved eyes, nose and lips agree.
    """
    area = np.s_[36:100, 32:96]
    before, now = cv2.mean(old[area])[0], cv2.mean(new[area])[0]
    # A profile can move a bright background into the cheek window. This
    # can hide a real gain change, or suggest one under steady lighting.
    if min(before, now) < 50 or abs(before - now) > min(9., .067 * now):
        return None
    if abs(before - now) < .25 and not profile:
        return None
    guess = new if abs(before - now) < .25 else cv2.convertScaleAbs(new, alpha=before / now)
    if fit is None:
        fit = _motion_trials(old)
    result = fit(guess)
    if result is None:
        return None
    flow, scatter, _ = result
    if scatter >= .47:
        return None
    moved = cv2.warpAffine(new, flow, (128, 128), flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR)
    level = cv2.mean(moved[area])[0]
    if level < 50 or abs(before - level) > min(9. if profile else 7.5, .055 * level):
        return None
    if abs(before - level) < .4:
        if guess is new:
            return new, result, 0.
        if not profile or abs(before - now) < 1.25:
            return None
    ratio = before / level
    aligned = cv2.convertScaleAbs(moved, alpha=ratio)
    if cv2.mean(cv2.absdiff(old[area], aligned[area]))[0] > 1.22:
        return None
    # Small uncorrelated sensor noise should not count as a blink.
    # Check each feature separately and veto local shadows or movement.
    def low_pass(image):
        return cv2.GaussianBlur(image[36:107, 27:101], (5, 5), 1.)

    error = cv2.absdiff(low_pass(old), low_pass(aligned))
    worst = max(cv2.mean(region)[0] for region in (
        error[4:28, :37], error[4:28, 37:], error[28:47, 18:56], error[47:67, 16:58]))
    if worst >= 1.2 or cv2.minMaxLoc(cv2.blur(error, (7, 7)))[1] > 7:
        return None
    weight = min(1., (1.2 - worst) / .35, (.47 - scatter) / .12, (4 - change) / .35)
    # Refine the fit if the initial ratio was biased by a moving edge.
    # Never carry support across a disagreement between the two fits.
    if abs(now - level) > .15:
        corrected = cv2.convertScaleAbs(new, alpha=ratio)
        refined = fit(corrected)
        if refined is None or refined[1] >= .47 or refined[2] >= 2.:
            return None
        delta = refined[0] - flow
        shift = delta[:, :2] @ ((32, 96, 32, 96), (40, 40, 104, 104)) + delta[:, 2:]
        if np.abs(shift).max() >= .45:
            return None
        guess, result = corrected, refined
    return guess, result, weight * weight * (3 - 2 * weight)


_Y, _X = np.mgrid[-34:34, -32:32].astype(np.float32)


def _refine_similarity(old, new, flow):
    """Try a single subpixel step. Measure support again at the new pose."""
    # A few corner tracks near the visible eye may dominate a strong profile.
    # Linearise around the LK solution, using both images symmetrically.
    def aligned(m):
        roi = m.copy()
        roi[:, 2] += m[:, :2] @ (32, 38)
        return cv2.warpAffine(new, roi, (64, 68), flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR)

    b = aligned(flow)
    # Coordinates are relative to (64, 72). The four columns are
    # translation in x and y, uniform scale and in-plane rotation.
    a = old[38:106, 32:96]
    mean = cv2.add(a, b, dtype=cv2.CV_32F)
    gx = cv2.Sobel(mean, cv2.CV_32F, 1, 0, scale=1 / 16)
    gy = cv2.Sobel(mean, cv2.CV_32F, 0, 1, scale=1 / 16)
    residual = cv2.subtract(a, b, dtype=cv2.CV_32F)
    cols = np.stack((gx, gy, _X * gx + _Y * gy, _X * gy - _Y * gx)).reshape(4, -1)
    ok, step = cv2.solve(cols @ cols.T, cols @ residual.ravel(), flags=cv2.DECOMP_CHOLESKY)
    if not ok:
        return flow, 0.
    x, y, scale, skew = step.ravel()
    linear = np.array([[scale, -skew], [skew, scale]])
    if not np.hypot(x, y) + 44 * np.hypot(scale, skew) <= .65:
        return flow, 0.
    delta = np.column_stack((linear, (x, y) - linear @ (64, 72)))
    trial = flow + flow[:, :2] @ delta
    moved = aligned(trial)
    # Do not trade a local blink or a lip change for lower global error.
    err = cv2.absdiff(a, moved)
    if cv2.mean(err)[0] > cv2.mean(cv2.absdiff(a, b))[0] + .01 or cv2.minMaxLoc(cv2.blur(err, (7, 7)))[1] > 6:
        return flow, 0.

    def worst_region(error):
        return max(cv2.mean(region)[0] for region in (
            error[2:26, :32], error[2:26, 32:], error[26:45, 13:51], error[45:65, 11:53]))

    worst = worst_region(err)
    if .87 < worst < 1.35:
        # Allow a little sensor noise only if it disappears after smoothing.
        # Never blur tracking inputs or give this concession to large changes.
        smooth = cv2.absdiff(cv2.GaussianBlur(a, (5, 5), 1.), cv2.GaussianBlur(moved, (5, 5), 1.))
        worst = max(worst - .24, worst_region(smooth))
    return trial, np.clip((1.25 - worst) / .38, 0., 1.)


class ProfileSeam:
    """Smooth uncertain subpixel lip estimates only on a rigid, still closed mouth."""

    def __init__(self, previous):
        self.prior = previous.seam if previous is not None and previous.rigid > .75 else None
        self._gray = getattr(previous, "gray", None) if self.prior is not None else None
        self.sample = None

    def stationary(self, crop, x, y, direction):
        """Head stability alone cannot tell us whether speech has started."""
        if self._gray is None or self.prior[0] != direction:
            return False
        _, before, _, weight = self.prior
        if weight < .8 or before[3] > 1.8:
            return False
        row, col = round(y), round(x)
        left = col - (11 if direction > 0 else 5)
        region = np.s_[row - 5:row + 8, left:left + 17]
        current = cv2.cvtColor(crop[region], cv2.COLOR_BGR2GRAY)
        delta = cv2.absdiff(current, self._gray[region])
        return delta.max() <= 10 and cv2.mean(delta)[0] < 2

    def smooth(self, direction, live, rendered, strength):
        if self.prior is not None:
            side, before, synthetic, weight = self.prior
            if (side == direction and abs(before[2] - live[2]) < 2.7
                    and abs(synthetic[2] - rendered[2]) < 2.7 and abs(before[3] - live[3]) < 1.5):
                # Open lips, a tooth or a broken line have already stopped
                # the current correction and cannot be filled from history.
                live = tuple(.86 * a + .14 * b for a, b in zip(before, live))
                rendered = tuple(.86 * a + .14 * b for a, b in zip(synthetic, rendered))
                strength = .87 * weight + .13 * strength
        return live, rendered, strength


class DimEye:
    """Keep only contrast and gaze scalars for one verified open eye."""

    def __init__(self, previous):
        self.prior = previous.dim_eye if previous is not None and previous.rigid > .75 else None
        self.previous_position = previous.dim_position if self.prior is not None else None
        self.sample = None
        self.position = None
        self.contrast = None

    def gaze(self, index, opening, position):
        # Damp subpixel noise only. A real glance must move on this frame.
        if self.previous_position is not None:
            side, gap, _ = self.prior
            if side == index and abs(gap - opening) < .045:
                delta = self.previous_position - position
                position += delta * .82 * min(1., max(0., (.13 - abs(delta)) / .07))
        self.position = position
        return position

    def observe(self, index, opening, confidence):
        # Only called after the current iris and both lid estimates agree.
        # A blink, a turn or even a single unsupported frame breaks the chain.
        if confidence <= 0:
            return 0.
        if self.prior is not None:
            side, gap, value = self.prior
            if side == index and abs(opening - gap) < .045:
                confidence = .93 * value + .07 * confidence
        self.sample = index, opening, confidence
        return confidence


@dataclass
class Registration:
    """Only the last valid crop's gray values, geometry and local adjustments."""
    gray: np.ndarray
    anchors: np.ndarray
    shape: tuple
    stamp: float
    residual: tuple[np.ndarray, float] | None = None
    gain: float | None = None
    lid_gaps: list[float] = field(default_factory=list)
    rendered: np.ndarray | None = None
    rigid: float = 0.
    dim_eye: tuple[int, float, float] | None = None
    dim_position: float | None = None
    eye_contrast: tuple[int, float] | None = None
    seam: tuple[int, tuple, tuple, float] | None = None
    turn_lead: float = 0.
    smile: tuple[float, float, float] | None = None
    stubble_edges: np.ndarray | None = None
    tone: np.ndarray | None = None
    contour_shade: np.ndarray | None = None
    matrix: np.ndarray | None = None

    @classmethod
    def remember(cls, crop, points, matrix, shape):
        anchors = points @ matrix[:, :2].T + matrix[:, 2]
        return cls(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), anchors, shape, time.monotonic(),
                   matrix=matrix.copy())

    def lost_detail(self, crop):
        """Veto a stale preview on a miss. Never use the match to render."""
        def detail(gray):
            light = gray.astype(np.float32)
            return light - cv2.GaussianBlur(light, (11, 11), 2.2)

        # Look for the area between eyes and lips within a small translation.
        # Correlate detail rather than overall skin tone or a wall's gradient.
        before = detail(self.gray)[40:94, 45:83]
        if before.std() < 2:
            return False
        latest = detail(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY))[24:110, 29:99]
        score = cv2.matchTemplate(latest, before, cv2.TM_CCOEFF_NORMED)
        return not (score.max() >= .22)

    def current(self, shape, *, now=None):
        observed = time.monotonic() if now is None else now
        return shape == self.shape and 0 <= observed - self.stamp <= 0.45

    def recent_gaps(self, anchors, shape, *, now=None):
        # A landmark switch or a new pose can change apparent aperture even
        # with both eyes open. Do not apply the other view's blink.
        if not self.lid_gaps or not self.current(shape, now=now):
            return []
        if np.max(np.linalg.norm(self.anchors - anchors, axis=1)) >= 3:
            return []
        return self.lid_gaps.copy()

    def render_anchors(self, anchors):
        # Only in the aligned face, after following this frame's motion.
        # Detection, clipping and the next flow check keep the raw points.
        if not self.rigid:
            return anchors
        old = self.anchors if self.rendered is None else self.rendered
        delta = old - anchors
        distance = np.max(np.linalg.norm(delta, axis=1))
        t = np.clip((4 - distance) / 1.25, 0., 1.)
        return anchors + .75 * self.rigid * (t * t * (3 - 2 * t)) * delta

    def refine(self, crop, points, matrix, shape, *, now=None):
        self.rigid = 0.
        if not self.current(shape, now=now):
            return None
        anchors = points @ matrix[:, :2].T + matrix[:, 2]
        change = np.max(np.linalg.norm(anchors - self.anchors, axis=1))
        # In a deep profile the detector can switch the hidden eye between
        # two guesses as it crosses a grid cell. Only that eye may disagree.
        # The other four points and the pixels still have to confirm motion.
        check_eye = edge = False
        if 3.85 < change < 5.5:
            shift = anchors[2, 0] - anchors[:2, 0].mean()
            side = 1 if shift > 0 else -1
            old_shift = self.anchors[2, 0] - self.anchors[:2, 0].mean()
            span = max(p[1, 0] - p[0, 0] for p in (anchors, self.anchors))
            visible = [0 if side > 0 else 1, 2, 3, 4]
            check_eye = (span < 19 and min(abs(shift), side * old_shift) > 10
                         and np.max(np.linalg.norm(anchors[visible] - self.anchors[visible], axis=1)) < 2.75)
            # The last correction can account for a large disagreement.
            # Defer rejection only for two views of the same narrow profile.
            edge = change >= 4 and span < 19 and min(abs(shift), side * old_shift) > 10
        if change >= 4 and not check_eye and not edge:
            return None
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        try:
            fit = _motion_trials(self.gray)
            light = _aligned_exposure(self.gray, gray, change, profile=anchors[1, 0] - anchors[0, 0] < 20,
                                      fit=fit)
            if light is None:
                gray, support = match_exposure(self.gray, gray), 0.
                result = fit(gray)
            else:
                gray, result, support = light
        except cv2.error:
            return None
        if result is None:
            return None
        flow, scatter, lip_error = result
        tight = 0.
        if scatter < .58 and lip_error < 1.5:
            try:
                polished, tight = _refine_similarity(self.gray, gray, flow)
            except cv2.error:
                return None
            if tight > 0.:
                flow = polished
        # Fit the correction in face coordinates, never smooth absolute
        # screen positions. A fast translation therefore has no EMA lag.
        shift = self.anchors @ flow[:, :2].T + flow[:, 2] - self.anchors
        excursion = np.max(np.linalg.norm(shift, axis=1))
        if edge and tight > .9 and excursion < 3.5 and lip_error < 1.14:
            # The measured motion must explain all five points together.
            # Neither this nor the far-eye check bypasses live pose checks.
            residual = np.max(np.linalg.norm(anchors - self.anchors - shift, axis=1))
            if residual < 3.:
                change = residual
        if check_eye and excursion < 2 and scatter < .35:
            # Require agreement in both eye regions, nose and lips even
            # when we distrust one coordinate. Ease back to fresh points
            # for larger jumps. Never bypass detection or the pose check.
            confidence = _rigid_support(self.gray, gray, flow, scatter, lip_error, 0.)
            if confidence > .9:
                change = max(0., change - 1.5)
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
        # A new detector grid cell can shift the fit despite nearly exact
        # optical correspondence. Keep some current-frame correction to
        # bound drift, even on a long, perfectly rigid pan.
        self.rigid = max(tight, support, _rigid_support(self.gray, gray, flow, scatter, lip_error, change))
        # Pull large corrections back gradually. Otherwise small biases can
        # accumulate until a reset produces a much larger single-frame jump.
        target = .94 + tight * (0.035 - 0.06 * max(0., excursion - 1.5))
        gain += self.rigid * max(0., target - gain)
        transform = np.eye(2, 3) * (1 - gain) + gain * flow
        inverse = cv2.invertAffineTransform(transform)
        refined = inverse[:, :2] @ matrix
        refined[:, 2] += inverse[:, 2]
        return refined
