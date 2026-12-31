# SPDX-License-Identifier: AGPL-3.0-only
"""Retarget generated features using measured motion and optional photo shading."""

from concurrent.futures import Future
from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np

from .profile_render import _smoothstep as ease


# Face Mesh V2. Curves run from screen left to screen right in the local
# coordinate system of each feature. Aperture uses three perpendicular gaps.
_CURVES = (
    ([33, 246, 161, 160, 159, 158, 157, 173, 133], [33, 7, 163, 144, 145, 153, 154, 155, 133]),
    ([362, 398, 384, 385, 386, 387, 388, 466, 263], [362, 382, 381, 380, 374, 373, 390, 249, 263]),
    ([78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308], [78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308]),
)
_ENDS = np.array([[33, 133], [362, 263], [61, 291]])
_TOP = np.array([[160, 159, 158], [385, 386, 387], [82, 13, 312]])
_BOTTOM = np.array([[144, 145, 153], [380, 374, 373], [87, 14, 317]])
_BROWS = (
    ([70, 63, 105, 66, 107], [46, 53, 52, 65, 55]),
    ([336, 296, 334, 293, 300], [285, 295, 282, 283, 276]),
)
# Skip the short, frequently folded segments immediately next to each corner.
_OUTER_LIPS = (
    [61, 40, 39, 37, 0, 267, 269, 270, 291],
    [61, 91, 181, 84, 17, 314, 405, 321, 291],
)


def visibility(anchors):
    """Fade out before a hidden eye can be mistaken for a blink."""
    span = anchors[1, 0] - anchors[0, 0]
    shift = abs(anchors[2, 0] - anchors[:2, 0].mean())
    return float(ease((span - 24) / 7) * ease((16 - shift) / 6))


def measure(net, crop):
    """Return geometry in aligned 128-space. No additional camera access."""
    rgb = cv2.cvtColor(cv2.resize(crop, (256, 256)), cv2.COLOR_BGR2RGB)
    blob = rgb.astype(np.float32) * (1 / 255)
    points, score = net.run(["Identity", "Identity_1"], {"input_12": blob[None]})
    if not np.isfinite(score.item()) or score.item() < 6:
        return None
    if points.shape != (1, 1, 1, 1434) or not np.isfinite(points).all():
        return None
    return points.reshape(478, 3)[:, :2] * 0.5 - 0.5


def _lid_gap(points, index):
    ends = points[_ENDS[index]]
    span = ends[1] - ends[0]
    width = np.linalg.norm(span)
    if not (10 <= width <= 24 and span[0] >= 0.88 * width):
        return None
    top, bottom = points[_TOP[index]], points[_BOTTOM[index]]
    if np.max(np.linalg.norm((top + bottom) * 0.5 - ends.mean(0), axis=1)) > width * 0.56:
        return None
    normal = np.array([-span[1], span[0]])
    gaps = (bottom - top) @ normal / width**2
    if gaps.min() < -0.08 or gaps.max() > 0.66 or np.ptp(gaps) > 0.32:
        return None
    return float(gaps.mean())


def _photo_opening(points, anchors, *, advice_only=False):
    """A foreshortened far lid alone can prompt a tip, never change the face."""
    if not isinstance(points, np.ndarray) or points.shape != (478, 2) or not np.isfinite(points).all():
        return None
    span = anchors[1, 0] - anchors[0, 0]
    shift = anchors[2, 0] - anchors[:2, 0].mean()
    gaps = [_lid_gap(points, i) for i in (0, 1)]
    visible = [gap for gap in gaps if gap is not None]
    if len(visible) == 2:
        return max(visible)
    if visible and abs(shift) > .35 * span:
        return visible[0] if advice_only else gaps[int(shift < 0)]
    return None


def photo_advice(points, anchors):
    """Offer a single, optional tip for the selected still, never live frames."""
    if not isinstance(points, np.ndarray) or points.shape != (478, 2) or not np.isfinite(points).all():
        return ""
    span = anchors[1, 0] - anchors[0, 0]
    offset = abs(anchors[2, 0] - anchors[:2, 0].mean())
    opening = _photo_opening(points, anchors, advice_only=True)
    if opening is not None and opening < .10:
        return "照片里眼睛看不清，建议换睁眼正脸照。"
    if span < 31 and offset > .44 * span:
        return "照片偏侧，换正脸照更适合左右转头。"
    lip_width = points[291, 0] - points[61, 0]
    if 18 <= lip_width <= 46 and points[14, 1] - points[13, 1] > .38 * lip_width:
        return "照片里嘴张得较大，建议换自然闭嘴照。"
    return ""


def _profile_measure(net, crop, anchor, index):
    # A symmetric view lets the frontal estimator locate the same visible
    # lid twice. Reflected pixels never enter the generator or the output.
    sign = 1 - 2 * index
    axis = float(anchor[0]) + sign * 17
    x, y = _grid(128, 128, 1)
    view = cv2.remap(crop, axis - sign * abs(x - 63.5) / 1.10,
                     y - 52 + float(anchor[1]), cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REPLICATE)
    points = measure(net, view)
    if points is None:
        return None
    gap = _lid_gap(points, index)
    if gap is None:
        return None
    points[:, 0] = axis + (points[:, 0] - 63.5) / 1.10
    points[:, 1] += anchor[1] - 52
    if np.linalg.norm(points[_ENDS[index]].mean(0) - anchor) > 6:
        return None
    return gap, points


def _profile_slit(crop, points, index):
    """Minimum fraction of the generated eye to retain when an iris is visible."""
    left, right = points[_ENDS[index]].astype(np.float32, copy=False)
    dx, dy = (right - left) / 24
    cx, cy = (left + right) * 0.5
    x, y = _grid(16, 24, 2)
    x, y = x - 11.5, y - 7.5
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    eye = cv2.remap(gray, cx + dx * x - dy * y, cy + dy * x + dx * y,
                    cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
    # In the central half just below the corner line, an exposed iris is
    # darker than both sides about one iris radius away. A lash line alone
    # typically stays dark across the row. Require contrast on both sides.
    strip = eye[17:22]
    trough = np.minimum(strip[:, 3:27], strip[:, 21:45]) - strip[:, 12:36]
    signal = float(trough.mean(axis=0).max())
    if signal <= 8:
        return 0.
    lo, hi = np.percentile(eye[6:26, 8:40], [10, 90])
    relative = signal / max(hi - lo, 16)
    return float(.35 * ease((relative - 1 / 3) * 6) * ease((signal - 8) / 4))


def _eye_strip(image, points, index):
    """Mean brightness along the eye, sampled in the direction of the corners."""
    left, right = points[_ENDS[index]]
    center = (left + right) * .5
    lids = (points[_TOP[index]] + points[_BOTTOM[index]]).mean(0) * .5
    dx, dy = (right - left) / 40
    x, y = _grid(7, 41, 1)
    x, y = x - 20, y - 3
    scale = len(image) // 128
    u = center[0] + dx*x - dy*y
    v = (center[1] + lids[1]) * .5 + dy*x + dx*y
    band = cv2.remap(image, (u + .5)*scale - .5, (v + .5)*scale - .5,
                     cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return cv2.cvtColor(band, cv2.COLOR_BGR2GRAY).astype(np.float32).mean(0)


def _iris_position(band):
    # Look for a dark region between two lighter flanks, not an eyelash
    # running all the way across the eye. Return only position and contrast.
    dip = np.minimum(band[2:21], band[20:39]) - band[11:30]
    pos = int(dip.argmax())
    return (pos + 11) / 40, float(dip[pos])


@dataclass(frozen=True)
class _EyeShading:
    iris: np.ndarray | None
    dim: np.ndarray | None


def _photo_eye_shading(crop, points, index, band):
    """Keep a small, exposure-independent luminance map for a dim profile."""
    left, right = points[_ENDS[index]]
    dx, dy = right - left
    width = np.hypot(dx, dy)
    x = points[468 + 5*index, 0]
    upper = points[_TOP[index], 1].mean()
    lower = points[_BOTTOM[index], 1].mean()
    position, contrast = _iris_position(band)
    if contrast < 14 or abs(position - (x - left[0]) / dx) > .12:
        return None
    u, v = _grid(33, 65, 1)
    offset = (u - 32) * (width / 64)
    y = .5 * (upper + lower) + offset * (dy / dx) + (v - 16) * ((lower - upper) / 20)
    patch = cv2.remap(crop, x + offset, y, cv2.INTER_CUBIC)
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY).astype(np.float32)
    white = float(np.percentile(gray[10:23, 8:57], 90))
    if not 48 <= white <= 242:
        return None
    # Require a shaded centre with lighter pixels on both sides. A lash
    # line, an overexposed glint or a uniform shadow is not enough.
    shading = np.clip(gray / white, .24, 1.1)
    core = shading[11:21, 28:37].mean()
    flank = min(shading[12:22, 15:21].mean(), shading[12:22, 43:49].mean())
    if core < .71 and flank > core + .07:
        return shading
    return None


def _dim_disc(iris):
    """Project a photo's relative iris tone into the open-lid shading grid."""
    # A disc contains neither lids nor sclera. Fade to a modest lift of the
    # generated exposure, letting the measured lids clip the disc vertically.
    x, y = _grid(33, 65, 1)
    u, v = (x - 32) / 14, (y - 18) / 15
    smooth = cv2.GaussianBlur(iris, (0, 0), 4.)
    tone = cv2.remap(smooth, 15 + 15*u, 15 + 15*v, cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REPLICATE)
    centre = np.median(iris[10:21, 10:21])
    return .81 + (.6 * centre + .4 * tone - .81) * ease((1.35 - np.hypot(u, v)) / .92)


def _iris_probe(net, face, anchor, index):
    """Share one lazy mesh reading across the two exposure checks of this eye."""
    sample = None

    def read():
        nonlocal sample
        if sample is None:
            small = cv2.resize(face, (128, 128), interpolation=cv2.INTER_AREA)
            # Keep the thumbnail even when the mesh cannot locate the lid.
            sample = small, _profile_measure(net, small, anchor, index)
        return sample

    return read


def _dim_iris(net, crop, face, anchors, eye, shading, dim, *, iris=None, probe_eye=None):
    """Follow the visible eye in deep shadow, reusing only photo contrast."""
    i, weight, _, (opened, live) = eye
    span = anchors[1, 0] - anchors[0, 0]
    disc_only = shading is None
    if disc_only and (iris is None or (dim is not None and dim.sample is None)):
        return face
    confidence = _dim_opening(crop, live, i, anchors[i], opened)
    if confidence > 0 and dim is not None and dim.sample is not None and dim.sample[0] == i:
        confidence = dim.sample[2]
    strength = confidence * weight * ease((22 - span) / 5) * ease((span - 9) / 3)
    if strength < .04:
        return face
    # Use the same below-lid probe as the opening check. The mesh alone
    # tends towards the middle of a foreshortened eye.
    a, b = live[_ENDS[i]]
    probe = live.copy()
    width = np.linalg.norm(b - a)
    probe[:, 1] += .10 * width
    position, dip = _iris_position(_eye_strip(crop, probe, i))
    centre = (live[468 + 5*i, 0] - a[0]) / (b[0] - a[0])
    strength *= ease((.36 - abs(position - centre)) / .09)
    if disc_only:
        # With only a photo disc, require a matching trough on two current
        # scans. A previous confident frame cannot rescue lost contrast.
        probe[:, 1] = live[:, 1] + .065 * width
        line = _eye_strip(crop, probe, i)
        check, contrast = _iris_position(line)
        strength *= ease((.12 - abs(position - check)) / .07)
        strength *= ease((min(dip, contrast) - 2) / 2)
        strength *= ease((float(line.mean()) - 55) / 18)
        strength *= ease((.28 - abs(position - centre)) / .08)
    if strength < .04:
        return face
    if probe_eye is None:
        probe_eye = _iris_probe(net, face, anchors[i], i)
    _, synthetic = probe_eye()
    if synthetic is None:
        return face
    gap, points = synthetic
    band = _eye_strip(face, points, i)
    level = float(band.mean())
    # A bright lid next to a dark orbital edge can mimic a pupil at the
    # end of the strip. Check the central third before adding contrast.
    trough = np.minimum(band[5:18], band[23:36]) - band[14:27]
    present = float(trough.max())
    # As exposure changes the generated mesh can briefly underestimate
    # the lid gap. Relax only that check when both live readings are open,
    # the previous frame used this same eye and gaze is steady. No saved
    # image or previous aperture is substituted for the current one.
    visible = ease((gap - .09) / .045)
    if visible < 1 and dim is not None and dim.previous_position is not None:
        side, prior_gap, prior_confidence = dim.prior
        if side == i:
            steady = ease((.045 - abs(prior_gap - opened)) / .02)
            steady *= ease((.13 - abs(position - dim.previous_position)) / .06)
            steady *= ease((min(confidence, prior_confidence) - .6) / .25)
            visible = max(visible, steady * ease((gap - .07) / .03))
    strength *= visible * ease((.43 - gap) / .09)
    strength *= ease((level - 53) / 19) * ease((122 - level) / 21)
    strength *= ease((.32 - present / max(1., level)) / .10)
    if disc_only:
        # Only restore a false squint. Keep the generated iris when it is
        # already distinct, even if the photo would add more contrast.
        strength *= ease((opened - gap - .045) / .06) * ease((12 - present) / 6)
    if strength < .04:
        return face
    if disc_only:
        shading = _dim_disc(iris)
        strength *= .72
    return _shade_opening(face, points, i, shading, centre, position, level, gap, opened,
                          strength, dim=dim, disc_only=disc_only)


def _shade_opening(face, points, i, shading, centre, position, level, gap, opened, strength,
                   *, dim=None, dark_photo=False, disc_only=False):
    left, right = points[_ENDS[i]]
    dx, dy = right - left
    width = np.hypot(dx, dy)
    mid = (left[0] + right[0]) * .5
    y = (points[_TOP[i], 1] + points[_BOTTOM[i], 1]).mean() * .5
    if not (10 <= width <= 24 and dx > .85 * width and 16 < mid < 112 and 24 < y < 80):
        return face
    if dim is not None and dim.sample is not None and dim.sample[0] == i:
        position = dim.gaze(i, opened, position)
    fraction = .70 * centre + .30 * position if dark_photo or disc_only else .32 * centre + .68 * position
    if dark_photo or disc_only:
        # If the generated centre still looks straight ahead, its remaining
        # texture pulls the blended iris away from the observed glance.
        # Offset only the new shading, never the eyelids or the camera image.
        rendered = (points[468 + 5*i, 0] - left[0]) / dx
        error = centre - rendered
        trust = ease((.13 - abs(position - centre)) / .055)
        trust *= ease((.11 - abs(rendered - .5)) / .06)
        trust *= ease((centre - .5) * error / .00125)
        fraction += trust * np.clip(.9 * error, -.055, .055)
    x = left[0] + fraction * dx
    # Restrict shading to the measured lids. Outside the iris, gently
    # remove excess skin colour without painting a white sclera.
    scale = len(face) // 128
    x0, y0 = round(mid) - 14, round(y) - 8
    region = np.s_[y0*scale:(y0+17)*scale, x0*scale:(x0+29)*scale]
    patch = face[region].astype(np.float32)
    xx, yy = _grid(17, 29, scale)
    u = (xx + x0 - mid) / width
    v = (yy + y0 - y - u * dy) / (width * (.31 * gap + .69 * opened))
    # A large plateau at the photo shading floor has no usable detail.
    # Keep more of the generated contour and soften the contrast there.
    # This weight depends only on the still, not on changing exposure.
    clipped = np.float32(ease((np.mean(shading <= .24) - .20) / .20))
    radius = np.hypot((2.26 + .17 * clipped) * u, (1.61 + .05 * clipped) * v)
    mask = ease((1.16 - radius) / .55)
    # A lower-strip gaze estimate can promote coordinates to float64.
    # OpenCV requires both remap grids to be single precision.
    map_x = np.float32(32 + (76 + 2 * clipped) * (xx + x0 - x) / width)
    map_y = np.float32(18 + 17 * v)
    tone = cv2.remap(shading, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    light = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)[..., None]
    if dark_photo:
        # Heavy makeup can join the lashes to the iris in the photograph.
        # Taper the clipped centre towards the photo's own lighter flanks.
        # This suppresses isolated bright notches along the lower lid.
        disc = np.hypot(5.8 * (xx + x0 - x) / width, 2.15 * (v + .05))
        center = np.median(shading[13:20, 29:36])
        flank = np.float32(np.percentile(shading[12:24, 10:55], 88))
        ramp = center + (flank - center) * ease((disc - .65) / .60)
        tone = .46 * cv2.GaussianBlur(tone, (0, 0), .21 * scale) + .54 * ramp
        target = level * .57 * (1 + tone)
        # A single reflection may disappear in the averaged scan line.
        mask *= ease((245 - light[..., 0]) / 22)
    else:
        target = level * (.43 + .88 * tone + .09 * clipped * (.82 - tone))
    change = target[..., None] - light - .58 * (patch - light)
    result = face.copy()
    result[region] = cv2.add(face[region], (.71 * strength * mask)[..., None] * change, dtype=cv2.CV_8U)
    return result


def photo_irises(crop, points):
    """Cache relative iris shading from the selected still, if clearly visible."""
    if points is None or points.shape != (478, 2) or not np.isfinite(points).all():
        return None
    result = {}
    u, v = _grid(31, 31, 1)
    for i in (0, 1):
        if (_lid_gap(points, i) or 0) < .20:
            continue
        center = 468 + 5*i
        x, y = points[center]
        rx, ry = np.ptp(points[center+1:center+5], axis=0) * .5
        if not (2.5 <= rx <= 5 and 2.5 <= ry <= 5 and 16 < x < 112 and 24 < y < 80):
            continue
        if np.linalg.norm(points[_ENDS[i]].mean(0) - points[center]) > rx:
            continue
        band = _eye_strip(crop, points, i)
        white = float(np.percentile(band, 86))
        dim = _photo_eye_shading(crop, points, i, band)
        iris = None
        if 85 <= white <= 242:
            # Trim the top and bottom of the disc to avoid picking up eyelashes.
            patch = cv2.remap(crop, x + (u-15)*(rx/15), y + (v-15)*(.68*ry/15), cv2.INTER_CUBIC)
            relative = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY).astype(np.float32) / white
            if .08 < np.median(relative[10:21, 10:21]) < .84:
                iris = np.clip(relative, .32, 1.)
        if dim is not None or iris is not None:
            result[i] = _EyeShading(iris, dim)
    return result or None


def _profile_gaze(crop, live, i, opened, span, *, band=None):
    position, contrast = _iris_position(_eye_strip(crop, live, i) if band is None else band)
    # A thin eyelid can obscure the pupil on the first scan line. Cross-check
    # just below it when both the eye opening and the first scan support it.
    gaze_weight = ease((contrast - 10) / 8)
    if span < 20 and 4 < contrast < 18 and opened > .245:
        a, b = live[_ENDS[i]]
        lower = live.copy()
        lower[:, 1] += .065 * (b[0] - a[0])
        gaze, dip = _iris_position(_eye_strip(crop, lower, i))
        agreement = ease((.14 - abs(gaze - position)) / .08)
        agreement *= ease((20 - span) / 4) * ease((opened - .245) / .04)
        agreement *= ease((contrast - 4) / 3) * ease((dip - 10) / 4)
        if agreement > gaze_weight:
            position += .55 * (agreement - gaze_weight) * (gaze - position)
            gaze_weight = agreement
    return position, contrast, gaze_weight


def _iris_deficit(band, level, present, span, aperture, position):
    missing = ease((level - min(band[7], band[33]) - 14) / 17) * ease((16 - present) / 8)
    # A dark corner can look like an iris at the end of the scan.
    # Require a bright, open centre with no clear dip near the measured gaze.
    local = float((np.minimum(band[5:18], band[23:36]) - band[14:27]).max())
    core = float(band[15:26].max())
    support = ease((core - 127) / 27) * ease((16 - span) / 3.5)
    support *= ease((.21 * level - present) / 10) * ease((.20 * level - local) / 10)
    support *= ease((aperture - .14) / .065) * ease((.19 - abs(position - .5)) / .06)
    return max(missing, support)


def _open_lid_agreement(live, i, opened):
    # Check the other half of the reflected eye measurement. A blink or
    # a disagreement in the current frame must cancel the correction.
    mirrored = live.copy()
    mirrored[:, 0] *= 1.10
    other = _lid_gap(mirrored, 1 - i)
    if other is None:
        return 0.
    return ease((.08 - abs(opened - other)) / .04) * ease((min(opened, other) - .23) / .05)


def _paired_deficit(band, gaze):
    """Check the expected iris, independent of the shadow in the eye corner."""
    # Scan a soft window around the live gaze. A genuine iris dips below
    # both flanks. Average each flank over a tenth of the eye width so
    # one glint or a ringing edge cannot substitute for a bright flank.
    distance = np.abs(np.arange(11, 30) / 40 - gaze)
    flank = np.convolve(band, np.full(5, .2), mode="valid")
    trough = np.minimum(flank[:19], flank[18:]) - band[11:30]
    weights = ease((.11 - distance) / .08)
    local = float((trough * weights).max())
    core = float(np.average(band[11:30], weights=weights))
    peak = float(band[8:33].max())
    support = ease((core - 92) / 26) * ease((core / max(peak, 1.) - .68) / .12)
    support *= ease((.31 * peak - float(trough.max())) / 10)
    return support * ease((12 - local) / 8) * ease((240 - peak) / 18)


def _narrow_deficit(live, index, opened, span, aperture, match, gaze, camera, band, level, present):
    """Look for a missing pupil inside a bright slit on a steep turn."""
    if not (.11 < aperture < .245 and opened > aperture + .03 and span < 17 and level > 112):
        return 0.
    # A small measurement change at the end of the slit can dominate
    # the ordinary contrast score. Use the current eye as a second check.
    trust = min(_open_lid_agreement(live, index, opened), match, ease((17 - span) / 4))
    trust *= ease((aperture - .11) / .045) * ease((.245 - aperture) / .025)
    trust *= ease((opened - aperture - .03) / .07) * ease((.175 - abs(gaze - .5)) / .07)
    trust *= ease((level - 112) / 22) * ease((.23 * level - present) / 10)
    trust *= ease((240 - float(camera.max())) / 20)
    return trust * _paired_deficit(band, gaze) if trust else 0.


def _bright_opening(band, camera, centre):
    """Measure a washed-out centre while excluding corner shadows and glare."""
    level = float(band.mean())
    if not 124 < level < 207 or abs(centre - .5) >= .14:
        return 0.
    support = ease((level - 124) / 22) * ease((207 - level) / 26)
    support *= ease((230 - float(band.max())) / 24) * ease((230 - float(camera.max())) / 18)
    support *= ease((float(camera.mean()) - 110) / 18) * ease((.14 - abs(centre - .5)) / .07)
    # Probe near the measured pupil, with a wider veto for a genuine
    # off-centre iris. Keep the window continuous during a glance.
    trough = np.minimum(band[2:21], band[20:39]) - band[11:30]
    distance = np.abs(np.arange(11, 30) / 40 - centre)
    depth = float(np.max(trough * ease((.105 - distance) / .075)))
    support *= ease((.205 * level - float(trough[3:16].max())) / 10)
    return support * ease((.17 * level - depth) / 14)


def _dark_photo_eye(crop, face, eye, shading, centre, position, points, aperture, band, strength):
    """Use relative shading only when the visible eye has lost its centre."""
    i, _, _, (opened, live) = eye
    strength *= _open_lid_agreement(live, i, opened)
    strength *= ease((opened - aperture - .025) / .045) * ease((aperture - .10) / .035)
    # Ignore the dark outer corners but protect any existing central iris.
    trough = np.minimum(band[5:18], band[23:36]) - band[14:27]
    level = float(band.mean())
    camera = _eye_strip(crop, live, i)
    dim = ease((18 - float(trough.max())) / 4) * ease((8 - float(trough[4:9].max())) / 8)
    dim *= ease((level - 70) / 26) * ease((158 - level) / 30)
    strength *= max(dim, _bright_opening(band, camera, centre))
    if strength < .04:
        return face
    # The first pass sometimes darkens one side more than the other.
    # Follow the live exposure within a narrow range of the generated
    # eye. No appearance or colour from the camera enters the texture.
    exposure = float(camera.mean())
    level = float(np.clip(.94 * exposure, .93 * level, 1.16 * level))
    return _shade_opening(face, points, i, shading, centre, position, level, aperture, opened,
                          .94 * strength, dark_photo=True)


def _warm_eye_tint(tone, light, points, live, i, x, y, radius, level):
    """Limit a broad amber cast to the visible eye during iris recovery."""
    # On reopening, the pre-restoration mesh often sees a thinner slit
    # than the live lids. Use both contours and taper before the corners.
    corners = points[_ENDS[i]]
    shift = np.linalg.norm(corners - live[_ENDS[i]], axis=1).max()
    width = np.linalg.norm(corners[1] - corners[0])
    aligned = ease((.25 - shift / max(1., width)) / .10)
    if not aligned:
        return 0.
    upper, lower = (.7 * live[ids] + .3 * points[ids] for ids in _CURVES[i])
    if np.any(np.diff(upper[:, 0]) <= 0) or np.any(np.diff(lower[:, 0]) <= 0):
        return 0.
    top = np.interp(x[0], *upper.T).astype(np.float32)
    bottom = np.interp(x[0], *lower.T).astype(np.float32)
    left, right = upper[0, 0], upper[-1, 0]
    u = (x - .5 * (left + right)) / (right - left)
    v = (y - .5 * (top + bottom)) / np.maximum(.1, bottom - top)
    inside = ease((1 - np.hypot(u / .42, v / .50)) / .53)
    inside *= ease((bottom - top - .5) / .75)
    # Leave dark pupils, highlights and a naturally warm iris alone.
    # The cast must also be present across the surrounding sclera.
    blue, green, red = cv2.split(tone)
    amber = (red + green) * .5 - blue
    cast = ease((amber - .10 * light) / np.maximum(10., .075 * light))
    cast *= ease((red - green - 2) / 9) * ease((green - blue - 2) / 6)
    cast *= ease((light / max(level, 1.) - .71) / .26) * ease((245 - light) / 24)
    cast *= .68 + .32 * ease((radius - .4) / .7)
    sclera = inside * ease((radius - 1.) / .40)
    coverage = float((cast * sclera).sum() / max(1., sclera.sum()))
    return .67 * cast * inside * np.float32(aligned * ease((coverage - .25) / .35))


def profile_iris(net, crop, face, anchors, eye, irises, *, dim=None):
    """Restore missing contrast inside a washed-out, open synthetic eye."""
    if eye is None or not irises:
        return face
    i, weight, _, (opened, live) = eye
    span = anchors[1, 0] - anchors[0, 0]
    if not .21 < opened < .53 or not 9 < span < 31:
        return face
    paired = i not in irises
    reference = irises.get(1 - i if paired else i)
    if reference is None or (paired and reference.iris is None):
        return face
    probe_eye = _iris_probe(net, face, anchors[i], i)
    if span < 22:
        shading = None if paired else reference.dim
        result = _dim_iris(net, crop, face, anchors, eye, shading, dim,
                           iris=reference.iris, probe_eye=probe_eye)
        if result is not face:
            return result
    dark_photo = reference.iris is None
    if dark_photo and (reference.dim is None or span >= 20):
        return face
    camera_band = _eye_strip(crop, live, i)
    position, contrast, gaze_weight = _profile_gaze(crop, live, i, opened, span, band=camera_band)
    strength = weight * ease((opened - .21) / .07) * ease((31 - span) / 4)
    opening_weight = strength
    strength *= gaze_weight
    # The darkest dip can jump between adjacent pixel columns in a
    # turn. Use the subpixel iris landmark only if it agrees with the
    # measured dip. A glance need not wait for a previous frame.
    left, right = live[_ENDS[i]]
    if right[0] <= left[0]:
        return face
    centre = (live[468 + 5*i, 0] - left[0]) / (right[0] - left[0])
    foreshortened = ease((20 - span) / 4)
    match = ease((.16 - abs(position - centre)) / .07)
    if paired:
        # These checks all describe the same live eye. Cap the response by
        # the weakest reading instead of compounding the loss on reopening.
        strength = min(strength, match, ease((.21 - abs(position - .5)) / .07),
                       _open_lid_agreement(live, i, opened))
        strength *= ease((240 - float(camera_band.max())) / 18)
    else:
        match *= foreshortened
        if dark_photo:
            strength *= match * ease((.21 - abs(position - .5)) / .07)
    if strength < .04:
        return face
    small, synthetic = probe_eye()
    if synthetic is None or not .10 < synthetic[0] < .50:
        return face
    aperture, points = synthetic
    band = _eye_strip(face, points, i)
    if dark_photo:
        return _dark_photo_eye(crop, face, eye, reference.dim, centre, position,
                               points, aperture, band, strength)
    level = float(band[12:29].mean())
    left, right = points[_ENDS[i]]
    gaze = position + .8 * match * (centre - position)
    preserve_glint = paired
    if paired:
        # On return from profile the entire strip is visible again. Allow
        # a partially reopened eye only if there is no iris anywhere on it.
        side = ease((aperture - .15) / .08)
        front = ease((aperture - .10) / .08) * ease((8 - _iris_position(band)[1]) / 7)
        visible = foreshortened * side + (1 - foreshortened) * front
        strength = min(strength, visible) * _paired_deficit(band, gaze)
    else:
        _, present = _iris_position(band)
        # When turning back into shadow, a washed-out sclera can be dimmer
        # than a normally lit eye. Compare with the cheek just below it. Only
        # extend the correction if gaze is clear and no second iris is visible.
        bright = ease((24 - span) / 5) * ease((level - 117) / 20)
        if bright < 1 and present < 10 and contrast > 11:
            mid = (left + right) * .5
            skin = cv2.getRectSubPix(small, (13, 7), (float(mid[0]), float(mid[1] + 8)))
            cheek = cv2.mean(cv2.cvtColor(skin, cv2.COLOR_BGR2GRAY))[0]
            relative = ease((level - .64 * cheek) / max(12., cheek * .15))
            relative *= ease((level - 76) / 26) * ease((10 - present) / 7)
            bright = max(bright, relative * ease((contrast - 11) / 5))
        ordinary = bright * _iris_deficit(band, level, present, span, aperture, position)
        # The darkest part of a foreshortened eye may be the inner
        # corner. Verify contrast *at the live gaze* before accepting it
        # as a pupil. Both reflected lids must be open in this frame.
        corner = ease((17 - span) / 4) * ease((aperture - .128) / .062)
        corner *= _open_lid_agreement(live, i, opened) * match
        corner *= ease((.19 - abs(gaze - .5)) / .07) * ease((contrast - 9) / 5)
        if corner > ordinary:
            # Compare at a common exposure when the live eye and the
            # generated opening are both dim. Never boost a dark lash.
            support = ease((level - 82) / 14) * ease((115 - float(camera_band.mean())) / 15)
            probe = band * (1 + .22 * support)
            corner *= _paired_deficit(probe, gaze)
            preserve_glint = corner > ordinary
        normal = ease((aperture - .10) / .07) * max(ordinary, corner)
        narrow = _narrow_deficit(live, i, opened, span, aperture, match, gaze,
                                 camera_band, band, level, present)
        # Two nearby scans can disagree about the depth of the pupil
        # while agreeing on its position. Cap their combined contribution
        # and taper it to zero if the live measurement becomes unreliable.
        support = min(.83, 1.7 * gaze_weight)
        strength = max(strength * normal, opening_weight * narrow * support)
    if strength < .04:
        return face
    dx, dy = right - left
    width = np.hypot(dx, dy)
    top, bottom = points[_TOP[i]], points[_BOTTOM[i]]
    cx = left[0] + gaze * dx
    cy = (top[:, 1] + bottom[:, 1]).mean() * .5
    if not (10 <= width <= 24 and dx > .85*width and 16 < cx < 112 and 24 < cy < 80):
        return face
    scale = len(face) // 128
    x, y = round(cx) - 7, round(cy) - 7
    region = np.s_[y*scale:(y+15)*scale, x*scale:(x+15)*scale]
    patch = face[region]
    xx, yy = _grid(15, 15, scale)
    u = xx + np.float32(x - cx)
    v = yy + np.float32(y - cy) - u * (dy / dx)
    p, q = u / (.17 * width), v / (.19 * width)
    # If makeup or shadow hid this eye in the photo, borrow only the
    # other iris's relative tone. Never mirror the gaze, lid or catchlight.
    iris = reference.iris
    if paired:
        iris = cv2.GaussianBlur(iris, (0, 0), 4.)
    shading = cv2.remap(iris, np.float32(15 + 15*p), np.float32(15 + 15*q),
                        cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    radius = np.hypot(p, q)
    mask = ease((1.20 - radius) / .88)
    # Blend the texture with the photograph's central tone. High-frequency
    # streaks on a compressed reference can otherwise look like split pupils.
    centre = float(np.median(reference.iris[10:21, 10:21]))
    shading = .35 * shading + .65 * centre
    shading *= 1 - .23 * ease((centre - .32) / .30) * ease((.72 - radius) / .46)
    # A subpixel change in lid height should not cut a straight line
    # through the restored disc at a steep angle.
    height = np.abs(v) / (.5 * width * aperture)
    lid = ease((1.34 + .14 * foreshortened - height) / (.68 + .35 * foreshortened))
    mask *= lid
    light = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY).astype(np.float32)
    mask *= ease((light - (level - 62)) / 56)
    if preserve_glint:
        # An isolated glasses glint can be much smaller than the scan band.
        # Preserve it in both the luminance and the tint passes.
        strength = np.float32(strength) * ease((245 - light) / 22)
    result = face.copy()
    tone = patch.astype(np.float32)
    cyan = np.minimum(tone[..., 0], tone[..., 1]) - tone[..., 2]
    # Some bright outputs have a turquoise cast. Limit desaturation to
    # the same opening and leave the skin and actual lash line alone.
    tint = .78 * strength * lid * ease((cyan - 4) / 24) * ease((1.72 - radius) / .68)
    green = tone[..., 1] - np.maximum(tone[..., 2], tone[..., 0])
    fringe = .86 * foreshortened * lid * ease(green / 11) * ease((2.25 - radius) / .86)
    tint = np.maximum(tint, strength * fringe)
    warm = _warm_eye_tint(tone, light, points, live, i, xx + x, yy + y, radius, level)
    tint = np.maximum(tint, ease(strength / .58) * warm)
    tone += (light[..., None] - tone) * tint[..., None]
    # Avoid an abrupt black spot when the photograph clips the pupil to
    # the luminance floor. Use a fixed bound per photo, independent of pose.
    amount = .84 * min(1., .48 / max(.01, 1 - centre))
    result[region] = np.rint(tone * (1 - amount * strength * mask * (1 - shading))[..., None])
    return result


def profile_eye(net, crop, anchors):
    """Measure only the camera eye, independently of the restoration pass."""
    shift = anchors[2, 0] - anchors[:2, 0].mean()
    span = anchors[1, 0] - anchors[0, 0]
    weight = ease((0.85 - visibility(anchors)) / 0.45)
    if not weight or abs(shift) < 9 or not 9 <= span <= 36:
        return None
    index = int(shift < 0)
    anchor = anchors[index]
    live = _profile_measure(net, crop, anchor, index)
    # Extreme foreshortening can make an open eye look half closed.
    threshold = 0.17 + 0.087 * ease((span - 12) / 5)
    if live is None or not -0.05 <= live[0] <= 0.57:
        return None
    return index, weight, threshold, live


def _iris_rows(crop, ends, position):
    """Require a dark centre supported by several distinct camera rows."""
    left, right = ends
    dx, dy = right - left
    if dx < 8:
        return 0.
    x = left[0] + position * dx
    y = left[1] + position * dy + .08 * dx
    # Two subpixel scans can sample the same dark speck. Do not
    # interpolate vertically here. Taper the outer rows as the eye moves.
    rows = np.arange(-3, 4, dtype=np.float32) + round(y)
    cols = np.float32(x + np.float32([-.225, 0., .225]) * dx)
    u, v = np.meshgrid(cols, rows)
    strip = cv2.remap(crop, u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    gray = cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY).astype(np.float32)
    depth = np.minimum(gray[:, 0], gray[:, 2]) - gray[:, 1]
    support = ease((depth - 1.) / 3) * ease(3.5 - abs(rows - y))
    return ease((float(support.sum()) - 2) / 1.25)


def _dim_opening(crop, points, index, anchor, opened):
    """Check a low-contrast iris where absolute contrast tests are unreliable."""
    if not .22 < opened < .48:
        return 0.
    line = _eye_strip(crop, points, index)
    spread = line.std()
    if not (48 < line.mean() < 125 and 1.5 < spread < 7):
        return 0.
    # The two halves of the reflected mesh must agree on an open lid.
    axis = anchor[0] + (1 - 2 * index) * 17
    other = points.copy()
    other[:, 0] = (points[:, 0] - axis) * 1.10 + 63.5
    second = _lid_gap(other, 1 - index)
    if second is None or second <= .22 or abs(second - opened) >= .095:
        return 0.
    # Sample slightly below the lash line. A dark strip alone is not a
    # pupil: there must be lighter pixels on both sides of the minimum.
    ends = points[_ENDS[index]]
    probe = points.copy()
    width = np.linalg.norm(ends[1] - ends[0])
    probe[:, 1] += .10 * width
    position, dip = _iris_position(_eye_strip(crop, probe, index))
    confidence = ease((min(opened, second) - .22) / .035) * ease((.07 - abs(second - opened)) / .02)
    if confidence < 1 and dip > 2.5 and ends[1, 0] - ends[0, 0] >= 8:
        # Foreshortening can cause the two lid estimates to differ by
        # about a pixel. Both must be open with a corroborated iris.
        probe[:, 1] = points[:, 1] + .065 * width
        check, contrast = _iris_position(_eye_strip(crop, probe, index))
        centre = (points[468 + 5*index, 0] - ends[0, 0]) / (ends[1, 0] - ends[0, 0])
        extra = ease((min(opened, second) - .22) / .027) * ease((.095 - abs(second - opened)) / .03)
        extra *= ease((.115 - abs(check - position)) / .065) * ease((min(dip, contrast) - 2.5) / 1.5)
        extra *= ease((.18 - abs(position - centre)) / .095)
        level = float(line.mean())
        extra *= ease((level - 48) / 14) * ease((125 - level) / 14) * ease((spread - 1.5) / 1.1)
        if extra > confidence:
            confidence = max(confidence, extra * _iris_rows(crop, ends, position))
    confidence *= ease((dip - 2) / 2) * ease((dip / spread - .65) / .5)
    return float(confidence * ease((7 - spread) / 2))


def _open_signal(crop, points, index, opened):
    signal = _profile_slit(crop, points, index)
    if opened > .23 and signal < .25:
        # A glance upwards can put the iris just above the lower strip.
        _, contrast = _iris_position(_eye_strip(crop, points, index))
        signal = max(signal, .35 * ease((opened - .23) / .08) * ease((contrast - 13) / 7))
    return signal


def _eye_detail(crop, width, cx, cy):
    x, y = _grid(128, 128, 1)
    radius = width * .58
    window = np.exp(-((x - cx)**2 + ((y - cy - .08 * width) / .57)**2) / radius**2)
    detail = crop.astype(np.float32) - cv2.GaussianBlur(crop, (0, 0), float(radius * .66))
    return 5.6 * window[..., None] * detail, window


_PROFILE_DETAIL = .56


def profile_input(crop, anchors, eye, previous, dim):
    """Precondition this camera eye only after a verified false squint."""
    if eye is None or previous is None or previous.eye_contrast is None:
        return crop
    index, _, _, (opened, points) = eye
    last, gap = previous.eye_contrast
    span = anchors[1, 0] - anchors[0, 0]
    if last != index or not 9 < span < 18 or not .24 < opened < .44:
        return crop
    trust = ease((previous.rigid - .5) / .3) * ease((.065 - abs(opened - gap)) / .035)
    trust *= ease((span - 9) / 1.5) * ease((18 - span) / 4)
    trust *= ease((.44 - opened) / .06) * _open_lid_agreement(points, index, opened)
    trust *= ease((_open_signal(crop, points, index, opened) - .12) / .13)
    trust *= ease((_eye_strip(crop, points, index).mean() - 114) / 11)
    ends = points[_ENDS[index]]
    width = np.linalg.norm(ends[1] - ends[0])
    if trust < .05 or not 10 <= width <= 24:
        return crop
    cue, _ = _eye_detail(crop, width, *ends.mean(0))
    dim.contrast = index, opened
    return cv2.add(crop, np.float32(_PROFILE_DETAIL * trust) * np.clip(cue, -116, 116), dtype=cv2.CV_8U)


def _stable_brow(face, candidate, centre):
    """Reject a cue that also changes a coherent patch above the eye."""
    x, y = np.rint(centre).astype(int)
    if not (23 <= x <= 104 and 31 <= y <= 96):
        return False
    area = np.s_[y-30:y-7, x-22:x+23]
    base = cv2.cvtColor(face[area], cv2.COLOR_BGR2GRAY)
    other = cv2.cvtColor(candidate[area], cv2.COLOR_BGR2GRAY)
    change = cv2.subtract(other, base, dtype=cv2.CV_32F)
    return np.max(abs(cv2.blur(change, (5, 5))[2:-2, 2:-2])) < 18


def finish_profile_eye(net, crop, face, anchors, eye, *, history=(), reinforced=False):
    """Recheck the opening after both restoration and iris treatment."""
    index, _, _, (opened, live) = eye
    if (not .23 < opened < .44 or anchors[1, 0] - anchors[0, 0] >= 18
            or _open_lid_agreement(live, index, opened) < .5
            or _open_signal(crop, live, index, opened) < .15):
        return face
    # profile_blink already appended this frame's sample. Do not resist a
    # closing stroke or the first frame of a real reopening.
    travel = abs(opened - history[-2]) if len(history) >= 2 else 0.
    steady = ease((.05 - travel) / .035)
    if steady <= 0:
        return face
    small = cv2.resize(face, (128, 128), interpolation=cv2.INTER_AREA)
    measured = _profile_measure(net, small, anchors[index], index)
    if measured is None or not opened + .004 < measured[0] < .50:
        return face
    gap, points = measured
    ends = points[_ENDS[index]]
    width = np.linalg.norm(ends[1] - ends[0])
    if not 10 <= width <= 24:
        return face
    # The reflected points can put the hidden eye beyond the visible
    # outline. Work only on the near eye and leave its corners pinned.
    centre = (points[_TOP[index]] + points[_BOTTOM[index]]).mean(0) * .5
    if np.any(centre < 18) or np.any(centre > 109):
        return face
    excess = gap - opened - .004
    reduction = min(.24, 1.8 * excess / gap) if reinforced else min(.15, excess / gap)
    ratio = 1 - steady * reduction
    camera = _eye_strip(crop, live, index)
    rendered = _eye_strip(face, points, index)
    contrast = ease((rendered.std() - camera.std() - 4) / 11)
    contrast *= steady * ease((rendered.mean() - camera.mean() + 10) / 26) * ease(excess / .02)
    result = face.copy()
    if contrast:
        # Damp excess luminance contrast, without importing camera colour
        # or a previous frame's iris into the current eye.
        scale = face.shape[0] // 128
        radius = int(width * .5)
        mid = np.rint(centre).astype(int)
        x0, y0 = mid - [radius + 3, radius]
        x1, y1 = mid + [radius + 3, radius]
        patch = result[y0*scale:y1*scale, x0*scale:x1*scale]
        gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY).astype(np.float32)
        change = np.clip((np.float32(np.percentile(gray, 40)) - gray)
                         * np.float32(.20 * contrast), -22, 10)
        u, v = _grid(2 * radius, 2 * radius + 6, scale)
        r = np.hypot((u+x0-centre[0]) / (width*.63), (v+y0-centre[1]) / (width*.35))
        change *= ease((1. - r) / .6)
        patch[:] = cv2.add(patch, cv2.merge((change,) * 3), dtype=cv2.CV_8U)
    _reshape(result, points, index, float(ratio), 1, (1, 1), centre=.77)
    return result


def recover_profile_eye(net, crop, face, anchors, eye, render, *, dim=None):
    """Repair a false squint using only a second, same-frame synthetic eye."""
    if eye is None:
        return face
    index, _, _, (opened, points) = eye
    span = anchors[1, 0] - anchors[0, 0]
    if not (9 < span < 23 and .17 < opened <= .57):
        return face
    # A gap alone can come from foreshortening. Also require a visible iris
    # in the current frame. A real blink must stop this immediately.
    strength = ease((23 - span) / 7) * ease((span - 9) / 2) * ease((opened - .17) / .06)
    signal = _open_signal(crop, points, index, opened)
    support = ease((signal - .10) / .15)
    shadow = _dim_opening(crop, points, index, anchors[index], opened) if signal < .25 else 0.
    if shadow and dim is not None:
        shadow = dim.observe(index, opened, shadow)
    shadow = shadow if shadow > support else 0.
    strength *= max(support, shadow)
    if strength < .03:
        return face
    anchor = anchors[index]
    first = _profile_measure(net, face, anchor, index)
    if dim is not None and (first is None or not .10 < first[0] < opened + .06):
        dim.contrast = None
    if first is None or not -.05 <= first[0] < .27:
        return face
    gap, original = first
    if shadow:
        strength *= ease((.20 - gap) / .055)
    strength *= ease((opened - gap - .045) / .085) * ease((.27 - gap) / .11)
    if strength < .03:
        return face
    # A narrow dark eyelid can overwhelm the iris in the 128 px input.
    # Supply a stronger local contrast cue only to the auxiliary inference.
    ends = points[_ENDS[index]]
    width = np.linalg.norm(ends[1] - ends[0])
    if not 10 <= width <= 24:
        return face
    x, y = _grid(128, 128, 1)
    cx, cy = ends.mean(0)
    # In a steep profile, the first prediction can collapse the open eye
    # into an unusually long lash line. Expand the auxiliary input along
    # the foreshortened axis only if there is no visible generated iris.
    corners = original[_ENDS[index]]
    aspect = np.linalg.norm(corners[1] - corners[0]) / width
    # At near-profile angles a subpixel change in the projected width
    # can toggle the retry grid. Allow that uncertainty only for a large
    # live-to-synthetic deficit, still requiring an absent synthetic iris.
    steep = ease((12.5 - span) / 1.5) * ease((opened - gap - .25) / .03)
    unfold = ease((.06 - gap) / .018) * ease((aspect - 1. + .045 * steep) / .05)
    unfold *= ease((16 - span) / 1.6)
    if unfold:
        unfold *= ease((.14 - _profile_slit(face, original, index)) / .10)
    if shadow:
        # Amplifying the three channels separately creates coloured streaks.
        # Brighten the retry in luminance only, with a tighter spatial scale.
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).astype(np.float32)
        local = gray - cv2.GaussianBlur(gray, (0, 0), float(width * .22))
        patch_weight = np.exp(-((x - cx)**2 + ((y - cy - .03*width) / .56)**2) / (width * .48)**2)
        cue = np.repeat((patch_weight * (44 + 14 * local))[..., None], 3, axis=2)
        unfold = 0.
    else:
        cue, window = _eye_detail(crop, width, cx, cy)
    if unfold:
        cue += np.float32(28 * unfold) * window[..., None]
    picture = cv2.add(crop, np.clip(cue, -116, 116), dtype=cv2.CV_8U)
    if unfold:
        pivot = np.float32(anchor[0])
        factor = np.float32(1 - .31 * unfold)
        picture = cv2.remap(picture, (x - pivot) * factor + pivot, y, cv2.INTER_CUBIC,
                            borderMode=cv2.BORDER_REPLICATE)
    if shadow:
        # Give the generator more pixels across and between the eyelids.
        px, py = np.float32(anchor)
        picture = cv2.remap(picture, (x - px) * .87 + px, (y - py) * .90 + py,
                            cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    candidate = render(picture)
    if shadow:
        inward = np.float32((1 - 2 * index) * .09 * width)
        candidate = cv2.remap(candidate, (x - px + inward) / .87 + px, y, cv2.INTER_CUBIC,
                              borderMode=cv2.BORDER_REPLICATE)
    if unfold:
        # Return to the original grid and compensate for the inward shift
        # towards the nose. All corner checks run on the restored geometry.
        inward = np.float32((1 - 2 * index) * (.10 + .05 * steep) * width * unfold)
        candidate = cv2.remap(candidate, (x - pivot + inward) / factor + pivot, y, cv2.INTER_CUBIC,
                              borderMode=cv2.BORDER_REPLICATE)
    other = _profile_measure(net, candidate, anchor, index)
    if other is None or not gap < other[0] <= .57:
        return face
    recovered, landmarks = other
    uncertain = (not unfold and .09 < recovered < .16 and recovered - gap < .045
                 and opened > recovered + .075)
    if unfold or uncertain or shadow:
        # Judge gaze relative to the corners, independent of scale or position.
        iris = 468 + 5 * index
        new_ends = landmarks[_ENDS[index]]
        new_width = np.linalg.norm(new_ends[1] - new_ends[0])
        drift = np.inf
        if 8 <= new_width <= 24:
            live_axis = (points[iris] - ends.mean(0)) / width
            new_axis = (landmarks[iris] - new_ends.mean(0)) / new_width
            drift = np.linalg.norm(live_axis - new_axis)
        if shadow:
            if not np.isfinite(drift) or drift >= .20:
                return face
            strength *= ease((.20 - drift) / .04)
        if unfold:
            if not np.isfinite(drift) or drift >= .13:
                return face
            strength *= ease((.13 - drift) / (.07 - .02 * steep))
    # A displaced corner would double the lash line during the blend.
    delta = corners - landmarks[_ENDS[index]]
    shift = np.linalg.norm(delta, axis=1).max()
    # Near the displacement limit a common offset can reject a good
    # synthetic eye. Only revisit a rejected, visibly closed prediction.
    # A single moving corner or vertical lid motion is not a translation.
    if (gap < .12 and recovered > .16 and .28 * width < shift < .35 * width
            and strength * ease((.30 - shift / width) / .10) < .03):
        offset = delta.mean(axis=0)
        residual = np.linalg.norm(delta - offset, axis=1).max()
        if residual < .12 * width and abs(offset[1]) < .08 * width:
            # Move the auxiliary texture by at most 5% of the observed eye
            # width. Reapply the same corner check to the remaining error.
            offset *= min(1., .05 * width / np.linalg.norm(offset))
            shift = np.linalg.norm(delta - offset, axis=1).max()
            transform = np.eye(2, 3, dtype=np.float32)
            transform[:, 2] = offset
            candidate = cv2.warpAffine(candidate, transform, (128, 128), flags=cv2.INTER_CUBIC)
            landmarks = landmarks + offset
    evidence = ease((recovered - gap - .005) / .04)
    extra = 0.
    if (uncertain and drift < .13) or (shadow and drift < .12):
        # The pupil may reappear before the mesh registers a wider opening.
        # Require a stronger dip than the first result, agreement with live
        # gaze and a clearly wider live opening. Never relax the corner check.
        _, before = _iris_position(_eye_strip(face, original, index))
        _, after = _iris_position(_eye_strip(candidate, landmarks, index))
    if uncertain and drift < .13:
        confidence = ease((after - 8) / 5) * ease((after - before - 3) / 6)
        confidence *= ease((opened - recovered - .075) / .03) * ease((.13 - drift) / .035)
        confidence *= ease((.16 - recovered) / .02) * ease((recovered - .09) / .01)
        extra = max(0., .88 * confidence - evidence)
    if shadow and drift < .12 and evidence + extra < 1:
        # A real improvement in contrast can precede a large change in
        # gap. Do not dilute an existing pupil with a flat retry.
        support = ease((recovered - gap - .004) / .014) * ease((after - 6) / 4)
        support *= ease((after - before - 2) / 4) * ease((.12 - drift) / .05)
        support *= ease((opened - recovered - .04) / .05)
        evidence = max(evidence, support - extra)
    strength *= ease((.30 - shift / width) / .10) * (evidence + extra)
    strength *= min(1., (opened - gap) / (recovered - gap))
    if strength < .03:
        return face
    if .10 - .01 * extra < recovered < opened - .045:
        limit = .36 + .24 * extra + .12 * steep * unfold
        scale = 1 + min(limit, (opened - .04 - recovered) / recovered)
        _reshape(candidate, landmarks, index, float(scale), 1, (1, 1))
    # Retain the first prediction's lighting. Only high frequencies from the
    # second prediction enter the visible eye, never camera pixels.
    base = face.astype(np.float32)
    patch = candidate.astype(np.float32)
    low = cv2.GaussianBlur(base, (0, 0), 3.6)
    texture = patch - cv2.GaussianBlur(patch, (0, 0), 3.6)
    if unfold:
        # Restrict the expanded prediction to the lids. Reduce chroma and
        # bright detail to avoid a white patch where the iris should be.
        gray = cv2.cvtColor(texture, cv2.COLOR_BGR2GRAY)
        texture += np.float32(.35 * unfold) * (gray[..., None] - texture)
        texture -= np.float32(.5 * unfold) * np.maximum(texture, 0)
    if extra:
        # Limit bright detail over the generated iris to prevent a white flash.
        ix, iy = landmarks[iris]
        area = ease((.24 - np.hypot(x - ix, y - iy) / new_width) / .12)
        texture -= np.float32(extra) * (.12 + .65 * area[..., None]) * np.maximum(texture, 0)
    cx, cy = corners.mean(0)
    distance = np.hypot(x - cx, (y - cy) * np.float32(1.5 + .5 * unfold)) / width
    radius = np.float32(1.55 - .65 * unfold)
    fade = np.float32(.85 - .40 * unfold)
    weight = ease((radius - distance) / fade) * np.float32(strength)
    # In a steep profile the far eye can fall inside this radius. Fade
    # across the bridge, leaving the other eye's centre untouched.
    bridge = (anchors[1 - index, 0] - x) * (1 - 2 * index)
    weight *= ease((bridge - 2) / (.35 * width))
    if shadow:
        # Preserve the first prediction's chroma. Compress strong highlights
        # on the iris and shadows below the eyelid before returning detail.
        gray = cv2.cvtColor(texture, cv2.COLOR_BGR2GRAY)
        gray = 34 * np.tanh(gray / 34)
        ix, iy = landmarks[468 + 5 * index]
        iris = ease((.23 - np.hypot(x - ix, y - iy) / width) / .14)
        gray -= .40 * iris * np.maximum(gray, 0)
        lower = ease(((y - iy) / width - .08) / .14)
        gray -= .24 * lower * np.minimum(gray, 0)
        gray += cv2.cvtColor(low - base, cv2.COLOR_BGR2GRAY) / .8
        return cv2.add(face, np.repeat((.8 * gray * weight)[..., None], 3, axis=2), dtype=cv2.CV_8U)
    contrast = np.float32(.78 + .12 * unfold)
    # A useful local repair is not necessarily a good guide to the next
    # input. Reject over-open retries and weak responses that would leave
    # more than a pixel of the original deficit at a typical 14 px eye.
    expected = gap + _PROFILE_DETAIL * (recovered - gap)
    if (dim is not None and not unfold and not shadow and not uncertain
            and .10 < gap < .24 and .04 < recovered - gap and strength > .2
            and abs(opened - recovered) < .06 and abs(opened - expected) < .08
            and _eye_strip(crop, points, index).mean() >= 120
            and _stable_brow(face, candidate, ends.mean(0))):
        dim.contrast = index, opened
    return cv2.add(face, (low + contrast * texture - base) * weight[..., None], dtype=cv2.CV_8U)


def _check_closure(crop, live, anchor, index, gaps, *, span=None):
    """Cross-check ambiguous lid measurements on both halves of the same mesh."""
    a, points = live
    if not gaps or not .105 < a < .19:
        return a
    # In a deep profile, one side of the symmetric probe can understate
    # aperture. Only consider this when the last matching pose was open.
    opening = 0.
    if span is not None and span < 15 and a < .17:
        opening = ease((15 - span) / 3) * ease((gaps[-1] - .15) / .04)
        opening *= ease((a - .105) / .02)
    # Two preceding open frames and a falling lid. A narrow eye at rest
    # or a half-open eye after a blink must not be forced shut.
    low = min(gaps[-2:])
    support = ease((low - .20) / .05) * ease((low - a - .04) / .06) if len(gaps) >= 2 else 0.
    if not (support or opening):
        return a
    axis = anchor[0] + (1 - 2 * index) * 17
    other = points.copy()
    other[:, 0] = (points[:, 0] - axis) * 1.10 + 63.5
    b = _lid_gap(other, 1 - index)
    if b is None:
        return a
    ends = _ENDS[1 - index]
    other[ends] = points[ends[::-1]]
    other[ends, 0] = 2 * axis - other[ends, 0]
    corners = points[_ENDS[index]]
    width = np.linalg.norm(corners[1] - corners[0])
    if width < 8:
        return a
    dist = np.linalg.norm(other[ends] - corners, axis=1).max()
    match = ease((.30 - dist / width) / .10)
    if b > a and opening and match:
        # Require a current iris, two consistent corners and a second open
        # reading. A subpixel change can move one strip above the iris.
        opening *= match * ease((b - .14) / .03) * ease((.10 - (b - a)) / .04)
        if not opening:
            return a
        iris = max(_profile_slit(crop, points, index), _profile_slit(crop, other, 1 - index))
        return float(a + opening * ease((iris - .16) / .16) * max(0., min(.17, b, gaps[-1]) - a))
    if not -.05 <= b < min(a, .12):
        return a
    support *= match * ease((.12 - b) / .025)
    support *= ease((.19 - a) / .03) * ease((a - .105) / .025)
    if not support:
        return a
    iris = max(_profile_slit(crop, points, index), _profile_slit(crop, other, 1 - index))
    return float(a - support * ease((.12 - iris) / .10) * min(a - b, .07))


def _partial_blink(gaps, aperture):
    """Calibrate a moving lid against this view's recent open eye."""
    if len(gaps) < 2:
        return 0., 1.
    # A small eye at rest is not a blink. Require two open readings and
    # a drop below BOTH, or a clear closure in the last two readings.
    opened = min(max(gaps), .36)
    low = min(gaps[-2:])
    closing = ease((low - .25) / .06) * ease((low - aperture - .03) / .025)
    closing *= ease((aperture - .19) / .06)
    confidence = ease((opened - .235) / .065) * max(closing, ease((.14 - low) / .03))
    confidence *= ease((aperture - .105) / .045) * ease((opened - aperture - .012) / .04)
    if confidence < .01:
        return 0., 1.
    fraction = (aperture - .08) / (opened - .08)
    # The generator has already reproduced part of the reopening. Correct
    # at most half of the relative deficit instead of shutting it twice.
    return float(confidence), float(.5 * (1 + fraction))


def _slit_support(crop, points, anchor, index, aperture, signal):
    """Require agreement from both estimates of the same visible iris."""
    if signal <= .20 or aperture <= .07:
        return 0.
    axis = anchor[0] + (1 - 2 * index) * 17
    other = points.copy()
    other[:, 0] = (points[:, 0] - axis) * 1.10 + 63.5
    gap = _lid_gap(other, 1 - index)
    if gap is None or gap <= .07 or abs(gap - aperture) >= .04:
        return 0.
    ends = _ENDS[1 - index]
    other[ends] = points[ends[::-1]]
    other[ends, 0] = 2 * axis - other[ends, 0]
    corners = points[_ENDS[index]]
    width = np.linalg.norm(corners[1] - corners[0])
    if width < 8:
        return 0.
    mismatch = np.linalg.norm(other[ends] - corners, axis=1).max() / width
    iris = min(signal, _profile_slit(crop, other, 1 - index))
    return float(ease((iris - .20) / .12) * ease((.22 - mismatch) / .08)
                 * ease((.04 - abs(gap - aperture)) / .025)
                 * ease((min(aperture, gap) - .07) / .02))


def profile_blink(net, crop, face, anchors, *, measured=None, history=None):
    """Recover only missed closure on the visible eye of a turning face."""
    eye = measured.result() if measured is not None else profile_eye(net, crop, anchors)
    if eye is None:
        if history is not None:
            history.clear()
        return face
    index, weight, threshold, live = eye
    a = _check_closure(crop, live, anchors[index], index, history or (),
                       span=anchors[1, 0] - anchors[0, 0])
    support, partial = _partial_blink(history or (), a)
    # A fast downward stroke can leave a thin opening in the synthesis.
    # Distinguish it from a narrow resting eye or the start of reopening.
    closing = 0.
    if history and len(history) >= 2 and .05 < a < .14:
        closing = ease((history[-2] - .24) / .06) * ease((history[-2] - history[-1] - .02) / .055)
        closing *= ease((history[-1] - a - .02) / .07) * ease((.14 - a) / .035)
        if closing:
            closing *= ease((a - .05) / .03) * ease((.12 - _profile_slit(crop, live[1], index)) / .10)
    if history is not None:
        history.append(a)
        del history[:-4]
    if a >= threshold and not support:
        return face
    anchor = anchors[index]
    # Measure after the regular expression pass, so a blink already
    # reproduced in a three-quarter view is never applied twice.
    small = cv2.resize(face, (128, 128), interpolation=cv2.INTER_AREA)
    generated = _profile_measure(net, small, anchor, index)
    if generated is None or not 0.07 <= generated[0] <= 0.57:
        return face
    b = generated[0]
    excess = weight * ease((b - a - 0.018) / 0.07)
    strength = excess * ease((threshold - a) / (threshold - 0.087))
    ratio = 1 + strength * (np.clip((a - 0.095) / b, 0.018, 1) - 1)
    if support:
        ratio += support * (1 + excess * (partial - 1) - ratio)
    if closing and b > a + .01:
        ratio = min(ratio, 1 - weight * closing * min(.38, 1.5 * (b - a - .006) / b))
    slit = 0.
    if 0.05 < a < 0.12 and ratio < 0.35:
        # Soften ambiguous closure only. Never open an already closed eye
        # or copy a live eye into the generated image.
        confidence = ease((a - 0.05) / 0.04) * ease((0.12 - a) / 0.02)
        signal = confidence * _profile_slit(crop, live[1], index)
        ratio = max(ratio, signal)
        slit = _slit_support(crop, live[1], anchor, index, a, signal)
    if ratio >= 0.995:
        return face
    result = face.copy()
    _reshape(result, generated[1], index, float(ratio), 1, (1, 1))
    if slit:
        # A tiny iris may disappear in the warp. Only relax this frame's
        # compression when the result actually undershot the measured gap.
        small = cv2.resize(result, (128, 128), interpolation=cv2.INTER_AREA)
        check = _profile_measure(net, small, anchor, index)
        if check is not None and -.05 <= check[0] < a - .01:
            correction = slit * ease((a - .01 - check[0]) / .04)
            ratio += correction * (.46 - ratio)
            result = face.copy()
            _reshape(result, generated[1], index, float(ratio), 1, (1, 1))
    return result


def _geometry(points, anchors):
    if points.shape != (478, 2) or not np.isfinite(points).all():
        return None
    ends = points[_ENDS]
    centers = np.vstack((ends[:2].mean(axis=1), points[[1, 61, 291]]))
    if np.max(np.linalg.norm(centers - anchors, axis=1)) > 9:
        return None
    spans = ends[:, 1] - ends[:, 0]
    width = np.linalg.norm(spans, axis=1)
    if (np.any(width < [8, 8, 15]) or np.any(width > [24, 24, 46])
            or np.any(spans[:, 0] < width * 0.86)):
        return None
    normal = np.column_stack((-spans[:, 1], spans[:, 0]))
    middle = (points[_TOP] + points[_BOTTOM]) * 0.5
    deviation = np.linalg.norm(middle - ends.mean(axis=1)[:, None], axis=-1)
    if np.any(deviation > width[:, None] * 0.60):
        return None
    gaps = (points[_BOTTOM] - points[_TOP]).mean(axis=1)
    return (normal * gaps).sum(axis=1) / width**2, centers


def _eye_support(points):
    # Keep the hard geometry rejection below 8px. Taper the last two
    # valid pixels so a foreshortened far eye cannot abruptly switch off
    # the visible blink, speech conditioning and mouth correction together.
    spans = points[_ENDS[:2, 1]] - points[_ENDS[:2, 0]]
    width = np.linalg.norm(spans, axis=1).min()
    return float(ease((width - 8) / 2))


def _seam_evidence(crop, x, y, direction):
    """A closed seam should be continuous, without a tooth or dark cavity."""
    u, v = _grid(14, 20, 1)
    strip = cv2.remap(crop, x + direction * (.5 * u - 10), y + (v - 6) * .55,
                      cv2.INTER_LINEAR)
    gray = cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY)
    trough = gray.min(axis=0)
    level = max(1., float(trough.mean()))
    colour = cv2.subtract(strip[..., 2], strip[..., 1], dtype=cv2.CV_32F)
    contrast = (1.4 * trough.std() + .26 * np.ptp(gray, axis=0).max()) / level
    confidence = ease((.156 - contrast) / .026)
    confidence *= ease((float(colour.min()) - 5) / 8)
    confidence *= ease((float(gray.min()) / max(1, int(gray.max())) - .56) / .15)
    return float(confidence)


def _side_lip(net, image, x, direction, offset):
    # A frontal mesh can place its unseen mouth corner inside the cheek.
    # Estimate the visible half in a reflected view, never used for rendering.
    u, v = _grid(128, 128, 1)
    view = cv2.remap(image, x + direction * (offset - .89 * abs(u - 63.5)),
                     v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    p = measure(net, view)
    if p is None or abs(p[13, 0] - 63.5) > 5 or abs(p[14, 0] - 63.5) > 5:
        return None
    corner = .89 * (float(p[61, 0]) - 63.5) + offset
    top, bottom = float(p[13, 1]), float(p[14, 1])
    if not (-19 < corner < -6 and 79 < top <= bottom + .8 and bottom < 109):
        return None
    if not (4 < p[17, 1] - p[0, 1] < 24 and abs(p[61, 1] - p[291, 1]) < 4):
        return None
    return corner, float(p[61, 1]), (top + bottom) * .5, bottom - top


def profile_samples(net, crop, anchors, history):
    """Run camera probes serially on one mesh, preserving independent failures."""
    def probe(fn, *args):
        result = Future()
        try:
            result.set_result(fn(*args))
        except Exception as exc:
            result.set_exception(exc)
        return result

    eye = probe(profile_eye, net, crop, anchors)
    lip = probe(_live_seam, net, crop, anchors, history)
    return eye, lip


def _crease(green):
    """Rate a single, narrow valley that continues along the visible lip."""
    low = green.min(axis=0)
    high = np.minimum(green[:2].mean(axis=0), green[-2:].mean(axis=0))
    depth = high - low
    middle = green.argmin(axis=0)
    dark = green - low < .48 * depth
    if (np.max(abs(middle - 4)) > 2 or np.ptp(middle) > 2
            or dark.sum(axis=0).max() > 4
            or np.count_nonzero(dark[1:] & ~dark[:-1], axis=0).max() > 1):
        return 0.
    relative = depth / high
    return float(ease((float(relative.min()) - .029) / .035)
                 * ease((float(relative.mean()) - .055) / .04))


def _fold_evidence(crop, x, y, direction, evidence, span):
    """Check the full mouth before allowing a shorter, foreshortened crease."""
    u, v = _grid(15, 10, 1)
    strip = cv2.remap(crop, x + direction * (u - 10), y + v - 7, cv2.INTER_LINEAR)
    _, green, red = cv2.split(strip.astype(np.float32))
    inner = green[3:-3, 3:-1]
    low, peak = inner.min(axis=0), inner.max(axis=0)
    depth = peak - low
    dark = inner - low < .48 * depth
    # Reject an open cavity even when it fills the entire inner window,
    # or when a strip of enamel splits it into two separate shadows.
    outer = np.minimum(green[:2, 3:-1].mean(0), green[-2:, 3:-1].mean(0))
    split = np.count_nonzero(dark[1:] & ~dark[:-1], axis=0) > 1
    if (np.count_nonzero((dark.sum(0) > 4) & (low < .8 * peak)) >= 4
            or np.count_nonzero(split & (depth > .12 * peak)) >= 3
            or np.count_nonzero((peak < .65 * outer) | (inner[2:-2].min(0) > 1.45 * outer)) >= 4):
        return 0., False, 0.
    # A real tooth or grey occluder near the corner can be just outside
    # the short crease. Do not let a displaced measurement bypass it.
    band = green[3:-3]
    if ((red[3:-3] - band).min() < 9 or band.min() < .56 * band.max()
            or band.min() < 50 or band.max() > 230):
        return evidence, False, 0.
    # The lip may end one pixel before the shadow of the cheek. Compare
    # overlapping windows rather than accepting a broken crease.
    full = _crease(inner)
    short = _crease(band[:, 5:])
    fold = max(full, short)
    # Strong, narrow folds must not disappear just because the wider
    # scan starts to register a weak signal during an exposure change.
    if fold > 0 and (evidence < .8 or span >= 20 or (depth / peak).mean() > .26):
        return fold, True, short * (1 - full)
    return evidence, False, 0.


def _live_seam(net, crop, anchors, history):
    """Check the current camera view without changing the tracking state."""
    span = anchors[1, 0] - anchors[0, 0]
    shift = anchors[2, 0] - anchors[:2, 0].mean()
    if not (9 < span < 30 and abs(shift) > 11):
        return None
    direction = 1 if shift > 0 else -1
    x, y = map(float, anchors[4 if direction > 0 else 3])
    if not (40 < x < 90 and 81 < y < 103):
        return None
    strength = float(ease((abs(shift) - 11) / 3))
    evidence = _seam_evidence(crop, x, y, direction)
    evidence, narrow, short = _fold_evidence(crop, x, y, direction, evidence, span)
    # As the far lip comes into view the visible crease gets longer.
    # Shift the reflection axis gradually instead of cutting on the turn.
    turn = float(ease((span - 14) / 7))
    if narrow:
        strength *= float(ease((30 - span) / 7)) * (1 - .1 * turn)
    else:
        strength *= float(ease((23 - span) / 5))
    strength *= evidence
    if strength < .025:
        return None
    # Sample inside the live lip to avoid the background at the notch.
    # In the synthesis keep both protruding lips in the measuring window.
    edge = float(ease((15 - span) / 3))
    offset = 2.6 - 1.25 * turn + (.4 + .55 * short) * edge
    live = _side_lip(net, crop, x, direction, offset if narrow else -1.4)
    if live is None:
        return None
    _, end, seam, opened = live
    if narrow:
        # Verify the outer tips as well as the interior crease. This is
        # only evidence against a broad tooth band, never against speech.
        limit = 2.45 + .9 * turn + .55 * edge
        strength *= float(ease((limit - opened) / .7) * ease((3.5 - abs(seam - y)) / 1.25))
        if strength < .025 or abs(end - seam) > 3:
            return None
        return x, y, direction, live, strength, True
    # A subpixel shift can move the reflection axis into the cheek and
    # leave a false gap in an otherwise still, closed profile. Only use
    # a second view of the *current* lips, never a past mouth position.
    if (1.8 < opened < 3. and evidence > .9 and history is not None
            and abs(end - seam) <= 5 and abs(seam - y) < 4
            and history.stationary(crop, x, y, direction)):
        other = _side_lip(net, crop, x, direction, -.5)
        if (other is not None and other[3] < 1.8
                and max(abs(a - b) for a, b in zip(other[:3], live[:3])) < 1.5):
            opened = other[3]
            live = (*live[:3], opened)
    strength *= float(ease((3.15 - opened) / 1.35) * ease((6 - abs(seam - y)) / 2))
    if strength < .025 or abs(end - seam) > 5:
        return None
    return x, y, direction, live, strength, False


def _tooth_band(image, x, y, direction, rendered):
    """Locate a narrow pale ridge between two warmer lips on a closed profile."""
    corner, start, centre, gap = rendered
    # A reflected mesh sometimes spans both lips instead of the opening.
    # A large gap alone cannot distinguish this from a speaking mouth.
    if not 5 < gap < 16 or abs(start - centre) > 6:
        return rendered, 0.
    u, v = _grid(17, 9, 1)
    strip = cv2.remap(image, x + direction * (u - 7), y + v - 8, cv2.INTER_LINEAR)
    _, green, red = cv2.split(strip.astype(np.float32))
    warm = red - green
    light = green[4:-4] - np.maximum(green[:-8], green[8:])
    flank = np.minimum(warm[:-8], warm[8:])
    # Require a single band across several neighbouring columns. A
    # highlight on one lip or a bright wall at the tip is insufficient.
    evidence = ease((light - 15) / 21) * ease((flank - warm[4:-4] - 1) / 5)
    evidence *= ease((flank - 5) / 9)
    columns = evidence.max(axis=0)
    contiguous = np.minimum(np.minimum(columns[:-2], columns[1:-1]), columns[2:]).max()
    peak = float(min(cv2.mean(columns)[0], contiguous))
    support = float(ease((peak - .36) / .29))
    if support <= 0:
        return rendered, 0.
    weights = evidence * np.maximum(light, 0)
    ridge = y + float((weights * (v[4:-4] - 8)).sum() / weights.sum())
    spread = float((weights * (v[4:-4] - 8 - (ridge - y))**2).sum() / weights.sum())
    support *= float(ease((5 - abs(ridge - centre)) / 1.8) * ease((16 - gap) / 2)
                     * ease((gap - 5) / 2) * ease((5 - spread) / 2.5))
    # Move the surfaces from the visible stripe, not the low mesh
    # midpoint. Cover the inner end without stretching the lip tip.
    estimate = (min(corner - 2, -14.), ridge - 2., ridge, min(12., gap + 1.5))
    return tuple(a + support * (b - a) for a, b in zip(rendered, estimate)), support


def _lower_lip_shadow(image, x, y, direction, rendered, live, span):
    """Confirm a displaced lower lip even without a bright row of teeth."""
    corner, start, centre, gap = rendered
    # A five-point detector cannot establish contact here. Only consider
    # two measured, foreshortened mouths with a clearly different gap.
    if not (span < 17 and 2.5 < gap < 9 and gap > live[3] + .1
            and abs(centre - live[2]) < 4.5 and abs(start - centre) < 4):
        return 0.
    u, v = _grid(19, 18, 1)
    strip = cv2.remap(image, x + direction * (u - 13), y + v - 9, cv2.INTER_LINEAR)
    _, green, red = cv2.split(strip.astype(np.float32))
    # Look for a dark crease with a red, lighter surface underneath it.
    # Reject interrupted highlights and a flat shadow on the lower face.
    cheek = float(green[:6, :6].mean())
    if cheek < 45:
        return 0.
    inner = green[8:14, 8:16]
    low = inner.min(0)
    raised = green[14:17, 8:16].mean(0) - low
    warmth = (red - green)[12:17, 8:16].mean(0)
    support = ease((.80 - low / cheek) / .16) * ease((raised - 5) / 13)
    support *= ease((warmth - 14) / 10)
    run = float(np.convolve(support, np.full(5, .2), mode="valid").max())
    evidence = ease((run - .53) / .35) * ease((1.31 - float(inner.max()) / cheek) / .16)
    evidence *= ease((cheek - 45) / 12)
    evidence *= ease((gap - 2.5) / .5) * ease((gap - live[3] - .1) / .5)
    evidence *= ease((9 - gap) / 2) * ease((17 - span) / 4)
    evidence *= ease((4.5 - abs(centre - live[2])) / 1.5) * ease((4 - abs(start - centre)) / 2)
    return float(evidence)


def profile_close(net, crop, face, anchors, *, history=None, colour=None, measured=None):
    """Match a spurious opening to a visibly closed profile."""
    sample = measured.result() if measured is not None else _live_seam(net, crop, anchors, history)
    if sample is None:
        return face
    x, y, direction, live, strength, narrow = sample
    _, _, seam, opened = live
    small = cv2.resize(face, (128, 128), interpolation=cv2.INTER_AREA)
    span = anchors[1, 0] - anchors[0, 0]
    offset = 3. + 1.4 * float(ease((span - 15) / 7)) if narrow else 3.
    rendered = _side_lip(net, small, x, direction, offset)
    if rendered is None:
        return face
    regular = 0. if narrow else float(ease((11 - rendered[3]) / 1.5))
    measured_lip = rendered
    rendered, band = _tooth_band(small, x, y, direction, measured_lip)
    shadow = 0.
    if narrow and band < 1:
        # A tiny highlight must not switch off an established dark crease.
        # Measure both on the same mesh, handing off continuously to enamel.
        shadow = .85 * (1 - band) * _lower_lip_shadow(
            small, x, y, direction, measured_lip, live, span)
        if shadow > 0:
            corner, start, centre, gap = measured_lip
            target = min(-10., corner), start, centre, gap + 2.8
            band += shadow
            rendered = tuple(a + shadow / band * (b - a) for a, b in zip(rendered, target))
    corner, start, centre, gap = rendered
    strength *= float(ease((gap - 2.5) / 2.3) * ease((gap - opened - 1.3) / 2.3))
    strength *= max(band, regular) * float(ease((6 - abs(centre - seam)) / 2))
    # A marginal synthetic gap may fluctuate on a motionless, clearly
    # closed mouth. Allow the rigid tracker to smooth it before discarding
    # a weak correction, but never revive a zero or an unverified seam.
    if strength <= 0 or abs(start - centre) > 6:
        return face
    if history is not None:
        # The two gap estimates can drift in opposite directions. Bound
        # history by the live opening alone, without compounding both
        # measurement errors. At 3 px only this frame can drive closure.
        ceiling = strength if narrow else max(strength, float(ease((3. - opened) / 1.2)))
        if shadow:
            # A second uncertain measurement of the same short opening
            # can briefly halve this correction. Only keep the smoothed
            # value while the current lower surface is still supported.
            ceiling = max(strength, shadow * float(ease((3. - opened) / .30)))
        live, rendered, strength = history.smooth(direction, live, rendered, strength)
        strength = min(strength, ceiling)
    if strength < .025:
        return face
    result = _meet_lips(face, x, y, direction, live, rendered, strength, colour, band=band)
    if history is not None:
        history.sample = direction, live, rendered, strength
    return result


def _profile_lip_colour(mix, light, cheek, u, v, weight, scale, colour):
    """Limit a local blue cast using the selected photo, preserving luminance."""
    blue, red = colour
    warm = mix[..., 2] - mix[..., 1]
    cool = mix[..., 0] - mix[..., 1]
    # Insist on warm tissue in both the render and the reference. Exclude
    # highlights, the background and isolated upsampling fringes.
    region = ease((warm - 5) / 12) * ease((1.13 - light / cheek) / .24)
    region *= ease((u + 17) / 5) * ease((6.5 - u) / 3.5) * ease((10 - abs(v)) / 4)
    peak = cv2.max(cv2.max(mix[..., 0], mix[..., 1]), mix[..., 2])
    region *= weight * ease((242 - peak) / 28) * ease((210 - light) / 28)
    excess = cv2.blur(cool, (2 * scale + 1,) * 2)
    # A naturally cool lipstick must not be neutralized.
    remove = np.clip(cool - light * blue, 0, 15) * ease((excess + 4) / 8)
    remove *= .75 * ease(-blue / .09) * region
    add = np.clip(light * red * .69 - warm, 0, 16) * .30 * region
    shift = .114 * remove - .299 * add
    mix[..., 0] += shift - remove
    mix[..., 1] += shift
    mix[..., 2] += shift + add


def _profile_contact(mix, light, cheek, u, v, line, weight, scale):
    """Close a bright slit only where both adjacent surfaces are lip tissue."""
    # The seam height is constant down a column. Sample two scanlines,
    # not two more full patches. Never pull in the live person's lips.
    columns = np.arange(mix.shape[1], dtype=np.float32)[None, :]
    rows = (line[:1] + .5) * scale - .5

    def sample(side):
        return cv2.remap(mix, columns, rows + side * (1.95 * scale),
                         cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    upper, lower = sample(-1), sample(1)
    red = np.minimum(upper[..., 2] - upper[..., 1], lower[..., 2] - lower[..., 1])
    bright = np.maximum(cv2.cvtColor(upper, cv2.COLOR_BGR2GRAY),
                        cv2.cvtColor(lower, cv2.COLOR_BGR2GRAY))
    band = ease((u + 10) / 4) * ease((5 - u) / 3) * weight
    band *= ease((red + 1) / 8) * ease((cheek * 1.16 - bright) / 22)
    peak = ease((light - bright - 2) / 13) * ease((1.45 - abs(v)) / 1.25)
    mix += (.5 * (upper + lower) - mix) * (.86 * peak * band)[..., None]
    return .085 * band * np.exp(-1.35 * v**2)


def _profile_fold(mix, cheek, u, v, line, corner, weight, direction, scale):
    """Clean up a bright inner lip left behind by closing an open render."""
    # Sample the two surfaces after the warp, avoiding the contact shadow.
    # One row of coordinates suffices for each scan. Scale is 1 or 4.
    cols = np.arange(mix.shape[1], dtype=np.float32)[None, :]
    rows = (line[:1] + .5) * scale - .5

    def scan(offset):
        return cv2.remap(mix, cols, rows + offset * scale, cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REPLICATE)

    up, down = scan(-2.6), scan(5.)
    upper, lower = (cv2.cvtColor(a, cv2.COLOR_BGR2GRAY) for a in (up, down))
    tissue = np.minimum(up[..., 2] - up[..., 1], down[..., 2] - down[..., 1])
    light = cv2.cvtColor(mix, cv2.COLOR_BGR2GRAY)
    red = mix[..., 2] - mix[..., 1]
    weight = weight * ease((1.16 * cheek - light) / 14) * ease((light - 26) / 22)
    weight *= ease((243 - cv2.max(cv2.max(mix[..., 0], mix[..., 1]), mix[..., 2])) / 28)
    core = ease((tissue - 4) / 14) * ease((red - 5) / 10)
    core *= ease((u + 13) / 5) * ease((3.8 - u) / 4) * weight
    peak = light - (.23 * upper + .77 * lower)
    ridge = np.clip(peak - .5, 0, 22) * ease((peak - 1) / 6)
    ridge *= ease((5.6 - v) / 2.2) * ease((v - .15) / 1.2) * .66

    # A gray tip must be darker AND less saturated than the interior
    # of this same lip. Never sample from the wall outside the face.
    smooth = cv2.blur(mix, (2 * scale + 1,) * 2)
    step = 5 * scale * direction
    inside = np.take(smooth, np.arange(mix.shape[1]) - step, axis=1, mode="clip")
    warm = inside[..., 2] - inside[..., 1]
    deficit = cv2.cvtColor(inside, cv2.COLOR_BGR2GRAY) - light
    dark = ease((deficit - 2) / 12) * ease((warm - red - 3) / 13)
    dark *= ease((warm - 10) / 12) * ease((red - 2) / 6)
    dark *= ease((u + 2) / 4) * ease((6.8 - u) / 2) * ease((2 - v) / 3) * ease((v + 9) / 3)
    dark *= ease((cheek * 1.08 - light) / 14) * weight
    mix += np.clip(inside - mix, -24, 24) * (.9 * dark)[..., None]

    # Preserve a narrow crease, not two wide shadows. Fade a vertical
    # notch at the back corner only where it is darker than both sides.
    spread = np.clip(np.minimum(upper, lower) - light, 0, 22) * ease((abs(v) - .45) / 1.5)
    seam = light * .055 * np.exp(-((v - .3) / .62)**2)
    change = (.47 * spread - seam) * ease((5.5 - abs(v)) / 2) - ridge
    mix += (change * core)[..., None]
    shade = cv2.cvtColor(mix, cv2.COLOR_BGR2GRAY)
    blur = cv2.blur(shade, (scale + 1 + scale % 2, 2 * scale + 1))
    step = 2 * scale
    local = np.minimum(blur[:, :-2 * step], blur[:, 2 * step:])
    mask = ease((4.5 - abs(u - corner)) / 2.5) * ease((8 - abs(v)) / 3) * weight
    mask *= ease((red - 4) / 10)
    inner = np.s_[:, step:-step]
    mix[inner] += (np.clip(local - shade[inner], 0, 12) * .8 * mask[inner])[..., None]
    tint = np.clip(.48 * cheek - red, 0, 24) * ease((red - 17) / 14)
    tint *= ease((v + 6) / 4) * ease((9 - v) / 6) * weight
    mix[..., 2] += .19 * tint * ease((u + 12) / 5) * ease((3 - u) / 3)


def _corner_notch(mix, u, v, scale, weight, cheek):
    """Soften the remnant of an open smile only if both sides are brighter."""
    light = cv2.cvtColor(mix, cv2.COLOR_BGR2GRAY)
    mean = cv2.blur(mix, (2 * scale + 1,) * 2)
    cols = np.arange(mix.shape[1])
    left = np.take(mean, cols - 3 * scale, axis=1, mode="clip")
    right = np.take(mean, cols + 3 * scale, axis=1, mode="clip")
    base = cv2.cvtColor(np.minimum(left, right), cv2.COLOR_BGR2GRAY)
    red = mix[..., 2] - mix[..., 1]
    warm = np.minimum(left[..., 2] - left[..., 1], right[..., 2] - right[..., 1])
    region = ease((5 - abs(u + 8)) / 2.4) * ease((4.5 - abs(v)) / 2.5)
    region *= ease((warm - 9) / 9) * ease((.23 * cheek - red) / 15) * ease((red - 2) / 10)
    change = region * ease((base - light - 1) / 14) * weight
    change = cv2.blur(change, (scale + 1 + scale % 2,) * 2)
    mix += np.clip(.5 * (left + right) - mix, 0, 34) * (.79 * change)[..., None]


def _meet_lips(face, x, y, direction, live, rendered, strength, colour=None, *, band=0.):
    """Resample two surfaces independently so the background is not pinched into a line."""
    _, end, seam, _ = live
    corner, start, centre, gap = rendered
    z = len(face) // 128
    y0, x0 = round(y) - 21, round(x) - 22
    box = np.s_[y0*z:(y0+44)*z, x0*z:(x0+42)*z]
    patch = face[box]
    xx, yy = _grid(44, 42, z)
    u = (xx + x0 - x) * direction
    along = ease((u - corner + 1) / (1.5 - corner))
    # An edge-on lip may extend past the landmark. Keep this extra
    # reach only on a smooth field, never pull background lines inwards.
    outside = patch[13*z:33*z, (26 if direction > 0 else 12)*z:(32 if direction > 0 else 18)*z]
    texture = max(cv2.mean(cv2.absdiff(outside[:-z], outside[z:]))[:3])
    # A single transition from the lip to a wall is expected across the
    # profile. Repeated changes of direction indicate vertical stripes.
    across = cv2.mean(cv2.absdiff(outside[:, :-z], outside[:, z:]))
    change = cv2.mean(cv2.absdiff(outside[:, :z], outside[:, -z:]))
    stripes = max(total - net / 5 for total, net in zip(across[:3], change[:3]))
    reach = float(ease((17 - max(texture, stripes)) / 9))
    edge = ease((3.5 + 8 * reach - u) / (3.5 + 1.5 * reach))
    region = ease((u - corner + 4) / 9) * edge
    target = centre + max(-2.7, min(2.7, seam - centre)) * .92
    # Follow the live opening while keeping the shape of the generated
    # corner. Straightening it completely can erase a characteristic smile.
    slope = .35 * (end - seam) + .65 * (start - centre)
    line = target + max(-2.8, min(2.8, slope)) * (1 - along)
    # Follow the slight upslope from the lower lip towards its tip.
    line += .38 * ease((u + 10) / 6) - .88 * ease((u + 4) / 7)
    v = yy + y0 - line
    radius = region * ease((18 - abs(v)) / 15)
    move = start + (centre - start) * along - line
    # Clamp the influence at the perimeter even at extreme pitch.
    radius *= ease((21 - abs(yy - 21)) / 4)
    scale = ease((u + 10) / 10) * edge * ease((12 - abs(v)) / 7)
    scale *= direction * min(1., gap / 5)

    # The tip needs more travel than the inner lip. Let each surface
    # retain its thickness instead of squeezing both into the crease.
    # In the foreshortened view a short inner lip otherwise barely
    # moves. Limit the extra travel to 2.5 percent of the measured gap.
    short = float(ease((corner + 12) / 3))
    travel = gap * (.28 + .09 * ease((u + 1) / 5) + .025 * short) * along
    # The wider tooth measurement already accounts for lip thickness.
    thickness = (.022 + .013 * float(ease((8 - gap) / 2))) * (1 - band)
    move -= thickness * gap * v * ease((u + 7) / 6)

    def layer(side):
        dx = strength * scale * (.55 + .28 * side)
        dy = (move + travel * side) * radius * strength
        return cv2.remap(patch, (xx + .5 + dx) * z - .5, (yy + .5 + dy) * z - .5,
                         cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)

    top, bottom = layer(-1), layer(1)
    mix = top + (bottom - top) * ease(.5 + .5 * v)[..., None]
    # Match the local lighting and limit the contact shadow to lip tissue.
    skin = cv2.getRectSubPix(face, (6*z, 6*z),
                             ((x - direction * 14 + .5)*z - .5, (y - 7 + .5)*z - .5))
    b, g, r, _ = cv2.mean(skin)
    cheek = max(1., .114*b + .587*g + .299*r)
    # Avoid carrying a bright slit from the former mouth interior across
    # a closed crease. A specular highlight outside the fold is unaffected.
    glint = cv2.cvtColor(mix - top, cv2.COLOR_BGR2GRAY)
    gain = ease((glint - 10) / 20) * ease((3 - abs(v)) / 2)
    gain *= ease((u - corner + 1) / 5) * ease((3.5 - u) / 3.5) * strength
    mix += (top - mix) * (.87 * gain)[..., None]
    light = cv2.cvtColor(mix, cv2.COLOR_BGR2GRAY)
    area = ease((u + 16) / 6) * ease((3.5 - u) / 3.5) * ease((13 - abs(v - 1)) / 6)
    area *= strength * ease((1.17 - light / cheek) / .28) * ease((r - g - 6) / 9)
    tint = np.clip(light * min(.34, 1.15 * (r-g) / cheek) - (mix[..., 2] - mix[..., 1]), 0, 24) * area
    mix[..., 2] += .79 * tint
    mix[..., 1] -= .21 * tint
    mix[..., 0] -= .38 * tint
    lift = np.clip(.90 * cheek - light, 0, 29) * .70 * area
    shadow = np.exp(-1.02 * v**2) * area * ease((u - corner + 1) / 4) * .08
    weight = edge * strength
    contact = _profile_contact(mix, light, cheek, u, v, line - y0, weight, z)
    shadow = np.maximum(shadow, contact)
    result = face.copy()
    adjusted = (mix + lift[..., None]) * (1 - shadow[..., None])
    _profile_fold(adjusted, cheek, u, v, line - y0, corner, weight, direction, z)
    if band > 0:
        _corner_notch(adjusted, u, v, z, weight * band, cheek)
    if colour is not None:
        light = cv2.cvtColor(adjusted, cv2.COLOR_BGR2GRAY)
        _profile_lip_colour(adjusted, light, cheek, u, v, weight, z, colour)
    result[box] = np.clip(adjusted + .5, 0, 255).astype(np.uint8)
    return result


def _mouth_light(face, points):
    """Two local light estimates, behind the corners in the plane of the lips."""
    left, right = points[[61, 291]]
    span = right - left
    normal = np.array([-span[1], span[0]], np.float32)
    rows = np.linspace(-.075, .075, 5, dtype=np.float32)[:, None, None]
    offset = np.linspace(.59, .75, 8, dtype=np.float32)[None, :, None] * span
    center = (left + right) * .5 + rows * normal
    samples = np.concatenate((center - offset, center + offset), axis=0)
    if samples.min() < 2 or samples.max() > 125:
        return None
    scale = len(face) // 128
    grid = ((samples + .5) * scale - .5).astype(np.float32, copy=False)
    patch = cv2.remap(face, grid, None, cv2.INTER_LINEAR)
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY).reshape(2, -1)
    return gray.mean(axis=1, dtype=np.float32)


def _light_confidence(light):
    dark, bright = min(light), max(light)
    return float(ease((dark - 25) / 25) * ease((247 - bright) / 20)
                 * ease((dark - .35 * bright) / 25))


def _photo_lips(crop, points, anchors):
    if anchors is None or anchors.shape != (5, 2) or not np.isfinite(anchors).all():
        return None
    if points is None or _geometry(points, anchors) is None or visibility(anchors) < .7:
        return None
    light = _mouth_light(crop, points)
    if light is None or _light_confidence(light) < .5:
        return None
    values = []
    for outer, inner in zip(_OUTER_LIPS, _CURVES[2]):
        a, b = points[outer[2:7]], points[inner[3:8]]
        if (np.median(np.linalg.norm(a - b, axis=1)) < 1.35
                or np.max(np.abs(a - b)) > 12):
            return None
        # Sample the coloured part, away from teeth and the dark seam.
        grid = a + (b - a) * np.array([.13, .32, .54], np.float32)[:, None, None]
        if grid.min() < 1 or grid.max() > 126:
            return None
        pixels = cv2.remap(crop, grid.astype(np.float32, copy=False), None, cv2.INTER_LINEAR)
        values.append(pixels)
    return light.mean(), values


def photo_tone(crop, points, anchors):
    """Keep only two lip/skin ratios from the selected 128px reference."""
    samples = _photo_lips(crop, points, anchors)
    if samples is None:
        return None
    light, lips = samples
    return tuple(min(.91, float(np.median(cv2.cvtColor(pixels, cv2.COLOR_BGR2GRAY)) / light))
                 for pixels in lips)


def photo_lip_colour(crop, points, anchors):
    """Cache colour differences relative to brightness, never image pixels."""
    samples = _photo_lips(crop, points, anchors)
    if samples is None:
        return None
    ratios = []
    for pixels in samples[1]:
        patch = pixels.astype(np.float32)
        b, g, r = cv2.split(patch)
        light = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
        if not 30 < np.median(light) < 222 or np.median(r - g) < 6:
            return None
        light = np.maximum(light, 20.)
        ratios.append((np.median((b - g) / light), np.median((r - g) / light)))
    blue, red = np.mean(ratios, axis=0)
    return float(blue), min(.70, float(red))


def _beard_samples(crop, points):
    """Compare each upper lip edge and the jaw with the cheek on its own side."""
    left, right, nose, top = points[[61, 291, 2, 0]]
    if not (17 < right[0] - left[0] < 45 and 70 < nose[1] < top[1] - 3
            and 80 < top[1] < 99 and abs(left[1] - right[1]) < 7):
        return None
    # Require a broad pattern on *both* sides, away from the lips. Neither
    # one dark crease nor a normal nose shadow qualifies on its own.
    sides = np.float32([cv2.mean(crop[65:75, x:x+12])[:3] for x in (36, 81)])
    light = cv2.cvtColor(sides[None], cv2.COLOR_BGR2GRAY)
    if light.min() < 36 or light.max() > 234:
        return None
    upper = (points[[61, 291]] + nose) * .5
    upper[:, 1] = (nose[1] + top[1]) * .5 + 1
    probes = np.vstack((upper, left + [-2, -5], right + [2, -5],
                        points[[61, 291]] + [0, 11])).astype(np.float32)
    if probes.min() < 3 or probes.max() > 124:
        return None
    samples = [cv2.mean(cv2.getRectSubPix(crop, (5, 4), tuple(point)))[:3] for point in probes]
    ratios = cv2.cvtColor(np.float32(samples).reshape(3, 2, 3), cv2.COLOR_BGR2GRAY) / light
    return ratios, sides


def photo_beard_limits(crop, points, anchors):
    """Retain only confidence and a relative lower-lip shadow level."""
    if points is None or visibility(anchors) < .8 or _geometry(points, anchors) is None:
        return 0., 0.
    samples = _beard_samples(crop, points)
    if samples is None or not (84 < points[17, 1] < 115 and 42 < points[17, 0] < 86):
        return 0., 0.
    upper = samples[0][:2]
    confidence = ease((upper.min() - .5) / .20) * ease((upper.mean() - .60) / .14)
    strip = cv2.getRectSubPix(crop, (11, 5), tuple(points[17] + [0, 1.5]))
    floor = cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY).mean(axis=1).min()
    cheeks = cv2.cvtColor(samples[1][None], cv2.COLOR_BGR2GRAY).mean()
    return float(confidence), min(.67, float(floor / cheeks))


def beard_input(crop, live, anchors, limit):
    """Reduce a strong live beard prior before synthesis, never paint the output."""
    if not limit or live is None:
        return crop, 0.
    shift = abs(anchors[2, 0] - anchors[:2, 0].mean())
    if shift >= 11 or _geometry(live, anchors) is None:
        return crop, 0.
    samples = _beard_samples(crop, live)
    if samples is None:
        return crop, 0.
    ratios, skin = samples
    confidence = limit * ease((.66 - ratios[:2].max()) / .28) * ease((.71 - ratios[2].mean()) / .25)
    confidence *= ease((11 - shift) / 6) * visibility(anchors)
    if confidence <= .01:
        return crop, 0.
    # A dark covering or shadow without a distinct lip is not evidence of
    # facial hair. Leave uncertain or folded contours to the original model.
    middle = .42 * live[17] + .58 * live[14]
    blue, green, red, _ = cv2.mean(cv2.getRectSubPix(crop, (6, 2), tuple(middle)))
    confidence *= ease((red - max(blue, green) - 9) / 16)
    if confidence <= .01 or any(np.any(np.diff(live[curve, 0]) <= 0) for curve in _OUTER_LIPS):
        return crop, 0.
    left, right = live[[61, 291]]
    cx, cy = (left + right) * .5
    width = right[0] - left[0]
    y = np.arange(73, 121, dtype=np.float32)[:, None]
    x = np.arange(26, 102, dtype=np.float32)[None, :]
    top, bottom = [np.interp(x, live[c, 0], live[c, 1]).astype(np.float32) for c in _OUTER_LIPS]
    u = abs((x - cx) / width)
    # Keep the oral cavity and the seam. Fade towards the nose, cheeks
    # and chin instead of cutting a round patch out of the beard.
    outside = ease((np.maximum(top - y, y - bottom) + 1.7) / 2.9)
    outside = np.maximum(outside, ease((u - .36) / .16))
    # Never condition the central gap, even if a lip is very thin.
    outside *= ease((np.maximum(live[13, 1] - y, y - live[14, 1]) + 2 * ease((u - .3) / .14)) / 1.5)
    nose = ease((y - live[2, 1] + np.clip(u - .19, 0, .45) * 8) / 4)
    region = crop[73:121, 26:102]
    falloff = ease((1 - ((x - cx) / 36)**2 - ((y - cy + 4) / 29)**2) / .9)
    mix = np.clip((x - cx) / (width * 1.55) + .5, 0., 1.)
    target = skin[0] + (skin[1] - skin[0]) * mix[:, :, None]
    relative = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY) / cv2.cvtColor(target, cv2.COLOR_BGR2GRAY)
    weight = np.float32(confidence) * falloff * outside * nose * ease((1.04 - relative) / .44)
    result = crop.copy()
    delta = np.maximum(.96 * target - region, 0) * weight[:, :, None]
    cv2.add(region, delta, dst=result[73:121, 26:102], dtype=cv2.CV_8U)
    return result, float(confidence)


def relieve_chin_line(face, points, level, weight):
    """Ease a narrow dark ridge under the lip only after a beard mismatch."""
    x, y = points[17]
    if not level or not (48 < x < 80 and 88 < y < 112):
        return
    support = ease((y - points[14, 1] - 2) / 2) * ease((2 - abs(points[13, 1] - points[14, 1])) / 1.5)
    if not support:
        return
    scale = len(face) // 128
    u, v = _grid(32, 56, scale)
    dx = u + 36 - x
    dy = v + 84 - y
    patch = face[84*scale:116*scale, 36*scale:92*scale]
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY).astype(np.float32)
    # Require an actual local dip. A normally shaded chin or dark skin
    # should not be raised towards an absolute brightness target.
    base = cv2.blur(gray, (scale * 3 + 1, scale * 8 + 1))
    ridge = ease((base - gray - 5) / 13)
    band = ease((11 - abs(dx)) / 6) * ease((3.8 - abs(dy - 1.4)) / 2)
    cheeks = np.mean([cv2.mean(face[65*scale:75*scale, i*scale:(i+12)*scale])[:3]
                      for i in (36, 81)], axis=0, dtype=np.float32)
    light = float(cheeks @ np.float32([.114, .587, .299]))
    lift = np.clip(level * light - gray, 0, 16) * ridge * band * np.float32(weight * support)
    cv2.add(patch, cv2.cvtColor(lift, cv2.COLOR_GRAY2BGR), dst=patch, dtype=cv2.CV_8U)


def oral_profile(crop, live):
    # Two averaged light measurements, no pixels passed to the renderer.
    if live is None or live.shape != (478, 2):
        return (1.0, 1.0)
    selected = live[[13, 14, 78, 308]]
    if not np.isfinite(selected).all() or np.any(selected < 1) or np.any(selected > 126):
        return (1.0, 1.0)
    top, bottom = live[13], live[14]
    width = live[308] - live[78]
    columns = np.linspace(-0.21, 0.21, 13, dtype=np.float32)
    rows = np.array([0.18, 0.32, 0.63, 0.75], np.float32)
    grid = top + (bottom - top) * rows[:, None, None] + width * columns[None, :, None]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    light = max(cv2.mean(gray[65:75, 36:92])[0], 45)
    bands = cv2.remap(gray, grid.astype(np.float32, copy=False), None, cv2.INTER_LINEAR).reshape(2, -1).mean(axis=1)
    return tuple(map(float, bands / light))


def _speech_strength(gap, tone):
    # Avoid enhancing a closed lip seam, a broad smile or bright enamel.
    return float(ease((gap - 0.026) / 0.066) * ease((0.244 - gap) / 0.105)
                 * ease((0.70 - min(tone)) / 0.14))


def speech_input(crop, live, anchors, tone):
    """Make a faint moving gap legible to the 128px generator only.

    The untouched crop still drives registration, light matching and masking.
    Work along the lip normal, tapering displacement before the patch edges.
    """
    geometry = _geometry(live, anchors) if live is not None else None
    if geometry is None:
        return crop
    gap = geometry[0][2]
    strength = _speech_strength(gap, tone)
    # A narrow, open mouth can collapse into a line in two situations:
    # a softly lit grin relaxing, and a dim opening growing wider during
    # speech. Require actual separation across the middle in both cases.
    soft = .05 < gap < .24 and .52 < min(tone) and max(tone) < .88
    dim = .055 < gap < .39 and .22 < min(tone) and max(tone) < .56
    if soft or dim:
        eyes = geometry[1][:2]
        width = np.linalg.norm(live[291] - live[61]) / max(1., np.linalg.norm(eyes[1] - eyes[0]))
        shift = abs(anchors[2, 0] - anchors[:2, 0].mean())
        separation = (live[_BOTTOM[2], 1] - live[_TOP[2], 1]).min()
        if soft:
            support = ease((gap - .05) / .065) * ease((.24 - gap) / .078)
            support *= ease((min(tone) - .52) / .10) * ease((.88 - max(tone)) / .11)
            support *= ease((separation - 1) / 1.6) * ease((7 - shift) / 3)
            strength = max(strength, 1.40 * support * ease((1. - width) / .18))
        if dim:
            # Stop well before bright enamel. Stretching its highlights
            # in just one frame causes a visible flash on the lower lip.
            support = ease((gap - .055) / .04) * ease((.39 - gap) / .10)
            support *= ease((min(tone) - .22) / .14) * ease((.56 - max(tone)) / .07)
            support *= ease((separation - 1.3) / 1.1) * ease((7 - shift) / 3)
            strength = max(strength, 1.42 * support * ease((.88 - width) / .14))
    strength = float(strength) * visibility(anchors) * _eye_support(live)
    if not strength:
        return crop
    return _speech_patch(crop, live, strength)


def _speech_patch(crop, live, strength):
    center = (live[13] + live[14]) * 0.5
    span = live[291] - live[61]
    width = np.linalg.norm(span)
    right = span / width
    down = np.array([-right[1], right[0]], np.float32)
    x, y = _grid(48, 72, 1)
    dx, dy = x + (28 - center[0]), y + (68 - center[1])
    across = dx * right[0] + dy * right[1]
    pos = dx * down[0] + dy * down[1]
    mask = ease((0.59 - abs(across) / width) / 0.28)
    mask *= ease(np.minimum(np.minimum(x, 71 - x), np.minimum(y, 47 - y)) / 4)
    delta = -pos * (1 - 1 / (1 + 0.48 * strength)) * mask * ease((0.57 - abs(pos) / width) / 0.37)
    patch = cv2.remap(crop, x + 28 + delta * down[0], y + 68 + delta * down[1], cv2.INTER_CUBIC)
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY).astype(np.float32)
    fine = gray - cv2.GaussianBlur(gray, (11, 11), 2.2)
    lift = np.clip(fine * 1.4, -20, 35) + np.clip(95 - gray, 0, 45) * 0.48
    lift *= min(strength, 2.75) * 0.9 * mask * ease((0.40 - abs(pos) / width) / 0.24)
    result = crop.copy()
    result[68:116, 28:100] = cv2.add(patch, cv2.cvtColor(lift, cv2.COLOR_GRAY2BGR), dtype=cv2.CV_8U)
    return result


def _rendered_gap(net, image, anchors):
    points = measure(net, image)
    if points is None or _geometry(points, anchors) is None or _eye_support(points) < .8:
        return None
    dx, dy = points[291] - points[61]
    gaps = (points[_BOTTOM[2]] - points[_TOP[2]]) @ np.float32([-dy, dx]) / (dx*dx + dy*dy)
    if gaps.min() < -.04 or gaps.max() > .8:
        return None
    return float(abs(gaps).mean()), points, gaps


def _opening_support(first, trial):
    """Confidence in a retry, using the signed gap at each of three lip pairs."""
    before = np.abs(first)
    gain = trial - before
    if gain.min() <= 0:
        return 0.
    # A single displaced landmark must not turn a closed seam into a mouth.
    # For a nearly sealed first render even a doubling can be a small absolute
    # gain. Require all three pairs to agree and floor the denominator at the
    # smallest gap that the subsequent mouth reshape can use.
    absolute = ease((np.median(gain) - .008) / .004)
    growth = (trial / np.maximum(before, .005)).min()
    return float(max(absolute, ease((growth - 1.5) * 2)))


def recover_speech(net, crop, face, live, anchors, tone, render):
    """Retry only a collapsed opening. Both sides of the blend are generated."""
    if (live is None or max(tone) > .62 or visibility(anchors) < .90
            or abs(anchors[2, 0] - anchors[:2, 0].mean()) > 6):
        return face
    geometry = _geometry(live, anchors)
    if geometry is None or _eye_support(live) < .9:
        return face
    gap = geometry[0][2]
    eyes = geometry[1][:2]
    if (not .078 < gap < .235
            or np.linalg.norm(live[291] - live[61]) >= .86 * np.linalg.norm(eyes[0] - eyes[1])
            or (live[_BOTTOM[2], 1] - live[_TOP[2], 1]).min() < 1.8):
        return face
    # Stretching a sealed seam cannot recover an opening. Give the same
    # model one more view, without changing the pose or photo embedding.
    first = _rendered_gap(net, face, anchors)
    if first is None or first[0] > .018:
        return face
    strength = 2.22 + .93 * float(ease((.46 - min(tone)) / .12))
    patch = _speech_patch(crop, live, strength)
    # A dark opening can disappear consistently in the same orientation.
    # Undo the reflection before measuring and blending the new prediction.
    if max(tone) <= .4:
        second = cv2.flip(render(cv2.flip(patch, 1)), 1)
        if any(cv2.norm(second, src, cv2.NORM_INF) <= 1 for src in (patch, crop)):
            return face
    else:
        second = render(patch)
    trial = _rendered_gap(net, second, anchors)
    if trial is None or trial[0] > gap * 1.4:
        return face
    support = _opening_support(first[2], trial[2])
    if not support:
        return face
    points = trial[1]
    if np.linalg.norm((points - first[1])[[61, 291]], axis=1).max() > 6:
        return face
    center = (points[13] + points[14]) * .5
    width = np.linalg.norm(points[291] - points[61])
    x, y = _grid(128, 128, 1)
    mask = ease((.52 * width - abs(x - center[0])) / 5) * ease((7 - abs(y - center[1])) / 3.8)
    mask *= support
    return np.rint(face + (second.astype(np.float32) - face) * mask[:, :, None]).astype(np.uint8)


def soften_speech_glints(face, points, tone):
    """Reduce thin bright spikes from restoration in a dim retried mouth."""
    if points is None or max(tone) >= .42 or len(face) not in (128, 512):
        return
    center = (points[13] + points[14]) * .5
    width = np.linalg.norm(points[291] - points[61])
    scale = len(face) // 128
    patch = face[72 * scale:112 * scale, 32 * scale:96 * scale]
    x, y = _grid(40, 64, scale)
    dx, dy = x + 32 - center[0], y + 72 - center[1]
    mask = ease((.48 * width - abs(dx)) / 4) * ease((7 - abs(dy)) / 3)
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    # An even kernel would shift a broad edge by one pixel at 128px.
    kernel = np.ones((1, (3 * scale) | 1), np.uint8)
    ridge = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel)
    excess = np.clip(ridge.astype(np.float32) - 6, 0, 48)
    excess *= mask * float(ease((.42 - max(tone)) / .08)) * .85
    cv2.subtract(patch, cv2.cvtColor(excess, cv2.COLOR_GRAY2BGR), dst=patch, dtype=cv2.CV_8U)


def _ratio(live, generated, mouth, weight, tone):
    if not (-0.05 <= live <= 0.65 and 0.005 < generated <= 0.65):
        return 1.0
    if mouth:
        # Do not invent a cavity in a fully sealed mouth or turn a
        # speech transition into a hard cut.
        gain = ease((abs(live - generated) - 0.012) / 0.05)
        change = np.clip(live - generated, -0.13, 0.14) * gain
        # A near-uniform, lightly parted lip can be measured too wide.
        shadow = ease((0.74 - min(tone)) / 0.28)
        reliable = max(shadow, ease((live - 0.15) / 0.09))
        change *= 0.36 + 0.64 * reliable if change > 0 else 1
        ratio = np.clip(1 + change * 1.14 / generated, 0.32, 1.45 + 2.7 * reliable)
        # A 128px estimate can include dark lip tissue in the gap. Allow
        # a small measurement tolerance for faint enamel, not deep shadow.
        faint = ease((0.78 - tone[0]) / 0.27)
        tolerance = 0.022 * ease((tone[1] - 0.30) / 0.10) * ease((0.24 - live) / 0.07)
        need = ease((live - generated + tolerance) / 0.04)
        small = _speech_strength(live, tone) * (0.11 + 0.36 * faint)
        # With visible teeth a large multiplier stretches the enamel.
        # Limit the extra displacement and fade it out as the jaw opens.
        medium = ease((live - 0.13) / 0.10) * ease((0.42 - live) / 0.14)
        medium *= ease((0.78 - min(tone)) / 0.21)
        ratio = min(4.2, ratio + need * (small * ratio + 0.19 * medium))
        # A low-contrast opening can include dark lip tissue. Compressing
        # it by the entire measured excess can hide the teeth again.
        if ratio < 1 and .58 < min(tone) and max(tone) < .86:
            soft = ease((min(tone) - .58) / .09) * ease((.86 - max(tone)) / .10)
            soft *= ease((live - .07) / .045) * ease((.20 - live) / .05)
            ratio += .42 * soft * (1 - ratio)
    else:
        # A single gap can establish a blink, never a wide-eyed expression.
        gain = ease((0.33 - live) / 0.14) * ease((generated - live - 0.017) / 0.056)
        ratio = np.clip(1 + (live - generated - 0.053) * gain / generated, 0.008, 1)
    return float(1 + weight * (ratio - 1))


@lru_cache(maxsize=4)
def _grid(h, w, scale):
    y, x = np.indices((h * scale, w * scale), dtype=np.float32)
    return (x + 0.5) / scale - 0.5, (y + 0.5) / scale - 0.5


def _lip_rows(first, last, scale):
    # The corner mask reaches 4.7 px beyond the contours. Include a
    # half-pixel shift for the enlarged grid and round outwards.
    return slice(max(0, int((first - 76 - 5) * scale)), int((last - 76 + 6) * scale))


def _light_lips(face, points, photo, weight, closed=0.):
    """Reduce broad excess shade on the generated lip surface, in place."""
    if photo is None or weight <= .02:
        return
    light = _mouth_light(face, points)
    if light is None:
        return
    # Fade as the mesh turns edge-on. Do not interpolate folded contours.
    rows = [points[ids].T for ids in _OUTER_LIPS + _CURVES[2]]
    vertical = np.concatenate([ys for _, ys in rows])
    first, last = vertical.min(), vertical.max()
    if not (76 <= first and last <= 109):
        return
    step = min(np.diff(xs).min() for xs, _ in rows)
    weight *= float(ease((step - .02) / .65)) * _light_confidence(light)
    if weight <= .01:
        return
    scale = len(face) // 128
    patch = face[76*scale:110*scale, 32*scale:96*scale]
    gx, gy = _grid(34, 64, scale)
    x, y = gx[0] + 32, gy[:, :1] + 76
    top, bottom, upper, lower = [
        np.interp(x, xs, ys).astype(np.float32) for xs, ys in rows
    ]
    left, right = points[[61, 291], 0]
    t = (x - left) / (right - left)
    side = np.abs(2 * t - 1)
    skin = light[0] + (light[1] - light[0]) * ease(t)
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY).astype(np.float32)
    # Measure a low-frequency error, not a target colour for every pixel.
    low = cv2.GaussianBlur(gray, (4 * scale + 1,) * 2, .85 * scale)
    # Keep the full blur neighbourhood, then skip rows with zero lift.
    if scale > 1:
        active = _lip_rows(first, last, scale)
        patch, gray, low, y = (v[active] for v in (patch, gray, low, y))
    ratio = (gray * .30 + low * .70) / skin
    up = ease((y - top + 1.75) / 2.5) * ease((upper - y - .20) / 1.45)
    down = ease((bottom - y + 1.25) / 2.5) * ease((y - lower - .36) / 1.85)
    shade = np.maximum(photo[0] - ratio, 0) * up + np.maximum(photo[1] - ratio, 0) * down * .67
    # Feather past the endpoints without crossing the seam or entering the mouth.
    along = np.abs(y - (top + bottom) * .5)
    edge = ease((side - .66) / .38) * ease((1.35 - side) / .20)
    wing = edge * ease((4.7 - along) / 2.7) * ease((along - .07) / 1.2)
    outside = ease((np.maximum(upper - y, y - lower) - .1) / .9)
    shadow = np.maximum(photo[0] + .06 - ratio, 0) * wing * outside
    delta = np.maximum(shade, shadow) * ease((1.32 - side) / .25)
    relative = gray / skin
    delta *= ease((relative - .22) / .26) * ease((.98 - relative) / .15)
    # Very dark wedges can fall below the surface correction. Relieve
    # only the ends when both measurements agree the mouth is closed.
    if closed > 0:
        rim = ease((side - .54) / .31) * ease((1.24 - side) / .22)
        rim = rim * ease((3.35 - along) / 1.85)
        depth = np.maximum(.52 - relative, 0)
        rescue = rim * depth * float(closed * ease((min(photo) - .50) / .18))
        delta = np.maximum(delta, rescue * .55)
    lift = np.minimum(19, skin * delta * .86) * np.float32(weight)
    patch[:] = cv2.add(patch, cv2.merge((lift, lift * .91, lift * 1.18)), dtype=cv2.CV_8U)


def _taper_shadow(face, point, mid, trough, center, other, weight):
    """Narrow a diffuse wedge without erasing a thin, closed crease."""
    direction = mid - point
    length = np.linalg.norm(direction)
    if not 8 < length < 25:
        return
    scale = len(face) // 128
    dx, dy = direction / length
    # Probe across the crease, excluding its central line. Estimate light
    # from this end alone so a side-lit face can keep its natural slope.
    columns = np.arange(-3, 4, dtype=np.float32)[:, None]
    rows = np.float32([-6.5, -5.5, -3, -2.5, -2, 2, 2.5, 3, 5.5, 6.5])[:, None, None]
    grid = point + columns * (dx, dy) + rows * (-dy, dx)
    probes = cv2.remap(face, np.float32((grid + .5) * scale - .5), None, cv2.INTER_LINEAR)
    lum = cv2.cvtColor(probes, cv2.COLOR_BGR2GRAY)
    a, b = cv2.mean(lum[:2])[0], cv2.mean(lum[-2:])[0]
    skin = (a + b) * .5
    if not 40 < skin < 230:
        return
    # Ordinary lip colour can span a wide area too. Require either an
    # unusually dark trough for this skin or an isolated dip on just
    # this side. Leave paired knots to the seam correction below.
    deep = ease((.565 - trough / skin) / .14)
    isolated = ease((center - trough + .5) / 4) * ease(((other - center) / skin - .125) / .06)
    # If even the opposite crease is as bright as the skin here, side
    # lighting can explain the asymmetry. Still allow a very deep shadow.
    isolated *= ease((1.02 - other / skin) / .10)
    broad = 1 - cv2.mean(lum[2:-2])[0] / skin
    confidence = weight * max(deep, isolated) * ease((broad - .034) / .068)
    confidence *= ease((.4 - abs(a - b) / skin) / .22)
    if confidence < .01:
        return
    cx, cy = map(int, np.rint(point))
    patch = face[(cy-8)*scale:(cy+8)*scale, (cx-8)*scale:(cx+8)*scale]
    x, y = _grid(16, 16, scale)
    u, v = x + cx - 8 - point[0], y + cy - 8 - point[1]
    along, across = u * dx + v * dy, v * dx - u * dy
    axis = ease((5.6 + along) / 3) * ease((6.4 - along) / 4.4)
    band = ease((5.4 - abs(across)) / 2.8) * (.43 + .57 * ease((abs(across) - .18) / 1.5))
    local = skin + across * np.float32((b - a) / 12)
    deficit = np.maximum(0, .895 * local - cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY))
    lift = np.minimum(18., .77 * deficit**2 / (deficit + 7)) * axis * band * np.float32(confidence)
    cv2.add(patch, cv2.cvtColor(lift, cv2.COLOR_GRAY2BGR), dst=patch, dtype=cv2.CV_8U)


def _closed_ends(face, points, anchors, photo, closed):
    """Handle broad shadows separately from paired dark points on the seam."""
    if not closed or photo is None:
        return
    yaw = abs(anchors[2, 0] - anchors[:2, 0].mean())
    confidence = closed * ease((6 - yaw) / 3) * ease((min(photo) - .50) / .18)
    left, right = points[[61, 291]]
    mid = .5 * (points[13] + points[14])
    if (confidence < .01 or not 36 < left[0] < mid[0] < right[0] < 92
            or not 80 < mid[1] < 104 or max(abs(left[1] - mid[1]), abs(right[1] - mid[1])) > 5):
        return
    scale = len(face) // 128

    def trough(point):
        # Track the crease down each column to tolerate a sloping mouth.
        # Require support across several columns, not just one dark pixel.
        patch = cv2.getRectSubPix(face, (5 * scale,) * 2, tuple((point + .5) * scale - .5))
        gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY).astype(np.float32)
        low = cv2.blur(gray, (scale, scale)).min(axis=0)
        return np.sort(low)[:3 * scale].mean()

    level = trough(mid)
    inset = .04 * (right - left)
    low_left, low_right = trough(left + inset), trough(right - inset)
    _taper_shadow(face, left, mid, low_left, level, low_right, confidence)
    _taper_shadow(face, right, mid, low_right, level, low_left, confidence)
    brighter = max(low_left, low_right)
    # A single naturally shaded side should not trigger bilateral relief.
    confidence *= ease((level - brighter + 6) / 6)
    if confidence < .01:
        return
    x, y = _grid(12, 16, scale)
    for point in (left, right):
        cx, cy = map(int, np.rint(point))
        patch = face[(cy-6)*scale:(cy+6)*scale, (cx-8)*scale:(cx+8)*scale]
        band = ease((7 - abs(x + cx - 8 - point[0])) / 4) * ease((4 - abs(y + cy - 6 - point[1])) / 2.75)
        deficit = np.maximum(0., level + 1 - cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY).astype(np.float32))
        lift = band * np.minimum(11, deficit**2 / (deficit + 3)) * np.float32(.82 * confidence)
        cv2.add(patch, cv2.cvtColor(lift, cv2.COLOR_GRAY2BGR), dst=patch, dtype=cv2.CV_8U)


def _lip_light(patch, fraction, pos, upper, lower, scale, weight, tone, *, ratio=1.):
    """Soften short dark creases and narrow gaps bracketed by tooth highlights."""
    full = patch
    gray = cv2.cvtColor(full, cv2.COLOR_BGR2GRAY).astype(np.float32)
    # Approximate oral_profile's exposure reference on the generated
    # face. Measure above the lips before clipping rows to the opening.
    light = max(45., cv2.mean(gray[:8 * scale, 6 * scale:-6 * scale])[0])
    local = cv2.blur(gray, (10 * scale + 1, 8 * scale + 1))
    # Corner relief vanishes outside the centre band. Other corrections
    # are zero outside the current lip contours. Preserve the full blur
    # above; the horizontal closing below never crosses a row boundary.
    rows = slice(None)
    if scale > 1:
        active = (np.abs(pos) < 5.2) | ((pos > upper) & (pos < lower))
        used = np.flatnonzero(active.any(axis=1))
        if not len(used):
            return full.copy()
        rows = slice(used[0], used[-1] + 1)
        patch, gray, local = full[rows], gray[rows], local[rows]
        fraction, pos, upper, lower = fraction[rows], pos[rows], upper[rows], lower[rows]
    edge = np.minimum(fraction, 1 - fraction)
    corners = ease((0.30 - np.abs(edge)) / 0.19) * ease((5.2 - np.abs(pos)) / 3.5)
    delta = np.clip(local - gray - 6, 0, 40) * corners * 0.48
    gap = lower - upper
    if gap.max() <= .7:
        # Both the enamel and cavity weights are zero. Only the
        # corner term can contribute to the three channels.
        adjustment = cv2.merge((delta, delta - 0.10 * delta, delta + 0.22 * delta))
        result = full.copy()
        cv2.add(patch, adjustment * weight, dst=result[rows], dtype=cv2.CV_8U)
        return result
    highlight = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, np.ones((1, 4 * scale + 1), np.uint8))
    support = ease((highlight - 100) / 58) * ease((gap - 2) / 3)
    support *= ease((pos - upper) / 1.8) * ease((lower - pos) / 1.5) * ease((edge - 0.04) / 0.15)
    lift = np.clip(highlight - gray, 0, 100) * 0.55 * support
    inc = delta + lift
    # Do not stretch a narrow row of upper teeth into the shadow below.
    middle = ease((pos - upper) / 1.15) * ease((lower - pos) / 1.15)
    inside = middle * ease((edge - 0.015) / 0.15) * ease((gap - 0.7) / 1.8)
    tooth = float(ease((tone[0] - 0.25) / 0.55))
    row = (pos - upper) / np.maximum(gap, 0.1)
    # Let the upper band place the tooth edge. Moving the edge AND
    # deepening the shadow from the same lower sample caused a flash
    # as the jaw opened between two non-consecutive frames.
    lower_light = float(ease((tone[1] - .20) / .70))
    bright = float(ease((tone[0] - .72) / .24))
    cavity = ease((row - .25 * tooth - .20 * bright) / (.25 + .20 * lower_light))
    # Preserve dim enamel if both bands are similarly lit. Limit darkening
    # to the excess over a floor relative to the generated face's exposure.
    enamel = ease((.25 - (tone[0] - tone[1])) / .21) * ease((tone[1] - .30) / .30)
    cavity *= float((1 - .72 * enamel) * ease((.84 - tone[1]) / .37))
    floor = float(np.clip((tone[1] + .06) * light, 40, 180))
    deficit = np.clip(gray + lift - floor, 0, 115)
    # Keep contrast between bright tooth ridges in intermediate light.
    deficit *= 1 - .55 * lower_light * ease((gray - 125) / 100)
    shade = inside * cavity * deficit * 0.90
    # A narrow shadow that is about to be stretched can turn into a
    # broad dark stripe. Judge the width *after* reshaping. Return only
    # part of the light removed here, never brighten a naturally dark
    # pixel or a sealed mouth. Keep the ordinary shading on wide gaps.
    dim = float(ease((.50 - max(tone)) / .14))
    if dim:
        opening = gap * ratio
        narrow = ease((opening - 1.) / 1.45) * ease((10 - opening) / 4)
        limit = 12 * dim * min(1., light / 115)
        shade -= narrow * inside * cavity * np.minimum(deficit * .72, limit)
    # A shadow over enamel needs to lose the blue/green tooth tint too.
    # Keep the channels separate until the final add so each operation
    # reads contiguous planes, including on 4x restored faces.
    mix = inside * cavity * ease((gray - floor - 7) / 28)
    b, g, r = cv2.split(patch.astype(np.float32))
    blue = inc - shade + (-1 - (b - gray)) * mix
    green = inc - 0.10 * delta - shade + (-6 - (g - gray)) * mix
    red = inc + 0.22 * delta - shade + (12 - (r - gray)) * mix
    # Keep teeth warm even when sharpening produced a green colour cast.
    cast = np.clip(g - (b + r) * 0.5, 0, 12) * inside * ease((gray - 61) / 40)
    adjustment = cv2.merge((blue, green - cast * 0.8, red + cast))
    result = full.copy()
    cv2.add(patch, adjustment * weight, dst=result[rows], dtype=cv2.CV_8U)
    return result


def _lid(patch, ratio, gap, distance, scale):
    # Antialias the compressed iris, keep a soft eyelash shadow that
    # tapers towards both ends of the lid and follows its curvature.
    strength = ease((0.48 - ratio) / 0.43) * ease(gap / 3.8)
    blur = cv2.GaussianBlur(patch, (0, 0), 0.68 * scale)
    weight = strength * ease((2.2 - np.abs(distance)) / 1.35)
    gray = cv2.cvtColor(blur, cv2.COLOR_BGR2GRAY).astype(np.float32)
    shadow = np.clip((gray - 45) * 0.32, 0, 32) * np.exp(-(distance / 1.1) ** 2)
    change = cv2.subtract(blur, patch, dtype=cv2.CV_32F) - shadow[:, :, None]
    return cv2.add(patch, weight[:, :, None] * change, dtype=cv2.CV_8U)


def _blink_centre(live, generated, i, a, b, anchors):
    """Split the closing stroke between both lids in eye-local coordinates."""
    if not (.04 < a < .29 and a + .04 < b < .48):
        return .87
    span = anchors[1, 0] - anchors[0, 0]
    turn = abs(anchors[2, 0] - anchors[:2, 0].mean())
    frontal = ease((span - 28) / 5) * ease((9 - turn) / 4)
    if not frontal:
        return .87

    def lower(points):
        left, right = points[_ENDS[i]]
        axis = right - left
        down = np.array([-axis[1], axis[0]])
        return (points[_BOTTOM[i]] - left) @ down / (axis @ axis)

    rise = lower(generated) - lower(live)
    # Require the lower arc to rise together. Preserve the original
    # closing position when just one landmark moves.
    strength = frontal * ease((b - a - .04) / .06)
    strength *= ease((rise.min() - .006) / .012) * ease((.055 - np.ptp(rise)) / .03)
    strength *= ease((a - .04) / .06) * ease((.29 - a) / .05) * ease((.48 - b) / .06)
    fraction = np.clip(rise.mean() / (b - a), .13, .36)
    return float(.87 - strength * (fraction - .13))


def _reshape(result, points, index, ratio, weight, tone, *, far_blink=False, centre=.87):
    mouth = index == 2
    top, bottom = _CURVES[index]
    curve = points[top + bottom]
    start, end = curve[0], curve[len(top) - 1]
    width = np.linalg.norm(end - start)
    if width < (13 if mouth else 8):
        return
    right = (end - start) / width
    down = np.array([-right[1], right[0]], np.float32)
    u, v = (curve - start) @ right, (curve - start) @ down
    n = len(top)
    if far_blink and not mouth and ratio < .48:
        # At the outside canthus a projected upper lid sample can land on
        # the corner itself. Drop just that redundant sample, not the
        # corner. Reject larger folds and all interior reversals below.
        tip = 1 if index == 0 else n - 2
        step = u[1] - u[0] if index == 0 else u[n - 1] - u[n - 2]
        if -.125 <= step <= 0 and abs(v[tip]) < .14 * width:
            u, v = np.delete(u, tip), np.delete(v, tip)
            n -= 1
    if (np.any(np.diff(u[:n]) <= 0) or np.any(np.diff(u[n:]) <= 0)
            or np.max(np.abs(v)) > 0.55 * width):
        return
    h, w = (48, 66) if mouth else (32, 36)
    x0, y0 = map(round, (start + end) / 2 - [w / 2, h / 2])
    if not (0 <= x0 <= 128 - w and 0 <= y0 <= 128 - h):
        return
    scale = len(result) // 128
    patch = result[y0 * scale:(y0 + h) * scale, x0 * scale:(x0 + w) * scale]
    x, y = _grid(h, w, scale)
    x, y = x[:1], y[:, :1]
    dx, dy = x + (x0 - start[0]), y + (y0 - start[1])
    across = dx * right[0] + dy * right[1]
    pos = dx * down[0] + dy * down[1]
    upper = np.interp(across, u[:n], v[:n]).astype(np.float32)
    lower = np.interp(across, u[n:], v[n:]).astype(np.float32)
    gap = np.maximum(lower - upper, 0)
    if mouth:
        patch[:] = _lip_light(patch, across / width, pos, upper, lower, scale, weight, tone, ratio=ratio)
    if abs(ratio - 1) < 0.005:
        return
    # Piecewise inverse map. When blinking the upper lid does most of the
    # moving. On a brow raise the lower lid may need to move down as well.
    # Displacement is zero at the corners and falls off into nearby skin.
    center = upper + gap * (0.42 if mouth else .36 if ratio > 1 else centre)
    top_new = center + (upper - center) * ratio
    bottom_new = center + (lower - center) * ratio
    above = (upper - top_new) * ease(1 - (top_new - pos) / (width * (0.31 if mouth else 0.68)))
    below = (lower - bottom_new) * ease(1 - (pos - bottom_new) / (width * (0.35 if mouth else 0.48)))
    step = np.where(pos < top_new, above,
                    np.where(pos > bottom_new, below, (pos - center) * (1 / ratio - 1)))
    step *= ease(np.minimum(y + 0.5, h - 0.5 - y) / 3)
    step *= ease(np.minimum(x + 0.5, w - 0.5 - x) / 3)
    tx = (x + down[0] * step + 0.5) * scale - 0.5
    ty = (y + down[1] * step + 0.5) * scale - 0.5
    patch[:] = cv2.remap(patch, tx, ty, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    if mouth and ratio > 1.25:
        # A very small original gap can contain too little contrast
        # once enlarged. Keep the visible seam confined to the opening.
        depth = float(ease((0.67 - min(tone)) / 0.22) * ease((ratio - 1.25) / 1.4))
        inside = ease((pos - top_new) / 1.5) * ease((bottom_new - pos) / 1.5)
        gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY).astype(np.float32)
        shade = np.clip(gray - 42, 0, 28) * inside * depth * 0.55
        patch[:] = cv2.subtract(patch, cv2.cvtColor(shade, cv2.COLOR_GRAY2BGR), dtype=cv2.CV_8U)
    if not mouth and ratio < 0.48:
        tip = ease((0.48 - ratio) / 0.43) * ease((0.24 - abs(across / width - (0 if index == 0 else 1))) / 0.18)
        tip *= ease((4.2 - abs(pos)) / 2.9)
        soft = cv2.GaussianBlur(patch, (0, 0), 1.75 * scale)
        delta = cv2.subtract(soft, patch, dtype=cv2.CV_32F)
        patch[:] = cv2.add(patch, delta * (0.75 * tip)[:, :, None], dtype=cv2.CV_8U)
        patch[:] = _lid(patch, ratio, gap, pos - top_new, scale)


@lru_cache(maxsize=2)
def _field(scale):
    # Five smooth, overlapping regions of influence in canonical space.
    # Pin the outer skin to zero displacement to keep the matte stationary.
    y, x = np.indices((80, 80), np.float32)
    edge = np.maximum(abs(x - 39.5), abs(y - 39.5))
    mask = ease((38 - edge) / 13)
    centers = np.array([[46, 52], [82, 52], [64, 72], [50, 92], [78, 92]], np.float32)
    dist = (x[:, :, None] + 24 - centers[:, 0])**2 + (y[:, :, None] + 32 - centers[:, 1])**2
    weights = np.exp(-dist / 225)
    weights *= mask[:, :, None] / weights.sum(axis=2, keepdims=True)
    v, u = np.indices((80 * scale, 80 * scale), np.float32)
    return np.dstack((u, v)), weights.reshape(-1, 5)


def _stabilize(result, delta, weight, previous):
    # Filter only synthesis error, never screen coordinates or the eye
    # and lip gaps. At most 0.7 aligned pixels of correction per feature.
    if previous is None:
        return delta, weight
    old, confidence = previous
    residual = old - delta
    length = np.linalg.norm(residual, axis=1, keepdims=True)
    # Small independent fluctuations in the two measurements are common
    # even for a rigid translation. Do not turn that noise into motion.
    strength = float(ease((length.max() - 0.16) / 0.26))
    offset = residual * np.minimum(1, 1.4 / np.maximum(0.001, length)) * (0.5 * min(weight, confidence))
    offset *= strength
    if np.max(abs(offset)) < 0.045:
        return delta, weight
    scale = len(result) // 128
    base, weights = _field(scale)
    shift = (weights @ offset.astype(np.float32)).reshape(80, 80, 2)
    if scale > 1:
        shift = cv2.resize(shift, None, fx=scale, fy=scale)
    box = result[32 * scale:112 * scale, 24 * scale:104 * scale]
    box[:] = cv2.remap(box, base - shift * scale, None, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return delta + offset, weight


def _far_lid(ratio, index, live, generated, source, target, anchors):
    """Restore a missed two-eye blink at an oblique angle, never a guessed wink."""
    shift = anchors[2, 0] - anchors[:2, 0].mean()
    near = 1 - index
    if (index != int(shift > 0) or abs(shift) <= 8
            or not -.03 <= source[near] < .13 or not 0 <= source[index] < .29
            or not .12 < target[index] <= .60):
        return ratio
    # Yaw shortens the far eye horizontally. Dividing by that width can
    # make the remaining slit look open. Compare actual lid separation
    # using the wider eye as a common scale, only if both meshes agree.
    ends = _ENDS[:2]
    widths = np.linalg.norm(live[ends[:, 1]] - live[ends[:, 0]], axis=1)
    out = np.linalg.norm(generated[ends[:, 1]] - generated[ends[:, 0]], axis=1)
    aspect = max(widths[index] / widths[near], out[index] / out[near])
    gap = source[index] * widths[index] / widths[near]
    excess = target[index] * out[index] / out[near] - gap
    confidence = ease((.13 - source[near]) / .05) * ease((.19 - gap) / .045)
    confidence *= ease((.29 - source[index]) / .05) * ease((excess - .02) / .07)
    confidence *= ease((target[index] - source[index] - .05) / .10)
    confidence *= ease((.82 - aspect) / .13) * ease((abs(shift) - 8) / 3)
    confidence *= ease((min(widths[index], out[index]) - 8) / 1.5)
    # Taper before the far landmark vanishes. Keep the near eye, lips,
    # and any closure already present in the generated face unchanged.
    confidence *= ease(visibility(anchors) / .4)
    desired = max(.04, (gap - .075) / target[index])
    return float(ratio + confidence * min(0., desired - ratio))


def _smile_shape(points):
    """Mouth width, rise above the seam, and drop below the nose in eye spans."""
    ends = points[[61, 291]]
    eyes = points[_ENDS[:2]].mean(axis=1)
    axis = eyes[1] - eyes[0]
    span = np.linalg.norm(axis)
    if not 29 < span < 42:
        return None
    down = np.array([-axis[1], axis[0]], np.float32) / span
    seam = (points[_TOP[2]] + points[_BOTTOM[2]]).mean(axis=0) / 2
    drops = (ends - points[1]) @ down / span
    if abs(drops[0] - drops[1]) > .16:
        return None
    width = np.linalg.norm(ends[1] - ends[0])
    rise = (seam - ends.mean(axis=0)) @ down
    return float(width / span), float(rise / span), float(drops.max())


def smile_corners(face, live, generated, anchors, previous):
    """Recover lost movement of the generated lips without copying camera pixels."""
    shift = abs(anchors[2, 0] - anchors[:2, 0].mean())
    if shift >= 7:
        return None
    pose, rendered = _smile_shape(live), _smile_shape(generated)
    if pose is None or rendered is None:
        return None
    width, rise, drop = pose
    # A person's resting mouth can curve down even during a smile. For
    # small closed smiles require both a pull and a lift on this track.
    # Store three scalars only. Never carry them across a detection miss.
    gap = max(np.linalg.norm(p[13] - p[14]) for p in (live, generated))
    if gap > 4:
        previous = None
    elif (previous is None or width < previous[0]) and gap < 2.5:
        previous = pose
    subtle = 0.
    if previous is not None:
        # Once the mouth is clearly wider, rely on the two vertical cues.
        # Blinking can move the fitted eye centres and hence the denominator
        # of the relative width, even with completely stationary lips.
        subtle = ease((width - previous[0] - .028) / .067)
        subtle *= ease((rise - previous[1] - .009) / .028)
        subtle *= ease((previous[2] - drop - .019) / .05)
        subtle *= ease((4 - gap) / 2) * ease((width - .76) / .083)
    # A wide grin can already be in progress when tracking starts.
    broad = ease((width - .88) / .18) * ease((rise + .01) / .05) * ease((.71 - drop) / .11)
    strength = max(subtle, broad) * ease((7 - shift) / 4)
    if strength < .04:
        return previous
    # A generated smile can already exceed the live smile on just one
    # axis. Tolerate small mesh differences, then taper that axis to zero
    # instead of forcing a minimum extra stretch on every speaking frame.
    rise_gap = rise - rendered[1]
    width_gap = width - rendered[0]
    lift = np.clip(.92 + 6 * rise_gap, .55, 1.35) * ease((rise_gap + .07) / .05)
    pull = np.clip(.86 + 4 * width_gap, .60, 1.25) * ease((width_gap + .10) / .07)
    if lift or pull:
        _pull_corners(face, generated, float(strength * lift), float(strength * pull))
    return previous


def _pull_corners(face, points, lift, pull):
    left, right = points[[61, 291]]
    if (not 33 < left[0] < right[0] < 95 or right[0] - left[0] < 20
            or not 79 < min(left[1], right[1]) <= max(left[1], right[1]) < 106):
        return
    scale = len(face) // 128
    x, y = _grid(40, 80, scale)
    patch = face[72*scale:112*scale, 24*scale:104*scale]
    # Use one continuous displacement field. Feather each corner into
    # the cheek, leaving the centre of the seam and the nose pinned.
    t = (x + 24 - left[0]) / (right[0] - left[0])
    across = 2 * t - 1
    depth = y + 72 - (left[1] + t * (right[1] - left[1]))
    weight = ease((.79 - abs(abs(across) - 1)) / .68) * ease((11 - abs(depth)) / 9)
    weight *= ease(np.minimum(x, 79 - x) / 6) * ease(np.minimum(y, 39 - y) / 5)
    tx = (x - np.sign(across) * weight * pull + .5) * scale - .5
    dy = weight * lift
    opening = points[14, 1] - points[13, 1]
    if opening > 4:
        # Preserve aperture relative to the wider smile. Taper before
        # reaching the nose or chin and leave a sealed seam untouched.
        offset = y + 72 - .5 * (points[13, 1] + points[14, 1])
        inside = ease((.93 - abs(across)) / .43) * ease((14 - abs(offset)) / 7)
        inside *= ease(np.minimum(y, 39 - y) / 5)
        widen = min(.085, 2.8 * pull / (right[0] - left[0]))
        dy -= offset * inside * np.float32(widen * ease((opening - 4) / 4))
    ty = (y + dy + .5) * scale - .5
    patch[:] = cv2.remap(patch, tx, ty, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def _brow_glints(result, generated, anchors):
    """Soften a narrow reflection between the generated brow and upper lid."""
    span = anchors[1, 0] - anchors[0, 0]
    shift = abs(anchors[2, 0] - anchors[:2, 0].mean())
    pose = float(ease((span - 31) / 3) * ease((9 - shift) / 3))
    if not pose or result.shape not in ((128, 128, 3), (512, 512, 3)):
        return
    scale = len(result) // 128
    grid_x, grid_y = _grid(28, 33, scale)
    kernel = np.ones((2 * scale + 1, 1), np.uint8)
    for index, (upper, lower) in enumerate(_BROWS):
        curves = generated[upper], generated[lower], generated[_CURVES[index][0]]
        top, bottom, lid = curves
        left = 29 + 38 * index
        if (any(np.any(np.diff(c[:, 0]) <= 0) or c[:, 1].min() < 29 or c[:, 1].max() >= 57
                or c[0, 0] < left or c[-1, 0] >= left + 33 for c in curves)
                or not 10 < lid[-1, 0] - lid[0, 0] < 21
                or not 12 < top[-1, 0] - top[0, 0] < 32
                or np.any(bottom[:, 1] <= top[:, 1])
                or np.max(abs((lid[0] + lid[-1]) * .5 - anchors[index])) > 6):
            continue
        patch = result[29 * scale:57 * scale, left * scale:(left + 33) * scale]
        gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
        # A vertical opening rejects broad illumination and isolated edges.
        ridge = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel).astype(np.float32)
        if ridge.max() <= 20:
            continue
        x, y = grid_x[0] + left, grid_y[:, :1] + 29
        high, low, eye = (np.interp(x, *c.T).astype(np.float32) for c in curves)
        across = ease((x - lid[0, 0] + 4) / 4) * ease((lid[-1, 0] - x + 4) / 4)
        safe = across * ease((eye - y - .75) / 1.25)
        skin = safe * ease((y - low + .15) / 1.5) * ease((eye - low - 3) / 2)
        support = np.sum(ease((ridge - 12) / 24) * skin)
        if support <= 1:  # A single bright pixel cannot establish a seam.
            continue
        area = support / scale**2
        gain = pose * ease(((ridge * skin).max() - 20) / 20) * ease((area - .7) / 3)
        if gain < .005:
            continue
        peak = cv2.dilate(ridge, np.ones((scale | 1, scale | 1), np.uint8))
        strength = .66 * gain * ease((peak - 10) / 23) * skin
        excess = cv2.morphologyEx(patch, cv2.MORPH_TOPHAT, kernel).astype(np.float32)
        patch[:] = cv2.subtract(patch, np.clip(excess - 5, 0, 56) * strength[:, :, None], dtype=cv2.CV_8U)
        # Only a confirmed reflection can soften the accompanying dark split.
        brow = safe * ease((y - high + 1) / 1.6) * ease((low - y + 2) / 1.6)
        weight = .85 * gain * brow * ease((85 - gray.astype(np.float32)) / 29)
        smooth = cv2.GaussianBlur(patch, (0, 0), 1.35 * scale, sigmaY=.64 * scale)
        delta = cv2.subtract(smooth, patch, dtype=cv2.CV_32F)
        patch[:] = cv2.add(patch, np.clip(delta, -15, 17) * weight[:, :, None], dtype=cv2.CV_8U)


def _wide_eyes(live, generated, source, target, anchors):
    """Only expand real, visible eyelids during a bilateral brow raise."""
    no_change = (1., 1.)
    shift = abs(anchors[2, 0] - anchors[:2, 0].mean())
    span = anchors[1, 0] - anchors[0, 0]
    a, b = source[:2], target[:2]
    if (shift >= 6 or span <= 30 or min(a) <= .31 or max(a) > .58
            or min(b) <= .205 or min(a - b) <= .012):
        return no_change
    corners = live[_ENDS[:2]]
    axes = corners[:, 1] - corners[:, 0]
    width = np.linalg.norm(axes, axis=1)
    other = np.linalg.norm(generated[_ENDS[:2, 1]] - generated[_ENDS[:2, 0]], axis=1)
    iris = np.linalg.norm(live[[469, 474]] - live[[471, 476]], axis=1)
    if (min(width) < 11 or min(other) < 11 or min(iris) < 4 or max(iris) > 10
            or min(width) < .78 * max(width) or min(other) < .78 * max(other)):
        return no_change
    normal = np.column_stack((-axes[:, 1], axes[:, 0])) / width[:, None]
    brows = live[[[63, 105, 66], [296, 334, 293]]].mean(axis=1)
    rise = ((corners.mean(axis=1) - brows) * normal).sum(axis=1) / width
    if min(rise) < .68 or max(rise) > 1.5:
        return no_change
    # Require a deficit in both actual height and the aspect ratio. Short
    # eye corners under yaw alone must never enlarge an eye.
    height = a * width
    missing = np.minimum(height - b * other, (a - b) * other)
    strength = ease((6 - shift) / 3) * ease((span - 30) / 4)
    strength *= ease((rise.mean() - .90) / .12) * ease(((height / iris).mean() - .72) / .11)
    strength *= ease((min(a) - .31) / .045) * ease((min(b) - .205) / .045)
    strength *= ease((min(width) / max(width) - .78) / .12)
    strength *= ease((min(missing) - .16) / .36)
    extra = np.minimum(.95, missing) * ease((missing - .35) / .5)
    return 1 + strength * np.minimum(.22, extra / (b * other))


def _retarget_mouth(result, generated, anchors, tone, a, b, ratio, weight, mesh):
    """Limit over-travel and check the visible opening on large corrections."""
    # A fixed expansion limit alone can reverse motion when a wider
    # opening produces a thinner generated seam than the previous one.
    # Approach the measured ratio for large expansions. Leave some room
    # for the teeth when shrinking a small opening instead.
    if .019 < b <= .65 and .04 < a < .39:
        strength = weight * ease((a - .04) / .05) * ease((.39 - a) / .12)
        strength *= ease((.81 - min(tone)) / .22)
        expand = ease((ratio - 1.10) / .90)
        shrink = ease((.92 - ratio) / .42)
        part = .62 * expand * (np.clip(a / b, .32, 4.2) - ratio) + .22 * shrink * (1 - ratio)
        ratio = float(ratio + strength * part)

    # The pre-restoration landmarks predict geometry, not how much of
    # the gap survives shading and interpolation. Measure only when the
    # adjustment is large or shading can hide a small gap even at 1:1.
    # Never reopen a seal.
    check = 0.
    if mesh is not None and .005 < b <= .65:
        risk = ease((.44 - max(tone)) / .09) * ease((.17 - a) / .055)
        check = weight * min(ease((a - .035) / .05), ease((.38 - a) / .12),
                             ease((.81 - min(tone)) / .22), max(risk, ease((abs(ratio - 1) - .12) / .20)))
    first = result.copy() if check else result
    _reshape(first, generated, 2, ratio, weight, tone)
    if not check:
        return first
    try:
        points = measure(mesh, cv2.resize(first, (128, 128), interpolation=cv2.INTER_AREA))
    except Exception:
        # This optional pass must never disable the expression model.
        return first
    shape = _geometry(points, anchors) if points is not None else None
    if shape is None or not -.05 <= shape[0][2] <= .65:
        return first
    error = a - shape[0][2]
    change = np.clip(error / max(b, .024), -.27 * ratio, .55 * ratio)
    gain = check * ease((abs(error) - .004) / .022)
    adjusted = float(np.clip(ratio + change * gain * .72, .32, 4.2))
    if abs(adjusted - ratio) <= .006:
        return first
    # Resample the untouched mouth once, never stretch the first result.
    _reshape(result, generated, 2, adjusted, weight, tone)
    return result


def retarget(face, live, generated, anchors, tone, previous=None, photo=None, *, mesh=None):
    weight = visibility(anchors)
    if not weight or live is None or generated is None:
        return face, None
    source, target = _geometry(live, anchors), _geometry(generated, anchors)
    if source is None or target is None:
        return face, None
    weight *= min(_eye_support(live), _eye_support(generated))
    if not weight:
        return face, None
    result = face.copy()
    _brow_glints(result, generated, anchors)
    closed = ease((.069 - max(source[0][2], target[0][2])) / .045)
    _light_lips(result, generated, photo, weight, closed)
    widen = _wide_eyes(live, generated, source[0], target[0], anchors)
    for index, (a, b) in enumerate(zip(source[0], target[0])):
        ratio = _ratio(a, b, index == 2, weight, tone)
        if index == 2:
            result = _retarget_mouth(result, generated, anchors, tone, a, b, ratio, weight, mesh)
        else:
            blink = _far_lid(ratio, index, live, generated, source[0], target[0], anchors)
            if blink < .995:
                centre = _blink_centre(live, generated, index, a, b, anchors)
                _reshape(result, generated, index, blink, weight, tone,
                         far_blink=blink < ratio, centre=centre)
            elif widen[index] > 1.005:
                _reshape(result, generated, index, float(1 + weight * (widen[index] - 1)), weight, tone)
    _closed_ends(result, generated, anchors, photo, closed * weight)
    return result, _stabilize(result, target[1] - source[1], weight, previous)
