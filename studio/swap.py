# SPDX-License-Identifier: AGPL-3.0-only
"""Single-person, offline face replacement. Use one instance per video worker.

The feathered mask and cropped paste-back below adapt _get_soft_alpha and
_fast_paste_back from hacksider/Deep-Live-Cam (AGPL-3.0, contributors),
09fea18cb58980e9c60f2916ded0cb5ec7396619, modules/processors/frame/face_swapper.py.
Modified 2026-12-29 for tapered adaptive blending, local lighting, optional
restoration and fail-closed output. ONNX inference implements
the InsightFace SCRFD / ArcFace / INSwapper conventions directly. Weights
have separate terms: https://github.com/deepinsight/insightface#license
"""

from __future__ import annotations

import logging
import os
import platform
import sys
import time
from concurrent.futures import Future, ThreadPoolExecutor, wait
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np
import onnxruntime as ort

from . import contour, expression, fringe, mesh_model, stubble, temporal
from .glints import remove_glints
from .light import profile_weights
from .lip_contact import closed_contact
from .motion import DimEye, ProfileSeam, Registration, match_exposure, side_view
from .occlusion import ObscuredFace, draw_foreground, foreground
from .profile import ProfileCheck, _RESIZE_STRIPS, _one_alignment, _reduce, covered_feature
from .profile_render import (
    _far_eye, _lash_dot, _nose_motion, _profile_corner, _profile_edge, _profile_lip,
    _cheek_spot, _corner_colour, _finish_corner, _profile_chroma, _photo_socket, _under_eye,
    _closed_wing, _photo_eye_colour, _profile_cheek, _profile_eye_colour,
    _photo_nose, _profile_shadow, _profile_tip, _profile_tone, _smoothstep,
)
from .profile_model import profile_path

_LOG = logging.getLogger(__name__)
# 416 recovers more small faces in widescreen shots. The slower CPU
# fallback uses a smaller square, keeping the same confidence threshold.
_LIVE_GPU = 416
_LIVE_CPU = 320


class DetectionMiss(ValueError):
    """A transient tracking failure, never a multi-face or inference error."""


class _NoCandidate(DetectionMiss):
    """An empty detector result, distinct from a weak or ambiguous face."""


class _WeakCandidate(DetectionMiss):
    """A weak observation can veto a hold, but cannot supply an alignment."""

    def __init__(self, points):
        super().__init__("面部不清晰，请正对镜头")
        self.points = points
        self.repeated = None

    def edges(self, width, height, dx=0, dy=0):
        points = self.points - np.float32([dx, dy])
        extent = np.linalg.norm(points[3:].mean(0) - points[:2].mean(0))
        # Compare in detector coordinates, excluding letterbox padding.
        room = np.r_[points.min(0), (width-1, height-1) - points.max(0)]
        return room < .17 * extent


class _NarrowEyes(ValueError):
    """A single on-screen candidate, never sufficient for rendering."""

    def __init__(self, points):
        super().__init__("面部过小或不完整，请移近镜头")
        self.points = points


# ArcFace's five-point 112x112 alignment. INSwapper adds 8px on each side.
_ARC = np.array(
    [[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366], [41.5493, 92.3655], [70.7299, 92.2041]],
    dtype=np.float32,
)
_PROVIDERS = {
    "CUDA": "CUDAExecutionProvider",
    "CoreML": "CoreMLExecutionProvider",
    "DirectML": "DmlExecutionProvider",
    "CPU": "CPUExecutionProvider",
}


def _valid_frame(frame):
    return (isinstance(frame, np.ndarray) and frame.ndim == 3 and frame.shape[2] == 3
            and frame.dtype == np.uint8 and min(frame.shape[:2]) >= 16)


def _cast_gain(frame):
    """Estimate a common warm/cool cast, independently on each full frame."""
    if not _valid_frame(frame):
        return None
    small = cv2.resize(frame, (64, 40), interpolation=cv2.INTER_LINEAR)
    blue, green, red = cv2.mean(small)[:3]
    gray = (blue + green + red) / 3
    if not (40 < gray < 222 and .14 * gray < abs(red - blue) < .65 * gray):
        return None
    # A coloured object or mixed lighting is poor evidence of a global
    # cast. Require support in all quadrants, tapering the correction
    # as the camera adjusts its own white balance.
    if not min(blue, red) < green < max(blue, red):
        return None
    b, g, r = cv2.split(small.astype(np.float32))
    intensity = (b + g + r) / 3
    if float(intensity.std()) < 15:
        return None
    signed = (r - b) if red > blue else (b - r)
    same = (signed > .09 * intensity) & (intensity > 28) & (intensity < 243)
    support = same.reshape(2, 20, 2, 32).mean(axis=(1, 3))
    weight = _smoothstep((support.min() - .45) / .26)
    weight *= _smoothstep((support.mean() - .63) / .19)
    weight *= _smoothstep((abs(red - blue) / gray - .14) / .16)
    weight *= _smoothstep((.65 - abs(red - blue) / gray) / .17)
    if weight < .02:
        return None
    gain = np.clip(gray / np.float32([blue, green, red]), .80, 1.24)
    return 1 + weight * (gain - 1)


def _apply_gain(frame, gain):
    if gain is None:
        return frame
    table = np.arange(256)[:, None] * gain
    return cv2.LUT(frame, np.minimum(np.rint(table), 255).astype(np.uint8)[None, ...])


def _visibility_message(error, frame):
    """Explain clipped highlights on a rejected frame without overriding the rejection."""
    if not isinstance(error, (DetectionMiss, ObscuredFace)):
        return str(error)
    # A white wall behind a normally lit subject is common. Require
    # extensive clipping across all three channels and a bright centre.
    sample = cv2.resize(frame, (48, 32), interpolation=cv2.INTER_AREA)
    white = cv2.inRange(sample, (246, 246, 246), (255, 255, 255))
    if (cv2.countNonZero(white) >= .55 * white.size
            and cv2.countNonZero(white[5:27, 12:36]) >= .25 * 22 * 24):
        return "画面大面积过亮，请降低曝光或避开强光再正对镜头"
    return str(error)


def _choose_provider(name: str) -> str:
    available = ort.get_available_providers()
    key = name.lower().replace(" ", "").removesuffix("executionprovider")
    for label, ep in _PROVIDERS.items():
        if key in ("auto", label.lower(), ep.lower().removesuffix("executionprovider")) and ep in available:
            return label
    raise ValueError(f"当前电脑无法使用 {name}，请改选自动或 CPU")


def _session(path: Path, provider: str, *, live_detector=False) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.log_severity_level = 3
    opts.intra_op_num_threads = min(4, os.cpu_count() or 1)
    opts.inter_op_num_threads = 1
    # Leave CPU time for audio, GUI and camera capture between frames.
    opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
    if live_detector:
        # Both dynamic axes of buffalo_l det_10g.onnx are named '?'. A
        # static input lets CoreML compile the detector as one graph.
        opts.add_free_dimension_override_by_name("?", _LIVE_GPU)
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    eps = ["CPUExecutionProvider"]
    if provider == "CoreML":
        eps.insert(
            0,
            (
                "CoreMLExecutionProvider",
                {
                    "ModelFormat": "MLProgram",
                    "MLComputeUnits": "ALL",
                    "SpecializationStrategy": "FastPrediction",
                },
            ),
        )
    elif provider in ("CUDA", "DirectML"):
        if provider == "DirectML":
            opts.enable_mem_pattern = False
            opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        eps.insert(0, _PROVIDERS[provider])
    return ort.InferenceSession(str(path), sess_options=opts, providers=eps)


def _projection(path: Path) -> np.ndarray:
    import onnx

    model = onnx.load(path, load_external_data=False)
    for tensor in reversed(model.graph.initializer):
        if tuple(tensor.dims) == (512, 512):
            return onnx.numpy_helper.to_array(tensor).astype(np.float32)
    raise ValueError("换脸模型缺少人脸特征映射，请重新下载模型")


def _normalized(row: np.ndarray) -> np.ndarray:
    magnitude = np.linalg.norm(row)
    if not np.isfinite(magnitude) or magnitude < 1e-8:
        raise ValueError("未能提取有效人脸特征，请换一张清晰正面照")
    return row / magnitude


def _reference_gain(anchors, previous=None, *, initial_view=False):
    # Blend continuously toward stronger conditioning as the far eye
    # disappears. Require both foreshortening and a displaced nose.
    width = anchors[1, 0] - anchors[0, 0]
    shift = abs(anchors[2, 0] - anchors[:2, 0].mean())
    profile = _smoothstep((37 - width) / 20) * _smoothstep((shift - 3) / 8)
    base = float(1 + 0.25 * profile)
    # An extra boost helps at sustained, nearly full profile. Rate-limit
    # its onset. A quick pass through a side view must not carry the
    # boosted identity into the following frontal frame.
    turned = _smoothstep((22 - width) / 8) * _smoothstep((shift - 11) / 4)
    target = float(base + 0.17 * turned)
    if previous is None:
        # A new track may already be in profile. With a verified reference
        # for this side, start there instead of visibly turning into it.
        return target if initial_view else base
    gain = min(target, previous + 0.045)
    # In a sustained profile a subpixel change in apparent eye width
    # otherwise changes the descriptor on every frame. Dampen only small
    # variations inside this band, leaving fast turns and its endpoints intact.
    difference = gain - previous
    if min(gain, previous) <= 1.24 or abs(difference) >= .03:
        return gain
    steady = _smoothstep((min(gain, previous) - 1.24) / .06)
    # Release the filter before a change reaches the normal ramp rate.
    steady *= _smoothstep((.03 - abs(difference)) / .017) * _smoothstep((1.42 - gain) / .02)
    return float(gain - .72 * steady * difference)


def _steady_profile_gain(previous, crop, anchors, gain):
    """Dampen changes of the reference only for matching, stationary profiles."""
    prior = previous.gain
    if min(prior, gain) <= 1.24 or gain == prior:
        return gain
    # A pixel of far-eye jitter can radically move the projected nose.
    # Require foreshortening on the same side in both aligned crops. The
    # previous crop is used only to check motion, never to render the face.
    old = previous.rendered if previous.rendered is not None else previous.anchors
    span = max(anchors[1, 0] - anchors[0, 0], old[1, 0] - old[0, 0])
    if span >= 20 or (old[2, 0] - old[:2, 0].mean()) * (anchors[2, 0] - anchors[:2, 0].mean()) <= 0:
        return gain
    rigid = getattr(previous, "rigid", 0.)
    step = abs(gain - prior)
    # Near the end of the profile ramp a small eye-span error can push
    # the gain past the ordinary smoothing band. Require consistent motion
    # across the whole face and an almost unchanged nose before damping it.
    pulse = rigid * _smoothstep((20 - span) / 2) * _smoothstep((min(gain, prior) - 1.30) / .03)
    pulse *= _smoothstep((step - .012) / .011) * _smoothstep((.045 - step) / .015)
    if span >= 15 and not pulse:
        return gain
    # Measure the bridge and nose between the lids and mouth. A blink or
    # a moving lip alone should not cause the identity to change.
    region = np.s_[55:83, 43:87]
    now = match_exposure(previous.gray, cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY))[region]
    change = cv2.mean(cv2.absdiff(now, previous.gray[region]))[0]
    stable = _smoothstep((15 - span) / 3) * _smoothstep((1.65 - change) / .8)
    # A detector-grid crossing can change the predicted nose offset
    # without a turn. Let the matched eyes, nose and mouth arbitrate.
    tolerance = .12 + .06 * rigid
    stable *= _smoothstep((tolerance - step) / .045)
    pulse *= _smoothstep((.55 - change) / .28)
    weight = max((.84 + .10 * rigid) * stable, .65 * pulse)
    return float(gain + weight * (prior - gain))


def _turn_direction(anchors, previous, gain, views):
    """Follow a fast turn in either direction without changing feature strength."""
    width = anchors[1, 0] - anchors[0, 0]
    if width >= 28 or not views or gain >= 1.40:
        return gain
    shift = anchors[2, 0] - anchors[:2, 0].mean()
    side = 1 if shift > 0 else -1
    if side not in views or abs(shift) <= 8:
        return gain
    old = previous.rendered if previous.rendered is not None else previous.anchors
    prior = side * (old[2, 0] - old[:2, 0].mean())
    if prior <= 3:
        return gain
    # On the way back the far eye can reappear in one frame, before the
    # nose has centred. Ease out of the verified view only while both
    # measurements still indicate the same side. Never hold its strength.
    old_width = old[1, 0] - old[0, 0]
    last = previous.gain + previous.turn_lead
    if width > 20 and last > 1.30 and gain < min(previous.gain, 1.33):
        returning = _smoothstep((width - 20) / 3) * _smoothstep((width - old_width - 2) / 5)
        returning *= _smoothstep((20 - old_width) / 4) * _smoothstep((28 - width) / 3)
        returning *= _smoothstep((min(prior, abs(shift)) - 10) / 2.5)
        returning *= _smoothstep((last - 1.30) / .06)
        if returning:
            return float(gain + returning * (1.33 - gain))
    # Only catch up when the strength ramp is limiting a real turn. Leave
    # the stationary profile filter alone, even if its nose estimate jumps.
    lag = _reference_gain(anchors, initial_view=True) - gain
    if lag <= 0:
        return gain
    follow = _smoothstep((26 - width) / 8) * _smoothstep((abs(shift) - 8) / 5)
    follow *= _smoothstep((prior - 3) / 5)
    advance = lag * _smoothstep((gain - previous.gain - .03) / .015)
    # On settling, the stationary filter can reduce the strength increment.
    # Don't jump back to the front view for one frame. Never outrun the
    # current side estimate or keep a lead after strength has caught up.
    keep = min(lag, previous.turn_lead, previous.gain + previous.turn_lead - gain)
    return float(gain + follow * max(advance, keep))


def _oblique_view(anchors, direction, views):
    """Start blending before a fast turn hides the far eye.

    The tracked direction can lag the pose by several frames. Use only the
    current foreshortening and nose offset for this lower bound. Do not write
    it back into the track or change the strength of the photo descriptor.
    """
    if direction >= 1.355 or not views:
        return direction
    width = anchors[1, 0] - anchors[0, 0]
    shift = anchors[2, 0] - anchors[:2, 0].mean()
    if not (0 < width < 32 and abs(shift) > 11) or (1 if shift > 0 else -1) not in views:
        return direction
    # The photo blend occupies 1.20..1.40. Leave the final part to the
    # tracked turn so a single uncertain landmark cannot select full profile.
    turned = _smoothstep((32 - width) / 7) * _smoothstep((abs(shift) - 11) / 2)
    extent = .60 + .175 * _smoothstep((25 - width) / 8)
    return max(direction, float(1.20 + .20 * extent * turned))


def _front_agreement(latent, pair, views):
    """Verify a centred pair against both shifted photo crops once."""
    if pair is None or -1 not in views or 1 not in views:
        return 0.
    score = min(float((pair * view).sum()) for view in (views[-1], views[1]))
    similarity = float((pair * latent).sum())
    if not (.94 < similarity <= 1.001 and .86 < score <= 1.001):
        return 0.
    # Do not amplify a poor mirror or an effectively identical one.
    distance = float(np.linalg.norm(pair - latent))
    return float(_smoothstep((score - .86) / .06) * _smoothstep((similarity - .94) / .035)
                 * _smoothstep((distance - .06) / .06))


def _turn_damping(score, agreement):
    """Bound excess gain when a photo changes under its own side descriptor."""
    # A failed match is not a reliable calibration. Require both the
    # original and shifted descriptors to agree about the drift.
    if not (.50 < score < .86 and .50 < agreement < .91):
        return 0.
    support = _smoothstep((min(score, agreement) - .50) / .10)
    drift = min(_smoothstep((.86 - score) / .10), _smoothstep((.91 - agreement) / .08))
    return float(.94 * support * drift)


def _reference_input(latent, profile, gain, *, direction=None, damping=0.):
    """Ease into a two-view photo descriptor on turns, keeping front views exact."""
    direction = gain if direction is None else direction
    if profile is None or direction <= 1.20:
        return latent * gain
    weight = float(_smoothstep((direction - 1.20) / .20))
    strength = weight if gain == direction else float(_smoothstep((gain - 1.20) / .20))
    base = latent.astype(np.float32, copy=False)
    blended = _normalized(base + weight * (profile - base))
    magnitude = gain + .1 * strength
    # Do not change the pose ramp or the track. The direction may lead
    # actual gain on a fast turn, even across the 1.20 transition.
    if damping and magnitude > 1.20:
        magnitude -= damping * (magnitude - 1.20)
    return (blended * magnitude).astype(latent.dtype, copy=False)


class _ClosedPhoto(NamedTuple):
    amount: float
    front: np.ndarray
    turn: np.ndarray

    def apply(self, reference, view):
        # Amplifying a shut eye in the photo can overpower a clearly
        # open live eye. Retain the original pose ramp and its timing.
        mix = _smoothstep((view - 1.24) / .16)
        target = _normalized(self.front + mix * (self.turn - self.front))
        base = reference.astype(np.float32, copy=False)
        return (base + self.amount * (target - base)).astype(reference.dtype, copy=False)

    def retry(self, reference):
        # This vector is only used for the same-frame eyelid recovery.
        direction = _normalized(reference.astype(np.float32, copy=False))
        return (reference + self.amount * (.83 * direction - reference)).astype(reference.dtype)


def _closed_photo(mesh, anchors, pair, views):
    """Re-centre a side portrait with shut lids, using its own verified crops."""
    gap = expression._photo_opening(mesh, anchors)
    if gap is None or gap >= .15 or pair is None or -1 not in views or 1 not in views:
        return None
    span = anchors[1, 0] - anchors[0, 0]
    shift = anchors[2, 0] - anchors[:2, 0].mean()
    if not 10 < span < 48:
        return None
    # The nose lies off centre on an oblique still. Pick the sampling
    # offset that brings it back towards the middle, independent of which
    # way the performer turns. The still may itself be mirrored.
    side = -1 if shift > 0 else 1
    near, far = views[side], views[-side]
    amount = _smoothstep((.15 - gap) / .065)
    amount *= _smoothstep((abs(shift) / span - .18) / .22)
    agreement = min(float((pair * near).sum()), float((pair * far).sum()))
    amount *= _smoothstep((agreement - .86) / .06)
    if not .01 <= amount <= 1:
        return None
    turn = _normalized(pair + np.float32(.82) * (near - far))
    if (turn * pair).sum() < .86:
        return None
    return _ClosedPhoto(float(amount), near, turn)


def _eye_reference(reference, latent, profile, gain, view, damping, shading):
    """Retain contrast in the existing eye retry for a shadowed photo."""
    if (damping <= .25 or profile is None or view <= 1.20 or gain <= 1.20
            or shading is None or shading.iris is not None or shading.dim is None):
        return reference
    # A dark photograph may provide lid shading but no isolated iris.
    # Strong attenuation can also remove that eye's fine detail. Restore
    # at most half the omitted strength only in the second eye prediction.
    weight = .5 * float(_smoothstep((damping - .25) / .60))
    original = _reference_input(latent, profile, gain, direction=view)
    return (reference + weight * (original - reference)).astype(reference.dtype, copy=False)


def _turn_strength(previous, anchors, crop, gain):
    """Keep photo conditioning during rapid turns through a near-frontal view."""
    # The ordinary profile ramp is weakest just as the nose crosses centre.
    # Use pose change in aligned coordinates, never screen velocity. Don't
    # accumulate the correction, reuse a past direction or amplify a profile.
    span = anchors[1, 0] - anchors[0, 0]
    if previous is None or span <= 19 or gain >= 1.22 or previous.rigid >= .5:
        return 0.
    old = previous.anchors
    shift = anchors[2, 0] - anchors[:2, 0].mean()
    prior = old[2, 0] - old[:2, 0].mean()
    step = max(abs(shift - prior), abs(span - (old[1, 0] - old[0, 0])))
    if not 2.5 < step < 16:
        return 0.
    # A hidden eye can jump even on a still face. Require change around the
    # nose as well, excluding blinking lids, speech and uniform exposure.
    region = np.s_[61:81, 43:85]
    gray = cv2.cvtColor(crop[region], cv2.COLOR_BGR2GRAY)
    difference = cv2.subtract(gray, previous.gray[region], dtype=cv2.CV_32F)
    contrast = cv2.meanStdDev(difference)[1][0, 0]
    weight = _smoothstep((step - 2.5) / 2.5) * _smoothstep((16 - step) / 4)
    weight *= _smoothstep((span - 19) / 11) * _smoothstep((1.22 - gain) / .15)
    return float(.10 * weight * _smoothstep((contrast - 2) / 4))


def _profile_zoom(anchors):
    """Give a foreshortened face more of the generator's 128 px grid."""
    width = anchors[1, 0] - anchors[0, 0]
    shift = abs(anchors[2, 0] - anchors[:2, 0].mean())
    if not 0 < width < 31 or shift <= 6:
        return None
    weight = _smoothstep((31 - width) / 11) * _smoothstep((shift - 6) / 6)
    if weight < .01:
        return None
    z = .08 * weight
    return np.float32([[1 + z, 0, -64 * z], [0, 1 + z, -68 * z]])


def _align(frame: np.ndarray, points: np.ndarray, size: int):
    """Least-squares similarity transform, without an extra scikit-image install."""
    target = _ARC if size == 112 else _ARC + [8, 0]
    center = points.mean(axis=0)
    src = points - center
    dest = target - target.mean(axis=0)
    scale = float(np.sum(src * src))
    if not np.isfinite(scale) or scale < 1:
        raise DetectionMiss("面部位置不稳定，请正对镜头")
    a = np.sum(src * dest) / scale
    b = np.sum(src[:, 0] * dest[:, 1] - src[:, 1] * dest[:, 0]) / scale
    linear = np.array([[a, -b], [b, a]])
    matrix = np.column_stack((linear, target.mean(axis=0) - linear @ center))
    projected = src @ linear.T
    error = np.mean((projected - dest) ** 2)
    if not np.isfinite(matrix).all() or not (
        error <= 50 or (size == 128 and error <= 84 and side_view(projected))
    ):
        raise DetectionMiss("面部角度过大或被遮挡，请正对镜头")
    return _sample(frame, matrix, size), matrix


def _rolled_clipping(aligned, matrix, gaps, lip_gap, height, eye_top):
    """Look for displaced landmarks as a tilted face leaves the frame."""
    dx, dy = matrix[0, :2]
    left, right, nose, lip_l, lip_r = aligned
    eyes = (left + right) / 2
    scale = np.hypot(dx, dy)
    # A cropped eye can flip the fit upside down. Require a second
    # inconsistency: the nose has moved into the upper third.
    depth = nose[1] - eyes[1]
    lower = (lip_l[1] + lip_r[1]) / 2 - nose[1]
    compressed = 2 * depth < lower
    if dx < 0 and gaps[:2].min() < 30 and compressed:
        return True
    if 2 * abs(dy) < scale:
        return False
    # After 30 degrees of roll, compare the slopes of the two aligned
    # pairs in the direction of the camera's lower edge. At the top,
    # a pushed-in eye can make both pairs tilt back towards the forehead.
    down = np.sign(dy)
    eye_tilt = down * (right[1] - left[1])
    lip_tilt = down * (lip_r[1] - lip_l[1])
    shear = eye_tilt + lip_tilt
    top = eye_top * scale
    if top < 42 and shear < -3 and (compressed or top < 10):
        return True
    # The same displaced eye can stretch the upper face instead. The
    # mouth must tilt back too, otherwise this can be ordinary pitch.
    if (top < 42 and abs(dy) > abs(dx) and lip_tilt < -3
            and shear < -.25 * height and lower < .8 * depth):
        return True
    # At over 60 degrees, either eye or lip can be the bottom landmark.
    if right[0] - left[0] < 20 or 2 * abs(dx) >= scale:
        return False
    if shear < -.5 * height or (gaps.min() < 24 and shear < -.25 * height):
        return True
    # A shift of the nose towards the lower edge is ambiguous on its own.
    # Look for the lower features being pushed back, strong yaw, or a lip
    # already inside the return margin. Include corners at a side edge.
    gap = gaps[3:].min()
    bias = down * (nose[0] - eyes[0])
    if top < 14 and bias > 5 and eye_tilt < -3:
        return True
    # When the head lies almost horizontal, the lower eye and lip can
    # disappear together. A fit to the remaining side overestimates
    # clearance for several consecutive frames. Check the skew and the
    # relative lengths of the upper and lower face in this pose only.
    if 4 * abs(dx) < scale and lip_gap < height:
        # Proximity to a side alone says nothing about bottom clipping.
        if gaps[:, 1].min() < 30 and shear < -.15 * height:
            return True
        if bias > 3 and lower > 1.3 * depth:
            if lip_gap < .4 * height and lower > 1.4 * depth and eye_tilt > 1:
                return True
            if lip_gap < lower and height > 1.25 * (right[0] - left[0]) and lip_tilt < 0:
                return True
    return (lip_gap < height and gap < 18 and bias > .15 * (lip_r[0] - lip_l[0])
            and (bias > 9 or shear < 0 or gap < 10))


def _clipped_features(points, matrix, gaps, lip_gap):
    """Check for landmarks pulled inwards by cropping, in aligned pixels."""
    aligned = points @ matrix[:, :2].T + matrix[:, 2]
    eyes = aligned[:2].mean(axis=0)
    nose = aligned[2]
    lips = aligned[3:].mean(axis=0)
    # Normally the eyes and mouth are about 41 px apart. When the mouth
    # moves up as the chin exits, don't spend the 3 px tracking allowance.
    # At a corner, the nearest lip can be against the side of the frame.
    height = np.linalg.norm(lips - eyes)
    if lip_gap < 13 and gaps[3:].min() < 10 and height < 38:
        return True
    span = aligned[1, 0] - aligned[0, 0]
    mouth_span = aligned[4, 0] - aligned[3, 0]
    # A short face and a compressed mouth together can overstate the
    # apparent bottom clearance even beyond the tracking allowance.
    if span >= 29 and height < 38 and mouth_span < .75 * span and lip_gap < 11:
        return True
    if _rolled_clipping(aligned, matrix, gaps, lip_gap, height, points[:2, 1].min()):
        return True
    lateral = abs(nose[0] - eyes[0]) > 9
    profile = 9 < span < 29 and lateral
    # The nose normally sits about 20 px below the eyes. As a profile
    # leaves the bottom edge, the lip may be predicted near the nose and
    # the remaining face magnified, hiding the loss of mouth clearance.
    depth = nose[1] - eyes[1]
    lower = lips[1] - nose[1]
    if profile:
        # Foreshortening normally narrows both pairs. If the lip pair
        # collapses disproportionately, require more chin clearance.
        collapsed = mouth_span < .65 * span
        base, slope = (13, 2.) if collapsed else (11, 1.6)
        if lip_gap < np.clip(base + slope * (depth - 20), base, 18):
            return True
    # A severely cropped profile can even look frontal to the detector.
    # The nose normally bisects the eye-to-mouth axis. If the lower
    # segment shortens, require room for it to unfold on re-entry.
    if span >= 20 and depth > 25 and lower < 17 and lip_gap < 24:
        return True
    if lower < .8 * depth and lip_gap < (21 if profile else 16):
        # A rolled profile can have a narrow eye pair despite a large
        # vertical separation in the original frame.
        dx, dy = points[1] - points[0]
        if span >= 20:
            return True
        if profile and abs(dy) > abs(dx):
            # A profile turning away from the bottom edge also shortens
            # this segment. Allow it back at the normal profile margin
            # only if both lip corners and the other landmarks are clear.
            away = np.sign(matrix[0, 1]) * (eyes[0] - nose[0]) > span
            if not (away and lip_gap >= 18 and gaps.min() >= 13 and mouth_span >= .70 * span):
                return True
    if span >= 29 and mouth_span < .72 * span:
        # A lateral nose contradicts the apparent front view. The
        # distorted landmarks can overstate clearance by half a face.
        if lip_gap < 16 or (depth > 22 and lip_gap < (24 if lateral else 21)):
            return True
    # Clipping one eye can widen the apparent eye pair as it moves toward
    # the nose. A narrow but consistent pair retains the normal margin.
    return (profile and depth < 20
            and ((span > 20 and gaps[:2].min() < 11) or (height < 38 and gaps[:2].min() < 12)))


def _check_frame_margin(shape, points, matrix, tracked):
    # With the eyes or lips partly cropped the detector can move its estimate
    # just inside the frame. Measure clearance in the aligned 128 px space.
    # Require a little more room on return so small movements at the boundary
    # don't alternate between a cut-off face and a covered frame.
    h, w = shape[:2]
    distances = np.minimum(points, (w - 1, h - 1) - points)
    scale = np.hypot(matrix[0, 0], matrix[0, 1])
    clearance = distances.min() * scale
    # A steeply tilted fit can pull a missing eye in by an entire
    # eye-to-mouth distance. Only inspect these poses further inland.
    inspect = clearance < 24 or (clearance < 42 and 2 * matrix[0, 0] < scale)
    if (not np.isfinite(clearance) or clearance < (7 if tracked else 10)
            or (inspect and _clipped_features(
                points, matrix, distances * scale, (h - 1 - points[3:, 1].max()) * scale))):
        raise ValueError("面部靠近画面边缘，请移到镜头中央")


def _sample(frame, matrix, size):
    # Affine linear interpolation alone aliases eyelashes and beards on near
    # faces. Average a 2x sampling grid while keeping the exact same pixel centres.
    if matrix[0, :2] @ matrix[0, :2] < 0.45:
        grid = matrix * 2
        grid[:, 2] += 0.5
        big = cv2.warpAffine(frame, grid, (2 * size, 2 * size))
        return cv2.resize(big, (size, size), interpolation=cv2.INTER_AREA)
    return cv2.warpAffine(frame, matrix, (size, size))


def _check_missed_profile(frame, points):
    """Veto reuse of a prior frame if a panel covers a rejected profile."""
    if frame is None or points is None or not np.isfinite(points).all():
        return False
    height = np.linalg.norm(points[3:].mean(0) - points[:2].mean(0))
    if (height * 512 < 32 * max(frame.shape[:2])
            or np.linalg.norm(points[1] - points[0]) >= .4 * height):
        return False
    scale = 40 / height
    grid = np.column_stack((np.eye(2) * scale, 64 - points.mean(0) * scale))
    anchors = points @ grid[:, :2].T + grid[:, 2]
    if covered_feature(_sample(frame, grid, 128), anchors):
        raise ObscuredFace("面部遮挡过多，请移开遮挡物")
    return True


@lru_cache(maxsize=1)
def _soft_alpha() -> np.ndarray:
    # The alignment puts the eyes at y=52 and the mouth at y=92. The old
    # circle included ears, hair and background. Taper below the cheekbones.
    y, x = np.indices((128, 128), dtype=np.float32)
    rx = 45 - 8 * _smoothstep((y - 73) / 42)
    radius = ((np.abs(x - 64) / rx) ** 2.4 + (np.abs(y - 65) / 56) ** 2.4) ** (1 / 2.4)
    return np.rint(255 * _smoothstep((1 - radius) / 0.32)).astype(np.uint8)


@lru_cache(maxsize=2)
def _cheek_extension(side):
    """Extra room for the camera-facing cheek, in the original 128px crop."""
    alpha = _soft_alpha()
    # Keep the nose, hidden eye, hairline, chin edge and crop border fixed.
    # Only the mask changes. Resizing the model input moves both eyes.
    y, x = np.indices(alpha.shape, dtype=np.float32)
    u = (64 - x) * side
    weight = _smoothstep(u / 22) * _smoothstep((60 - u) / 11)
    top = 18 + 15 * _smoothstep((u - 20) / 23)
    weight *= _smoothstep((y - top) / 16) * _smoothstep((124 - y) / 12)
    enlarged = cv2.remap(alpha, .83 * (x - 64) + 64 + 6 * side,
                         .83 * (y - 72) + 72, cv2.INTER_LINEAR)
    return cv2.subtract(enlarged, alpha).astype(np.float32) * weight


@lru_cache(maxsize=1)
def _light_curves():
    # These fields depend on a single eight-bit input, with no frame state.
    level = np.arange(256, dtype=np.float32)
    strength = _smoothstep((level - 48) / 92) * _smoothstep((252 - level) / 30)
    edge = _smoothstep((level - 20) / 38)
    fade = _smoothstep((255 - level) / 145)
    support = _smoothstep((55 - level) / 28)
    return strength, edge, fade, support


def _profile_alpha(anchors, residual):
    alpha = _soft_alpha()
    if anchors is None:
        return alpha
    width = anchors[1, 0] - anchors[0, 0]
    shift = anchors[2, 0] - anchors[:2, 0].mean()
    if width >= 26 or abs(shift) <= 7:
        return alpha
    pose = _smoothstep((26 - width) / 10) * _smoothstep((abs(shift) - 7) / 5)
    # A sharp mismatch at an ear, glasses or hair must not be promoted
    # from the old feathered edge to an opaque patch.
    support = cv2.LUT(residual, _light_curves()[3])
    extra = _cheek_extension(1 if shift > 0 else -1) * np.float32(pose)
    return cv2.add(alpha, extra * support, dtype=cv2.CV_8U)


@lru_cache(maxsize=1)
def _samples():
    # Use the forehead and cheeks to estimate ambient light. Don't infer
    # colour from hair, eye sockets, teeth, lips or the nose shadow.
    y, x = np.indices((128, 128), dtype=np.float32)
    dx = np.abs(x - 64)
    forehead = ((dx / 22) ** 2 + ((y - 28) / 7) ** 2) < 1
    cheeks = (((dx - 23) / 11) ** 2 + ((y - 71) / 13) ** 2) < 1
    return (forehead | cheeks).astype(np.float32)


def _bgr_field(values):
    # Expand the scalar field once in OpenCV. Subsequent pixel arithmetic
    # can then stream contiguous BGR triples instead of broadcasting strides.
    return cv2.cvtColor(values, cv2.COLOR_GRAY2BGR)


@lru_cache(maxsize=2)
def _temple_fields(side):
    # The visible temple lies above the existing cheek extension. Keep
    # the opposite silhouette fixed and end the blend before the eye.
    y, x = np.indices((52, 64), dtype=np.float32)
    x += 0 if side > 0 else 64
    u = (64 - x) * side
    outer = cv2.remap(_soft_alpha(), .84*(x-64) + 64 + 4*side,
                      .78*(y-64) + 64, cv2.INTER_LINEAR)
    zone = _smoothstep(u/10) * _smoothstep((54-u)/11)
    zone *= _smoothstep((y-6)/15) * _smoothstep((46-y)/12)
    # The brow itself is often legitimately darker than the live brow.
    end = 32 + 18*_smoothstep((u-10)/20)
    guard = _smoothstep((u-2)/13) * _smoothstep((54-u)/10)
    guard *= _smoothstep((y-6)/12) * _smoothstep((end-y)/9)
    return outer, zone, guard


def _temple_mask(toned, crop, mask, residual, profile):
    """Follow the near temple on deep turns without extending a false fringe."""
    if profile is None:
        return mask
    span = profile[1, 0] - profile[0, 0]
    shift = profile[2, 0] - profile[:2, 0].mean()
    if not (0 < span < 27 and abs(shift) > 8):
        return mask
    strength = _smoothstep((27-span)/15) * _smoothstep((abs(shift)-8)/7)
    strength *= _smoothstep((profile[:2, 1].min()-44)/5)
    side = 1 if shift > 0 else -1
    area = np.s_[:52, :64] if side > 0 else np.s_[:52, 64:]
    outer, zone, guard = _temple_fields(side)
    error = residual[area].astype(np.float32)
    support = _smoothstep((47-error)/26)
    current = mask[area]
    blend = current + np.float32(strength)*zone*support*cv2.subtract(outer, current)

    # A shifted generated hairline can form an isolated diagonal streak.
    # Measure the local dip in the difference, so a real strand in both
    # images or a broad lighting change alone does not erase the temple.
    live = cv2.cvtColor(crop[area], cv2.COLOR_BGR2GRAY)
    model = cv2.cvtColor(toned[area], cv2.COLOR_BGR2GRAY)
    dark = cv2.GaussianBlur(cv2.subtract(live, model, dtype=cv2.CV_32F), (3, 3), .7)
    dip = dark - cv2.GaussianBlur(dark, (19, 19), 4.5)
    rise = cv2.GaussianBlur(np.maximum(dip, 0), (5, 5), 1.)
    line = np.minimum(np.maximum(dark, 0)/19, rise/10)
    spread = cv2.GaussianBlur(cv2.dilate(line, None), (7, 7), 1.5)
    blend *= 1 - np.float32(strength)*guard*(1 - 1/(1+spread**2))
    # On a fast return the far eye can reappear in one frame. Limit
    # the additional contribution smoothly to about 12 luma levels.
    extra = np.maximum(0, blend-current)
    local = cv2.GaussianBlur(error, (9, 9), 2.)
    blend -= extra*(1 - 1/np.sqrt(1 + (extra*local/(255*12))**2))
    result = mask.copy()
    result[area] = np.rint(blend).astype(np.uint8)
    return result


def _forehead_mask(toned, crop, mask, profile):
    """Exclude a second hairline invented over a smooth profile forehead."""
    if profile is None:
        return mask
    span = profile[1, 0] - profile[0, 0]
    shift = abs(profile[2, 0] - profile[:2, 0].mean())
    if span >= 27 or shift <= 7:
        return mask
    strength = _smoothstep((27 - span) / 9) * _smoothstep((shift - 7) / 5)
    strength *= _smoothstep((profile[:2, 1].min() - 44) / 5)

    # Estimate the shadow against a fixed taper. Measuring through the
    # moving temple correction makes a nearly static hairline alternate
    # between visible and hidden as the edge moves a fraction of a pixel.
    # Stop above the eyebrows, allowing six more rows for a skin sample.
    camera = cv2.cvtColor(crop[6:34, 30:99], cv2.COLOR_BGR2GRAY)
    generated = cv2.cvtColor(toned[6:34, 30:99], cv2.COLOR_BGR2GRAY)
    dark = cv2.subtract(camera, generated, dtype=cv2.CV_32F)
    opacity = mask[6:28, 30:99]
    baseline = _soft_alpha()[6:28, 30:99]
    visible = cv2.blur(cv2.multiply(dark[:-6], baseline, scale=1 / 255, dtype=cv2.CV_32F), (5, 3))
    if visible.max() <= 10 or not np.any((dark[:-6] > 0) & (opacity > 0)):
        return mask

    # A broad strip of generated hair above a return to matched skin.
    # A real fringe, flat side light or an isolated dark line is insufficient.
    delta = cv2.blur(dark, (3, 3))
    above, below = delta[:-6], delta[6:]
    rise = cv2.subtract(generated[6:], generated[:-6], dtype=cv2.CV_32F)
    evidence = _smoothstep((above - 16) / 15) * _smoothstep((above - below - 16) / 16)
    evidence *= _smoothstep((rise - 15) / 15) * _smoothstep((26 - np.abs(below)) / 12)
    evidence[4:] *= _smoothstep((above[:-4] - 8) / 12)
    evidence[:4] = 0
    support = cv2.blur(evidence, (9, 5)) * _smoothstep((cv2.dilate(visible, None) - 10) / 9)
    if support.max() <= .16:
        return mask

    # Roll the existing edge back to the hairline, not a hole inside it.
    band = _smoothstep((support.max(axis=0, keepdims=True) - .16) / .44)
    band = cv2.dilate(band, np.ones((1, 21), np.uint8))
    band = cv2.GaussianBlur(band, (13, 1), 2.25)
    x = np.arange(69, dtype=np.float32) - 34
    y = np.arange(22, 0, -1, dtype=np.float32)[:, None]
    fade = band * _smoothstep((34 - np.abs(x)) / 8) * _smoothstep(y / 5)
    result = mask.copy()
    result[6:28, 30:99] = np.rint(opacity * (1 - .98 * strength * fade)).astype(np.uint8)
    return result


def _match_light(face, crop, profile=None):
    """Transfer only broad illumination and chroma, never live facial detail."""
    alpha = _soft_alpha()
    delta = cv2.subtract(crop, face, dtype=cv2.CV_32F)
    # Exclude clipped pixels and severe outliers such as a lock of hair.
    valid = (cv2.inRange(face, (6, 6, 6), (249, 249, 249))
             & cv2.inRange(crop, (6, 6, 6), (249, 249, 249))
             & cv2.inRange(delta, (-75, -75, -75), (75, 75, 75)))
    weights = _samples() * (valid > 0)
    weights = profile_weights(face, crop, delta, weights, profile)
    support = weights.sum()
    if support < 180:
        return face, alpha

    # A coarse, normalized filter keeps the lit and shadow sides distinct.
    # This field contains no high-frequency texture or previous frames.
    field = cv2.merge((delta * _bgr_field(weights), weights))
    grid = cv2.resize(field, (16, 16), interpolation=cv2.INTER_AREA)
    grid = cv2.GaussianBlur(grid, (13, 13), 2.1, borderType=cv2.BORDER_REPLICATE)
    tint = grid[:, :, :3] / np.maximum(grid[:, :, 3:], 0.015)
    tint = cv2.resize(np.clip(tint, -32, 32), (128, 128), interpolation=cv2.INTER_LINEAR)
    luma = cv2.cvtColor(tint, cv2.COLOR_BGR2GRAY)
    # Match chroma closely but keep some of the model's shading in the centre.
    tint = 0.94 * tint - _bgr_field(0.30 * (alpha / np.float32(255)) * luma)
    # Dark brows, pupils and white teeth should not acquire a skin cast.
    strength_curve, edge_curve, fade_curve, _ = _light_curves()
    strength = cv2.LUT(cv2.cvtColor(face, cv2.COLOR_BGR2GRAY), strength_curve)
    toned = cv2.add(face, tint * _bgr_field(strength), dtype=cv2.CV_8U)

    # Let large discontinuities in the transition zone (hair, glasses, jaw
    # outline) end the fade earlier. Leave eyes, nose and mouth fully replaced.
    residual = cv2.cvtColor(cv2.absdiff(crop, toned), cv2.COLOR_BGR2GRAY)
    residual = cv2.GaussianBlur(residual, (7, 7), 1.4)
    alpha = _profile_alpha(profile, residual)
    edge = cv2.LUT(residual, edge_curve)
    fade = cv2.LUT(alpha, fade_curve)
    mask = np.rint(alpha * (1 - 0.94 * fade * edge)).astype(np.uint8)
    mask = _temple_mask(toned, crop, mask, residual, profile)
    mask = _forehead_mask(toned, crop, mask, profile)
    mask = fringe.protect(toned, crop, mask, profile)
    mask = contour.follow_turn(toned, crop, mask, _soft_alpha(), profile)
    mask = contour.follow_front(toned, crop, mask, _soft_alpha(), profile)
    mask = contour.upper_transition(toned, crop, mask, _soft_alpha(), profile)
    # A single newly visible sample must not switch on the entire colour
    # field and the residual-dependent boundary in one frame.
    if support < 260 and profile is not None:
        mix = float(_smoothstep((support - 180) / 80))
        toned = cv2.addWeighted(face, 1 - mix, toned, mix, 0)
        mask = cv2.addWeighted(_soft_alpha(), 1 - mix, mask, mix, 0)
    return toned, mask


@lru_cache(maxsize=1)
def _lower_face():
    y, x = np.indices((40, 64), dtype=np.float32)
    dx = np.abs(x - 32)
    edge = _smoothstep((1 - (dx / 31) ** 2 - ((y - 21) / 20) ** 2) / 0.43)
    # Fade below the nostrils. Exclude the middle of the mouth even when
    # the generated lips have very little colour.
    edge *= _smoothstep((y - 4) / 6)
    edge *= _smoothstep(((dx / 18) ** 2 + ((y - 20) / 7) ** 2 - 0.55) / 0.65)
    return edge, _smoothstep((x - 8) / 48)[:, :, None]


def _chin_light(face, skin, left, right, mix, anchors, live):
    """Keep the far cheek from sampling the background during a turn."""
    if anchors is None or live is None or live.shape != (478, 2):
        return skin, None
    yaw = float(anchors[2, 0] - anchors[:2, 0].mean())
    if abs(yaw) <= 4:
        return skin, None
    near, far = (left, right) if yaw > 0 else (right, left)
    drop = (near[2] - near[1]) - (far[2] - far[1])
    if drop <= 3:
        return skin, None
    # Compare two strips on the same side. Move the estimate inward
    # only when the usual sample has lost colour and follows the exterior.
    view = face if yaw > 0 else face[:, ::-1]
    inside = np.median(view[65:77, 74:83], axis=(0, 1)).astype(np.float32)
    warmth = inside[2] - inside[1]
    drop = min(drop, warmth - (far[2] - far[1]))
    if warmth <= 8 or drop <= 3:
        return skin, None
    outside = np.median(view[65:77, 99:108], axis=(0, 1)).astype(np.float32)
    separation = np.max(abs(inside - outside)) - np.max(abs(far - outside))
    if separation <= 3:
        return skin, None
    x, y = live[17]
    gap = live[14, 1] - live[13, 1]
    if not (44 < x < 84 and 88 < y < 109 and -2 < gap < 5
            and live[14, 1] + 1 < y < live[14, 1] + 12):
        return skin, None
    # The central chin needs a dark dip. The outer jaw instead needs a
    # bright exterior contaminating the far cheek.
    cx, cy = round(float(x)), round(float(y))
    strip = face[cy:cy + 10, cx - 4:cx + 5]
    line = np.median(cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY), axis=1)
    depth = min(line[:2].mean(), line[-2:].mean()) - line[2:7].min()
    dip = _smoothstep((depth - 7) / 10)
    glare = _smoothstep((far[1] - inside[1] - 28) / 15)
    if not dip and not glare:
        return skin, None
    confidence = _smoothstep((abs(yaw) - 4) / 4) * _smoothstep((warmth - 8) / 11)
    confidence *= _smoothstep((drop - 3) / 8) * _smoothstep((separation - 3) / 10)
    confidence *= _smoothstep((5 - gap) / 3) * expression.visibility(anchors)
    # Only update the light estimate below the current lower lip. Leave
    # teeth, lip colour, corners and the far outline on the original path.
    u = np.arange(32, 96, dtype=np.float32) - np.float32(x)
    v = np.arange(72, 112, dtype=np.float32)[:, None] - np.float32(y)
    weight = _smoothstep((15 - abs(u)) / 7) * _smoothstep((v - 2) / 1.5)
    weight *= _smoothstep((11 - v) / 4) * np.float32(dip * confidence)
    side = mix if yaw > 0 else 1 - mix
    # A bright far sample also leaves a grey patch below the far end of
    # the lip. Only trim its lift where the jaw still has some skin tone.
    jaw = None
    ex, ey = live[321 if yaw > 0 else 91]
    sign = 1 if yaw > 0 else -1
    if glare and 4 < sign * (ex - x) < 14 and y - 7 < ey < y:
        patch = cv2.getRectSubPix(face, (3, 4), (float(ex), float(y + 2)))
        _, g, r = patch.mean(axis=(0, 1))
        glare *= _smoothstep((r - g - 7) / 7) * _smoothstep((min(warmth - 3, 22) - (r - g)) / 5)
        glare *= _smoothstep((g - .6 * inside[1]) / 20)
        d = sign * (u - (ex - x))
        jaw = _smoothstep((d + 1.75) / 1.65) * _smoothstep((4 - d) / 2)
        below = v - max(-.75, ey - y + 1.25)
        jaw = jaw * _smoothstep(below / 1.3) * _smoothstep((7 - v) / 3)
        jaw *= np.float32(.40 * glare * confidence)
    return skin + weight[:, :, None] * side * (inside - far), jaw


def _balance_lower_face(face, anchors=None, live=None, *, split=False):
    """Soften dark grey stubble casts without borrowing the live mouth."""
    # Compare against lit and shadow cheeks of the *generated* face. Use
    # only broad colour statistics, never transfer texture across the lips.
    left = np.median(face[65:77, 36:47], axis=(0, 1)).astype(np.float32)
    right = np.median(face[65:77, 81:92], axis=(0, 1)).astype(np.float32)
    edge, mix = _lower_face()
    skin = left + (right - left) * mix
    skin, jaw = _chin_light(face, skin, left, right, mix, anchors, live)
    region = face[72:112, 32:96]
    smooth = cv2.GaussianBlur(region, (5, 5), 1.0).astype(np.float32)
    gray = cv2.cvtColor(smooth, cv2.COLOR_BGR2GRAY)
    target = cv2.cvtColor(skin, cv2.COLOR_BGR2GRAY)
    # Protect lip reds, highlights, and deep shadows inside an open mouth.
    red = smooth[:, :, 2] - smooth[:, :, 1]
    skin_red = skin[:, :, 2] - skin[:, :, 1]
    skin_weight = 1 - _smoothstep((red - skin_red - 2) / 14)
    skin_weight *= _smoothstep((gray / np.maximum(target, 1) - 0.42) / 0.27)
    shadow = _smoothstep((target - gray - 4) / 20)
    delta = np.clip((skin - smooth) * 0.38, 0, 22)
    # Red and green can collapse together under the bottom lip. Match
    # a fraction of the adjacent skin chroma without recolouring the lips.
    delta[:, :, 2] += np.clip((skin_red - red) * 0.52, 0, 13)
    weight = (edge * shadow * skin_weight)[:, :, None]
    geometry = None
    if jaw is not None:
        # A colour-only change should not move the generated mesh or the
        # next frame's expression residual. Keep the original light here.
        if split and np.any(jaw):
            geometry = face.copy()
            geometry[72:112, 32:96] = cv2.add(region, delta * weight, dtype=cv2.CV_8U)
        # Attenuate the excess cool lift only. Never add light or pigment.
        delta[:, :, :2] *= 1 - jaw[:, :, None]
    result = face.copy()
    result[72:112, 32:96] = cv2.add(region, delta * weight, dtype=cv2.CV_8U)
    if split:
        return result, result if geometry is None else geometry
    return result


@lru_cache(maxsize=2)
def _mouth_weights(scale):
    # Aligned mouth corners lie near (50, 92) and (79, 92). Work only on
    # their neighbourhood, with a soft falloff to absorb speech motion.
    y, x = (np.indices((40 * scale, 64 * scale), dtype=np.float32) + 0.5) / scale - 0.5
    return _smoothstep((1 - ((x - 32) / 31) ** 2 - ((y - 20) / 18) ** 2) / 0.44)


@lru_cache(maxsize=1)
def _mouth_curves():
    level = np.arange(256, dtype=np.float32)
    return _smoothstep((124 - level) / 64), 10 * _smoothstep((82 - level) / 68)


def _protect_mouth(base, enhanced):
    """Limit extra shadow from sharpening. Both inputs are generated faces."""
    scale = base.shape[0] // 128
    region = np.s_[72 * scale:112 * scale, 32 * scale:96 * scale]
    before = cv2.cvtColor(base[region], cv2.COLOR_BGR2GRAY)
    after = cv2.cvtColor(enhanced[region], cv2.COLOR_BGR2GRAY)
    shadow_curve, toe_curve = _mouth_curves()
    gain = _mouth_weights(scale) * cv2.LUT(after, shadow_curve)
    # A short shadow toe also avoids crushed blacks already in the
    # generated mouth. Highlights receive no adjustment.
    toe = cv2.LUT(before, toe_curve)
    light_change = cv2.subtract(before, after, dtype=cv2.CV_32F)
    lift = (np.clip(light_change - 2, 0, 32) + toe) * gain
    # Avoid washing the corners grey. Retain the chroma of the unsharpened
    # lips where the restoration model clipped one colour channel.
    change = cv2.subtract(base[region], enhanced[region], dtype=cv2.CV_32F)
    chroma = np.clip(change - _bgr_field(light_change), -12, 12)
    adjustment = _bgr_field(lift) + chroma * _bgr_field(0.8 * gain)
    enhanced[region] = cv2.add(enhanced[region], adjustment, dtype=cv2.CV_8U)
    return enhanced


@lru_cache(maxsize=2)
def _lip_grid(scale):
    # Keep one row and one column until a term actually depends on both axes.
    x = np.arange(64 * scale, dtype=np.float32)[None, :]
    y = np.arange(40 * scale, dtype=np.float32)[:, None]
    return 31.5 + (x + 0.5) / scale, 71.5 + (y + 0.5) / scale


def _correct_corners(face, corners):
    """Relight the generated lip corners, never paste through the camera mouth.

    Track the two endpoints in aligned 128-space. The synthesized crease can
    end several pixels inside the detector landmarks, especially on a smile.
    Use a continuous weight instead of choosing a single darkest pixel.
    """
    (lx, ly), (rx, ry) = np.asarray(corners, dtype=np.float32)
    width = rx - lx
    if not (10 < width <= 48 and 36 < lx < rx < 92 and 80 < min(ly, ry)
            and max(ly, ry) < 104 and abs(ry - ly) < 13):
        return face
    scale = face.shape[0] // 128
    box = np.s_[72 * scale:112 * scale, 32 * scale:96 * scale]
    area = face[box]
    gray = cv2.cvtColor(area, cv2.COLOR_BGR2GRAY).astype(np.float32)
    x, y = _lip_grid(scale)
    # Estimate light independently on each side. Use only generated skin
    # outside the lips. Averaging an area avoids anchor-dependent flicker.
    def side_light(cx, cy, direction):
        side = (x - cx) * direction
        horizontal = _smoothstep((side + 2) / 5) * _smoothstep((10 - side) / 4)
        vertical = _smoothstep((cy - y + 4) / 5) * _smoothstep((y - cy + 10) / 5)
        w = horizontal * vertical
        return (gray * w).sum() / max(1, w.sum())

    left = side_light(lx, ly, -1)
    right = side_light(rx, ry, 1)
    t = (x - lx) / width
    skin = np.maximum(1, left + (right - left) * _smoothstep(t))
    across = np.abs(2 * t - 1)
    height = y - (ly + t * (ry - ly))
    band = _smoothstep((8 - np.abs(height)) / 5)
    band *= _smoothstep((1.46 - across) / 0.32) * _smoothstep((y - 78) / 5)
    corner = _smoothstep((across - 0.32) / 0.48)
    # A thin, closed seam needs some relief too. As the dark cavity gets
    # taller, fade that relief out continuously, leaving the interior alone.
    relative = gray / skin
    inner = _smoothstep((0.54 - across) / 0.20) * band
    depth = (inner * _smoothstep((0.42 - relative) / 0.22)).sum() / max(1, inner.sum())
    closed = 1 - _smoothstep((depth - 0.09) / 0.22)
    # Keep the depth of broad areas of oral shadow, even when teeth split
    # the cavity in two. A short angular crease gets more correction.
    dark = _smoothstep((0.57 - relative) / 0.32)
    extent = cv2.blur(dark, (2 * scale + 1, 8 * scale + 1))
    # Keep both reductions and the neighbourhood blur at their original
    # size. Rows outside the lip band cannot change any output pixel.
    _, top, _, count = cv2.boundingRect(cv2.compare(band, 0, cv2.CMP_GT))
    if not count:
        return face.copy()
    rows = slice(top, top + count)
    gray, band, extent, area = gray[rows], band[rows], extent[rows], area[rows]
    # Skin and corner depend on x alone.
    skin, corner = skin[:1], corner[:1]
    wide = _smoothstep((extent - 0.22) / 0.51)
    strength = 0.16 * closed + corner * (0.39 + 0.045 * closed)
    strength = strength * (1 - 0.35 * wide)
    # Compress only the shadow tail. Keep a nonzero slope in deep tones so
    # a dark wedge becomes a shaded lip crease rather than a flat grey patch.
    deficit = np.maximum(0.72 * skin - gray, 0)
    curve = deficit * deficit / (deficit + 0.18 * skin + 1)
    lift = np.minimum(curve, 62) * band * strength
    # Avoid a one-frame black flash when a turning mouth crosses the old
    # width cutoff. The hidden corner is unreliable on steep profiles.
    lift *= _smoothstep((width - 10) / 10) * _smoothstep((48 - width) / 5)
    # Warm neutral black from the synthesis model. Taper the correction for
    # naturally saturated lips. Tooth highlights receive exactly zero gain.
    _, green, red = cv2.split(area)
    red = cv2.subtract(red, green, dtype=cv2.CV_32F)
    warm = lift * (1 - _smoothstep((red - 12) / 26))
    adjustment = cv2.merge((lift - 0.02 * warm, lift - 0.20 * warm, lift + 0.40 * warm))
    result = face.copy()
    result[box][rows] = cv2.add(area, adjustment, dtype=cv2.CV_8U)
    return result


def _detail(face):
    # A bounded luma-only enhancement for the fast path.
    gray = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
    band = cv2.subtract(gray, cv2.GaussianBlur(gray, (5, 5), 1.0), dtype=cv2.CV_32F)
    sharp = cv2.add(face, cv2.cvtColor(np.clip(band * 0.23, -6, 6), cv2.COLOR_GRAY2BGR), dtype=cv2.CV_8U)
    return _protect_mouth(face, sharp)


def _lip_gloss(base, enhanced, live):
    """Taper a pale ridge added to the lower lip by detail restoration."""
    if live is None or live.shape != (478, 2) or not np.isfinite(live).all():
        return enhanced
    x, y = live[14]
    gap = y - live[13, 1]
    depth = live[17, 1] - y
    if not (42 < x < 86 and 79 < y < 104 and -1 < gap < 1.8 and 2 < depth < 10):
        return enhanced
    if base.shape != (512, 512, 3) or enhanced.shape != base.shape:
        return enhanced
    scale = 4
    cx, cy = round(float(x)), round(float(y))
    # Restrict the correction to the generated lip. Leave a margin for
    # the neighbourhood average and reuse the existing cubic interpolation.
    region = np.s_[(cy - 3) * scale:(cy + 12) * scale, (cx - 14) * scale:(cx + 15) * scale]
    patch, plain = enhanced[region], base[region]
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY).astype(np.float32)
    light = gray - cv2.cvtColor(plain, cv2.COLOR_BGR2GRAY)
    red = cv2.subtract(patch[:, :, 2], patch[:, :, 1], dtype=cv2.CV_32F)
    tint = cv2.subtract(plain[:, :, 2], plain[:, :, 1], dtype=cv2.CV_32F)
    # Keep existing gloss, enamel and saturated lip colour. Blend back only
    # where restoration both brightened the lip and removed its colour.
    # A horizontal average avoids isolated specks in low-saturation gloss.
    signal = np.maximum(0, np.minimum(light, 2 * (tint - red)))
    signal = cv2.blur(signal, (6 * scale + 1, 2 * scale + 1))
    if signal.max() <= .5:
        return enhanced
    pale = _smoothstep((signal - .5) / 4.5)
    pale *= _smoothstep((gray - 124) / 20) * _smoothstep(light / 3)
    pale *= _smoothstep((red - 9) / 10) * _smoothstep((42 - red) / 10)
    u = (np.arange(patch.shape[1], dtype=np.float32) + .5) / scale + (cx - x) - 14.5
    v = (np.arange(patch.shape[0], dtype=np.float32)[:, None] + .5) / scale + (cy - y) - 3.5
    band = _smoothstep((11 - abs(u)) / 5) * _smoothstep((v - .15) / 1.4)
    band *= _smoothstep((depth - v) / 1.5) * _smoothstep((1.8 - gap) / 1.2)
    weight = .88 * band * pale * _smoothstep((gap + 1) / .8)
    change = np.minimum(cv2.subtract(patch, plain), 20)
    patch[:] = cv2.subtract(patch, change * weight[:, :, None], dtype=cv2.CV_8U)
    return enhanced


def _restore(net, face, live=None):
    blob = cv2.dnn.blobFromImage(face, 1 / 255, swapRB=True)
    output = net.run(None, {"image": blob})[0]
    if output.shape != (1, 3, 512, 512) or not np.isfinite(output).all():
        raise ValueError("超分模型输出异常")
    # Full-strength restoration can invent hard eyelids and waxy skin.
    # Blend back part of the model's fine detail, keeping the corrected tone.
    # Combine the planar RGB output directly in BGR order, avoiding a
    # second contiguous 512x512 float image for the transposed view.
    restored = cv2.merge((output[0, 2], output[0, 1], output[0, 0]))
    base = cv2.resize(face, (512, 512), interpolation=cv2.INTER_CUBIC)
    enhanced = cv2.addWeighted(base, 0.38, restored, 255 * 0.62, 0, dtype=cv2.CV_8U)
    return _lip_gloss(base, _protect_mouth(base, enhanced), live)


@lru_cache(maxsize=1)
def _skin_zones():
    # Only transfer fine grain on the forehead and cheeks. Leave generous
    # holes for eyebrows, eyes, nose and the full range of mouth motion.
    y, x = np.indices((128, 128), dtype=np.float32)
    dx = np.abs(x - 64)
    forehead = _smoothstep((36 - y) / 6)
    cheek = _smoothstep((y - 57) / 7) * _smoothstep((dx - 11) / 7)
    cheek *= _smoothstep((94 - y) / 14)
    return np.rint(255 * np.maximum(forehead, cheek)).astype(np.uint8)


@lru_cache(maxsize=1)
def _grain_gain():
    span = np.arange(256, dtype=np.float32)
    return _smoothstep((50 - span) / 25) * (0.86 / 255)


def _grain_detail(original, transform, size, *, offset=(0, 0)):
    # The 7x7 blur needs three pixels on every side of the visible mask.
    # Clip the halo at the same frame edges as the full-size filter.
    left, top = offset
    right, bottom = size
    x, y = max(0, left - 3), max(0, top - 3)
    gray = cv2.cvtColor(original[y:bottom + 3, x:right + 3], cv2.COLOR_BGR2GRAY)
    active = np.s_[top - y:bottom - y, left - x:right - x]
    low = cv2.GaussianBlur(gray, (7, 7), 1.35)
    # Preserve texture, not contours. Keep strong edges out of the band,
    # e.g. if an occluder or a raised eyebrow crosses the sample area.
    span = cv2.dilate(gray, None, iterations=2) - cv2.erode(gray, None, iterations=2)
    gain = cv2.warpAffine(_skin_zones(), transform, size)[top:, left:].astype(np.float32)
    gain *= cv2.LUT(span[active], _grain_gain())
    detail = np.clip(cv2.subtract(gray[active], low[active], dtype=cv2.CV_32F), -8, 8) * gain
    return _bgr_field(detail)


class _Background(NamedTuple):
    x: int
    y: int
    placement: np.ndarray
    weight: np.ndarray
    outside: np.ndarray
    detail: np.ndarray | None
    interior: bool
    offset: tuple[int, int]


def _background(frame, transform, alpha):
    """The current frame's mask, skin texture and weighted background."""
    inv = cv2.invertAffineTransform(transform)
    corners = np.array([[0, 0], [128, 0], [128, 128], [0, 128]]) @ inv[:, :2].T + inv[:, 2]
    h, w = frame.shape[:2]
    x, y = np.maximum(np.floor(corners.min(axis=0)).astype(int) - 2, 0)
    right, bottom = np.minimum(np.ceil(corners.max(axis=0)).astype(int) + 3, (w, h))
    if right - x < 16 or bottom - y < 16:
        raise ValueError("面部不完整，请移到镜头中央")
    inv[:, 2] -= [x, y]
    size = (int(right - x), int(bottom - y))
    alpha = _soft_alpha() if alpha is None else alpha
    mask = cv2.warpAffine(alpha, inv, size)
    # Blend only the matte's bounding box. Keep the original warp origin
    # for both the texture and the face to preserve subpixel interpolation.
    left, top, width, height = cv2.boundingRect(mask)
    if not width:
        raise ValueError("人脸未成功替换，已暂停输出")
    area = np.s_[top:top + height, left:left + width]
    weight = _bgr_field(mask[area])
    original = frame[y:y + mask.shape[0], x:x + mask.shape[1]]
    outside = cv2.multiply(original[area], 255 - weight, scale=1 / 255)
    detail = None
    if min(size) >= 190:
        detail = _grain_detail(original, inv, (left + width, top + height), offset=(left, top))
    # One pixel for linear mask interpolation plus two for the cubic
    # face kernel guarantees zero weight wherever a border tap is needed.
    ax, ay, aw, ah = cv2.boundingRect(alpha)
    interior = alpha.shape == (128, 128) and min(ax, ay, 128 - ax - aw, 128 - ay - ah) >= 3
    return _Background(x + left, y + top, inv, weight, outside, detail, interior, (left, top))


_PARALLEL_PLANES = sys.platform == "darwin" and platform.machine() == "arm64"


def _place_face(face, inv, size, border, workers):
    def warp(image):
        return cv2.warpAffine(image, inv, size, flags=cv2.INTER_CUBIC, borderMode=border)

    # Small patches cannot repay splitting the channels. Leave larger
    # patches to OpenCV when its own parallel warp is available.
    area = size[0] * size[1]
    if (not _PARALLEL_PLANES or workers is None or border != cv2.BORDER_CONSTANT or area < 56 * 1024
            or (area >= 96 * 1024 and cv2.getNumThreads() > 1)):
        return warp(face)

    # Separate planes preserve the original subpixel sampling origin.
    # The existing CPU pool is idle once the background is ready.
    blue, green, red = cv2.split(face)
    jobs = []
    try:
        for plane in (blue, green):
            jobs.append(workers.submit(warp, plane))
        last = warp(red)
        return cv2.merge((jobs[0].result(), jobs[1].result(), last))
    finally:
        if any(not job.done() for job in jobs):
            wait(jobs)


def _composite(frame: np.ndarray, face: np.ndarray, transform: np.ndarray, alpha=None,
               *, prepared=None, workers=None) -> np.ndarray:
    x, y, inv, weight, outside, detail, interior, (left, top) = (
        prepared.result() if prepared is not None else _background(frame, transform, alpha)
    )
    height, width = weight.shape[:2]
    size = (width + left, height + top)
    bottom, right = y + height, x + width
    if face.shape[0] != 128:
        # Pixel-centre convention for a 4x enlarged face, same 128-space mask.
        inv = inv.copy()
        ratio = 128 / face.shape[0]
        inv[:, 2] += inv[:, :2] @ np.full(2, (ratio - 1) / 2)
        inv[:, :2] *= ratio
    # Skip edge replication in the empty corners of rotated patches.
    # Keep IPP's original path as its cubic kernel can depend on border mode.
    safe = interior and face.shape[:2] in ((128, 128), (512, 512)) and not cv2.ipp.useIPP()
    border = cv2.BORDER_CONSTANT if safe else cv2.BORDER_REPLICATE
    patch = _place_face(face, inv, size, border, workers)[top:, left:]
    original = frame[y:bottom, x:right]
    if detail is not None:
        patch = cv2.add(patch, detail, dtype=cv2.CV_8U)
    blend = cv2.add(cv2.multiply(patch, weight, scale=1 / 255), outside)
    if cv2.norm(original, blend, cv2.NORM_INF) <= 1:
        raise ValueError("画面未成功替换，已暂停输出")
    result = frame.copy()
    result[y:bottom, x:right] = blend
    return result


def _landmarks(outputs: list[np.ndarray], side: int) -> np.ndarray:
    """Decode SCRFD's two anchors per grid position. Never choose among multiple faces."""
    boxes, scores, points = [], [], []
    for idx, stride in enumerate((8, 16, 32)):
        conf = outputs[idx].ravel()
        keep = np.flatnonzero(conf >= 0.45)
        if not keep.size:
            continue
        y, x = np.divmod(keep // 2, side // stride)
        anchor = np.column_stack((x, y)).astype(np.float32) * stride
        bounds = outputs[idx + 3].reshape(-1, 4)[keep] * stride
        rects = np.column_stack((anchor - bounds[:, :2], bounds[:, :2] + bounds[:, 2:]))
        boxes.extend(rects.tolist())
        scores.extend(conf[keep].tolist())
        offsets = outputs[idx + 6].reshape(-1, 5, 2)[keep] * stride
        points.extend(anchor[:, None, :] + offsets)
    if not boxes:
        raise _NoCandidate("没有检测到人脸")
    selected = cv2.dnn.NMSBoxes(boxes, scores, 0.44, 0.4)
    if len(selected) > 1:
        raise ValueError("检测到多张人脸，请保持单人入镜")
    if not len(selected):
        raise DetectionMiss("没有检测到人脸")
    index = int(np.asarray(selected).item())
    if scores[index] < 0.60:
        raise _WeakCandidate(points[index])
    # NMS can switch between nearby anchors from frame to frame. Average
    # only mutually consistent estimates for this detection, after rejecting
    # multiple people. No stale landmarks are carried across frames.
    candidates = np.asarray(points, dtype=np.float32)
    winner = candidates[index]
    if not np.isfinite(winner).all():
        raise ValueError("人脸关键点无效")
    span = np.linalg.norm(winner[0] - winner[1])
    close = np.max(np.linalg.norm(candidates - winner, axis=2), axis=1) <= 0.20 * span
    weights = (np.asarray(scores, dtype=np.float32)[close] - 0.45) ** 2
    return np.average(candidates[close], axis=0, weights=weights)


def _input_type(node) -> type:
    return np.float16 if node.type == "tensor(float16)" else np.float32


class SwapEngine:
    """BGR uint8 input/output. Never publish an input when the result is None."""

    def __init__(self, model_dir: str | Path, provider: str = "auto", *, enhance=False):
        root = Path(model_dir)
        det = root / "det_10g.onnx"
        rec = root / "w600k_r50.onnx"
        model = root / "inswapper_128_fp16.onnx"
        if not model.is_file() and (root / "inswapper_128.onnx").is_file():
            model = root / "inswapper_128.onnx"
        for file in (det, rec, model):
            if not file.is_file():
                raise FileNotFoundError(f"缺少模型 {file.name}，请先完成模型下载")
        selected = _choose_provider(provider)
        self._projection = _projection(model)
        self._photo_detector = _session(det, "CPU")
        self._recognizer = _session(rec, "CPU")  # used only while loading a photo
        self._detector = self._photo_detector
        self._live_side = _LIVE_CPU
        self._workers = None
        self._mesh = None
        mesh = mesh_model.model_path()
        if mesh is not None:
            try:
                self._mesh = _session(mesh, "CPU")
            except Exception:
                _LOG.warning("表情校正不可用，继续使用基础融合", exc_info=True)
        self._profile = None
        path = profile_path()
        if path is not None:
            try:
                self._profile = ProfileCheck(path)
            except (AttributeError, cv2.error):
                _LOG.warning("侧脸复核不可用，继续使用主检测器", exc_info=True)
        if selected != "CPU":
            try:
                live = _session(det, selected, live_detector=True)
                # Warm up before the camera opens. Failed accelerator setup
                # is recoverable because the CPU graph accepts dynamic sizes.
                warmup = np.zeros((1, 3, _LIVE_GPU, _LIVE_GPU), np.float32)
                live.run(None, {live.get_inputs()[0].name: warmup})
                self._detector = live
                self._live_side = _LIVE_GPU
                if (os.cpu_count() or 1) >= 4:
                    self._workers = ThreadPoolExecutor(_RESIZE_STRIPS - 1, thread_name_prefix="face-cpu")
            except Exception:
                _LOG.warning("检测加速不可用，改用 CPU", exc_info=True)
        try:
            self._swapper = _session(model, selected)
        except Exception:
            if selected == "CPU" or provider.lower() != "auto":
                raise
            _LOG.warning("换脸加速不可用，改用 CPU", exc_info=True)
            self._swapper = _session(model, "CPU")
        active = self._swapper.get_providers()
        self.provider = selected if _PROVIDERS[selected] in active else "CPU"
        self._image, self._identity = sorted(self._swapper.get_inputs(), key=lambda node: -len(node.shape))
        self._latent = self._profile_latent = None
        self._turn_views = {}
        self._turn_damping = {}
        self._front_support = 0.
        self._lip_tone = None
        self._lip_colour = None
        self._corner_colour = None
        self._beard_limit = 0.
        self._chin_level = 0.
        self._stubble = None
        self._eye_colour = None
        self._socket_cast = None
        self._nose_tone = None
        self.status = "请选择一张单人正面照"
        self._restorer = None
        if enhance and self.provider != "CPU":
            try:
                from .superres import find_model
                path = find_model(root)
                if path is not None:
                    net = _session(path, self.provider)
                    if _PROVIDERS[self.provider] in net.get_providers():
                        self._restorer = net
            except Exception:
                _LOG.warning("细节增强不可用，使用基础融合", exc_info=True)

    @property
    def enhancing(self):
        return getattr(self, "_restorer", None) is not None

    def _locate(self, frame: np.ndarray, side: int, *, inset=False, phase=0) -> np.ndarray:
        if not _valid_frame(frame):
            raise ValueError("图像无法读取")
        h, w = frame.shape[:2]
        extent = _LIVE_CPU if inset else side
        scale = extent / max(h, w)
        rh, rw = max(round(h * scale), 1), max(round(w * scale), 1)
        # Downsample the live frame with a low-pass filter to avoid the
        # detector seeing alternate rows of eyelashes as the camera pans.
        if side in (self._live_side, _LIVE_GPU) and scale < 0.75:
            resized = _reduce(frame, rw, rh, getattr(self, "_workers", None))
        else:
            resized = cv2.resize(frame, (rw, rh), interpolation=cv2.INTER_LINEAR)
        detector = self._detector if side == self._live_side else self._photo_detector

        def locate(dx, dy):
            img = np.zeros((side, side, 3), np.uint8)
            img[dy:dy + rh, dx:dx + rw] = resized
            blob = cv2.dnn.blobFromImage(img, 1 / 128, mean=(127.5,) * 3, swapRB=True)
            inputs = {detector.get_inputs()[0].name: blob}
            outputs = detector.run(None, inputs)
            points = _landmarks(outputs, side)
            offset = np.float32([dx, dy])
            # Check the current frame before any face can be used. Neither
            # the inset retry nor the 640px reference pass is a live input.
            profile = getattr(self, "_profile", None)
            if profile is not None and not inset and side in (self._live_side, _LIVE_GPU):
                profile.reject_distant(frame, outputs, side, points, scale, offset)
            return (points - offset) / scale

        try:
            if inset:
                # Keep the whole field centred in the smaller square, using
                # the already compiled 416px graph instead of a CPU session.
                points = locate((extent - rw) // 2 + phase, (extent - rh) // 2 + phase)
            else:
                points = locate(0, 0)
        except DetectionMiss as first:
            # Recheck the same frame at a different detector-grid offset.
            # Preserve the whole field of view, thresholds and multi-face gate.
            dx, dy = min(12, side - rw), min(12, side - rh)
            if inset or side != self._live_side or not (dx or dy):
                raise
            try:
                points = locate(dx, dy)
            except _WeakCandidate as second:
                # When both full views put a feature against the same
                # boundary, the person may already be leaving the frame.
                # End the previous preview instead of holding it on screen.
                if isinstance(first, _WeakCandidate):
                    if (first.edges(rw, rh) & second.edges(rw, rh, dx, dy)).any():
                        raise ValueError("面部靠近画面边缘，请移到镜头中央") from second
                    repeat = second.points - np.float32([dx, dy])
                    if np.linalg.norm(first.points - repeat, axis=1).max() <= 3:
                        second.repeated = repeat / scale
                raise
            except _NoCandidate:
                # With a 16:9 camera the 320px CPU pass sees only 180
                # rows of content. Try the dynamic CPU graph once at 416
                # only when both full-field passes found no candidates.
                # Never override weak, ambiguous or multi-person results.
                if (side != _LIVE_CPU or not isinstance(first, _NoCandidate)
                        or max(w, h) < _LIVE_GPU or max(w, h) < 1.5 * min(w, h)
                        or cv2.meanStdDev(resized)[1].max() < 4):
                    raise
                return self._locate(frame, _LIVE_GPU)
        if (
            not np.isfinite(points).all()
            or (points < 0).any()
            or (points >= [w, h]).any()
        ):
            raise ValueError("面部过小或不完整，请移近镜头")
        if np.linalg.norm(points[0] - points[1]) < 10:
            raise _NarrowEyes(points)
        return points

    def _encode_photo(self, crop):
        data = cv2.dnn.blobFromImage(crop, 1 / 127.5, mean=(127.5,) * 3, swapRB=True)
        key = self._recognizer.get_inputs()[0].name
        embedding = self._recognizer.run(None, {key: data})[0].reshape(1, 512)
        return _normalized(_normalized(embedding) @ self._projection)

    def _photo_pair(self, photo, matrix):
        crop = _sample(photo, matrix, 112)
        straight = self._encode_photo(crop)
        flipped = self._encode_photo(cv2.flip(crop, 1))
        if (straight * flipped).sum() < .8:
            return None
        return _normalized(straight + flipped)

    def _encode_turns(self, photo, matrix):
        """Build two directional descriptors once, before opening the camera."""
        views = {}
        base = self._profile_latent
        for side in (-1, 1):
            shifted = matrix.copy()
            shifted[0, 2] += 8 * side
            view = self._photo_pair(photo, shifted)
            if view is not None and (view * base).sum() >= .86:
                views[side] = _normalized(.75 * view + .25 * base)

        # With the head turned, horizontal distances shorten. Sample the
        # original photo at a second aspect ratio about the 112px crop centre.
        # Combine features only, never stretch the video or blend old frames.
        for side, view in views.items():
            narrow = matrix.copy()
            narrow[0] *= .92
            narrow[0, 2] += 55.5 * .08 + 10 * side
            try:
                extra = self._photo_pair(photo, narrow)
            except Exception:
                _LOG.warning("额外侧脸取样失败，继续使用已验证的照片特征", exc_info=True)
                continue
            if extra is None or (extra * base).sum() < .80 or (extra * view).sum() < .85:
                continue
            combined = _normalized(view + _normalized(.75 * extra + .25 * base))
            if (combined * base).sum() >= .86:
                views[side] = combined
        return views

    def _calibrate_turns(self, sample, views):
        """Probe the two full-turn inputs on the selected still, never on live frames."""
        self._turn_damping = {}
        # A reliable embedding of a shifted crop can still be exaggerated
        # by the generator at the end of the turn. Re-encode its output at
        # the same 112px alignment as the original photograph.
        if not views or np.ptp(sample) < 32:
            return views
        base = self._latent.astype(np.float32, copy=False)

        def probe(vector):
            prediction = self._predict_face(sample, vector.astype(self._latent.dtype), sample)
            return self._encode_photo(prediction[:112, 8:120])

        result = views.copy()
        damping = {}
        neutral = None
        for side, view in views.items():
            # Probe the normal full-profile range (gain up to 1.42 + .10).
            projected = probe(1.5 * view)
            score = float((projected * base).sum())
            amount = _turn_damping(score, float((projected * view).sum()))
            if amount > .01:
                damping[side] = amount
            if not .50 < score < .82:
                continue
            weight = .35 * _smoothstep((.82 - score) / .12)
            weight *= _smoothstep((score - .50) / .10)
            # Near either limit, leave the original vector bit-exact.
            # Even a tiny change can toggle pixels after quantization.
            if weight < .01:
                continue
            if neutral is None:
                neutral = probe(base)
                confidence = float((neutral * base).sum())
                if not .85 <= confidence <= 1.001:
                    return views
            # Transfer only a bounded part of the change observed when
            # generating the original pose. Keep the direction-specific
            # descriptor unit length so the live gain ramp is unchanged.
            candidate = _normalized(view + np.float32(weight) * (neutral - base))
            if (candidate * base).sum() >= .86 and (candidate * view).sum() >= .98:
                result[side] = candidate
        self._turn_damping = damping
        return result

    def _turn_reference(self, anchors, gain):
        profile = getattr(self, "_profile_latent", None)
        if profile is None or gain <= 1.24:
            return profile
        shift = anchors[2, 0] - anchors[:2, 0].mean()
        view = self._turn_views.get(1 if shift > 0 else -1)
        if view is None:
            return profile
        if gain >= 1.40:
            return view
        # Ease back to the centred pair before returning to the frontal
        # descriptor. Full offset at a shallow angle can darken the lip.
        mix = float(_smoothstep((gain - 1.24) / .16))
        return _normalized(profile + mix * (view - profile))

    def set_source(self, photo_bgr: np.ndarray) -> None:
        """Cache the reference. A failed change clears all descriptors."""
        self.reset_tracking()
        self.photo_advice = ""
        self._closed_photo = None
        self._irises = None
        self._latent = self._profile_latent = None
        self._turn_views = {}
        self._turn_damping = {}
        self._front_support = 0.
        self._lip_tone = None
        self._lip_colour = None
        self._corner_colour = None
        self._beard_limit = 0.
        self._chin_level = 0.
        self._stubble = None
        self._eye_colour = None
        self._socket_cast = None
        self._nose_tone = None
        try:
            points = self._locate(photo_bgr, 640)
            crop, matrix = _align(photo_bgr, points, 112)
            latent = self._encode_photo(crop)
            self._latent = latent.astype(_input_type(self._identity), copy=False)
        except ValueError as error:
            self.status = str(error)
            raise
        # No extra detection or recognition on live frames. The original
        # aligned pair remains available if an offset crop is unreliable.
        try:
            mirror = self._encode_photo(cv2.flip(crop, 1))
            if (latent * mirror).sum() >= .8:
                self._profile_latent = _normalized(latent + mirror)
                self._turn_views = self._encode_turns(photo_bgr, matrix)
        except Exception:
            _LOG.warning("部分侧脸特征不可用，继续使用已提取的照片特征", exc_info=True)
        try:
            sample, matrix = _align(photo_bgr, points, 128)
            anchors = points @ matrix[:, :2].T + matrix[:, 2]
            try:
                self._turn_views = self._calibrate_turns(sample, self._turn_views)
            except Exception:
                _LOG.warning("转头校准失败，继续使用原照片特征", exc_info=True)
            self._front_support = _front_agreement(latent, self._profile_latent, self._turn_views)
            self._nose_tone = _photo_nose(sample, anchors)
            self._corner_colour = _corner_colour(sample, anchors)
            self._eye_colour = _photo_eye_colour(sample, anchors)
            self._socket_cast = _photo_socket(sample, anchors)
            if getattr(self, "_mesh", None) is not None:
                mesh = expression.measure(self._mesh, sample)
                self.photo_advice = expression.photo_advice(mesh, anchors)
                self._lip_tone = expression.photo_tone(sample, mesh, anchors)
                self._lip_colour = expression.photo_lip_colour(sample, mesh, anchors)
                self._irises = expression.photo_irises(sample, mesh)
                if not self._irises:
                    self._closed_photo = _closed_photo(mesh, anchors, self._profile_latent, self._turn_views)
                self._beard_limit, self._chin_level = expression.photo_beard_limits(sample, mesh, anchors)
                if self._beard_limit:
                    self._stubble = stubble.reference(sample, mesh, photo_bgr, matrix)
        except Exception:
            _LOG.warning("无法完整测量参考照局部色调，保留未测区域原有效果", exc_info=True)
        self.status = "人脸已就绪"

    def reset_tracking(self):
        self._registration = None

    @_one_alignment()
    def _live_alignment(self, frame, *, view=None, checks=None):
        if view is None:
            view = _apply_gain(frame, _cast_gain(frame))
        points, crop, matrix = self._locate_live(view, hold_source=frame)
        if view is not frame:
            # Reuse only coordinates. Occlusion, expression and colour
            # matching must all see the actual camera pixels.
            crop = _sample(frame, matrix, 128)
        # In a tilted profile the eyes and nose can lie outside the fixed
        # foreground test windows. A completely clipped patch over both
        # eyes or the nose supplies no evidence of a clear return.
        gap = np.minimum(points, np.array(frame.shape[1::-1]) - 1 - points).min()
        height = np.linalg.norm(points[3:].mean(0) - points[:2].mean(0))
        deep_profile = (height * 512 >= 32 * max(frame.shape[:2])
                        and np.linalg.norm(points[1] - points[0]) < .4 * height)
        edge = gap < 1.5 * height
        if not (edge or deep_profile):
            return points, crop, matrix
        anchors = points @ matrix[:, :2].T + matrix[:, 2]
        if deep_profile and covered_feature(crop, anchors):
            raise ObscuredFace("面部遮挡过多，请移开遮挡物")
        if edge:

            def clipped(point):
                patch = cv2.getRectSubPix(crop, (9, 9), tuple(point))
                return patch.max() <= 3 or patch.min() >= 252

            if clipped(anchors[2]) or (clipped(anchors[0]) and clipped(anchors[1])):
                if int(crop.max()) - int(crop.min()) > 60:
                    raise ObscuredFace("面部遮挡过多，请移开遮挡物")
            # At 320 a distant person can change the foreground fit
            # just enough to pass normal alignment and skip recovery.
            # Also veto separate small face proposals on this path.
            profile = getattr(self, "_profile", None)
            if deep_profile and getattr(self, "_live_side", None) == _LIVE_CPU and profile is not None:
                profile.reject_multiple(view, small_background=True)
        else:
            # In a deep profile only one eye and lip corner are visible.
            # Check the original pixels even after colour-corrected detection.
            near = int(anchors[2, 0] < anchors[:2, 0].mean())
            for index in (near, 2, 3 + near):
                patch = cv2.getRectSubPix(crop, (9, 9), tuple(anchors[index]))
                # Resampling or compression can put a faint texture on
                # a flat obstruction. Ignore the interpolated outer row.
                # Require local contrast outside the core so dark scenes
                # and underexposed faces do not count as obstructions.
                flat = (patch == patch[0, 0]).all()
                # Interpolation can push one edge of a solid block
                # into the centre window. Count the same 7x7 area of
                # exact matches only when the entire core is constant.
                if not flat and ((patch[2:-2, 2:-2] == patch[4, 4]).all()
                                 and np.count_nonzero((patch == patch[4, 4]).all(axis=2)) >= 49
                                 or np.ptp(patch[1:-1, 1:-1], axis=(0, 1)).max() <= 3):
                    surround = cv2.getRectSubPix(crop, (21, 21), tuple(anchors[index]))
                    flat = cv2.meanStdDev(surround)[1].max() >= 16
                if flat:
                    raise ObscuredFace("面部遮挡过多，请移开遮挡物")
            # A small background face can be missed when the auxiliary
            # views are scaled for the foreground profile. Check the
            # full field, using this pass only to reject multiple faces.
            profile = getattr(self, "_profile", None)
            if profile is not None:
                workers = getattr(self, "_workers", None)
                if workers is None or checks is None:
                    profile.reject_multiple(view, workers=workers)
                else:
                    # The auxiliary detector is idle during inference. Do
                    # not recursively submit resize work to the same pool.
                    checks.append(workers.submit(profile.reject_multiple, view))
        return points, crop, matrix

    def _locate_live(self, frame, *, hold_source=None):
        # A miss, a point off screen, multiple faces or a failed reference
        # photo never enters the profile rescue path.
        check = getattr(self, "_profile", None)
        try:
            points = self._locate(frame, self._live_side)
        except _WeakCandidate as error:
            if _check_missed_profile(hold_source, error.repeated) and check is not None:
                check.reject_multiple(frame, small_background=True)
            raise
        except _NarrowEyes as error:
            if check is None or self._live_side != _LIVE_GPU:
                raise
            return self._checked_inset(frame, error.points, hold_source)
        try:
            crop, matrix = _align(frame, points, 128)
        except DetectionMiss:
            if check is None:
                raise
            confirmed = check.confirm(frame, points, workers=getattr(self, "_workers", None))
            if confirmed is not None:
                try:
                    crop, matrix = _align(frame, confirmed, 128)
                    return confirmed, crop, matrix
                except DetectionMiss:
                    pass
            from .profile import _NoseBoundary, _profile, agree, lower_clearance
            primary = _profile(points)
            can_confirm = confirmed is not None or primary is None
            if self._live_side == _LIVE_GPU:
                return self._checked_inset(frame, points, hold_source,
                                           can_confirm=can_confirm, confirmed=confirmed)

            # A wide CPU image occupies just 180 of 320 rows at 16:9.
            # A single strong profile can lose eye separation as it pans
            # across the grid. Re-centre the whole image in the padding
            # only for a large, fully visible face. No crop or upscaling.
            h, w = frame.shape[:2]
            height = np.linalg.norm(points[3:].mean(0) - points[:2].mean(0))
            gap = np.minimum(points, [w - 1, h - 1] - points).min()
            edge = gap < 1.5 * height
            lower = gap < height
            if (self._live_side != _LIVE_CPU or max(w, h) < 1.5 * min(w, h)
                    or np.rint(height) <= 48):
                raise
            try:
                if (height * (448 if edge else 512) < 32 * max(w, h)
                        or (lower and (primary is None
                                       or not lower_clearance(points, frame.shape, height, hint=True)))):
                    raise
                retry = self._inset_alignment(frame, points, can_confirm=can_confirm, padded=edge)
            except DetectionMiss:
                # A failed fit would otherwise allow replay of the last
                # good frame before the ordinary obstruction checks run.
                # Use the hint only to veto a hold, never to render a face.
                if _check_missed_profile(hold_source, points):
                    check.reject_multiple(frame, small_background=True)
                raise
            refined = retry[0]
            gate = _profile(refined)
            if (gate is None or np.linalg.norm(refined[gate[1]] - points[gate[1]]) > .12 * height
                    or (lower and not lower_clearance(refined, frame.shape, gate[0]))
                    or (primary is not None and agree(points, refined) is None)
                    or (confirmed is not None and agree(confirmed, refined) is None)):
                raise
            # Require independent full-field evidence at the proposed nose.
            # A low profile can put the nose just outside the 640 grid's
            # box. Sample more densely before the separate 768 veto, with
            # no fallback if the box misses or another person is present.
            try:
                check.reject_multiple(frame, returning=refined[2], max_side=704 if lower else 640)
            except _NoseBoundary as error:
                # Keep the original transient miss. Turning it into a
                # hard cover would also hide the next valid frame.
                raise DetectionMiss(str(error)) from error
            return retry
        return points, crop, matrix

    def _checked_inset(self, frame, points, hold_source, **options):
        # The accelerated path can fail before the crop is made, too.
        # Check the original camera pixels before allowing any short hold.
        try:
            return self._inset_alignment(frame, points, **options)
        except DetectionMiss:
            if _check_missed_profile(hold_source, points):
                self._profile.reject_multiple(frame, small_background=True)
            raise

    def _inset_alignment(self, frame, primary, *, can_confirm=True, confirmed=None, padded=False):
        from .profile import _profile, agree

        # At large yaw even a large face can project the eyes <10px apart.
        # These landmarks are a consistency check ONLY. Require two other
        # valid measurements of the same face and a full geometry check.
        axis = primary[3:].mean(0) - primary[:2].mean(0)
        height = np.linalg.norm(axis)
        across = np.array([axis[1], -axis[0]])
        eye = (primary[1] - primary[0]) @ across
        lip = (primary[4] - primary[3]) @ across
        nose = (primary[2] - primary[:2].mean(0)) @ across
        # A 40–48 px eye-to-mouth span is only 10–12 samples in the
        # 320 px inset at 720p. A one-pixel pan can lose the near eye.
        # Recheck the entire field with a different grid phase or a
        # higher sampling density, only for a plausible single profile.
        if (40 <= height and np.rint(height) <= 48 and 512 * height >= 16 * max(frame.shape[:2])
                and np.linalg.norm(primary[1] - primary[0]) >= 10):
            clearance = np.minimum(primary, np.array(frame.shape[1::-1]) - 1 - primary).min()
            if clearance >= .30 * height and _profile(primary) is not None:
                return self._small_profile_alignment(frame, primary, height)
        compact = not (height >= 48 and 0.05 * height ** 2 < eye < 0.60 * height ** 2
                       and lip > 0.02 * height ** 2 and abs(nose) > 0.18 * height ** 2)
        if compact:
            from .profile import lower_hint
            if (self._live_side != _LIVE_GPU or not can_confirm
                    or not lower_hint(frame.shape, primary, axis, height, self._live_side)):
                raise DetectionMiss("面部角度过大或被遮挡，请正对镜头")
        # Use the same canonical direction on mirrored camera streams.
        view = cv2.flip(frame, 1) if nose > 0 else frame
        # A well-sized side view can move between detector grid cells. When
        # only the geometry fails, try one shifted placement in the padding.
        # Never retry a miss, a disagreement, or a multi-person detection.
        # A returning CPU profile can need the shifted grid. Keep the
        # content at 320 and use the dynamic CPU graph's extra padding.
        side = _LIVE_GPU if padded else self._live_side
        can_shift = side >= _LIVE_CPU + 8
        first_inset = None
        for phase in (0, 8):
            narrow = None
            try:
                secondary = self._locate(view, side, inset=True, phase=phase)
            except _NarrowEyes as error:
                secondary, narrow = error.points, error
            if nose > 0:
                secondary = secondary[[1, 0, 2, 4, 3]]
                secondary[:, 0] = frame.shape[1] - 1 - secondary[:, 0]
            error = np.linalg.norm(secondary - primary, axis=1)
            if compact:
                # The live hint gives the direction only. Both inset
                # phases must independently find a well-formed profile.
                if narrow is not None:
                    raise narrow
                if error.max() > .12 * height or _profile(secondary) is None:
                    raise DetectionMiss("侧脸位置不稳定，请稍微转向镜头")
                if not phase:
                    first_inset = secondary
                    continue
                points = self._profile.confirm_lower(
                    frame, primary, first_inset, secondary, height, int(nose < 0),
                    workers=getattr(self, "_workers", None))
                if points is None:
                    raise DetectionMiss("侧脸位置不稳定，请稍微转向镜头")
                crop, matrix = _align(frame, points, 128)
                _check_frame_margin(frame.shape, points, matrix, False)
                if foreground(crop, _soft_alpha()) is not None:
                    raise ObscuredFace("面部遮挡过多，请移开遮挡物")
                return points, crop, matrix
            if error.max() > 0.12 * height:
                if narrow is not None:
                    # Preserve immediate cover for an invalid narrow hint.
                    # DetectionMiss would permit a hold of the previous frame.
                    raise narrow
                # At full yaw the first detector can collapse both eyes
                # around a reliable midpoint. Only that hint is ambiguous.
                # Never move the nose/lips or retry a disputed valid pose.
                if (not phase and self._live_side == _LIVE_GPU and can_confirm
                        and np.linalg.norm(primary[1] - primary[0]) < 10
                        and error[:2].max() <= .14 * height and error[2:].max() <= .12 * height
                        and np.linalg.norm((secondary[:2] - primary[:2]).mean(0)) <= .06 * height
                        and _profile(secondary) is not None):
                    fitted = self._confirm_collapsed_eyes(frame, primary, secondary, height)
                    if fitted is not None:
                        return fitted
                raise DetectionMiss("侧脸位置不稳定，请稍微转向镜头")
            if narrow is not None:
                if ((secondary[1] - secondary[0]) @ across <= 0.05 * height**2
                        or (secondary[4] - secondary[3]) @ across <= 0.02 * height**2):
                    raise narrow
                if not phase and can_shift and np.linalg.norm(primary[1] - primary[0]) >= 10:
                    continue
            # If the hint itself is too narrow, confirm() has no valid
            # geometry to sample. Never retry a weak or disputed observation.
            if can_confirm and _profile(secondary) is None:
                result = self._edge_on_alignment(frame, primary, secondary, height, int(nose < 0))
                if result is not None:
                    return result
            if narrow is not None:
                # Both unshifted observations passed independent confirmation,
                # but failed alignment. The shifted hint is never rendered.
                if confirmed is not None and first_inset is not None:
                    points = self._profile.refine_return(
                        frame, primary, secondary, confirmed, first_inset,
                        workers=getattr(self, "_workers", None))
                    if points is not None:
                        try:
                            crop, matrix = _align(frame, points, 128)
                            _check_frame_margin(frame.shape, points, matrix, False)
                        except DetectionMiss:
                            raise narrow
                        if foreground(crop, _soft_alpha()) is None:
                            return points, crop, matrix
                raise narrow
            # Only the 416 path uses the inset's orientation for nose
            # confirmation. The 320 return has its own original-field
            # nose check after the inset and must keep its veto order.
            fused = self._profile.confirm(
                frame, secondary, workers=getattr(self, "_workers", None), inset=True,
                mirrored_inset=self._live_side == _LIVE_GPU and nose > 0)
            if (fused is None or np.linalg.norm(fused[1] - fused[0]) < 10
                    or np.max(np.linalg.norm(fused - primary, axis=1)) > 0.16 * height):
                raise DetectionMiss("侧脸位置不稳定，请稍微转向镜头")
            try:
                crop, matrix = _align(frame, fused, 128)
            except DetectionMiss:
                if not phase and can_shift:
                    first_inset = fused
                    continue
                if not can_confirm:
                    raise
                result = self._edge_on_alignment(frame, primary, secondary, height, int(nose < 0), fused)
                if result is not None:
                    return result
                # On a return, both inset phases can agree but still project
                # the eyes too close together. Use the confirmed second grid
                # as the sampling anchor. The full-frame hint only vetoes.
                gap = np.minimum(primary, np.array(frame.shape[1::-1]) - 1 - primary).min()
                # When both inset fits failed, reserve the full area below
                # the mouth (about 35 of 40 aligned pixels) on CPU returns.
                lower = padded and self._live_side == _LIVE_CPU and .875 * height <= gap < height
                if first_inset is None or not (lower or height <= gap < 1.5 * height):
                    raise
                points = self._profile.refine_return(
                    frame, secondary, primary, fused, first_inset,
                    workers=getattr(self, "_workers", None), both_insets=True, lower=lower)
                if points is None or (confirmed is not None and agree(confirmed, points) is None):
                    raise
                crop, matrix = _align(frame, points, 128)
                _check_frame_margin(frame.shape, points, matrix, False)
                landmarks = points @ matrix[:, :2].T + matrix[:, 2]
                visible = int(nose < 0)
                for i in (visible, 2, 3 + visible):
                    patch = cv2.getRectSubPix(crop, (7, 7), tuple(landmarks[i]))
                    if np.ptp(patch, axis=(0, 1)).max() <= 3:
                        raise ObscuredFace("面部遮挡过多，请移开遮挡物")
                if foreground(crop, _soft_alpha()) is not None:
                    raise ObscuredFace("面部遮挡过多，请移开遮挡物")
                return points, crop, matrix
            return fused, crop, matrix

    def _confirm_collapsed_eyes(self, frame, primary, secondary, height):
        """An independent fit must satisfy the original limit on every point."""
        from .profile import agree

        if (height * 448 < 32 * max(frame.shape[:2])
                or np.minimum(primary, np.array(frame.shape[1::-1]) - 1 - primary).min() < .8 * height):
            return None
        fused = self._profile.confirm(frame, secondary, workers=getattr(self, "_workers", None), inset=True)
        if (fused is None or agree(secondary, fused) is None
                or np.linalg.norm(fused[1] - fused[0]) < 10
                or np.linalg.norm(fused - primary, axis=1).max() > .12 * height
                or np.linalg.norm(fused - secondary, axis=1).max() > .08 * height):
            return None
        crop, matrix = _align(frame, fused, 128)
        _check_frame_margin(frame.shape, fused, matrix, False)
        self._profile.reject_multiple(frame, small_background=True)
        return fused, crop, matrix

    def _edge_on_alignment(self, frame, primary, secondary, height, visible, fused=None):
        """Confirm an interior profile using full-field auxiliary samples.

        Narrow raw coordinates specify orientation and the sampling grid
        only. Never render from them. Keep the ordinary alignment tests.
        """
        from .profile import _profile, agree

        h, w = frame.shape[:2]
        # Keep 32 eye-to-mouth samples for each full-field profile check.
        # If 448 px cannot deliver them, require a valid profile from at
        # least one live pass and direct agreement at the denser scale.
        dense = height * 448 < 32 * max(w, h)
        if dense and fused is None and _profile(primary) is None:
            return None
        if ((fused is None and _profile(secondary) is not None)
                or height * 512 < 32 * max(w, h)
                or np.minimum(primary, [w - 1, h - 1] - primary).min() < 1.5 * height):
            return None

        # The hint may be foreshortened but must have the expected
        # feature order, direction and tilt in both live detections.
        for p in (primary, secondary):
            eyes = p[:2].mean(0)
            axis = p[3:].mean(0) - eyes
            size = np.linalg.norm(axis)
            if dense and (size * 512 < 32 * max(w, h)
                          or np.minimum(p, [w - 1, h - 1] - p).min() < 1.5 * size):
                return None
            down = axis / size
            across = np.array([down[1], -down[0]])
            eye, mouth, nose = (p[1] - p[0]) / size, (p[4] - p[3]) / size, (p[2] - eyes) / size
            if not (.05 < eye @ across < .25 and .02 < mouth @ across < .20
                    and abs(eye @ down) < .14 and abs(mouth @ down) < .14
                    and .24 < abs(nose @ across) < .58 and .25 < nose @ down < .72
                    and (nose @ across < 0) == visible):
                return None

        # Each pair covers the whole image at two grid phases. Both
        # detections must be confident, single and consistent. If the
        # original geometry was usable, require its agreement as well.
        # Only an invalid hint makes agree(hint, observation) undefined
        # by construction. In that case test the observations themselves.
        def sample(detail, midscale=False):
            result, pair = self._profile._sample_pair(
                frame, secondary, (height, visible), getattr(self, "_workers", None),
                detail=detail, midscale=midscale)
            if pair is None or (fused is not None and result is None):
                return None
            first, second = pair
            if np.linalg.norm(first - second, axis=1).max() > .06 * height:
                return None
            return agree(first, second)

        fine = sample(True, midscale=dense)
        if fine is None:
            return None
        coarse = fused if fused is not None else sample(False)
        if coarse is None:
            return None
        confirmed = agree(coarse, fine)
        if confirmed is None and fused is None and not dense:
            # Both eyes can shift together between pyramid scales on a
            # near-edge-on face. An isolated eye jump or unstable mouth
            # is not that case. Require one more full-field pair at the
            # intermediate 32 px scale, with agreement on both sides.
            shift = (coarse - fine) / height
            if (np.linalg.norm(shift[0] - shift[1]) > .06
                    or np.linalg.norm(shift[2:], axis=1).max() > .12):
                return None
            middle = sample(True, midscale=True)
            if middle is None:
                return None
            low, high = agree(coarse, middle), agree(middle, fine)
            if low is None or high is None:
                return None
            confirmed = agree(low, high)
            if (confirmed is None or agree(coarse, confirmed) is None
                    or agree(fine, confirmed) is None):
                return None
        if confirmed is None or np.linalg.norm(confirmed[1] - confirmed[0]) < 10:
            return None
        if dense:
            size = np.linalg.norm(confirmed[3:].mean(0) - confirmed[:2].mean(0))
            if (size * 512 < 32 * max(w, h)
                    or np.minimum(confirmed, [w - 1, h - 1] - confirmed).min() < 1.5 * size):
                return None
        for p in (primary, secondary):
            error = np.linalg.norm(confirmed - p, axis=1)
            if error.max() > .16 * height or error[visible] > .12 * height:
                return None
        try:
            crop, matrix = _align(frame, confirmed, 128)
        except DetectionMiss:
            return None
        if foreground(crop, _soft_alpha()) is not None:
            return None
        return confirmed, crop, matrix

    def _small_profile_alignment(self, frame, primary, height):
        from .profile import agree

        # Keep the entire field for both checks. Do not retry a miss,
        # disagreement or multi-person detection on another grid.
        h, w = frame.shape[:2]
        scale = (_LIVE_GPU - 32) / max(h, w)
        if self._live_side == _LIVE_GPU and height < 48 and 13 <= height * scale <= 16:
            # In this size band, keep the nose at a stable phase of the
            # 16 px detector grid. The 32 px reserve fits every translation
            # without excluding a second face or clipping a frame corner.
            shift = (np.float64([12, 5.5]) - primary[2] * scale) % 16
            # Supersample the translation. _locate area-averages this
            # canvas into the existing live graph. Align pixel centres.
            matrix = np.column_stack((np.eye(2) * (3 * scale), 3 * shift + 1))
            padded = cv2.warpAffine(frame, matrix, (_LIVE_GPU * 3,) * 2)
            found = self._locate(padded, _LIVE_GPU)
            secondary = ((found / 3 - shift) / scale).astype(np.float32)
            if (not np.isfinite(secondary).all() or (secondary < 0).any()
                    or (secondary >= [w, h]).any() or np.linalg.norm(secondary[1] - secondary[0]) < 10):
                raise ValueError("面部过小或不完整，请移近镜头")
        else:
            secondary = self._locate(frame, 512)
        if np.max(np.linalg.norm(secondary - primary, axis=1)) > .12 * height:
            raise DetectionMiss("侧脸位置不稳定，请稍微转向镜头")
        fused = self._profile.confirm(frame, secondary, workers=getattr(self, "_workers", None))
        if (fused is None or np.linalg.norm(fused[1] - fused[0]) < 10
                or np.max(np.linalg.norm(fused - primary, axis=1)) > .16 * height
                or agree(primary, fused) is None):
            raise DetectionMiss("侧脸位置不稳定，请稍微转向镜头")
        crop, matrix = _align(frame, fused, 128)
        return fused, crop, matrix

    def _measure_expression(self, crop):
        # Overlap generated-face measurement with restoration of this frame.
        if getattr(self, "_workers", None) is not None:
            return self._workers.submit(expression.measure, self._mesh, crop)
        done = Future()
        try:
            done.set_result(expression.measure(self._mesh, crop))
        except Exception as exc:
            done.set_exception(exc)
        return done

    def _predict_face(self, model_input, reference, crop, balance=None, zoom=None):
        # Give both predictions the same neutral lighting, then restore
        # the camera cast before blending. Never trust an echoed input.
        image = model_input if zoom is None else cv2.warpAffine(
            model_input, zoom, (128, 128), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT101)
        neutral = _apply_gain(image, balance)
        data = cv2.dnn.blobFromImage(neutral, 1 / 255, swapRB=True)
        inputs = {
            self._image.name: data.astype(_input_type(self._image), copy=False),
            self._identity.name: reference,
        }
        output = self._swapper.run(None, inputs)[0]
        if output.shape != (1, 3, 128, 128) or not np.isfinite(output).all():
            raise ValueError("换脸模型输出异常")
        rgb = np.clip(output[0].transpose(1, 2, 0) * 255, 0, 255).astype(np.uint8)
        face = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        if balance is not None or zoom is not None:
            if any(cv2.norm(face, src, cv2.NORM_INF) <= 1 for src in (neutral, image, crop, model_input)):
                raise ValueError("人脸未成功替换，已暂停输出")
        if balance is not None:
            face = _apply_gain(face, 1 / balance)
        if zoom is not None:
            # Restore the original coordinate system before expression
            # checks and blending. The outer border uses generated pixels.
            face = cv2.warpAffine(face, zoom, (128, 128), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
                                  borderMode=cv2.BORDER_REPLICATE)
        if (cv2.norm(face, crop, cv2.NORM_INF) <= 1 or
                (model_input is not crop and cv2.norm(face, model_input, cv2.NORM_INF) <= 1)):
            raise ValueError("人脸未成功替换，已暂停输出")
        return face

    def process(self, frame_bgr: np.ndarray) -> np.ndarray | None:
        """Always detect the current frame. A missed detection clears all history."""
        previous = getattr(self, "_registration", None)
        self.reset_tracking()
        self.tracking_miss = False
        if self._latent is None:
            self.status = "请先选择有效的单人照片"
            return None
        checks = []
        try:
            balance = _cast_gain(frame_bgr)
            points, crop, matrix = self._live_alignment(
                frame_bgr, view=_apply_gain(frame_bgr, balance), checks=checks)
            # Inference can cross the history timeout. Use one observation
            # time for pose, motion and expression, then stamp the new result
            # only after a successful render.
            observed = time.monotonic()
            if previous is not None and not previous.current(frame_bgr.shape, now=observed):
                previous = None
            _check_frame_margin(frame_bgr.shape, points, matrix, previous is not None)
            refined = None
            if previous is not None:
                refined = previous.refine(crop, points, matrix, frame_bgr.shape, now=observed)
                if refined is not None:
                    matrix = refined
                    crop = _sample(frame_bgr, matrix, 128)
            obstruction = foreground(crop, _soft_alpha())
            anchors = points @ matrix[:, :2].T + matrix[:, 2]
            if obstruction is None and previous is not None:
                anchors = previous.render_anchors(anchors)
            live = generated = residual = smile = stubble_edges = None
            dim = DimEye(previous)
            seam = ProfileSeam(previous)
            model_input = crop
            beard = 0.
            if (getattr(self, "_mesh", None) is not None and obstruction is None
                    and expression.visibility(anchors)):
                try:
                    live = expression.measure(self._mesh, crop)
                    tone = expression.oral_profile(crop, live)
                    model_input = expression.speech_input(crop, live, anchors, tone)
                    model_input, beard = expression.beard_input(
                        model_input, live, anchors, getattr(self, "_beard_limit", 0.))
                except Exception:
                    _LOG.warning("表情测量已停用，继续使用基础融合", exc_info=True)
                    self._mesh = live = None
            last_gain = previous.gain if previous is not None else None
            if last_gain is None and getattr(self, "_turn_views", None):
                side = 1 if anchors[2, 0] > anchors[:2, 0].mean() else -1
                gain = _reference_gain(anchors, initial_view=side in self._turn_views)
            else:
                gain = _reference_gain(anchors, last_gain)
                if last_gain is not None and refined is not None and obstruction is None:
                    gain = _steady_profile_gain(previous, crop, anchors, gain)
            direction = gain
            if last_gain is not None and obstruction is None:
                direction = _turn_direction(anchors, previous, gain, getattr(self, "_turn_views", None))
            view = direction
            if obstruction is None:
                view = _oblique_view(anchors, direction, getattr(self, "_turn_views", None))
            damping = 0.
            if obstruction is None and view > 1.20:
                side = 1 if anchors[2, 0] > anchors[:2, 0].mean() else -1
                damping = getattr(self, "_turn_damping", {}).get(side, 0.)
            turn_vector = self._turn_reference(anchors, view)
            reference = _reference_input(self._latent, turn_vector, gain, direction=view, damping=damping)
            if obstruction is None:
                # A faint shadow can toggle the beard estimate during speech.
                # Do not let that turn off the support for this pose.
                boost = max(.18 * beard, _turn_strength(previous, anchors, crop, gain))
                # At small yaw use a little of the reflected photo when
                # both shifted views agree. Return continuously to the
                # original direction before the profile transition.
                span = anchors[1, 0] - anchors[0, 0]
                pair = getattr(self, "_profile_latent", None)
                if pair is not None and span > 28 and gain < 1.15:
                    support = min(.06, float(np.linalg.norm(pair - self._latent)))
                    front = _smoothstep((span - 28) / 6) * _smoothstep((1.15 - gain) / .12)
                    agreement = getattr(self, "_front_support", 0.)
                    if agreement and view < 1.20:
                        # _oblique_view starts at 1.20 when the two pose
                        # thresholds meet. Fade out before crossing either
                        # boundary, including when the tracked gain lags.
                        yaw = abs(anchors[2, 0] - anchors[:2, 0].mean())
                        leaving = _smoothstep((34 - span) / 2) * _smoothstep((yaw - 9) / 2)
                        weight = float(front * _smoothstep((1.20 - view) / .10)
                                       * agreement * (1 - leaving))
                        primary = self._latent.astype(np.float32, copy=False)
                        mix = .5 * weight
                        mixed = _normalized((1 - mix) * primary + mix * pair)
                        reference = (mixed * gain).astype(reference.dtype, copy=False)
                        support += .04 * weight
                    boost = max(boost, support * float(front))
                if boost:
                    reference = reference * (1 + boost)
                closed = getattr(self, "_closed_photo", None)
                if closed is not None:
                    reference = closed.apply(reference, view)
            workers = getattr(self, "_workers", None)
            eye = lip = probes = None
            speech_recovered = False
            if workers is not None and obstruction is None and getattr(self, "_mesh", None) is not None:
                # Serialize both camera measurements on the idle mesh
                # during generation. Verify the rendered lips only later.
                probes = workers.submit(expression.profile_samples, self._mesh, crop, anchors, seam)
            zoom = _profile_zoom(anchors) if obstruction is None else None

            def track_motion():
                # Both flows read only the final camera crop and its history.
                # Neither can apply a correction until this face is rendered.
                gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
                return gray, temporal.prepare(gray, previous), contour.prepare(gray, anchors, previous)

            motion = None
            try:
                if workers is not None and previous is not None and obstruction is None:
                    motion = workers.submit(track_motion)
                if (obstruction is None and model_input is crop and getattr(self, "_mesh", None) is not None
                        and getattr(previous, "eye_contrast", None) is not None and previous.rigid > .5):
                    # Only recurrent false squints need the *current* eye
                    # probe before generation. Never wait on a later frame.
                    try:
                        if probes is not None:
                            eye, lip = probes.result()
                        else:
                            eye = Future()
                            eye.set_result(expression.profile_eye(self._mesh, crop, anchors))
                        model_input = expression.profile_input(crop, anchors, eye.result(), previous, dim)
                    except Exception:
                        eye = None
                        dim.contrast = None
                        _LOG.warning("本帧侧脸输入校正不可用，保留常规处理", exc_info=True)
                face = self._predict_face(model_input, reference, crop, balance, zoom)
                # A second face or detector failure must stop this frame
                # before restoration, blending or saving tracking history.
                for check in checks:
                    check.result()
                checks.clear()
            finally:
                # Even a failed swap cannot leave a mesh call running into
                # the next frame. Each probe has its own fallback below.
                if probes is not None and not probes.done():
                    wait([probes])
                if motion is not None and not motion.done():
                    wait([motion])
            if obstruction is None and getattr(self, "_mesh", None) is not None:
                try:
                    if probes is not None:
                        eye, lip = probes.result()
                    elif eye is None:
                        eye = Future()
                        eye.set_result(expression.profile_eye(self._mesh, crop, anchors))
                    measured = eye.result()
                except Exception:
                    # Never pass a failed Future on to profile_blink.
                    _LOG.warning("本帧眼部测量失败，跳过侧脸校正", exc_info=True)
                    eye = Future()
                    measured = None
                    eye.set_result(None)
                if measured is not None:
                    try:
                        def retry_eye(image):
                            shading = (getattr(self, "_irises", None) or {}).get(measured[0])
                            detail = _eye_reference(
                                reference, self._latent, turn_vector, gain, view, damping, shading)
                            if closed is not None:
                                detail = closed.retry(detail)
                            return self._predict_face(image, detail, crop, balance, zoom)

                        face = expression.recover_profile_eye(
                            self._mesh, crop, face, anchors, measured, retry_eye, dim=dim,
                        )
                    except Exception:
                        # A failed retry must preserve the validated first
                        # prediction and the original blink measurement.
                        dim.sample = None
                        dim.contrast = None
                        _LOG.warning("侧脸眼部复核失败，保留初次合成画面", exc_info=True)
                if live is not None and not beard:
                    try:
                        revised = expression.recover_speech(
                            self._mesh, crop, face, live, anchors, tone,
                            lambda image: self._predict_face(image, reference, crop, balance, zoom),
                        )
                        speech_recovered = revised is not face
                        face = revised
                    except Exception:
                        _LOG.warning("口型复核失败，保留首次合成画面", exc_info=True)
            face, mask = _match_light(face, crop, anchors if obstruction is None else None)
            face, geometry = _balance_lower_face(face, anchors, live, split=True)
            if live is not None:
                generated = self._measure_expression(geometry)
            background = None
            lid_gaps = []
            if workers is not None:
                # Independent CPU work for this frame only. No camera read
                # ahead and no concurrent calls on the same model session.
                background = workers.submit(_background, frame_bgr, matrix, mask)
            if self.enhancing:
                try:
                    face = _restore(self._restorer, face, live)
                except Exception:
                    _LOG.warning("细节增强已停用，继续使用基础融合", exc_info=True)
                    self._restorer = None
            if not self.enhancing:
                face = _detail(face)
            face = _correct_corners(face, anchors[3:])
            if generated is not None:
                try:
                    landmarks = generated.result()
                    face = remove_glints(face, landmarks, anchors)
                    history = previous.residual if previous is not None else None
                    face, residual = expression.retarget(
                        face, live, landmarks, anchors, tone, history,
                        photo=getattr(self, "_lip_tone", None), mesh=self._mesh,
                    )
                    if speech_recovered:
                        expression.soften_speech_glints(face, landmarks, tone)
                    if beard and residual is not None:
                        expression.relieve_chin_line(face, landmarks, self._chin_level, beard)
                        if self._stubble is not None:
                            stubble_edges = stubble.restore(
                                face, landmarks, live, self._stubble, beard,
                                previous.stubble_edges if previous is not None else None)
                    if residual is not None:
                        smile = expression.smile_corners(
                            face, live, landmarks, anchors, previous.smile if previous is not None else None)
                except Exception:
                    _LOG.warning("表情校正已停用，继续使用基础融合", exc_info=True)
                    self._mesh = None
            face = _profile_lip(face, crop, anchors, getattr(self, "_lip_tone", None))
            face = _profile_edge(face, crop, anchors)
            if obstruction is None:
                if getattr(self, "_mesh", None) is not None:
                    try:
                        if previous is not None:
                            lid_gaps = previous.recent_gaps(anchors, frame_bgr.shape, now=observed)
                        face = expression.profile_blink(self._mesh, crop, face, anchors, measured=eye,
                                                        history=lid_gaps)
                    except Exception:
                        _LOG.warning("侧脸眨眼校正不可用，保留合成画面", exc_info=True)
                        self._mesh = None
                face = _far_eye(face, crop, anchors)
                face = _lash_dot(face, crop, anchors)
                face = _profile_tip(face, crop, anchors)
                face = _profile_shadow(face, crop, anchors)
                face = _profile_corner(face, anchors, getattr(self, "_lip_tone", None), crop=crop)
                face = _profile_chroma(face, crop, anchors, getattr(self, "_corner_colour", None))
                face = _closed_wing(face, crop, anchors, live)
                face = _nose_motion(face, anchors)
                face = _profile_tone(face, crop, anchors, getattr(self, "_nose_tone", None), balance=balance)
                face = _profile_eye_colour(face, crop, anchors, getattr(self, "_eye_colour", None))
                face = _under_eye(face, crop, anchors, getattr(self, "_socket_cast", None))
                face = _cheek_spot(face, crop, anchors)
                face = _profile_cheek(face, crop, anchors)
                if getattr(self, "_mesh", None) is not None:
                    try:
                        profile = expression.profile_close(
                            self._mesh, crop, face, anchors, history=seam, measured=lip,
                            colour=getattr(self, "_lip_colour", None))
                        # When both corners reappear, check the residual
                        # smile along the live curve. Never warp twice.
                        face = closed_contact(face, crop, live) if profile is face else profile
                    except Exception:
                        _LOG.warning("侧脸唇线复核失败，保留本帧合成结果", exc_info=True)
                face = _finish_corner(face, crop, anchors, getattr(self, "_corner_colour", None))
                if eye is not None and getattr(self, "_irises", None) and self._mesh is not None:
                    try:
                        face = expression.profile_iris(
                            self._mesh, crop, face, anchors, eye.result(), self._irises, dim=dim,
                        )
                    except Exception:
                        _LOG.warning("眼部明暗复核失败，保留本帧合成结果", exc_info=True)
            if obstruction is not None:
                face = draw_foreground(face, obstruction)
            else:
                face = contour.orbital_detail(face, anchors)
                if eye is not None and self._mesh is not None and measured is not None:
                    try:
                        face = expression.finish_profile_eye(
                            self._mesh, crop, face, anchors, measured, history=lid_gaps,
                            reinforced=dim.contrast is not None)
                    except Exception:
                        dim.contrast = None
                        _LOG.warning("侧脸开合复核失败，保留当前合成画面", exc_info=True)
                gray, texture, border = motion.result() if motion is not None else track_motion()
                span = anchors[1, 0] - anchors[0, 0]
                shift = abs(anchors[2, 0] - anchors[:2, 0].mean())
                turn = _smoothstep((34-span)/7) * _smoothstep((shift-4)/6)
                face, field = temporal.stabilize(face, gray, previous, turn=float(turn), prepared=texture)
                face, shade = contour.steady(face, gray, mask, anchors, previous, prepared=border)
            result = _composite(frame_bgr, face, matrix, mask, prepared=background, workers=workers)
            if obstruction is None:
                self._registration = Registration.remember(crop, points, matrix, frame_bgr.shape)
                self._registration.tone = field
                self._registration.contour_shade = shade
                self._registration.rendered = anchors
                self._registration.residual = residual
                self._registration.smile = smile
                self._registration.stubble_edges = stubble_edges
                self._registration.gain = gain
                self._registration.turn_lead = direction - gain
                self._registration.lid_gaps = lid_gaps
                self._registration.dim_eye = dim.sample
                self._registration.dim_position = dim.position
                self._registration.eye_contrast = dim.contrast
                self._registration.seam = seam.sample
        except ValueError as error:
            self.tracking_miss = not checks and isinstance(error, DetectionMiss)
            if (self.tracking_miss and isinstance(previous, Registration)
                    and previous.matrix is not None and previous.current(frame_bgr.shape)):
                try:
                    self.tracking_miss = not previous.lost_detail(_sample(frame_bgr, previous.matrix, 128))
                except cv2.error:
                    self.tracking_miss = False
            self.status = _visibility_message(error, frame_bgr)
            return None
        except Exception as error:
            self.status = f"视频推理失败（{type(error).__name__}）"
            return None
        finally:
            # An early return must not let the next frame reset the same
            # detector's input dimensions while it is still processing.
            if checks:
                wait(checks)
        self.status = "人脸已替换"
        return result
