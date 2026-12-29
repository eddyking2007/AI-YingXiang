"""Offline motion regression. Run python -m tools.check_motion from the repo root.

Only geometric registration differs between runs. No camera, files written or
downloads. Planar rotation is not a test of real head turns or call latency.
"""

import argparse
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from studio.models import FILES, verify
from studio.motion import Registration
from studio.swap import SwapEngine, _align, _LIVE_CPU
from studio.video import FrameGuard, cover, fit, marked, read_image
from tools.self_check import _portrait

MASK = np.zeros((256, 256), np.uint8)
cv2.ellipse(MASK, (128, 136), (54, 72), 0, 0, 360, 255, -1)


def sequences(count):
    t = np.linspace(0, 2 * np.pi, count)
    yield "small", [(11 * np.sin(a), 5 * np.sin(2 * a), 0, 1) for a in t]
    yield "pan", [(180 * np.sin(a), 0, 0, 1) for a in t]
    yield "roll", [(0, 0, 20 * np.sin(a), 1) for a in t]
    yield "zoom", [(0, 0, 0, 0.85 + 0.25 * np.cos(a)) for a in t]


def measure(engine, target, points, steps):
    """Undo known motion, never re-detect the result to hide its jitter."""
    engine.reset_tracking()
    center = tuple(points.mean(axis=0).tolist())
    _, reference = _align(target, points, 128)
    reference *= 2
    reference[:, 2] += 0.5
    prev = None
    residuals = []
    missing = {}
    for i, (dx, dy, angle, scale) in enumerate(steps):
        move = cv2.getRotationMatrix2D(center, angle, scale)
        move[:, 2] += [dx, dy]
        frame = cv2.warpAffine(target, move, target.shape[1::-1], flags=cv2.INTER_CUBIC)
        result = engine.process(frame)
        current = None
        if result is None:
            missing[i] = engine.status
        else:
            inverse = np.vstack((cv2.invertAffineTransform(move), [0, 0, 1]))
            crop = cv2.warpAffine(result, reference @ inverse, (256, 256))
            current = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        if i:
            value = np.nan
            if current is not None and prev is not None:
                value = cv2.mean(cv2.absdiff(prev, current), MASK)[0]
            residuals.append(value)
        prev = current
    return missing, np.array(residuals)


def expressions(engine):
    """Measure first-frame lip response to a sudden change, relative to isolated renders."""
    closed = _portrait(0)
    opened = closed.copy()
    cv2.ellipse(opened, (320, 298), (39, 21), 0, 0, 360, (78, 78, 172), -1)
    cv2.ellipse(opened, (320, 298), (34, 14), 0, 0, 360, (21, 22, 36), -1)
    inputs = (closed, opened)
    # Keep the mouth large enough for the smaller CPU detector.
    if engine._live_side == _LIVE_CPU:
        zoom = cv2.getRotationMatrix2D((320, 240), 0, 1.25)
        inputs = [cv2.warpAffine(face, zoom, (640, 480)) for face in inputs]
    outputs = []
    for i, choice in enumerate((0, 1, 0, 1, 0)):
        if i < 3:
            engine.reset_tracking()
        result = engine.process(inputs[choice])
        if result is None:
            raise RuntimeError(f"Expression frame {i} missing: {engine.status}")
        outputs.append(result[260:355, 250:390].copy())
    signal = cv2.absdiff(outputs[0], outputs[1]).mean()
    error = max(cv2.absdiff(outputs[i], outputs[i % 2]).mean() for i in (3, 4))
    print(f"lip change={signal:.3f} transition error={error:.3f} (BGR MAE)")
    return error < signal


def reentry(engine, target):
    """At 100 ms intervals allow a single labelled hold, then require cover and reconfirmation."""
    engine.reset_tracking()
    size = target.shape[1::-1]
    waiting = marked(cover(size), size)
    guard = FrameGuard(waiting)
    empty = np.zeros_like(target)
    states = []
    first = None
    for i, frame in enumerate((target, empty, empty, empty, target, target)):
        result = engine.process(frame)
        if frame is empty and result is not None:
            raise RuntimeError("Rendered an empty frame")
        rendered = None if result is None else marked(result, size)
        if i == 0:
            first = rendered
        shown, _ = guard.select(rendered, engine.tracking_miss, engine.status, i / 10, (True, False))
        if shown is waiting:
            states.append("cover")
        elif shown is rendered:
            states.append("new")
        elif shown is first:
            states.append("hold")
        else:
            raise RuntimeError("Unexpected output from FrameGuard")
    print("exit/return", *states)
    return states == ["new", "hold", "cover", "cover", "cover", "new"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=Path("runtime/models"))
    parser.add_argument("--source", type=Path, help="authorized local reference photo")
    parser.add_argument("--target", type=Path, help="authorized centered portrait for motion and reentry")
    parser.add_argument("--cpu", action="store_true", help="force the CPU fallback")
    parser.add_argument("--frames", type=int, default=13, help="frames per geometric sequence (minimum 5)")
    args = parser.parse_args()
    if args.frames < 5:
        parser.error("--frames must be at least 5")
    if not all(verify(args.models / Path(k).name, *v) for k, v in FILES.items()):
        parser.error("Missing or invalid models. Prepare them in AI映像 first.")
    engine = SwapEngine(args.models, provider="CPU" if args.cpu else "auto", enhance=True)
    engine.set_source(read_image(args.source) if args.source else _portrait(1))
    size = (960, 720) if engine._live_side == _LIVE_CPU else (1280, 720)
    target = fit(read_image(args.target) if args.target else _portrait(0), size)
    points = engine._locate(target, engine._live_side)
    print(engine.provider, size, "enhance", engine.enhancing, "off -> on, compensated luma MAE (0-255)")
    passed = True
    for name, steps in sequences(args.frames):
        with patch.object(Registration, "refine", return_value=None):
            old_miss, old = measure(engine, target, points, steps)
        new_miss, new = measure(engine, target, points, steps)
        paired = np.isfinite(old) & np.isfinite(new)
        # A flat cartoon can evade SCRFD at extreme poses even before registration.
        # Show both failures and only score consecutive pairs valid in both runs.
        passed &= bool(paired.any()) and new_miss.keys() <= old_miss.keys()
        scores = [np.percentile(a[paired], [50, 95]).round(3).tolist() if paired.any() else []
                  for a in (old, new)]
        print(f"{name}: missed {len(old_miss)}->{len(new_miss)}, pairs {paired.sum()}, p50/p95 {scores[0]}->{scores[1]}")
        if old_miss or new_miss:
            print("  off", old_miss, "on", new_miss)
    for mode in ("off", "on"):
        print("registration", mode)
        context = patch.object(Registration, "refine", return_value=None) if mode == "off" else nullcontext()
        with context:
            passed &= expressions(engine)
            passed &= reentry(engine, target)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
