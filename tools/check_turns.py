"""Replay an authorized local video. Never open devices, download models or save frames."""

import argparse
from collections import Counter
from itertools import groupby
from pathlib import Path
import time

import cv2
import numpy as np

from studio.models import FILES, verify
from studio import expression
from studio.swap import SwapEngine
from studio.video import FrameGuard, fit, marked, read_image
from tools.self_check import _portrait


def summarize(states):
    """Report both model misses and visible card transitions. Holds are not new frames."""
    runs = [len(list(group)) for missing, group in groupby(states, lambda x: x != "new") if missing]
    counts = Counter(states)
    changes = sum((a in {"cover", "confirm"}) != (b in {"cover", "confirm"}) for a, b in zip(states, states[1:]))
    return dict(frames=len(states), new=counts["new"], held=counts["hold"], covered=counts["cover"],
                confirming=counts["confirm"], longest_gap=max(runs, default=0), switches=changes)


def motion_errors(states, observations):
    """Compare aperture changes only on consecutive, measurable new frames."""
    if states.count("new") != len(observations):
        raise ValueError("测量条数和新画面数量不符")
    measured = iter(observations)
    previous = None
    changes = []
    for state in states:
        values = next(measured) if state == "new" else None
        if values is None:
            previous = None
            continue
        error = np.subtract(values[2:], values[:2])
        if previous is not None:
            changes.append(abs(error - previous))
        previous = error
    if not changes:
        return dict(pairs=0, eye=None, mouth=None)
    eye, mouth = np.mean(changes, axis=0)
    return dict(pairs=len(changes), eye=round(float(eye), 5), mouth=round(float(mouth), 5))


def apertures(engine, mesh, original, output):
    """Measure final rendered pixels, excluding held, obstructed or unmeasurable frames."""
    if engine._registration is None:
        return None
    from studio.swap import _sample

    try:
        points, crop, matrix = engine._live_alignment(original)
    except ValueError:
        return None
    anchors = points @ matrix[:, :2].T + matrix[:, 2]
    if not expression.visibility(anchors):
        return None
    values = []
    for sample in (crop, _sample(output, matrix, 128)):
        points = expression.measure(mesh, sample)
        data = expression._geometry(points, anchors) if points is not None else None
        if data is None:
            return None
        values.extend((float(data[0][:2].mean()), float(data[0][2])))
    return values


def replay(engine, clip, start, count, fps, mirror, *, observe=None):
    camera = cv2.VideoCapture(str(clip))
    waiting = object()
    guard = FrameGuard(waiting)
    states, times, failures = [], [], Counter()
    engine.reset_tracking()
    try:
        if not camera.isOpened() or (start and not camera.set(cv2.CAP_PROP_POS_FRAMES, start)):
            raise ValueError("无法读取视频或定位到指定帧")
        for index in range(count):
            ok, frame = camera.read()
            if not ok:
                raise ValueError(f"视频在第 {start + index} 帧结束或解码失败")
            if mirror:
                frame = cv2.flip(frame, 1)
            frame = fit(frame, (1280, 720))
            stamp = time.monotonic()
            result = engine.process(frame)
            times.append((time.monotonic() - stamp) * 1000)
            if result is None:
                failures[engine.status] += 1
            elif (result.shape != frame.shape or np.shares_memory(result, frame)
                  or cv2.norm(result, frame, cv2.NORM_INF) <= 1):
                raise RuntimeError("输出未成功替换")
            output = marked(result, (1280, 720)) if result is not None else None
            shown, _ = guard.select(output, engine.tracking_miss, engine.status, index / fps, "replay")
            if shown is waiting:
                states.append("cover" if output is None else "confirm")
            else:
                states.append("new" if output is shown else "hold")
            if observe is not None and states[-1] == "new":
                observe(frame, result)
    finally:
        camera.release()
    return states, failures, np.percentile(times, [50, 95]).round(2).tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clip", type=Path)
    parser.add_argument("--source", type=Path, help="local reference, defaults to a synthetic portrait")
    parser.add_argument("--models", type=Path, default=Path("runtime/models"))
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--count", type=int, default=60)
    parser.add_argument("--fps", type=float, default=12, help="simulated clock for the output guard")
    parser.add_argument("--mirror", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--primary-only", action="store_true")
    parser.add_argument("--without-expression", action="store_true", help="render without expression correction")
    parser.add_argument("--measure-expression", action="store_true", help="report paired eye/lip aperture errors")
    args = parser.parse_args()
    if not args.clip.is_file() or args.start < 0 or args.count < 1 or not 0 < args.fps <= 240:
        parser.error("需要本地视频、非负起始帧、正帧数和 0 到 240 之间的模拟帧率")
    if not all(verify(args.models / Path(k).name, *v) for k, v in FILES.items()):
        parser.error("请先在软件中准备并校验模型")
    engine = SwapEngine(args.models, provider="CPU" if args.cpu else "auto", enhance=True)
    mesh = engine._mesh
    if args.measure_expression and mesh is None:
        parser.error("未加载表情检测模型，请先运行 python -m studio.mesh_model")
    if args.without_expression:
        engine._mesh = None
    if args.primary_only:
        engine._profile = None
    elif engine._profile is None:
        parser.error("未加载侧脸复核模型，请先运行 python -m studio.profile_model")
    engine.set_source(read_image(args.source) if args.source else _portrait(1))
    measurements = []

    def observe(frame, result):
        measurements.append(apertures(engine, mesh, frame, result))

    states, failures, ms = replay(engine, args.clip, args.start, args.count, args.fps, args.mirror,
                                 observe=observe if args.measure_expression else None)
    print(engine.provider, "profile", engine._profile is not None, "expression", engine._mesh is not None,
          "render ms p50/p95", ms)
    print(summarize(states), "reasons", dict(failures))
    print("new +, hold =, confirming ?, cover -")
    print("".join(dict(new="+", hold="=", confirm="?", cover="-")[x] for x in states))
    if args.measure_expression:
        pairs = [v for v in measurements if v is not None]
        print("paired", len(pairs), "of", args.count)
        print("mean absolute change error", motion_errors(states, measurements))
        if not pairs or (not args.without_expression and engine._mesh is None):
            return 1
        eye, mouth, out_eye, out_mouth = np.asarray(pairs).T
        print("mean absolute error", "eye", round(abs(eye - out_eye).mean(), 5),
              "mouth", round(abs(mouth - out_mouth).mean(), 5))
        print("closed eyes matched", int(((eye <= 0.12) & (out_eye <= 0.12)).sum()), "of", int((eye <= 0.12).sum()))
    return 0 if "new" in states else 1


if __name__ == "__main__":
    raise SystemExit(main())
