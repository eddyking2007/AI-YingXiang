"""Replay an authorized local video. Never open devices, download models or save frames."""

import argparse
from collections import Counter
from contextlib import ExitStack
from itertools import groupby
from math import ceil
from pathlib import Path
import time
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

from studio.models import FILES, verify
from studio import expression
from studio.swap import SwapEngine, _sample
from studio.video import FrameGuard, _CAMERA_GAP, fit, marked, read_image
from tools.self_check import _portrait

_CLOSED = 0.12
_OPEN = 0.22


def longest_interruption(states, *, include_hold=False):
    """Return a half-open interval. A pending confirmation still shows the card."""
    start = 0
    best = (0, 0)
    for index, status in enumerate(states):
        if status == "new" or (status == "hold" and not include_hold):
            start = index + 1
        elif index + 1 - start > best[1] - best[0]:
            best = (start, index + 1)
    return best


def report_interruptions(states, fps, *, first=0, frame_step=1, frames=None):
    if frames is None:
        frames = range(first, first + len(states) * frame_step, frame_step)
    for label, include_hold in (("连续保护（含等待确认）", False), ("连续没有新画面（含沿用）", True)):
        start, stop = longest_interruption(states, include_hold=include_hold)
        if stop > start:
            a, b = frames[start], frames[stop - 1]
            end = frames[stop] if stop < len(frames) else b + frame_step
            print(f"{label}最长 {stop-start} 帧，位置 {a}–{b}（从 0 开始），"
                  f"按模拟时钟约 {(end-a)/fps:.3f} 秒")
        else:
            print(label, "0 帧")


def summarize(states):
    """Report both model misses and visible card transitions. Holds are not new frames."""
    start, stop = longest_interruption(states, include_hold=True)
    counts = Counter(states)
    changes = sum((a in {"cover", "confirm"}) != (b in {"cover", "confirm"}) for a, b in zip(states, states[1:]))
    return dict(frames=len(states), new=counts["new"], held=counts["hold"], covered=counts["cover"],
                confirming=counts["confirm"], longest_gap=stop-start, switches=changes)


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


def _alignment(engine, original):
    """One input-defined transform for the original and final composite."""
    if engine._registration is None:
        return None
    try:
        points, crop, matrix = engine._live_alignment(original)
    except ValueError:
        return None
    return points @ matrix[:, :2].T + matrix[:, 2], crop, matrix


def apertures(engine, mesh, original, output):
    """Measure final rendered pixels, excluding held, obstructed or unmeasurable frames."""
    aligned = _alignment(engine, original)
    if aligned is None:
        return None
    anchors, crop, matrix = aligned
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


def _speech_gap(points):
    """Mean inner-lip separation along the mouth normal, in mouth widths."""
    if points is None or points.shape != (478, 2) or not np.isfinite(points).all():
        return None
    axis = points[291] - points[61]
    span = float(np.linalg.norm(axis))
    if not (16 <= span <= 60 and axis[0] > .8 * span):
        return None
    dx, dy = axis / span
    gaps = (points[[87, 14, 317]] - points[[82, 13, 312]]) @ np.float32([-dy, dx]) / span
    if gaps.min() < -.06 or gaps.max() > .8:
        return None
    return float(abs(gaps).mean())


class Speech:
    """Compare the input and final output through the same actual render transform."""
    def __init__(self, mesh):
        self.mesh = mesh
        self.frames = []
        self.tracks = []
        self.last = self.matrix = None

    def observe(self, tick, frame, output):
        self.frames.append(tick)
        if output is None or self.matrix is None:
            self.last = None
            return
        gaps = [_speech_gap(expression.measure(self.mesh, _sample(image, self.matrix, 128)))
                for image in (frame, output)]
        if None in gaps:
            self.last = None
            return
        if self.last is None:
            self.last = []
            self.tracks.append(self.last)
        self.last.append((tick, *gaps))


class ReferenceMotion:
    """Measure final pixels using the live transform, keeping just one prior feature."""
    def __init__(self):
        self.frames = []
        self.scores = []
        self.changes = []
        self.last = self.matrix = None

    @staticmethod
    def _unit(value):
        row = np.asarray(value, dtype=np.float64).reshape(-1)
        length = np.linalg.norm(row)
        if not np.isfinite(length) or length < 1e-8:
            raise ValueError("无效人脸特征")
        return row / length

    def observe(self, engine, tick, frame, output):
        self.frames.append(tick)
        previous, self.last = self.last, None
        matrix = self.matrix
        if (output is None or matrix is None or matrix.shape != (2, 3)
                or not np.isfinite(matrix).all() or np.linalg.det(matrix[:, :2]) <= 0):
            return
        # An off-frame crop can still produce a nonzero model embedding.
        x, y = cv2.invertAffineTransform(matrix.astype(np.float64, copy=False)) @ (64., 56., 1.)
        if not (0 <= x < frame.shape[1] and 0 <= y < frame.shape[0]):
            return
        try:
            source = self._unit(engine._latent)
            # The live alignment adds an eight-pixel horizontal margin.
            # Keep the same face and pixel centres in both observations.
            original, rendered = (
                self._unit(engine._encode_photo(_sample(image, matrix, 128)[:112, 8:120]))
                for image in (frame, output)
            )
        except ValueError:
            return
        if original.shape != source.shape or rendered.shape != source.shape:
            return
        self.scores.append((tick, float(np.clip(rendered @ source, -1, 1)),
                            float(np.clip(rendered @ original, -1, 1))))
        if previous is not None:
            before, vector = previous
            distance = 1 - float(np.clip(rendered @ vector, -1, 1))
            self.changes.append((before, tick, distance))
        self.last = tick, rendered


def _report_reference(meter):
    total = len(meter.frames)
    print("复用合成引擎的人脸特征编码器，非独立模型。余弦相似度不是识别概率，仅用于同片同采样条件对比。")
    print(f"参考照片对照可测 {len(meter.scores)}/{total} 帧，"
          f"相邻可测 {len(meter.changes)}/{max(0, total - 1)} 对。原片帧号从 0 开始。")
    if len(meter.scores) < total:
        print("未生成新画面或无法测量的原片帧号", sorted(set(meter.frames) - {r[0] for r in meter.scores}))
    if not meter.scores:
        return 1
    for column, label, extreme, name in ((1, "参考照片", min, "最低"), (2, "同帧原片", max, "最高")):
        values = [row[column] for row in meter.scores]
        peak = extreme(meter.scores, key=lambda row: row[column])
        print(f"成片与{label}的余弦相似度，均值 {np.mean(values):.5f}，中位数 {np.median(values):.5f}，"
              f"{name} {peak[column]:.5f}，第 {peak[0]} 帧。")
    if meter.changes:
        changes = [v for _, _, v in meter.changes]
        a, b, peak = max(meter.changes, key=lambda row: row[2])
        print(f"相邻成片特征距离（1 减余弦相似度），均值 {np.mean(changes):.5f}，"
              f"P95 {np.percentile(changes, 95):.5f}，最大 {peak:.5f}，第 {a} → {b} 帧。")
    else:
        print("没有连续可测的新画面，无法计算相邻特征距离。")
    return 0


def _report_speech(meter):
    """Count only measurable states and adjacent samples within a single track."""
    rows = [row for track in meter.tracks for row in track]
    pairs = [(a, b) for track in meter.tracks for a, b in zip(track, track[1:])]
    triples = [(a, b, c) for track in meter.tracks for a, b, c in zip(track, track[1:], track[2:])]
    total = len(meter.frames)
    print(f"内唇开度可测 {len(rows)}/{total} 帧，连续可测 {len(pairs)}/{max(0, total - 1)} 对，"
          f"{len(triples)}/{max(0, total - 2)} 组三帧。开度为三处内唇间距均值除以嘴宽。")
    if len(rows) < total:
        print("没有新画面或无法测量的原片帧号", sorted(set(meter.frames) - {t for t, _, _ in rows}))
    if not rows:
        return 1

    def reversal(a, b, c):
        return min(abs(b - a), abs(b - c)) if (b - a) * (b - c) > 0 else 0.

    closed = [row for row in rows if row[1] <= .04]
    opened = [row for row in rows if row[1] >= .085]
    moving = [(a, b) for a, b in pairs if abs(b[1] - a[1]) >= .025]
    quiet = [(a, b, c) for a, b, c in triples if reversal(a[1], b[1], c[1]) < .02]
    false_open = [t for t, _, y in closed if y >= .085]
    false_close = [t for t, _, y in opened if y <= .04]
    opposite = [(a[0], b[0]) for a, b in moving
                if abs(b[2] - a[2]) >= .025 and (b[2] - a[2]) * (b[1] - a[1]) < 0]
    extra = [(a[0], b[0], c[0]) for a, b, c in quiet if reversal(a[2], b[2], c[2]) >= .04]
    print("闭合 ≤0.04、张开 ≥0.085。原片和成片开度变化幅度均 ≥0.025 且方向相反才算反向。")
    print("分母按原片符合条件的帧或连续片段计算。0/0 表示没有符合条件的样本。")
    print(f"误闭嘴 {len(false_close)}/{len(opened)}，原片帧号", false_close)
    print(f"误张嘴 {len(false_open)}/{len(closed)}，原片帧号", false_open)
    print(f"反向开合 {len(opposite)}/{len(moving)}，原片帧对", opposite)
    print(f"新增反转（原片 <0.02，成片 ≥0.04）{len(extra)}/{len(quiet)}，原片三帧", extra)
    flagged = set(false_open + false_close)
    for window in opposite + extra:
        flagged.update(window)
    for tick, original, result in rows:
        if tick in flagged:
            print(f"第 {tick} 帧，原片开度 {original:.5f}，成片开度 {result:.5f}")
    return 0


def smile(engine, mesh, original, output):
    """Measure each mouth on its own mesh, in the same input-defined view."""
    aligned = _alignment(engine, original)
    if aligned is None:
        return None
    anchors, crop, matrix = aligned
    span = anchors[1, 0] - anchors[0, 0]
    if span < 31 or abs(anchors[2, 0] - anchors[:2, 0].mean()) > .18 * span:
        return None
    values = []
    for sample in (crop, _sample(output, matrix, 128)):
        p = expression.measure(mesh, sample)
        geometry = expression._geometry(p, anchors) if p is not None else None
        if geometry is None:
            return None
        eyes = geometry[1][:2]
        distance = np.linalg.norm(eyes[1] - eyes[0])
        if distance < 24:
            return None
        left, right = p[[61, 291]]
        width = np.linalg.norm(right - left)
        dx, dy = (right - left) / width
        center = p[[13, 14, 82, 87, 312, 317]].mean(axis=0)
        # Down is positive. A seam below its corners means lifted corners.
        lift = (center - (left + right) * .5) @ [-dy, dx]
        values.append((width / distance, lift / width))
    return values


def smile_stats(states, observations):
    """Compare motion, not resting shape. Never join two separate tracks."""
    if states.count("new") != len(observations):
        raise ValueError("测量条数和新画面数量不符")
    it = iter(observations)
    rows = (next(it) if state == "new" else None for state in states)
    tracks = []
    measured = 0
    for valid, run in groupby(rows, lambda x: x is not None and np.isfinite(x).all()):
        if valid:
            segment = np.asarray(list(run), dtype=float)
            measured += len(segment)
            if len(segment) >= 3:
                tracks.append(segment - np.median(segment[:3], axis=0))
    stats = dict(measured=measured, segments=len(tracks), used=0, pairs=0)
    if tracks:
        values = np.concatenate(tracks)
        errors = [row[:, 1] - row[:, 0] for row in tracks]
        changes = np.abs(np.concatenate([np.diff(error, axis=0) for error in errors]))
        stats.update(used=len(values), pairs=len(changes), low=values.min(axis=0),
                     high=values.max(axis=0), mae=np.abs(np.concatenate(errors)).mean(axis=0),
                     motion=changes.mean(axis=0), p90=np.percentile(changes, 90, axis=0))
    return stats


def profile_eye(engine, mesh, original, output, *, iris=False):
    """Select the visible eye as in profile_blink, including clearly open eyes."""
    if iris:
        # Use the transform applied to this output. A fresh detection would
        # lose the tracker's subpixel adjustment and add a second motion.
        track = engine._registration
        if track is None or track.matrix is None:
            return None
        anchors, matrix = track.anchors, track.matrix
        crop = _sample(original, matrix, 128)
    else:
        aligned = _alignment(engine, original)
        if aligned is None:
            return None
        anchors, crop, matrix = aligned
    shift = anchors[2, 0] - anchors[:2, 0].mean()
    span = anchors[1, 0] - anchors[0, 0]
    if expression.visibility(anchors) >= 0.85 or abs(shift) < 9 or not 9 <= span <= 36:
        return None
    index = int(shift < 0)
    values = []
    for sample in (crop, _sample(output, matrix, 128)):
        data = expression._profile_measure(mesh, sample, anchors[index], index)
        if iris:
            values.append(_iris_offset(data, index))
        else:
            values.append(data[0] if data is not None else None)
    if iris:
        return index, values[0], values[1]
    return values


def _iris_offset(data, index):
    """Iris centre relative to the corners, in eye widths. No screen gaze estimate."""
    if data is None or not -.05 <= data[0] <= .57:
        return None
    gap, points = data
    left, right = points[expression._ENDS[index]]
    width = np.linalg.norm(right - left)
    if not np.isfinite(width) or width < 1:
        return None
    offset = (points[468 + 5*index] - (left + right) / 2) / width
    if np.isfinite(offset).all():
        return gap, offset


def _report_iris(states, observations, start):
    if states.count("new") != len(observations):
        raise ValueError("测量条数和新画面数量不符")
    frames = (i for i, state in enumerate(states, start) if state == "new")
    distances, steps, missing = [], [], []
    previous = None
    skipped = 0
    for i, row in zip(frames, observations):
        if row is None:
            continue
        side, live, output = row
        if live is None or output is None:
            missing.append(i)
            continue
        if live[0] < _OPEN:
            skipped += 1
            continue
        # Keep a falsely closed output in the error count. Do not compare
        # across a blink, a missing sample, a hold or a change of side.
        delta = output[1] - live[1]
        distances.append((i, np.linalg.norm(delta)))
        if previous is not None and previous[:2] == (i - 1, side):
            steps.append((i, np.linalg.norm(delta - previous[2])))
        previous = i, side, delta
    print(f"原片眼睑开度低于 {_OPEN} 的可测帧 {skipped}，缺少定位 {len(missing)} 帧", missing)
    for label, rows in (("虹膜中心偏差", distances), ("相邻帧偏差变化", steps)):
        if not rows:
            print(label, "无可测数据")
            continue
        peak, largest = max(rows, key=lambda row: row[1])
        mean = np.mean([v for _, v in rows])
        print(f"{label}（眼宽）样本 {len(rows)}，平均 {mean:.5f}，最大 {largest:.5f}，原片帧号 {peak}")
    return int(not distances)


def profile_gap(engine, mesh, original, output, *, samples=None):
    """Compare openings only at positions measurable in both images."""
    aligned = _alignment(engine, original)
    if aligned is None:
        return None
    anchors, crop, matrix = aligned
    shift = anchors[2, 0] - anchors[:2, 0].mean()
    span = anchors[1, 0] - anchors[0, 0]
    if not (9 < span < 23 and abs(shift) > 11):
        return None
    direction = 1 if shift > 0 else -1
    x, y = anchors[4 if direction > 0 else 3]
    if not (40 < x < 90 and 81 < y < 103):
        return None
    rendered = _sample(output, matrix, 128)
    pairs = []
    for offset in (-1.4, -.5, 1., 3.):
        a, b = (expression._side_lip(mesh, image, float(x), direction, offset)
                for image in (crop, rendered))
        if a is not None and b is not None and np.isfinite([a[3], b[3]]).all():
            pairs.append((a[3], b[3]))
            if samples is not None:
                samples[direction, offset] = pairs[-1]
    if not pairs:
        return None
    before, after = np.median(pairs, axis=0)
    return float(before), float(after), len(pairs)


def _report_gap_motion(states, samples, start):
    """Exclude cuts and view changes, then subtract the person's own motion."""
    frames = (i for i, state in enumerate(states, start) if state == "new")
    changes = []
    last_index, last = start - 2, {}
    for index, current in zip(frames, samples, strict=True):
        if index == last_index + 1:
            shared = last.keys() & current.keys()
            if shared:
                # The set of measurable offsets can change at each frame.
                # Never subtract medians taken from different positions.
                a, b = (np.median([row[key] for key in shared], axis=0) for row in (last, current))
                changes.append((index, abs((b[1] - a[1]) - (b[0] - a[0])), len(shared)))
        last_index, last = index, current
    print(f"同侧唇缝连续可比 {len(changes)}/{max(0, len(states) - 1)} 对")
    if changes:
        frame, peak, count = max(changes, key=lambda item: item[1])
        mean = np.mean([delta for _, delta, _ in changes])
        print(f"扣除原片开合变化后，相邻误差均值 {mean:.3f} 像素，"
              f"最大 {peak:.3f}，第 {frame - 1} → {frame} 帧，共同位置 {count}/4。")


def _report_profile_gap(states, measurements, start):
    frames = (i for i, state in enumerate(states, start) if state == "new")
    valid = [(i, v) for i, v in zip(frames, measurements, strict=True) if v is not None]
    print(f"侧脸唇缝可比 {len(valid)}/{len(states)} 帧，"
          f"新画面中不可比 {len(measurements) - len(valid)} 帧，"
          f"没有新画面 {len(states) - len(measurements)} 帧")
    if not valid:
        return 1
    errors = [abs(a - b) for _, (a, b, _) in valid]
    peak = int(np.argmax(errors))
    frame, (before, after, count) = valid[peak]
    print(f"每帧仅用共同有效位置，只有一个位置 {sum(v[2] == 1 for _, v in valid)} 帧。"
          f"128 × 128 对齐图中开合误差均值 {np.mean(errors):.3f} 像素，"
          f"最大 {errors[peak]:.3f}，第 {frame} 帧，原片 {before:.3f}，"
          f"成片 {after:.3f}，共同位置 {count}/4。")
    return 0


def _lip_band(patch):
    """Light below the darkest two adjacent rows, minus their mean."""
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY).astype(np.float32)
    row = gray.mean(axis=1)
    i = 9 + int(np.argmin(row[9:19] + row[10:20]))
    seam = float(row[i:i + 2].mean())
    lower = gray[i + 4:i + 8]
    red = cv2.subtract(patch[:, :, 2], patch[:, :, 1], dtype=cv2.CV_32F)
    baseline = float(np.median(gray[:6]))
    band = np.s_[i - 2:i + 3, :]
    contrast = float(np.median(lower)) - seam
    # Qualify on the input only. Never discard a bad output to improve a score.
    eligible = (9 < i < 18 and gray[band].min() > .55 * baseline
                and gray[band].max() < 1.06 * baseline and red[band].min() > 7
                and np.median(red[i + 4:i + 8]) >= 18 and contrast >= 12
                and row[i + 3:i + 6].mean() > seam + 7)
    return contrast, eligible


def profile_lip(engine, original, output):
    """Use the input lip centre and a common half-pixel grid for both images."""
    aligned = _alignment(engine, original)
    if aligned is None:
        return None
    anchors, _, matrix = aligned
    if abs(anchors[2, 0] - anchors[:2, 0].mean()) < 9 or anchors[4, 0] - anchors[3, 0] < 6:
        return None
    y, x = np.indices((29, 7), dtype=np.float32)
    xy = np.stack((x - 3, y - 14), axis=2) * .5 + anchors[3:].mean(axis=0)
    grid = cv2.transform(xy.astype(np.float32), cv2.invertAffineTransform(matrix))
    if (grid < 0).any() or (grid >= np.array(original.shape[1::-1]) - 1).any():
        return None
    before, eligible = _lip_band(cv2.remap(original, grid, None, cv2.INTER_LINEAR))
    if not eligible:
        return None
    after, _ = _lip_band(cv2.remap(output, grid, None, cv2.INTER_LINEAR))
    return before, after


def profile_colour(engine, original, output):
    """Compare tip and two cheek samples on the same input-defined profile."""
    aligned = _alignment(engine, original)
    if aligned is None:
        return None
    anchors, _, matrix = aligned
    x, y = anchors[2]
    yaw = x - anchors[:2, 0].mean()
    if abs(yaw) < 10 or not 0 < anchors[1, 0] - anchors[0, 0] < 24:
        return None
    side = 1 if yaw > 0 else -1
    v, u = np.indices((5, 7), dtype=np.float32)
    offsets = np.float32([[-5, -2], [-23, -1], [-23, 5]])
    patches = offsets[:, None, None] + np.stack((u - 3, v - 2), axis=2)
    xy = patches.reshape(15, 7, 2) * np.float32([side, 1]) + anchors[2]
    grid = cv2.transform(xy.astype(np.float32), cv2.invertAffineTransform(matrix))
    if not np.isfinite(grid).all() or (grid < 0).any() or (grid >= np.array(original.shape[1::-1]) - 1).any():
        return None

    def contrast(image):
        samples = cv2.remap(image, grid, None, cv2.INTER_LINEAR).reshape(3, 35, 3)
        red = samples[:, :, 2].astype(np.float32) - samples[:, :, 1]
        tip, above, below = red.mean(axis=1)
        return float(tip - (above + below) * .5)

    return contrast(original), contrast(output)


def _cheek_bands(image, grid):
    """Compare two cheek bands with the line between the upper and jaw samples."""
    b, g, r = cv2.split(cv2.remap(image, grid, None, cv2.INTER_LINEAR).astype(np.float32))
    channels = np.dstack((.299 * r + .587 * g + .114 * b, r - g, g - .5 * (r + b)))
    # Grid starts at row 6. Flank centres are 15 and 41, band centres 25 and 31.5.
    top, shadow, colour, jaw = (channels[i-6:j-6].mean(axis=(0, 1))
                                for i, j in ((12, 19), (22, 29), (28, 36), (38, 45)))
    dark = (top + (jaw - top) * (10 / 26) - shadow)[0]
    red, minus_green = (top + (jaw - top) * (16.5 / 26) - colour)[1:]
    return np.array([red, -minus_green, dark], dtype=float)


def _wing_redness(image, grid):
    """Fixed wing minus cheek R-G, independent of the renderer's correction mask."""
    _, g, r = cv2.split(cv2.remap(image, grid, None, cv2.INTER_LINEAR).astype(np.float32))
    rg = r - g
    return np.array([rg[5:, 9:].mean() - rg[:, :7].mean()], dtype=float)


def cheeks(engine, original, output, *, nose_wing=False):
    """Compare the same visible cheek or nose wing on an input-defined grid."""
    aligned = _alignment(engine, original)
    if aligned is None:
        return None
    anchors, crop, matrix = aligned
    span = anchors[1, 0] - anchors[0, 0]
    shift = anchors[2, 0] - anchors[:2, 0].mean()
    if not np.isfinite(anchors).all():
        return None
    side = 1 if shift > 0 else -1
    if nose_wing:
        if not (0 < span < 23 and abs(shift) > 9):
            return None
        # Offsets from the nose towards the visible cheek, y positive down.
        # Wing: 11..16 px, y=0..4. Cheek: 19..25 px, y=-5..4.
        y, x = np.mgrid[-5:5, -25:-10]
        grid = anchors[2] + np.dstack((side * x, y))
        measure = _wing_redness
    else:
        if not (0 < span <= 29 and abs(shift) >= 8):
            return None
        eye, lip = anchors[[0, 3] if side > 0 else [1, 4]]
        # Follow the eye-to-mouth axis, slanting out towards the visible ear.
        t, x = np.mgrid[6:54, 4:18]
        grid = eye + (lip - eye) * (t - .35 * (x - 10))[..., None] / 42
        grid[:, :, 0] -= side * x
        measure = _cheek_bands
    if grid.min() < 0 or grid.max() >= 127:
        return None
    grid = grid.astype(np.float32)
    # A valid crop coordinate can still land in the alignment's black padding.
    pixels = cv2.transform(grid, cv2.invertAffineTransform(matrix))
    if not np.isfinite(pixels).all() or (pixels < 0).any() or (pixels >= np.array(original.shape[1::-1]) - 1).any():
        return None
    return side, measure(_sample(output, matrix, 128), grid) - measure(crop, grid)


def _report_cheeks(states, observations, start, *, nose_wing=False):
    if states.count("new") != len(observations):
        raise ValueError("测量条数和新画面数量不符")
    frames = (i for i, state in enumerate(states, start) if state == "new")
    rows = [(i, *v) for i, v in zip(frames, observations) if v is not None and np.isfinite(v[1]).all()]
    region = "侧脸鼻翼" if nose_wing else "侧脸面颊"
    print(f"{region}可测 {len(rows)}/{len(states)} 帧，按原片定位，排除未测帧")
    if not rows:
        print(f"没有可测的{region}，未计算偏差和跳变")
        return 1
    if nose_wing:
        labels = ("鼻翼偏红",)
        print("比较鼻翼与同侧面颊的红绿通道差，输出减原片，正值表示鼻翼相对偏红。单位为 8 位色阶。")
    else:
        labels = ("缺红", "偏绿", "暗带")
        print("以面颊上、下区域插值为基准，输出减原片，正值表示缺红、偏绿或暗带加重。单位为 8 位色阶。")
    numbers, sides, errors = map(np.asarray, zip(*rows))
    pairs = np.flatnonzero((np.diff(numbers) == 1) & (sides[1:] == sides[:-1])) + 1
    steps = np.abs(errors[pairs] - errors[pairs - 1])
    if not len(pairs):
        print("没有同侧连续可测帧，未计算跳变")
    for i, label in enumerate(labels):
        values = errors[:, i]
        peak = int(np.argmax(values))
        print(f"{label}平均偏差 {values.mean():.2f}，平均绝对误差 {abs(values).mean():.2f}，"
              f"最大偏差 {values[peak]:.2f}，原片第 {numbers[peak]} 帧")
        if len(pairs):
            changes = steps[:, i]
            frame = numbers[pairs[np.argmax(changes)]]
            print(f"{label}同侧相邻 {len(pairs)} 对，平均跳变 {changes.mean():.2f}，"
                  f"P95 {np.percentile(changes, 95):.2f}，最大跳变 {changes.max():.2f}，"
                  f"原片第 {frame-1} → {frame} 帧")
    return 0


def _chin_edges(patch):
    """Require a stripe, not a single dark pixel or a flat gradient."""
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY).astype(np.float32)

    def peak(signal):
        windows = np.lib.stride_tricks.sliding_window_view(signal, 9, axis=1)
        return max(0., float(np.median(windows, axis=-1).max()))

    middle = gray[6:20]
    shade = peak(np.minimum(gray[:14], gray[12:26]) - middle)
    highlight = peak(middle - np.maximum(gray[2:16], gray[11:25]))
    return shade, highlight


def chin_edges(engine, mesh, original, output):
    """Measure both sides of the lower-lip boundary on the input grid."""
    aligned = _alignment(engine, original)
    if aligned is None:
        return None
    anchors, crop, matrix = aligned
    if not expression.visibility(anchors):
        return None
    points = expression.measure(mesh, crop)
    if points is None or not np.isfinite(points[17]).all():
        return None
    y, x = np.indices((26, 33), dtype=np.float32)
    xy = points[17] + np.stack((x - 16, y - 8), axis=2) * .5
    grid = cv2.transform(xy.astype(np.float32), cv2.invertAffineTransform(matrix))
    if (grid < 0).any() or (grid >= np.array(original.shape[1::-1]) - 1).any():
        return None
    return [_chin_edges(cv2.remap(im, grid, None, cv2.INTER_LINEAR)) for im in (original, output)]


def _corner_shade(strip):
    """Compare the shoulders of a crease with the skin above and below it."""
    gray = cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY).astype(np.float32)
    seam = 6 + gray[6:11].argmin(axis=0)
    rows = seam + np.array([-2, -1, 1, 2])[:, None]
    shade = gray[rows, np.arange(gray.shape[1])].mean()
    return float((gray[1:4].mean() + gray[-4:-1].mean()) / 2 - shade)


# Face Mesh oval, in contour order. The mouth mesh can still supply the
# hidden endpoint after the head has turned past the far cheek.
_FACE_OVAL = np.int32([
    10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
    397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
    172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109,
])


def corner_shadows(engine, mesh, original, output):
    """Return input/output pairs in screen order. A missing side gets NaN."""
    aligned = _alignment(engine, original)
    if aligned is None:
        return None
    anchors, crop, matrix = aligned
    if not expression.visibility(anchors):
        return None
    points = expression.measure(mesh, crop)
    if (points is None or points.shape != (478, 2) or not np.isfinite(points).all()
            or not -1.4 < points[14, 1] - points[13, 1] < 2
            or points[291, 0] - points[61, 0] < 10):
        return None
    oval = points[_FACE_OVAL].astype(np.float32)
    shift = anchors[2, 0] - anchors[:2, 0].mean()
    span = anchors[1, 0] - anchors[0, 0]
    v, u = np.indices((17, 4), dtype=np.float32)
    values = [[np.nan, np.nan], [np.nan, np.nan]]
    for k, (corner, sign) in enumerate(((61, -1), (291, 1))):
        # Do not rate a strongly foreshortened far corner even if the mesh
        # projects it inside the silhouette. Decide using only input data.
        if sign * shift > .25 * span:
            continue
        xy = points[corner] + np.stack(((u + 1) * sign, v - 8), axis=2)
        # Include the skin samples above and below the seam. Keep a pixel
        # of clearance so that interpolation does not pick up hair or wall.
        if any(cv2.pointPolygonTest(oval, (float(x), float(y)), True) < 1
               for x, y in xy[1:-1].reshape(-1, 2)):
            continue
        grid = cv2.transform(xy.astype(np.float32), cv2.invertAffineTransform(matrix))
        if (not np.isfinite(grid).all() or (grid < 0).any()
                or (grid >= np.array(original.shape[1::-1]) - 1).any()):
            continue
        for row, image in zip(values, (original, output)):
            row[k] = _corner_shade(cv2.remap(image, grid, None, cv2.INTER_LINEAR))
    return values if np.isfinite(values[0]).any() else None


def _core_bands(points, anchors):
    """Locate three narrow bands along this image's own closed lip seam."""
    geometry = expression._geometry(points, anchors) if points is not None else None
    if geometry is None:
        return None
    centers = geometry[1]
    if abs(centers[2, 0] - centers[:2, 0].mean()) > .25 * (centers[1, 0] - centers[0, 0]):
        return None
    left, right = points[[61, 291]]
    width = np.linalg.norm(right - left)
    along = (right - left) / width
    down = np.float32([-along[1], along[0]])
    gaps = (points[expression._BOTTOM[2]] - points[expression._TOP[2]]) @ down
    if (width < 19 or along[0] < .94 or gaps.min() < -1 or gaps.max() > 2
            or gaps.mean() > .06 * width):
        return None
    # The commissures, inner side points and centre form a shallow curve.
    # Project onto the lip axis first so tilt cannot widen one sample.
    seam = (points[[191, 13, 415]] + points[[95, 14, 324]]) * .5
    u = (seam - left) @ along / width
    v = (seam - left) @ down
    depth = (seam[1] - points[0]) @ down, (points[17] - seam[1]) @ down
    if (not (.04 < u[0] < .25 and .33 < u[1] < .67 and .75 < u[2] < .96)
            or np.max(abs(v)) > .22 * width or not (1 < min(depth) <= max(depth) < .4 * width)):
        return None
    # The outermost 12% includes the endpoint, but not the adjacent cheek.
    t = np.float32([.06, .5, .94])[:, None] + np.linspace(-.06, .06, 9, dtype=np.float32)
    height = np.interp(t, [0, *u, 1], [0, *v, 0]).astype(np.float32)
    centers = left + t[:, :, None] * (right - left) + height[:, :, None] * down
    rows = np.linspace(-2, 2, 9, dtype=np.float32)
    return centers[:, None] + rows[None, :, None, None] * down


def _corner_sample(image, band, inverse, oval):
    """Reject a truncated sampling window instead of padding with black."""
    grid = cv2.transform(band.astype(np.float32), inverse)
    if (not np.isfinite(grid).all() or (grid < 0).any()
            or (grid >= np.array(image.shape[1::-1]) - 1).any()
            or any(cv2.pointPolygonTest(oval, (float(x), float(y)), True) < 1
                   for x, y in band[[0, -1]].reshape(-1, 2))):
        return None
    strip = cv2.remap(image, grid, None, cv2.INTER_LINEAR)
    return cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY).astype(np.float32)


def _core_light(image, bands, points, matrix):
    """Sample uncompressed pixels. A lone dark dot cannot set a band's level."""
    inverse = cv2.invertAffineTransform(matrix)
    oval = points[_FACE_OVAL].astype(np.float32)
    values = []
    for band in bands:
        gray = _corner_sample(image, band, inverse, oval)
        if gray is None:
            values.append(np.nan)
            continue
        trough = (gray[:-2] + gray[1:-1] + gray[2:]).min(axis=0) / 3
        values.append(float(np.median(trough)))
    left, center, right = values
    return [center - left, center - right]


def _corner_area(image, _bands, points, matrix):
    """Percentage of the corner disk darker than the local skin by over 22 levels."""
    inverse = cv2.invertAffineTransform(matrix)
    oval = points[_FACE_OVAL].astype(np.float32)
    left, right = points[[61, 291]]
    along = right - left
    down = np.float32([-along[1], along[0]])
    # One grid step is 1% of this mouth's width. Tilt the skin strips with
    # the lip axis so neither side borrows the opposite cheek's lighting.
    v, u = np.mgrid[-27:28, -12:13]
    disk = u * u + v * v <= 12 ** 2
    offset = (u[..., None] * along + v[..., None] * down) / 100
    values = []
    for corner in (left, right):
        gray = _corner_sample(image, corner + offset, inverse, oval)
        if gray is None:
            values.append(np.nan)
            continue
        # The two medians are centred at -23.5% and +23.5% of lip width.
        top, bottom = [cv2.GaussianBlur(np.median(rows, axis=0)[None], (9, 1), 2)
                       for rows in (gray[:8], gray[-8:])]
        reference = (top + bottom) / 2 + (bottom - top) * v / 47
        # Float blur may turn a constant strip of 95 into 95.000008.
        values.append(float(100 * np.mean(np.round((reference - gray)[disk], 4) > 22)))
    return values


def _closed_corners(engine, mesh, original, output, metric):
    # The engine clears its registration on obstruction. Do not score a
    # covered frame or depend on another frame's generated landmarks.
    aligned = _alignment(engine, original)
    if aligned is None:
        return None
    anchors, crop, matrix = aligned
    span = anchors[1, 0] - anchors[0, 0]
    if not (span >= 31 and abs(anchors[2, 0] - anchors[:2, 0].mean()) <= .18 * span):
        return None
    source = expression.measure(mesh, crop)
    before = _core_bands(source, anchors)
    if before is None:
        return None
    target = expression.measure(mesh, _sample(output, matrix, 128))
    after = _core_bands(target, anchors)
    if after is None or np.linalg.norm(before[:, 4, 4] - after[:, 4, 4], axis=1).max() > 6:
        return None
    values = [metric(original, before, source, matrix), metric(output, after, target, matrix)]
    paired = np.isfinite(values).all(axis=0)
    return values if paired.any() else None


def corner_cores(engine, mesh, original, output):
    """Positive values mean a corner is darker than the centre of that seam."""
    return _closed_corners(engine, mesh, original, output, _core_light)


def corner_area(engine, mesh, original, output):
    """Compare dark coverage around each image's own closed mouth corners."""
    return _closed_corners(engine, mesh, original, output, _corner_area)


def lip_contrast_changes(paired):
    """Excess contrast changes at adjacent measured frames in the original clip."""
    changes = []
    for (i, (raw, out)), (j, (next_raw, next_out)) in zip(paired, paired[1:]):
        if j == i + 1:
            changes.append((j, abs((next_out - out) - (next_raw - raw))))
    return changes


def profile_eye_errors(states, observations, start):
    """Only paired measurements enter the error. Keep original clip frame numbers."""
    if states.count("new") != len(observations):
        raise ValueError("测量条数和新画面数量不符")
    frames = (i for i, state in enumerate(states, start) if state == "new")
    errors, matched, missed, false_closed, missing = [], [], [], [], []
    closed = opened = 0
    for i, row in zip(frames, observations):
        if row is None:  # Outside profile geometry or no unobstructed registration.
            continue
        live, rendered = row
        # A missing output cannot improve the closed-eye hit rate.
        if live is None or not np.isfinite(live):
            missing.append(i)
            continue
        if live <= _CLOSED:
            closed += 1
        if rendered is None or not np.isfinite(rendered):
            missing.append(i)
            continue
        errors.append(abs(live - rendered))
        if live <= _CLOSED:
            (matched if rendered <= _CLOSED else missed).append(i)
        elif live >= _OPEN:
            opened += 1
            if rendered <= _CLOSED:
                false_closed.append(i)
    return dict(paired=len(errors), eligible=len(errors) + len(missing),
                mae=round(float(np.mean(errors)), 5) if errors else None,
                closed=closed, matched=matched, missed=missed, open_paired=opened,
                false_closed=false_closed, missing=missing)


def _leave(engine, frame, guard, tick, fps):
    """Inject distinct empty frames without resetting the tracker by hand."""
    blank = np.zeros_like(frame)
    for _ in range(ceil(.5 * fps)):
        blank[0, 0, 0] = tick % 255
        if engine.process(blank) is not None:
            raise RuntimeError("空画面被误判为人脸")
        if getattr(engine, "_registration", None) is not None:
            raise RuntimeError("离场后仍在沿用先前的人脸定位")
        shown, _ = guard.select(None, engine.tracking_miss, engine.status, tick / fps, "replay")
        tick += 1
    if shown is not guard.waiting:
        raise RuntimeError("离场后未切换至遮挡卡")
    return tick


def _vary_exposure(image, index, rng):
    """Simulate a small periodic exposure change and common-channel sensor noise."""
    t = index * np.pi / 8
    changed = cv2.convertScaleAbs(image, alpha=.95 + .055 * np.cos(1.5 * t))
    noise = rng.normal(0, 1.6, image.shape[:2]).round().astype(np.int16)
    return cv2.add(changed, cv2.merge((noise, noise, noise)), dtype=cv2.CV_8U)


def _vary_cast(image, index, mode):
    """Repeat a 19-frame light ramp or switch colour temperature every three frames."""
    if mode == "alternate":
        strength = (-1) ** (index // 3)
    else:
        k = index % 19
        strength = min(1, max(0, min(k - 2, 16 - k) / 4))
        if mode == "cool":
            strength = -strength
    gains = 1 + strength * np.array([-.15, .03, .18])
    lut = np.clip(np.arange(256)[:, None] * gains, 0, 255).astype(np.uint8)
    return cv2.LUT(image, lut[None, ...])


def _flow_error(before, after, *, compare_motion=False):
    """Measure added luminance change and optionally flow disagreement in crop pixels."""
    a, b = before
    c, d = after
    height, width = a.shape
    y, x = np.mgrid[:height, :width].astype(np.float32)
    face = ((x - 64) / 36) ** 2 + ((y - 67) / 43) ** 2 < 1
    # Follow the unmodified input. A second flow estimated on the generated
    # face could explain away exactly the extra motion we want to measure.
    def flow(first, second):
        return cv2.calcOpticalFlowFarneback(first, second, None, .5, 3, 13, 3, 5, 1.1, 0)

    forward = flow(a, c)
    target = np.stack((x, y), axis=2) + forward
    valid = ((target[:, :, 0] >= 0) & (target[:, :, 0] < width - 1)
             & (target[:, :, 1] >= 0) & (target[:, :, 1] < height - 1))
    backward = cv2.remap(flow(c, a), target, None, cv2.INTER_LINEAR)
    valid &= np.linalg.norm(forward + backward, axis=2) < .65
    valid &= face
    if valid.sum() < .65 * face.sum():
        return None
    old = b.astype(np.float32) - a
    new = cv2.remap(d.astype(np.float32) - c, target, None, cv2.INTER_LINEAR)
    luminance = float(np.abs(old - new)[valid].mean())
    if not compare_motion:
        return luminance
    # Use the same raw-frame support for both metrics. In particular, an
    # inconsistent output must never remove a pixel from the measurement.
    extra = np.linalg.norm(flow(b, d) - forward, axis=2)
    return luminance, float(extra[valid].mean())


class Flicker:
    """Offline diagnostic only. Retain one pair of crops, never cross a gap."""
    def __init__(self):
        self.last = None
        self.values = []
        self.motion = []
        self.frames = []

    def observe(self, engine, tick, frame, output, *, frame_step=1):
        self.frames.append(tick)
        aligned = _alignment(engine, frame) if output is not None else None
        if aligned is None:
            self.last = None
            return
        _, crop, matrix = aligned
        pair = (cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY),
                cv2.cvtColor(_sample(output, matrix, 128), cv2.COLOR_BGR2GRAY))
        if self.last is not None and self.last[0] + frame_step == tick:
            errors = _flow_error(self.last[1], pair, compare_motion=True)
            if errors is not None:
                self.values.append((tick, errors[0]))
                self.motion.append((tick, errors[1]))
        self.last = tick, pair


def _skip_list(text):
    try:
        return tuple(int(number) for number in text.split(","))
    except ValueError:
        raise argparse.ArgumentTypeError("请用英文逗号分隔原片帧号") from None


def _check_skips(skip_frames, start, count):
    # The first and last frames are samples. A skip past the last requested
    # sample (including a trailing skip) would silently change the schedule.
    if len(set(skip_frames)) != len(skip_frames):
        raise ValueError("--skip-frames 包含重复帧号")
    if any(not start < n < start + count + len(skip_frames) - 1 for n in skip_frames):
        raise ValueError("--skip-frames 只能跳过首个和最后一个采样帧之间的原片帧")


def _shake_exposure(frame, index):
    """Move a live clip through a brief light change on the source timeline."""
    h, w = frame.shape[:2]
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), 3 * np.sin(index * .36), 1.)
    matrix[:, 2] += (28 * np.sin(index * .53), 12 * np.cos(index * .42))
    moved = cv2.warpAffine(frame, matrix, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    gain = np.interp(index, [0, 8, 9, 16, 22], [.98, .77, 1.09, 1.03, .93])
    return cv2.convertScaleAbs(moved, alpha=gain)


def replay(engine, clip, start, count, fps, mirror, *, observe=None, returns=(), exposure_seed=None, cast=None,
           flicker=None, speech=None, reference=None, frame_step=1, skip_frames=(), clip_clock=False,
           shake_exposure=False):
    """Replay count samples on the source timeline, starting at frame start."""
    if reference is not None and (speech is not None or flicker is not None):
        raise ValueError("参考照片测量需要单独回放")
    aligned = speech if speech is not None else reference
    meter = aligned if aligned is not None else flicker
    if frame_step < 1 or (frame_step != 1 and (meter is None or returns)):
        raise ValueError("--frame-step 需为正整数，跳帧只适用于 --measure-flicker、--measure-speech 或 --measure-reference")
    if skip_frames:
        if frame_step != 1 or meter is None or returns:
            raise ValueError("--skip-frames 需选择闪烁、口型或参考照片测量，不能与 --frame-step 同用")
        _check_skips(skip_frames, start, count)
    clip_clock = clip_clock or shake_exposure
    skipped = set(skip_frames)
    camera = cv2.VideoCapture(str(clip))
    waiting = object()
    guard = FrameGuard(waiting)
    states, times, failures = [], [], Counter()
    rng = np.random.default_rng(exposure_seed) if exposure_seed is not None else None
    engine.reset_tracking()
    tick = 0
    previous = 0
    confirming = False
    last_size = None
    with ExitStack() as stack:
        stack.callback(camera.release)
        if meter is not None or clip_clock:
            # The standalone diagnostic has one replay engine. Replace only
            # its observation and registration clocks, never time.monotonic
            # itself: inference cost and optical flow cannot age the track.
            clock = SimpleNamespace(monotonic=lambda: tick / fps)
            stack.enter_context(patch("studio.swap.time", clock))
            stack.enter_context(patch("studio.motion.time", clock))
        if meter is not None:
            meter.last = None
        if reference is not None:
            stack.callback(setattr, reference, "last", None)
            stack.callback(setattr, reference, "matrix", None)
        if aligned is not None:
            from studio.swap import _composite

            def capture(frame, face, matrix, *args, **kwargs):
                # Re-detecting after the render would lose the tracker's
                # subpixel adjustment and could move the mouth landmarks.
                aligned.matrix = matrix.copy()
                return _composite(frame, face, matrix, *args, **kwargs)

            stack.enter_context(patch("studio.swap._composite", capture))
        if not camera.isOpened() or (start and not camera.set(cv2.CAP_PROP_POS_FRAMES, start)):
            raise ValueError("无法读取视频或定位到指定帧")
        for index in range((count - 1) * frame_step + 1 + len(skipped)):
            skip = index % frame_step or start + index in skipped
            if skip and rng is None:
                if not camera.grab():
                    raise ValueError(f"视频在第 {start + index} 帧结束或解码失败")
                continue
            ok, frame = camera.read()
            if not ok:
                raise ValueError(f"视频在第 {start + index} 帧结束或解码失败")
            size = frame.shape[:2]
            if mirror:
                frame = cv2.flip(frame, 1)
            frame = fit(frame, (1280, 720))
            if shake_exposure:
                frame = _shake_exposure(frame, index)
            if rng is not None:
                # Advance seeded noise on skipped inputs, exactly as in a
                # dense run. Only selected frames enter the engine or guard.
                frame = _vary_exposure(frame, index, rng)
                if skip:
                    continue
            if cast:
                frame = _vary_cast(frame, index, cast)
            interval = index - previous
            tick += interval
            previous = index
            if meter is not None or clip_clock:
                if last_size is not None and (size != last_size or interval / fps >= _CAMERA_GAP):
                    engine.reset_tracking()
                    if meter is not None:
                        meter.last = None
                last_size = size
            if aligned is not None:
                aligned.matrix = None
            if start + index in returns:
                tick = _leave(engine, frame, guard, tick, fps)
                confirming = True
            stamp = time.monotonic()
            result = engine.process(frame)
            times.append((time.monotonic() - stamp) * 1000)
            if result is None:
                failures[engine.status] += 1
            elif (result.shape != frame.shape or np.shares_memory(result, frame)
                  or cv2.norm(result, frame, cv2.NORM_INF) <= 1):
                raise RuntimeError("输出未成功替换")
            output = marked(result, (1280, 720)) if result is not None else None
            shown, _ = guard.select(output, engine.tracking_miss, engine.status, tick / fps, "replay")
            if confirming and shown is not waiting:
                raise RuntimeError("重新入镜未等待第二次有效检测")
            if output is not None:
                confirming = False
            if shown is waiting:
                states.append("cover" if output is None else "confirm")
            else:
                states.append("new" if output is shown else "hold")
            if observe is not None and states[-1] == "new":
                observe(frame, result)
            if flicker is not None:
                flicker.observe(engine, start + index, frame, result if states[-1] == "new" else None,
                                frame_step=interval or frame_step)
            if aligned is not None:
                measured = result if states[-1] == "new" else None
                if reference is not None:
                    reference.observe(engine, start + index, frame, measured)
                else:
                    speech.observe(start + index, frame, measured)
    return states, failures, np.percentile(times, [50, 95]).round(2).tolist()


def _motion_sample(image, matrix, center):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    aligned = cv2.warpAffine(gray, matrix, (1280, 720),
                             flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR)
    return cv2.getRectSubPix(aligned, (108, 136), center)


def _motion_steps(wide, exposure_seed):
    if wide and exposure_seed is not None:
        raise ValueError("大幅运动和曝光变化需分开测试")
    return 41 if wide else 17 if exposure_seed is not None else 29


def motion_cycle(engine, frame, *, positions=None, exposure_seed=None, wide=False, states=None, fps=12):
    """Exercise detector grid crossings with known translation, roll and zoom."""
    engine.reset_tracking()
    frame = fit(frame, (1280, 720))
    try:
        landmarks = engine._live_alignment(frame)[0]
    except ValueError as error:
        raise ValueError(f"原片起始帧定位失败，未开始运动测试。{error}") from error
    center = tuple(landmarks.mean(0).astype(float))
    previous = None
    missed, changes = [], []
    guard = FrameGuard(object()) if states is not None else None
    rng = np.random.default_rng(exposure_seed) if exposure_seed is not None else None
    for k in range(_motion_steps(wide, exposure_seed)):
        if wide:
            t = k * np.pi / 20
            matrix = cv2.getRotationMatrix2D(center, 17 * np.sin(1.5 * t), 1 + .09 * np.sin(2 * t))
            matrix[:, 2] += (150 * np.sin(t), 60 * np.sin(2 * t))
        elif rng is None:
            t = k * np.pi / 14
            matrix = cv2.getRotationMatrix2D(center, 9 * np.sin(t), 1 + .04 * np.sin(2 * t))
            matrix[:, 2] += (105 * np.sin(t), 31 * np.sin(2 * t))
        else:
            t = k * np.pi / 8
            matrix = cv2.getRotationMatrix2D(center, 5 * np.cos(.85 * t), 1 + .023 * np.sin(t))
            matrix[:, 2] += (52 * np.cos(t), 20 * np.sin(2 * t))
        image = cv2.warpAffine(frame, matrix, (1280, 720), borderMode=cv2.BORDER_REPLICATE)
        if rng is not None:
            image = _vary_exposure(image, k, rng)
        result = engine.process(image)
        if guard is not None:
            shown, _ = guard.select(result, engine.tracking_miss, engine.status, k / fps, "motion")
            if shown is guard.waiting:
                states.append("cover" if result is None else "confirm")
            else:
                states.append("new" if shown is result else "hold")
        if result is None:
            missed.append((k, engine.status))
            previous = None
            continue
        reference = landmarks @ matrix[:, :2].T + matrix[:, 2]
        if np.any(reference < 0) or np.any(reference >= (1280, 720)):
            raise RuntimeError(f"运动位置 {k} 的原片关键点已出界，仍生成了画面")
        if (result.shape != image.shape or np.shares_memory(image, result)
                or cv2.norm(result, image, cv2.NORM_INF) <= 1):
            raise RuntimeError("输出未成功替换")
        # Undo only the known movement, never the algorithm's own tracking.
        sample = _motion_sample(result, matrix, center)
        if rng is not None:
            # The input itself changes brightness. Keep signed differences
            # so a darker result is not clipped before the temporal comparison.
            sample = sample.astype(np.float32) - _motion_sample(image, matrix, center)
        if previous is not None:
            changes.append(float(cv2.absdiff(sample, previous).mean()))
            # A missing result removes both adjacent pairs. List indices
            # alone no longer identify the step to replay after a gap.
            if positions is not None:
                positions.append(k)
        previous = sample
    return missed, changes


def edge_path(engine, frames, landmarks, direction):
    """Move 35 consecutive frames out of view, then return along the same axis."""
    axis, positive = divmod(direction, 2)
    width, height = frames[0].shape[1::-1]
    limits = (width, height)
    center = landmarks[0].mean(axis=0)[axis]
    boundary = (limits[axis] if positive else 0) - center
    outside = boundary + (160 if positive else -160)
    shifts = np.rint(np.r_[0, 0, 0, np.linspace(boundary * .36, outside, 10),
                           [outside] * 4, np.linspace(outside, 0, 14), [0] * 4])
    engine.reset_tracking()
    guard = FrameGuard(object())
    states, clipped = "", []
    # Expire tracking and preview protection on the same source timeline.
    # Model latency and diagnostic work must not age the last registration.
    clock = SimpleNamespace(monotonic=lambda: i / 12)
    with patch("studio.swap.time", clock), patch("studio.motion.time", clock):
        for i, (frame, shift) in enumerate(zip(frames, shifts, strict=True)):
            move = np.eye(2, 3, dtype=np.float32)
            move[axis, 2] = shift
            if 12 <= i < 18:
                image = np.full_like(frame, 122)
                image[0, 0, 0] = i
            else:
                image = cv2.warpAffine(frame, move, limits, borderValue=(122,) * 3)
            result = engine.process(image)
            if result is not None and (result.shape != image.shape or np.shares_memory(result, image)
                                       or cv2.norm(result, image, cv2.NORM_INF) <= 1):
                raise RuntimeError(f"离场测试第 {i} 帧未成功替换")
            reference = landmarks[i] + move[:, 2]
            if result is not None and (12 <= i < 18 or np.any(reference < 0) or np.any(reference >= limits)):
                clipped.append(i)
            shown, _ = guard.select(result, engine.tracking_miss, engine.status, clock.monotonic(), "sweep")
            if shown is guard.waiting:
                states += "?" if result is not None else "-"
            else:
                states += "+" if shown is result else "="
    return states, clipped


def return_positions(states, start=18):
    """First new output and start of the uninterrupted tail, both zero-based."""
    first = states.find("+", start)
    if first < 0:
        return None, None
    steady = len(states.rstrip("+"))
    return first, max(start, steady) if steady < len(states) else None


def sweep_edges(engine, clip, start, mirror):
    video = cv2.VideoCapture(str(clip))
    frames, landmarks = [], []
    engine.reset_tracking()
    try:
        if not video.isOpened() or (start and not video.set(cv2.CAP_PROP_POS_FRAMES, start)):
            raise ValueError("无法读取原片或定位到指定帧")
        for _ in range(35):
            ok, frame = video.read()
            if not ok:
                raise ValueError("请选取连续 35 帧完整人脸作为对照")
            frame = fit(cv2.flip(frame, 1) if mirror else frame, (1280, 720))
            landmarks.append(engine._live_alignment(frame)[0])
            frames.append(frame)
    finally:
        video.release()
    passed = True
    for direction, label in enumerate("左右上下"):
        try:
            states, clipped = edge_path(engine, frames, landmarks, direction)
        except RuntimeError as error:
            print(label, error)
            passed = False
            continue
        first, steady = return_positions(states)
        print(label, states, "离场或出界仍生成的原片帧", [start + i for i in clipped])
        print("返回后首次显示原片帧", start + first if first is not None else "无",
              "持续显示起点", start + steady if steady is not None else "无")
        if (clipped or first != steady or not states.startswith("+++") or states[14:18] != "----"
                or not states[18:].lstrip("-").startswith("?+") or not states.endswith("+++")):
            passed = False
    return 0 if passed else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clip", type=Path)
    parser.add_argument("--source", type=Path, help="local reference, defaults to a synthetic portrait")
    parser.add_argument("--models", type=Path, default=Path("runtime/models"))
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--count", type=int, help="采样帧数，跳过的原片帧不计入")
    parser.add_argument("--fps", type=float, default=12, help="模拟输入帧率，跳帧前的原片帧率，默认 12")
    sampling = parser.add_mutually_exclusive_group()
    sampling.add_argument("--frame-step", type=int, default=1, metavar="N",
                          help="用于闪烁、口型或参考照片测量，每 N 帧取一帧，默认 1")
    sampling.add_argument("--skip-frames", type=_skip_list, default=(), metavar="N,M,...",
                          help="用于闪烁、口型或参考照片测量，跳过指定原片帧号（从 0 开始，英文逗号分隔）")
    parser.add_argument("--mirror", action="store_true")
    parser.add_argument("--shake-exposure", action="store_true",
                        help="在视频回放中叠加平移、倾斜和先变暗后突然变亮的光线，按原片帧号推进")
    parser.add_argument("--cast", choices=["warm", "cool", "alternate"],
                        help="模拟偏暖、偏冷或每三帧切换一次的光线，只用于视频回放")
    parser.add_argument("--exposure-seed", type=int,
                        help="add reproducible exposure changes and noise to replay, or reseed --motion-exposure")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--primary-only", action="store_true")
    parser.add_argument("--without-expression", action="store_true", help="render without expression correction")
    metrics = parser.add_mutually_exclusive_group()
    metrics.add_argument("--measure-expression", action="store_true", help="report paired eye/lip aperture errors")
    metrics.add_argument("--measure-speech", action="store_true",
                         help="按原片帧号定位说话时误闭嘴、误张嘴、反向开合和新增的三帧反转")
    metrics.add_argument("--measure-reference", action="store_true",
                         help="需 --source 本地照片，测量成片与照片、同帧原片的余弦相似度及相邻特征距离")
    metrics.add_argument("--measure-smile", action="store_true",
                         help="compare mouth width and corner lift from each run's first three frames")
    metrics.add_argument("--measure-profile-lip", action="store_true",
                         help="measure lower-lip contrast on eligible input profiles")
    metrics.add_argument("--measure-profile-gap", action="store_true",
                         help="比较大侧脸上下唇间距，报告最大误差的帧号和可测位置数")
    metrics.add_argument("--measure-profile-colour", action="store_true",
                         help="compare nose and cheek red-green contrast on the input and output")
    metrics.add_argument("--measure-cheeks", action="store_true",
                         help="比较侧脸面颊缺红、偏绿和暗带，统计同侧连续帧的跳变")
    metrics.add_argument("--measure-nose-wing", action="store_true",
                         help="比较大侧脸鼻翼相对同侧面颊的偏红程度，统计同侧连续帧的跳变")
    metrics.add_argument("--measure-chin", action="store_true",
                         help="compare shadow and highlight contrast below the lower lip")
    metrics.add_argument("--measure-corners", action="store_true",
                         help="compare each visible closed-mouth corner separately, excluding the seam")
    metrics.add_argument("--measure-corner-cores", action="store_true",
                         help="compare the ends and centre of a closed lip seam on near-frontal faces")
    metrics.add_argument("--measure-corner-area", action="store_true",
                         help="比较近正面闭嘴时左右嘴角暗区占比，分别按原片和成片的局部亮度测量")
    metrics.add_argument("--measure-flicker", action="store_true",
                         help="按原片光流对齐相邻帧，分别测量额外的亮度变化和运动差异")
    metrics.add_argument("--measure-profile-eye", action="store_true",
                         help="measure the visible eye on profiles and report zero-based clip frame numbers")
    metrics.add_argument("--measure-iris", action="store_true",
                         help="检查侧脸睁眼时虹膜中心偏差和同侧连续帧的偏差变化，单位为眼宽")
    metrics.add_argument("--return-at", type=int, action="append", default=[],
                         help="simulate leaving for half a second before this absolute frame (repeatable)")
    metrics.add_argument("--sweep-edges", action="store_true",
                         help="用 35 帧模拟四边离场和返回，首张新画面后再次中断也视为失败")
    metrics.add_argument("--motion-cycle", action="store_true",
                         help="move one frame through 29 known positions to check detector stability")
    metrics.add_argument("--motion-wide", action="store_true",
                         help="用单帧测试 41 个大幅运动位置，平移、倾斜和缩放同步变化")
    metrics.add_argument("--motion-exposure", action="store_true",
                         help="move one frame through 17 positions with exposure changes and seeded noise")
    args = parser.parse_args(argv)
    timed = args.measure_flicker or args.measure_speech or args.measure_reference
    if args.measure_reference and (args.source is None or not args.source.is_file()):
        parser.error("--measure-reference 需要用 --source 指定本地参考照片")
    if args.frame_step < 1 or (args.frame_step != 1 and not timed):
        parser.error("--frame-step 需为正整数，跳帧只适用于 --measure-flicker、--measure-speech 或 --measure-reference")
    motion = args.motion_cycle or args.motion_exposure or args.motion_wide
    if args.shake_exposure and (motion or args.sweep_edges):
        parser.error("--shake-exposure 只适用于视频回放")
    if args.cast and (motion or args.sweep_edges):
        parser.error("--cast 只适用于视频回放")
    if args.exposure_seed is not None and (args.exposure_seed < 0 or args.motion_cycle or args.motion_wide or args.sweep_edges):
        parser.error("--exposure-seed 需要非负整数，只适用于视频回放或 --motion-exposure")
    if motion and (args.count is not None or args.fps != 12):
        parser.error("受控运动使用一帧原片，不需要 --count 或 --fps")
    if args.sweep_edges and (args.count not in (None, 35) or args.fps != 12):
        parser.error("四边离场测试固定使用 35 帧，每秒 12 帧")
    if args.count is None:
        args.count = 35 if args.sweep_edges else 60
    if not args.clip.is_file() or args.start < 0 or args.count < 1 or not 0 < args.fps <= 240:
        parser.error("需要本地视频、非负起始帧、正帧数和 0 到 240 之间的模拟帧率")
    if args.skip_frames:
        if not timed:
            parser.error("--skip-frames 只适用于 --measure-flicker、--measure-speech 或 --measure-reference")
        try:
            _check_skips(args.skip_frames, args.start, args.count)
        except ValueError as error:
            parser.error(str(error))
    returns = sorted(set(args.return_at))
    end = args.start + args.count
    if returns and (returns[0] <= args.start or any(
            b - a < 2 for a, b in zip(returns, returns[1:] + [end]))):
        parser.error("首次离场前至少需要一帧，每处重新入镜后至少需要两帧")
    if not all(verify(args.models / Path(k).name, *v) for k, v in FILES.items()):
        parser.error("请先在软件中准备并校验模型")
    engine = SwapEngine(args.models, provider="CPU" if args.cpu else "auto", enhance=True)
    mesh = engine._mesh
    corners = args.measure_corners or args.measure_corner_cores or args.measure_corner_area
    measuring = (args.measure_expression or args.measure_smile or args.measure_profile_eye
                 or args.measure_iris or args.measure_profile_gap or args.measure_chin or corners)
    if (measuring or args.measure_speech) and mesh is None:
        parser.error("未加载表情检测模型，请先运行 python -m studio.mesh_model")
    if args.without_expression:
        engine._mesh = None
    if args.primary_only:
        engine._profile = None
    elif engine._profile is None:
        parser.error("未加载侧脸复核模型，请先运行 python -m studio.profile_model")
    engine.set_source(read_image(args.source) if args.source else _portrait(1))
    if motion:
        video = cv2.VideoCapture(str(args.clip))
        try:
            if not video.isOpened() or (args.start and not video.set(cv2.CAP_PROP_POS_FRAMES, args.start)):
                parser.error("无法读取原片或定位到指定帧")
            ok, frame = video.read()
            if not ok:
                parser.error("无法读取指定帧")
        finally:
            video.release()
        positions, states = [], []
        seed = args.exposure_seed
        if seed is None and args.motion_exposure:
            seed = 19431 + args.start + int(args.mirror)
        steps = _motion_steps(args.motion_wide, seed)
        try:
            missed, changes = motion_cycle(engine, cv2.flip(frame, 1) if args.mirror else frame,
                                            positions=positions, exposure_seed=seed, wide=args.motion_wide,
                                            states=states, fps=args.fps)
        except (ValueError, RuntimeError) as error:
            parser.error(f"原片第 {args.start} 帧，{error}")
        print(f"受控运动生成 {steps-len(missed)}/{steps}，失败位置及原因", missed)
        counts = Counter(states)
        print(f"显示新画面 {counts['new']}，沿用 {counts['hold']}，遮挡 {counts['cover']}，"
              f"等待确认 {counts['confirm']}")
        report_interruptions(states, args.fps)
        if args.motion_exposure:
            print(f"模拟曝光与噪声，随机种子 {seed}。逐帧扣除输入亮度后统计，不能与普通运动测试直接比较。")
        if changes:
            print(f"补偿已知运动后的相邻帧灰度平均绝对差 {np.mean(changes):.3f}，共 {len(changes)} 对")
            peak = positions[int(np.argmax(changes))]
            print(f"灰度差 P90 {np.percentile(changes, 90):.3f}，最大值 {max(changes):.3f}，"
                  f"运动位置 {peak - 1} → {peak}（从 0 开始）")
        return int(bool(missed))
    if args.sweep_edges:
        return sweep_edges(engine, args.clip, args.start, args.mirror)
    measurements = []
    gap_samples = []
    measure = profile_eye if args.measure_profile_eye else apertures
    if args.measure_smile:
        measure = smile
    elif args.measure_chin:
        measure = chin_edges
    elif args.measure_corners:
        measure = corner_shadows
    elif args.measure_corner_cores:
        measure = corner_cores
    elif args.measure_corner_area:
        measure = corner_area
    contrast = args.measure_profile_lip or args.measure_profile_colour
    skin = args.measure_cheeks or args.measure_nose_wing

    def observe(frame, result):
        if args.measure_iris:
            measurements.append(profile_eye(engine, mesh, frame, result, iris=True))
        elif args.measure_profile_gap:
            gap_samples.append({})
            measurements.append(profile_gap(engine, mesh, frame, result, samples=gap_samples[-1]))
        elif skin:
            measurements.append(cheeks(engine, frame, result, nose_wing=args.measure_nose_wing))
        elif contrast:
            sample = profile_colour if args.measure_profile_colour else profile_lip
            measurements.append(sample(engine, frame, result))
        else:
            measurements.append(measure(engine, mesh, frame, result))

    if args.exposure_seed is not None:
        print(f"原视频逐帧叠加模拟曝光与噪声，随机种子 {args.exposure_seed}")
    if args.cast:
        print("模拟色温变化", args.cast)
    flicker = Flicker() if args.measure_flicker else None
    speech = Speech(mesh) if args.measure_speech else None
    reference = ReferenceMotion() if args.measure_reference else None
    meter = reference or speech or flicker
    diagnostic = {}
    if args.shake_exposure:
        diagnostic["shake_exposure"] = True
        print(f"模拟镜头晃动和曝光变化，原片第 {args.start} 帧为起点，第 {args.start + 9} 帧开始变亮。")
    if reference is not None:
        diagnostic["reference"] = reference
    elif speech is not None:
        diagnostic["speech"] = speech
    elif flicker is not None:
        diagnostic["flicker"] = flicker
    elif args.measure_iris:
        diagnostic["clip_clock"] = True
    if args.skip_frames:
        diagnostic["skip_frames"] = args.skip_frames
        print(f"输入 {args.fps:g} fps，跳过原片帧号", sorted(args.skip_frames))
    elif timed:
        diagnostic["frame_step"] = args.frame_step
        last = args.start + (args.count - 1) * args.frame_step
        print(f"原片第 {args.start}–{last} 帧，每 {args.frame_step} 帧取一帧，"
              f"输入 {args.fps:g} fps，模拟采样 {args.fps / args.frame_step:g} fps。")
        if args.frame_step / args.fps >= _CAMERA_GAP:
            print("采样间隔达到跟踪重置阈值，每帧重新定位，不跨间隔测量变化。")
    states, failures, ms = replay(engine, args.clip, args.start, args.count, args.fps, args.mirror,
                                 observe=observe if measuring or contrast or skin else None,
                                 returns=returns, exposure_seed=args.exposure_seed, cast=args.cast, **diagnostic)
    print(engine.provider, "profile", engine._profile is not None, "expression", engine._mesh is not None,
          "render ms p50/p95", ms)
    print(summarize(states), "reasons", dict(failures))
    if args.skip_frames:
        print("实际采样帧号（从 0 开始）", meter.frames)
        report_interruptions(states, args.fps, frames=meter.frames)
    else:
        report_interruptions(states, args.fps, first=args.start if timed else 0, frame_step=args.frame_step)
    print("new +, hold =, confirming ?, cover -")
    print("".join(dict(new="+", hold="=", confirm="?", cover="-")[x] for x in states))
    if reference is not None:
        return _report_reference(reference)
    if args.measure_iris:
        return _report_iris(states, measurements, args.start) or int(not args.without_expression and engine._mesh is None)
    if speech is not None:
        return _report_speech(speech) or int(not args.without_expression and engine._mesh is None)
    if flicker is not None:
        values = flicker.values
        print(f"原片运动补偿后可测 {len(values)}/{args.count - 1} 对相邻帧")
        if args.skip_frames:
            previous = dict(zip(flicker.frames[1:], flicker.frames))
            print("有效原片帧对", [(previous[i], i) for i, _ in values])
        if not values:
            return 1
        for title, series in (("合成引入的灰度变化", values),
                              ("原片和合成画面的运动差异（128×128 对齐区域内的像素）", flicker.motion)):
            peak, maximum = max(series, key=lambda row: row[1])
            before = previous[peak] if args.skip_frames else peak - args.frame_step
            errors = [value for _, value in series]
            print(f"{title}，平均 {np.mean(errors):.3f}，P95 {np.percentile(errors, 95):.3f}，"
                  f"最大 {maximum:.3f}，第 {before} → {peak} 帧。")
        print("仅供同一片段和采样间隔对照。遮挡、光照和缺少纹理都会影响运动估计。")
        return 0
    if returns:
        success = "new" in states[:returns[0] - args.start]
        if not success:
            print("首次离场前未生成有效画面")
        for a, b in zip(returns, returns[1:] + [end]):
            run = states[a - args.start:b - args.start]
            if "new" not in run:
                print(f"第 {a} 帧重新入镜，本段未恢复")
                success = False
                continue
            delay = run.index("new")
            print(f"第 {a} 帧重新入镜，第 {a + delay} 帧首次恢复，"
                  f"间隔 {delay} 帧，恢复后新画面 {run.count('new')}/{len(run) - delay}")
        return 0 if success else 1
    if skin:
        return _report_cheeks(states, measurements, args.start, nose_wing=args.measure_nose_wing)
    if args.measure_profile_gap:
        _report_gap_motion(states, gap_samples, args.start)
        return _report_profile_gap(states, measurements, args.start)
    if args.measure_chin or corners:
        region = "唇下区域" if args.measure_chin else "闭嘴嘴角（至少一侧）"
        labels = ("暗带", "亮边") if args.measure_chin else ("画面左嘴角", "画面右嘴角")
        if args.measure_corner_cores:
            region = "近正面闭嘴唇缝（至少一端）"
            labels = ("画面左嘴角核心", "画面右嘴角核心")
            print("暗度为唇缝中央亮度减去该端亮度，正值表示嘴角更暗")
        elif args.measure_corner_area:
            region = "近正面闭嘴嘴角（至少一侧）"
            print("各自以嘴宽的 12% 为半径，统计比同侧上下皮肤估算亮度低超过 22 级的面积占比。"
                  "占比单位为 %，差值和变化单位为百分点。")
        frames = (i for i, state in enumerate(states, args.start) if state == "new")
        paired = [(i, v) for i, v in zip(frames, measurements) if v is not None]
        print(f"可测{region} {len(paired)}/{args.count} 帧，仅作明暗对照")
        for k, label in enumerate(labels):
            scores = [(i, (a[k], b[k])) for i, (a, b) in paired
                      if np.isfinite(a[k]) and np.isfinite(b[k])]
            if corners:
                print(f"{label}可测 {len(scores)}/{args.count} 帧，遮挡或定位不可靠的样本不计入")
            if not scores:
                continue
            peak, (_, level) = max(scores, key=lambda item: item[1][1])
            medians = np.median([v for _, v in scores], axis=0).round(2)
            unit = "暗区占比" if args.measure_corner_area else "暗度" if args.measure_corner_cores else "对比度"
            print(f"{label}{unit}中位数，原片、输出 {medians}，输出最高 {level:.2f}，第 {peak} 帧")
            if corners:
                excess = [(i, b - a) for i, (a, b) in scores]
                j, delta = max(excess, key=lambda pair: pair[1])
                mae = np.mean([abs(d) for _, d in excess])
                print(f"{label}平均绝对误差 {mae:.2f}，输出减原片最大值 {delta:.2f}，第 {j} 帧")
            changes = lip_contrast_changes(scores)
            if changes:
                j, change = max(changes, key=lambda pair: pair[1])
                print(f"扣除原片变化后，相邻 {len(changes)} 对{label}最大变化 {change:.2f}，"
                      f"第 {j-1} → {j} 帧")
            elif corners:
                print(f"{label}无连续可测帧，未计算变化")
        return 0 if paired else 1
    if contrast:
        part = "鼻尖" if args.measure_profile_colour else "下唇"
        unit = "红绿通道差" if args.measure_profile_colour else "亮度差"
        paired = [(frame, v) for frame, v in zip(
            (i for i, state in enumerate(states, args.start) if state == "new"), measurements
        ) if v is not None]
        print(f"可测{part} {len(paired)}/{args.count} 帧，仅作局部对照，不能判定相似度")
        if not paired:
            return 1
        medians = np.median([v for _, v in paired], axis=0).round(2)
        if args.measure_profile_colour:
            print("鼻尖减面颊的红绿通道差中位数，原片、输出", medians)
        else:
            low = [frame for frame, (_, value) in paired if value < 7]
            print("下唇与唇缝亮度差中位数，原片、输出", medians)
            print("输出亮度差小于 7 的原片帧号", len(low), low)
        changes = lip_contrast_changes(paired)
        if changes:
            frame, peak = max(changes, key=lambda pair: pair[1])
            errors = [value for _, value in changes]
            print(f"扣除原片变化后，相邻 {len(changes)} 对{unit}的平均变化 {np.mean(errors):.2f}，"
                  f"最大变化 {peak:.2f}，原片第 {frame-1} → {frame} 帧")
        else:
            print(f"没有连续可测的{part}画面，无法判断{unit}稳定性")
    if args.measure_smile:
        stats = smile_stats(states, measurements)
        print(f"近正面微笑可测 {stats['measured']}/{args.count} 帧，连续至少 3 帧的 {stats['segments']} 段"
              f"共 {stats['used']} 帧，{stats['pairs']} 对相邻帧")
        if not stats["used"]:
            return 1
        print("每段原片和输出各减去本段前 3 帧中位数，含基线帧。单位为百分点，正值表示变宽或上扬。")
        for i, label in enumerate(("嘴宽/眼距", "嘴角上扬/嘴宽")):
            a, b = stats["low"][:, i] * 100
            c, d = stats["high"][:, i] * 100
            print(f"{label}变化范围，原片 [{a:.2f}, {c:.2f}]，输出 [{b:.2f}, {d:.2f}]，"
                  f"平均绝对误差 {100 * stats['mae'][i]:.2f}，扣除原片后的相邻变化绝对值"
                  f"均值 {100 * stats['motion'][i]:.2f}，P90 {100 * stats['p90'][i]:.2f}")
        return int(not args.without_expression and engine._mesh is None)
    if args.measure_expression:
        pairs = [v for v in measurements if v is not None]
        print("paired", len(pairs), "of", args.count)
        print("mean absolute change error", motion_errors(states, measurements))
        if not pairs or (not args.without_expression and engine._mesh is None):
            return 1
        eye, mouth, out_eye, out_mouth = np.asarray(pairs).T
        print("mean absolute error", "eye", round(abs(eye - out_eye).mean(), 5),
              "mouth", round(abs(mouth - out_mouth).mean(), 5))
        print("closed eyes matched", int(((eye <= _CLOSED) & (out_eye <= _CLOSED)).sum()),
              "of", int((eye <= _CLOSED).sum()))
    if args.measure_profile_eye:
        stats = profile_eye_errors(states, measurements, args.start)
        print("profile eye paired", stats["paired"], "of", stats["eligible"], "eligible", "of", args.count,
              "frames, mean absolute error", stats["mae"])
        print(f"closed <= {_CLOSED}, open >= {_OPEN}, zero-based clip frames")
        print("closed eyes matched", len(stats["matched"]), "of", stats["closed"], stats["matched"],
              "measured misses", stats["missed"])
        print("open eyes falsely closed", len(stats["false_closed"]), "of", stats["open_paired"],
              "paired open eyes", stats["false_closed"])
        print("unmeasurable profiles", len(stats["missing"]), stats["missing"])
        if not stats["paired"] or (not args.without_expression and engine._mesh is None):
            return 1
    return 0 if "new" in states else 1


if __name__ == "__main__":
    raise SystemExit(main())
