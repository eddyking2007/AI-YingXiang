# SPDX-License-Identifier: AGPL-3.0-only
"""Single-person, offline face replacement. Use one instance per video worker.

The feathered mask and cropped paste-back below adapt _get_soft_alpha and
_fast_paste_back from hacksider/Deep-Live-Cam (AGPL-3.0, contributors),
09fea18cb58980e9c60f2916ded0cb5ec7396619, modules/processors/frame/face_swapper.py.
Modified 2026-12-29 to use a fixed-size mask, validate the blend and reject
unsafe output rather than forwarding the input. ONNX inference implements
the InsightFace SCRFD / ArcFace / INSwapper conventions directly. Weights
have separate terms: https://github.com/deepinsight/insightface#license
"""

from __future__ import annotations

import logging
import os
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

_LOG = logging.getLogger(__name__)
# 416 recovers more small faces in widescreen shots. The slower CPU
# fallback uses a smaller square, keeping the same confidence threshold.
_LIVE_GPU = 416
_LIVE_CPU = 320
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


def _align(frame: np.ndarray, points: np.ndarray, size: int):
    """Least-squares similarity transform, without an extra scikit-image install."""
    target = _ARC if size == 112 else _ARC + [8, 0]
    center = points.mean(axis=0)
    src = points - center
    dest = target - target.mean(axis=0)
    scale = float(np.sum(src * src))
    if not np.isfinite(scale) or scale < 1:
        raise ValueError("面部位置不稳定，请正对镜头")
    a = np.sum(src * dest) / scale
    b = np.sum(src[:, 0] * dest[:, 1] - src[:, 1] * dest[:, 0]) / scale
    linear = np.array([[a, -b], [b, a]])
    matrix = np.column_stack((linear, target.mean(axis=0) - linear @ center))
    residual = src @ linear.T - dest
    if not np.isfinite(matrix).all() or np.mean(residual**2) > 50:
        raise ValueError("面部角度过大或被遮挡，请正对镜头")
    return cv2.warpAffine(frame, matrix, (size, size)), matrix


@lru_cache(maxsize=1)
def _soft_alpha() -> np.ndarray:
    # Fixed mask in 128px face space, scaled with the face during the warp.
    alpha = np.zeros((128, 128), np.uint8)
    cv2.ellipse(alpha, (64, 64), (56, 56), 0, 0, 360, 255, -1)
    alpha = cv2.GaussianBlur(alpha, (31, 31), 12)
    coord = np.arange(128, dtype=np.float32)
    dist = np.minimum(coord, coord[::-1])
    t = np.clip(np.minimum.outer(dist, dist) / 8, 0, 1)
    return np.rint(alpha * t * t * (3 - 2 * t)).astype(np.uint8)


def _composite(frame: np.ndarray, face: np.ndarray, transform: np.ndarray) -> np.ndarray:
    inv = cv2.invertAffineTransform(transform)
    corners = np.array([[0, 0], [128, 0], [128, 128], [0, 128]]) @ inv[:, :2].T + inv[:, 2]
    h, w = frame.shape[:2]
    x, y = np.maximum(np.floor(corners.min(axis=0)).astype(int) - 2, 0)
    right, bottom = np.minimum(np.ceil(corners.max(axis=0)).astype(int) + 3, (w, h))
    if right - x < 16 or bottom - y < 16:
        raise ValueError("面部不完整，请移到镜头中央")
    inv[:, 2] -= [x, y]
    size = (int(right - x), int(bottom - y))
    patch = cv2.warpAffine(face, inv, size, borderMode=cv2.BORDER_REPLICATE)
    mask = cv2.warpAffine(_soft_alpha(), inv, size)
    original = frame[y:bottom, x:right]
    weight = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
    blend = cv2.add(
        cv2.multiply(patch, weight, scale=1 / 255), cv2.multiply(original, 255 - weight, scale=1 / 255)
    )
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
        raise ValueError("没有检测到人脸")
    selected = cv2.dnn.NMSBoxes(boxes, scores, 0.44, 0.4)
    if len(selected) > 1:
        raise ValueError("检测到多张人脸，请保持单人入镜")
    if not len(selected):
        raise ValueError("没有检测到人脸")
    index = int(np.asarray(selected).item())
    if scores[index] < 0.60:
        raise ValueError("面部不清晰，请正对镜头")
    return points[index]


def _input_type(node) -> type:
    return np.float16 if node.type == "tensor(float16)" else np.float32


class SwapEngine:
    """BGR uint8 input/output. A None result must be displayed as a privacy card."""

    def __init__(self, model_dir: str | Path, provider: str = "auto"):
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
        self._recognizer = _session(rec, "CPU")  # once per reference photo
        self._detector = self._photo_detector
        self._live_side = _LIVE_CPU
        if selected != "CPU":
            try:
                live = _session(det, selected, live_detector=True)
                # Warm up before the camera opens. Failed accelerator setup
                # is recoverable because the CPU graph accepts dynamic sizes.
                warmup = np.zeros((1, 3, _LIVE_GPU, _LIVE_GPU), np.float32)
                live.run(None, {live.get_inputs()[0].name: warmup})
                self._detector = live
                self._live_side = _LIVE_GPU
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
        self._latent = None
        self.status = "请选择一张单人正面照"

    def _locate(self, frame: np.ndarray, side: int) -> np.ndarray:
        if (
            not isinstance(frame, np.ndarray)
            or frame.ndim != 3
            or frame.shape[2] != 3
            or frame.dtype != np.uint8
            or min(frame.shape[:2]) < 16
        ):
            raise ValueError("图像无法读取")
        h, w = frame.shape[:2]
        scale = side / max(h, w)
        rh, rw = max(round(h * scale), 1), max(round(w * scale), 1)
        img = np.zeros((side, side, 3), np.uint8)
        img[:rh, :rw] = cv2.resize(frame, (rw, rh))
        blob = cv2.dnn.blobFromImage(img, 1 / 128, mean=(127.5,) * 3, swapRB=True)
        detector = self._detector if side == self._live_side else self._photo_detector
        inputs = {detector.get_inputs()[0].name: blob}
        points = _landmarks(detector.run(None, inputs), side) / scale
        if (
            not np.isfinite(points).all()
            or (points < 0).any()
            or (points >= [w, h]).any()
            or np.linalg.norm(points[0] - points[1]) < 10
        ):
            raise ValueError("面部过小或不完整，请移近镜头")
        return points

    def set_source(self, photo_bgr: np.ndarray) -> None:
        """Extract the reference identity once. A failed change clears the old identity."""
        self._latent = None
        try:
            crop, _ = _align(photo_bgr, self._locate(photo_bgr, 640), 112)
            data = cv2.dnn.blobFromImage(crop, 1 / 127.5, mean=(127.5,) * 3, swapRB=True)
            key = self._recognizer.get_inputs()[0].name
            embedding = self._recognizer.run(None, {key: data})[0].reshape(1, 512)
            latent = _normalized(_normalized(embedding) @ self._projection)
            self._latent = latent.astype(_input_type(self._identity), copy=False)
        except ValueError as error:
            self.status = str(error)
            raise
        self.status = "人脸已就绪"

    def process(self, frame_bgr: np.ndarray) -> np.ndarray | None:
        """Always re-detect. Never reuse the previous landmarks on a new frame."""
        if self._latent is None:
            self.status = "请先选择有效的单人照片"
            return None
        try:
            crop, matrix = _align(frame_bgr, self._locate(frame_bgr, self._live_side), 128)
            data = cv2.dnn.blobFromImage(crop, 1 / 255, swapRB=True)
            inputs = {
                self._image.name: data.astype(_input_type(self._image), copy=False),
                self._identity.name: self._latent,
            }
            output = self._swapper.run(None, inputs)[0]
            if output.shape != (1, 3, 128, 128) or not np.isfinite(output).all():
                raise ValueError("换脸模型输出异常")
            rgb = np.clip(output[0].transpose(1, 2, 0) * 255, 0, 255).astype(np.uint8)
            face = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            if cv2.norm(face, crop, cv2.NORM_INF) <= 1:
                raise ValueError("人脸未成功替换，已暂停输出")
            result = _composite(frame_bgr, face, matrix)
        except ValueError as error:
            self.status = str(error)
            return None
        except Exception as error:
            self.status = f"视频推理失败（{type(error).__name__}）"
            return None
        self.status = "人脸已替换"
        return result
