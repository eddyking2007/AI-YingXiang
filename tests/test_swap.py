"""Synthetic BGR fixtures only. No physical camera or network needed."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from tools.self_check import _portrait
from studio.swap import SwapEngine, _ARC, _align, _choose_provider, _landmarks, _soft_alpha


class SwapTests(unittest.TestCase):
    def setUp(self):
        self.img = np.full((128, 128, 3), 32, np.uint8)
        self.engine = SwapEngine.__new__(SwapEngine)
        self.engine._image = SimpleNamespace(name="picture", type="tensor(float)")
        self.engine._identity = SimpleNamespace(name="person", type="tensor(float)")
        self.engine._live_side = 320
        self.engine._latent = np.full((1, 512), 0.1, np.float32)
        self.engine._swapper = Mock()
        self.engine._locate = Mock(return_value=_ARC + [8, 0])

    def test_no_missing_model_is_silently_ignored(self):
        with TemporaryDirectory() as root:
            with self.assertRaisesRegex(FileNotFoundError, "det_10g"):
                SwapEngine(root)

    @patch("studio.swap.ort.get_available_providers")
    def test_device(self, available):
        available.return_value = ["DmlExecutionProvider", "CPUExecutionProvider"]
        self.assertEqual(_choose_provider("auto"), "DirectML")
        self.assertEqual(_choose_provider("cpu"), "CPU")
        with self.assertRaises(ValueError):
            _choose_provider("CUDA")

    def test_alignment(self):
        rot = np.array([[0.0, 1.2], [-1.2, 0.0]])
        observed = _ARC @ rot + [136, 24]
        _, m = _align(self.img, observed, 112)
        np.testing.assert_allclose(observed @ m[:, :2].T + m[:, 2], _ARC, atol=1e-4)
        with self.assertRaises(ValueError):
            _align(self.img, np.zeros((5, 2)), 112)

    def test_duplicate_anchors_and_multiple_faces(self):
        s = [np.zeros((128, 1), np.float32) for _ in range(3)]
        boxes = [np.full((128, 4), 1.2, np.float32) for _ in range(3)]
        kp = [np.zeros((128, 10), np.float32) for _ in range(3)]
        outputs = s + boxes + kp
        with self.assertRaisesRegex(ValueError, "没有检测"):
            _landmarks(outputs, 64)
        s[0][18:20] = 0.9
        np.testing.assert_array_equal(_landmarks(outputs, 64), np.full((5, 2), 8))
        s[0][108] = 0.91
        with self.assertRaisesRegex(ValueError, "多张"):
            _landmarks(outputs, 64)

    def test_mask_smooth_edges_and_bgr(self):
        alpha = _soft_alpha()
        self.assertEqual(alpha[64, 64], 255)
        self.assertFalse(alpha[[0, -1]].any() or alpha[:, [0, -1]].any())
        fake = np.zeros((1, 3, 128, 128), np.float32)
        fake[:, 0] = 1
        self.engine._swapper.run.return_value = [fake]
        out = self.engine.process(self.img)
        self.assertIsNotNone(out)
        np.testing.assert_array_equal(out[64, 64], [0, 0, 255])
        np.testing.assert_array_equal(out[0], self.img[0])
        self.assertTrue((self.img == 32).all())

    def test_failures_never_pass_an_original_frame(self):
        self.engine._swapper.run.side_effect = [
            RuntimeError("model error"),
            [np.full((1, 3, 128, 128), np.nan)],
            [np.full((1, 3, 128, 128), 32 / 255)],
        ]
        for _ in range(3):
            self.assertIsNone(self.engine.process(self.img))
        self.engine._locate.side_effect = ValueError("不可用")
        self.assertIsNone(self.engine.process(self.img))
        with self.assertRaises(ValueError):
            self.engine.set_source(self.img)
        self.engine._locate.side_effect = None
        self.assertIsNone(self.engine._latent)
        self.assertIsNone(self.engine.process(self.img))


_MODEL_DIR = Path(__file__).resolve().parents[1] / "runtime" / "models"


@unittest.skipUnless(
    all(
        (_MODEL_DIR / name).is_file()
        for name in ("det_10g.onnx", "w600k_r50.onnx", "inswapper_128_fp16.onnx")
    ),
    "No local ONNX weights",
)
class InferenceTests(unittest.TestCase):
    def test_inference_avoids_camera(self):
        engine = SwapEngine(_MODEL_DIR)
        frame = _portrait(0)
        engine.set_source(_portrait(1))
        out = engine.process(frame)
        self.assertIsNotNone(out, engine.status)
        self.assertEqual(out.shape, frame.shape)
        self.assertGreater(cv2.norm(out, frame, cv2.NORM_L1), 1000)
        self.assertIsNone(engine.process(np.hstack([frame[:, 160:480]] * 2)))
        self.assertIn("多张", engine.status)
        self.assertIsNone(engine.process(np.zeros_like(frame)))


if __name__ == "__main__":
    unittest.main()
