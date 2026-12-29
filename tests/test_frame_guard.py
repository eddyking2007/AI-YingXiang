"""No cameras, voice devices, model files, clocks or network required."""

from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np

from studio.swap import DetectionMiss, SwapEngine
from studio.video import FrameGuard, cover, marked


POINTS = np.array([[10, 12], [24, 12], [17, 18], [12, 26], [22, 26]], np.float32)


def detections(score=0, *, offset=(0, 0), multiple=False):
    """Synthetic SCRFD tensors with a candidate on the first 8-pixel anchor."""
    sizes = (128, 32, 8)
    scores = [np.zeros((n, 1), np.float32) for n in sizes]
    boxes = [np.ones((n, 4), np.float32) for n in sizes]
    points = [np.zeros((n, 10), np.float32) for n in sizes]
    scores[0][0] = score
    points[0][0] = (POINTS + offset).reshape(-1) / 8
    if multiple:
        scores[0][-1] = 0.92
    return scores + boxes + points


class DetectionRetryTests(unittest.TestCase):
    def setUp(self):
        self.engine = SwapEngine.__new__(SwapEngine)
        self.engine._latent = np.ones((1, 512), np.float32)
        self.engine._live_side = 64
        self.live = self.engine._detector = Mock()
        self.photo = self.engine._photo_detector = Mock()
        for net in (self.live, self.photo):
            net.get_inputs.return_value = [SimpleNamespace(name="image")]
        self.frame = np.full((80, 128, 3), 180, np.uint8)

    def test_same_frame_retry_preserves_contents_and_restores_coordinates(self):
        for height, width, dx, dy in ((80, 128, 0, 12), (128, 80, 12, 0), (120, 128, 0, 4)):
            with self.subTest(height=height, width=width):
                frame = np.full((height, width, 3), 180, np.uint8)
                self.live.reset_mock()
                self.live.run.side_effect = [detections(0.5), detections(0.9, offset=(dx, dy))]
                np.testing.assert_allclose(self.engine._locate(frame, 64), POINTS * 2, atol=1e-5)
                self.assertEqual(self.live.run.call_count, 2)
                for call, x, y in zip(self.live.run.call_args_list, (0, dx), (0, dy)):
                    content = call.args[1]["image"][0, 0] > 0
                    expected = np.zeros((64, 64), bool)
                    expected[y:y + height // 2, x:x + width // 2] = True
                    np.testing.assert_array_equal(content, expected)

    def test_no_retry_for_photo_or_square_frame(self):
        self.photo.run.return_value = detections()
        with self.assertRaises(DetectionMiss):
            self.engine.set_source(self.frame)
        self.photo.run.assert_called_once()
        self.live.run.assert_not_called()
        self.live.run.return_value = detections()
        with self.assertRaises(DetectionMiss):
            self.engine._locate(self.frame[:, :80], 64)
        self.live.run.assert_called_once()

    def test_multiple_faces_never_treated_as_temporary_miss(self):
        multiple = detections(0.91, multiple=True)
        for responses in ([multiple], [detections(), multiple]):
            with self.subTest(calls=len(responses)):
                self.live.reset_mock()
                self.live.run.side_effect = responses
                self.assertIsNone(self.engine.process(self.frame))
                self.assertIn("多张", self.engine.status)
                self.assertFalse(self.engine.tracking_miss)
                self.assertEqual(self.live.run.call_count, len(responses))

    def test_retry_once_and_do_not_carry_miss_into_engine_error(self):
        self.live.run.return_value = detections()
        self.assertIsNone(self.engine.process(self.frame))
        self.assertTrue(self.engine.tracking_miss)
        self.assertEqual(self.live.run.call_count, 2)
        self.live.run.side_effect = RuntimeError("inference failed")
        self.assertIsNone(self.engine.process(self.frame))
        self.assertFalse(self.engine.tracking_miss)
        self.assertEqual(self.live.run.call_count, 3)


class FrameGuardTests(unittest.TestCase):
    def setUp(self):
        size = (192, 108)
        self.waiting = marked(cover(size), size)
        self.a = marked(np.full_like(self.waiting, 100), size)
        self.b = marked(np.full_like(self.waiting, 200), size)
        self.guard = FrameGuard(self.waiting)
        self.live = (True, False)

    def select(self, frame, now, *, miss=False, route=None, reason=""):
        return self.guard.select(frame, miss, reason, now, route or self.live)[0]

    def test_only_hold_last_rendered_frame_for_180_ms_without_renewal(self):
        self.assertIs(self.select(self.a, 0.0), self.a)
        self.assertIs(self.select(None, 0.08, miss=True), self.a)
        self.assertIs(self.select(None, 0.179, miss=True), self.a)
        self.assertIs(self.select(None, 0.180, miss=True), self.waiting)
        self.assertIs(self.select(None, 0.181, miss=True), self.waiting)

    def test_no_history_and_two_consecutive_successes_required_for_recovery(self):
        self.assertIs(self.select(None, 0.00, miss=True), self.waiting)
        self.assertIs(self.select(self.a, 0.04), self.waiting)
        self.assertIs(self.select(None, 0.08, miss=True), self.waiting)
        self.assertIs(self.select(self.a, 0.12), self.waiting)
        self.assertIs(self.select(self.b, 0.16), self.b)
        self.assertIs(self.select(None, 0.20, miss=True), self.b)

    def test_multiple_faces_and_errors_immediately_clear_history(self):
        for reason in ("检测到多张人脸", "视频推理失败"):
            with self.subTest(reason=reason):
                self.guard = FrameGuard(self.waiting)
                self.assertIs(self.select(self.a, 0), self.a)
                self.assertIs(self.select(None, 0.04, reason=reason), self.waiting)
                self.assertIs(self.select(None, 0.06, miss=True), self.waiting)
                self.assertIs(self.select(self.a, 0.08), self.waiting)
                self.assertIs(self.select(self.b, 0.12), self.b)

    def test_recovery_does_not_count_a_confirmation_from_a_different_route(self):
        self.assertIs(self.select(None, 0, miss=True), self.waiting)
        self.assertIs(self.select(self.a, 0.04), self.waiting)
        self.assertIs(self.select(self.a, 0.08, route=(False, False)), self.waiting)
        self.assertIs(self.select(self.b, 0.12, route=(False, False)), self.b)

    def test_no_replay_across_preview_sharing_or_voice_hold_changes(self):
        preview, held = (False, False), (True, True)
        for start, end in ((preview, self.live), (self.live, preview), (held, self.live), (self.live, held)):
            with self.subTest(start=start, end=end):
                self.guard = FrameGuard(self.waiting)
                self.assertIs(self.select(self.a, 0, route=start), self.a)
                self.assertIs(self.select(None, 0.04, miss=True, route=end), self.waiting)
                self.assertIs(self.select(None, 0.08, miss=True, route=start), self.waiting)


if __name__ == "__main__":
    unittest.main()
