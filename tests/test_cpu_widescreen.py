# SPDX-License-Identifier: AGPL-3.0-only
"""CPU alternate scale and packaged motion checks, without models or devices."""

from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from studio.swap import DetectionMiss, ObscuredFace, SwapEngine, _ARC, _NoCandidate, _WeakCandidate
from tools.self_check import _check_movement


class WidescreenTests(TestCase):
    def setUp(self):
        self.engine = SwapEngine.__new__(SwapEngine)
        self.engine._live_side = 320
        self.net = self.engine._photo_detector = self.engine._detector = Mock()
        self.net.get_inputs.return_value = [SimpleNamespace(name="image")]
        self.image = np.zeros((360, 640, 3), np.uint8)
        self.image[100:270, 140:400] = 180

    def sizes(self):
        return [args[0][1]["image"].shape[-1] for args in self.net.run.call_args_list]

    @patch("studio.swap._landmarks")
    def test_weak_pair_can_end_a_hold_only_at_the_same_border(self, decode):
        edge = _ARC + (60, 84)
        centre = _ARC + (60, 28)
        for first, second, clipped in ((edge, edge, True), (centre, centre, False),
                                       (edge, centre, False), (edge, _ARC - (0, 49), False)):
            with self.subTest(clipped=clipped):
                decode.side_effect = [_WeakCandidate(first), _WeakCandidate(second + (0, 12))]
                with self.assertRaises(ValueError) as caught:
                    self.engine._locate(self.image, 320)
                self.assertEqual(isinstance(caught.exception, DetectionMiss), not clipped)
        decode.side_effect = [_WeakCandidate(edge), centre + (0, 12)]
        np.testing.assert_allclose(self.engine._locate(self.image, 320), 2 * centre)

    @patch("studio.swap._landmarks")
    def test_weak_profile_is_checked_for_obstruction_in_camera_coordinates(self, decode):
        frame = np.full((720, 1280, 3), 100, np.uint8)
        p = np.float32([[480, 526], [490, 533], [447, 567], [466, 619], [474, 623]]) * .25
        blocked = frame.copy()
        blocked[607:647, 453:493] = 255
        for source, shift, error in ((frame, 0, _WeakCandidate), (blocked, 0, ObscuredFace),
                                     (blocked, 6, _WeakCandidate)):
            decode.side_effect = [_WeakCandidate(p), _WeakCandidate(p + (shift, 12))]
            with self.assertRaises(error):
                self.engine._locate_live(frame, hold_source=source)

    @patch("studio.swap._landmarks")
    def test_only_two_empty_cpu_results_allow_one_full_field_larger_pass(self, decode):
        points = (_ARC + 60).astype(np.float32)
        for frame in (self.image, self.image.transpose(1, 0, 2)):
            self.net.run.reset_mock()
            decode.side_effect = [_NoCandidate(), _NoCandidate(), points]
            found = self.engine._locate(frame, 320)
            self.assertEqual(self.sizes(), [320, 320, 416])
            np.testing.assert_allclose(found, points / (416 / 640))
        self.net.run.reset_mock()
        decode.side_effect = [_NoCandidate(), _NoCandidate(), ValueError("多人")]
        with self.assertRaisesRegex(ValueError, "多人"):
            self.engine._locate(self.image, 320)
        self.assertEqual(self.sizes(), [320, 320, 416])

    @patch("studio.swap._landmarks")
    def test_no_override_of_weak_multi_or_empty_frames(self, decode):
        for frame, failures in (
            (self.image, [ValueError("多人")]),
            (self.image, [_NoCandidate(), ValueError("多人")]),
            (self.image, [_NoCandidate(), DetectionMiss("弱")]),
            (self.image, [DetectionMiss("弱"), _NoCandidate()]),
            (np.zeros_like(self.image), [_NoCandidate(), _NoCandidate()]),
            (self.image[:, :480], [_NoCandidate(), _NoCandidate()]),
        ):
            self.net.run.reset_mock()
            decode.side_effect = failures
            with self.assertRaises(ValueError):
                self.engine._locate(frame, 320)
            self.assertEqual(self.sizes(), [320] * len(failures))

    @patch("studio.swap._landmarks", side_effect=_NoCandidate())
    def test_no_extra_pass_on_empty_photo_or_accelerated_input(self, decode):
        self.engine._live_side = 416
        for side, expected in ((640, [640]), (416, [416, 416])):
            self.net.run.reset_mock()
            with self.assertRaises(_NoCandidate):
                self.engine._locate(self.image, side)
            self.assertEqual(self.sizes(), expected)

    def test_packaged_check_rejects_stale_passthrough_and_uncovered_absence(self):
        for bad, reason in (
            (lambda image: image, "未成功替换"),
            (lambda image: np.full_like(image, 117), "重复画面"),
            (lambda image: 255 - image, "空帧遮挡失败"),
        ):
            with self.assertRaisesRegex(RuntimeError, reason):
                _check_movement(SimpleNamespace(process=bad, tracking_miss=False, status="bad"), self.image)
