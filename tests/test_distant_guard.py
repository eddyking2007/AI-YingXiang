# SPDX-License-Identifier: AGPL-3.0-only
"""The distant-face veto is synchronous and cannot choose a replacement face."""

from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock

import numpy as np

from studio import swap
from studio.profile import ProfileCheck


def detections(side=416, *, second=(43, 13), score=.08):
    """One real SCRFD layout with an extra small, low-score candidate."""
    cells = [2 * (side // stride) ** 2 for stride in (8, 16, 32)]
    out = [np.zeros((n, width), np.float32) for width in (1, 4, 10) for n in cells]
    main = 2 * (14 * (side // 8) + 26)
    out[0][main, 0] = .93
    out[3][main] = (6, 7, 6, 7)
    out[6][main] = ((swap._ARC - [56, 56]) / 8).ravel()
    x, y = second
    other = 2 * (y * (side // 8) + x)
    out[0][other, 0] = score
    out[3][other] = (1, 1.5, 1, 1.5)
    return out


def response(box=(43, 32, 42, 64)):
    rows = np.zeros((1, 15), np.float32)
    rows[0, :4], rows[0, 14] = box, .86
    rows[0, 4:14] = (54, 51, 74, 51, 64, 64, 55, 78, 73, 78)
    return None, rows


class DistantFaceTests(TestCase):
    def setUp(self):
        self.frame = np.zeros((720, 1280, 3), np.uint8)
        self.frame[310:330, 1048:1069] = 255
        self.engine = swap.SwapEngine.__new__(swap.SwapEngine)
        self.engine._profile = ProfileCheck.__new__(ProfileCheck)
        self.yunet = self.engine._profile.detector = Mock()
        self.yunet.detect.return_value = response()
        self.engine._live_side = 416
        self.net = self.engine._detector = Mock()
        self.net.get_inputs.return_value = [SimpleNamespace(name="image")]
        self.net.run.return_value = detections()
        self.engine._latent = np.ones((1, 512), np.float32)
        self.engine._predict_face = Mock()

    def test_first_frame_stops_before_swapping_or_holding(self):
        self.assertIsNone(self.engine.process(self.frame))
        self.assertIn("多张", self.engine.status)
        self.engine._predict_face.assert_not_called()
        self.assertFalse(self.engine.tracking_miss)
        self.assertIsNone(self.engine._registration)
        self.yunet.detect.assert_called_once()
        patch = self.yunet.detect.call_args.args[0]
        self.assertEqual(patch.shape, (128, 128, 3))
        self.assertEqual(patch[64, 64, 0], 255)
        self.net.run.assert_called_once()

    def test_weak_proposal_and_unrelated_confirmation_never_replace_landmarks(self):
        expected = swap._landmarks(detections(), 416) / (416 / 1280)
        for reply in ((None, None), response((0, 0, 16, 16))):
            self.yunet.detect.return_value = reply
            np.testing.assert_allclose(self.engine._locate(self.frame, 416), expected)
        self.assertEqual(self.yunet.detect.call_count, 2)

    def test_duplicate_padding_and_photo_do_not_trigger_the_live_check(self):
        for position in ((27, 13), (43, 38)):
            self.net.run.return_value = detections(second=position)
            self.engine._locate(self.frame, 416)
        self.engine._photo_detector = self.net
        self.net.run.return_value = detections(640)
        self.engine._locate(self.frame, 640)
        self.yunet.detect.assert_not_called()

    def test_overlapping_nearby_face_is_not_a_second_person(self):
        # The crop includes a nearby face whose box overlaps the proposal
        # but whose nose and other features belong outside that window.
        _, rows = response((36, 9, 80, 106))
        rows[0, 4:14] = (77, 39, 105, 35, 104, 60, 86, 81, 111, 77)
        self.yunet.detect.return_value = None, rows
        expected = swap._landmarks(detections(), 416) / (416 / 1280)
        np.testing.assert_allclose(self.engine._locate(self.frame, 416), expected)
        _, rows = response()
        rows[0, 14] = .59
        self.yunet.detect.return_value = None, rows
        np.testing.assert_allclose(self.engine._locate(self.frame, 416), expected)

    def test_subpixel_profile_landmark_still_blocks_the_frame(self):
        _, rows = response()
        # The 16 x 24 input proposal has its right edge at 85 1/3 here.
        rows[0, 8] = 86
        self.yunet.detect.return_value = None, rows
        with self.assertRaisesRegex(ValueError, "多张"):
            self.engine._locate(self.frame, 416)

    def test_primary_multi_person_veto_takes_precedence(self):
        self.net.run.return_value = detections(score=.72)
        with self.assertRaisesRegex(ValueError, "多张"):
            self.engine._locate(self.frame, 416)
        self.yunet.detect.assert_not_called()

    def test_shifted_retry_checks_the_same_camera_pixels(self):
        empty = detections()
        empty[0].fill(0)
        self.net.run.side_effect = [empty, detections()]
        # In the second placement the image starts 12 detector pixels lower.
        self.frame.fill(0)
        self.frame[276:290, 1050:1067] = 255
        with self.assertRaisesRegex(ValueError, "多张"):
            self.engine._locate(self.frame, 416)
        self.yunet.detect.assert_called_once()
        self.assertEqual(self.yunet.detect.call_args.args[0][64, 64, 0], 255)

    def test_detector_failure_cannot_publish_a_frame(self):
        self.yunet.detect.side_effect = RuntimeError("unavailable")
        self.assertIsNone(self.engine.process(self.frame))
        self.assertIn("推理失败", self.engine.status)
        self.assertFalse(self.engine.tracking_miss)
        self.engine._predict_face.assert_not_called()
