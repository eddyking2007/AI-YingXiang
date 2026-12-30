"""A small returning profile must still have two fresh, matching observations."""
from unittest import TestCase
from unittest.mock import Mock

import numpy as np

from studio.swap import DetectionMiss, SwapEngine, _NarrowEyes, _align


class SmallReentryTests(TestCase):
    def setUp(self):
        self.frame = np.zeros((720, 1280, 3), np.uint8)
        self.good = np.float32([[61, 51], [72, 52], [52, 72], [64, 92], [71, 93]]) * 1.12
        self.hint = self.good.copy()
        self.hint[[0, 3], 0] += 1.5
        self.engine = SwapEngine.__new__(SwapEngine)
        self.engine._live_side = 416
        self.engine._profile = Mock()
        self.engine._locate = Mock()

    def detector_points(self, points, hint=None):
        # Simulate _locate returning points on the padded, supersampled field.
        hint = self.hint if hint is None else hint
        scale = 384 / max(self.frame.shape[:2])
        shift = (np.float64([12, 5.5]) - hint[2] * scale) % 16
        return np.float32(3 * (points * scale + shift))

    def test_reentry_uses_confirmed_current_landmarks_only(self):
        for sign in (-1, 1):
            def turn(points):
                if sign == 1:
                    points = points[[1, 0, 2, 4, 3]] * np.float32([-1, 1]) + [150, 0]
                return np.float32(points + [1110, 520])

            hint, good = turn(self.hint), turn(self.good)
            with self.assertRaises(DetectionMiss):
                _align(self.frame, hint, 128)
            self.engine._locate.side_effect = [hint, self.detector_points(good, hint)]
            self.engine._profile.confirm.side_effect = [None, good]
            points, crop, matrix = self.engine._live_alignment(self.frame)
            self.assertIs(points, good)
            self.assertEqual(crop.shape, (128, 128, 3))
            self.assertTrue(np.isfinite(matrix).all())
            self.assertIs(self.engine._profile.confirm.call_args.args[0], self.frame)
            np.testing.assert_allclose(self.engine._profile.confirm.call_args.args[1], good, atol=.001)

    def test_live_recheck_keeps_all_four_corners_and_restores_camera_coordinates(self):
        for shape in ((720, 1280), (1280, 720)):
            self.frame = np.zeros((*shape, 3), np.uint8)
            self.frame[:10, :10] = 51
            self.frame[-10:, :10] = 102
            self.frame[:10, -10:] = 153
            self.frame[-10:, -10:] = 204
            before = self.frame.copy()
            self.engine._locate.return_value = self.detector_points(self.good)
            self.engine._profile.confirm.return_value = self.good
            self.engine._inset_alignment(self.frame, self.hint)
            padded, side = self.engine._locate.call_args.args
            self.assertEqual(side, 416)
            self.assertEqual(padded.shape, (1248, 1248, 3))
            for corner in (51, 102, 153, 204):
                self.assertGreater(np.count_nonzero(padded[:, :, 0] == corner), 25)
            original, verified = self.engine._profile.confirm.call_args.args
            self.assertIs(original, self.frame)
            np.testing.assert_allclose(verified, self.good, atol=.001)
            np.testing.assert_array_equal(self.frame, before)

    def test_padding_and_collapsed_eyes_are_rejected_before_confirmation(self):
        outside = self.good.copy()
        outside[0, 0] = -1
        narrow = self.good.copy()
        narrow[1, 0] = narrow[0, 0] + 9
        for invalid in (outside, narrow, self.good * np.nan):
            self.engine._locate.return_value = self.detector_points(invalid)
            with self.assertRaisesRegex(ValueError, "过小或不完整"):
                self.engine._inset_alignment(self.frame, self.hint)
        self.engine._profile.confirm.assert_not_called()

    def test_lower_sampling_density_stays_on_the_original_full_field(self):
        wide = np.zeros((810, 1440, 3), np.uint8)
        self.engine._locate.return_value = self.good
        self.engine._profile.confirm.return_value = self.good
        self.engine._inset_alignment(wide, self.hint)
        self.engine._locate.assert_called_once_with(wide, 512)

    def test_unreliable_primary_cannot_start_a_small_face_rescue(self):
        p = self.hint
        narrow = p.copy()
        narrow[1, 0] -= 2
        for hint in (p * .8, p[[1, 0, 2, 3, 4]], p[[0, 1, 2, 4, 3]],
                     p - [49, 0], narrow, np.full_like(p, np.nan)):
            with self.assertRaises(DetectionMiss):
                self.engine._inset_alignment(self.frame, hint)
        self.engine._locate.assert_not_called()
        self.engine._profile.confirm.assert_not_called()

    def test_full_field_recheck_requires_enough_detector_samples(self):
        # A 46 px profile on a 1920 px-wide frame has only 12 samples
        # in the 512 px pass. Do not zoom in and exclude other people.
        wide = np.zeros((1080, 1920, 3), np.uint8)
        with self.assertRaises(DetectionMiss):
            self.engine._inset_alignment(wide, self.hint)
        self.engine._locate.assert_not_called()
        self.engine._profile.confirm.assert_not_called()

    def test_larger_profile_keeps_the_existing_inset_path(self):
        good = self.good * 1.08
        self.engine._locate.return_value = good
        self.engine._profile.confirm.return_value = good
        points, _, _ = self.engine._inset_alignment(self.frame, good)
        self.assertIs(points, good)
        self.engine._locate.assert_called_once_with(self.frame, 416, inset=True, phase=0)

    def test_no_retry_or_render_after_miss_multi_or_disagreement(self):
        for reject in (DetectionMiss("失检"), ValueError("多人"), _NarrowEyes(self.hint)):
            self.engine._locate.reset_mock()
            self.engine._locate.side_effect = reject
            with self.assertRaises(type(reject)):
                self.engine._inset_alignment(self.frame, self.hint)
            self.engine._locate.assert_called_once()
        self.engine._locate.side_effect = None
        self.engine._locate.return_value = self.detector_points(self.good + [10, 0])
        with self.assertRaises(DetectionMiss):
            self.engine._inset_alignment(self.frame, self.hint)
        self.engine._profile.confirm.assert_not_called()

    def test_independent_veto_and_final_pose_check_are_mandatory(self):
        self.engine._locate.return_value = self.detector_points(self.good)
        for result in (None, self.good + [10, 0], self.hint, ValueError("多人")):
            self.engine._profile.confirm.side_effect = [result]
            with self.assertRaises(ValueError):
                self.engine._inset_alignment(self.frame, self.hint)
