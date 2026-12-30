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

    def test_reentry_uses_confirmed_current_landmarks_only(self):
        for sign in (-1, 1):
            def turn(points):
                if sign == 1:
                    points = points[[1, 0, 2, 4, 3]] * np.float32([-1, 1]) + [150, 0]
                return np.float32(points + [1110, 520])

            hint, good = turn(self.hint), turn(self.good)
            with self.assertRaises(DetectionMiss):
                _align(self.frame, hint, 128)
            self.engine._locate.side_effect = [hint, good]
            self.engine._profile.confirm.side_effect = [None, good]
            points, crop, matrix = self.engine._live_alignment(self.frame)
            self.assertIs(points, good)
            self.assertEqual(crop.shape, (128, 128, 3))
            self.assertTrue(np.isfinite(matrix).all())
            self.assertIs(self.engine._profile.confirm.call_args.args[0], self.frame)
            np.testing.assert_allclose(self.engine._profile.confirm.call_args.args[1], good)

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
        self.engine._locate.return_value = self.good + [10, 0]
        with self.assertRaises(DetectionMiss):
            self.engine._inset_alignment(self.frame, self.hint)
        self.engine._profile.confirm.assert_not_called()

    def test_independent_veto_and_final_pose_check_are_mandatory(self):
        self.engine._locate.return_value = self.good
        for result in (None, self.good + [10, 0], self.hint, ValueError("多人")):
            self.engine._profile.confirm.side_effect = [result]
            with self.assertRaises(ValueError):
                self.engine._inset_alignment(self.frame, self.hint)
