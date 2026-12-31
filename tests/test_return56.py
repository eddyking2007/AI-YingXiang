# SPDX-License-Identifier: AGPL-3.0-only
"""Mirrored lower-edge profiles whose inset puts the nose too far outward."""

from unittest import TestCase
from unittest.mock import Mock

import numpy as np

from studio import profile, swap


class MirroredNoseTests(TestCase):
    def setUp(self):
        self.frame = np.zeros((720, 1280, 3), np.uint8)
        self.frame[:, :30] = 200
        self.inset = np.float32([[776, 535], [790, 535], [815, 580], [778, 635], [788, 635]])
        self.sample = np.float32([[769, 535], [797, 535], [811, 580], [772, 635], [794, 635]])
        self.check = profile.ProfileCheck.__new__(profile.ProfileCheck)
        self.check.detector = Mock()

    def confirm(self, second=None, *, reject=None, mirrored=True):
        if second is None:
            second = self.sample
        self.check._observe = Mock(side_effect=[self.sample, second])
        self.check.reject_multiple = Mock(side_effect=reject)
        return self.check.confirm(self.frame, self.inset, inset=True, mirrored_inset=mirrored)

    def test_an_ordinary_inset_keeps_the_original_nose_veto(self):
        points = self.confirm(mirrored=False)
        calls = self.check.reject_multiple.call_args_list
        self.assertEqual([c.kwargs["max_side"] for c in calls], [704, 768])
        for call in calls:
            self.assertIs(call.args[0], self.frame)
            np.testing.assert_array_equal(call.kwargs["returning"], points[2])

    def test_only_a_mirrored_416_inset_can_switch_orientation(self):
        other = self.inset[[1, 0, 2, 4, 3]]
        other[:, 0] = 1279 - other[:, 0]
        engine = swap.SwapEngine.__new__(swap.SwapEngine)
        engine._locate = Mock(return_value=other)
        engine._profile = Mock()
        engine._profile.confirm.return_value = None
        for side, hint, mirrored in ((320, self.inset, False), (416, self.inset, True), (416, other, False)):
            engine._live_side = side
            with self.assertRaises(swap.DetectionMiss):
                engine._inset_alignment(self.frame, hint, padded=side == 320)
            call = engine._profile.confirm.call_args
            self.assertEqual(call.kwargs["mirrored_inset"], mirrored)
            np.testing.assert_array_equal(call.args[1], hint)

    def test_full_frame_vetoes_are_in_both_directions_without_moving_the_fit(self):
        points = self.confirm()
        np.testing.assert_array_equal(points[2:], profile.agree(self.inset, self.sample)[2:])
        calls = self.check.reject_multiple.call_args_list
        self.assertEqual([c.kwargs["max_side"] for c in calls], [704, 704, 768, 768])
        self.assertTrue(all(c.kwargs["small_background"] for c in calls))
        for eye, nose in (calls[:2], calls[2:]):
            self.assertIs(eye.args[0], self.frame)
            np.testing.assert_array_equal(eye.kwargs["returning"], points[0])
            np.testing.assert_array_equal(nose.args[0], self.frame[:, ::-1])
            np.testing.assert_array_equal(nose.kwargs["returning"], [1279 - points[2, 0], points[2, 1]])

    def test_original_box_is_used_for_an_unresolved_or_inconsistent_shift(self):
        for dx, dy in ((2, 0), (-2.5, 0), (4, 0)):
            with self.subTest(dx=dx, dy=dy):
                second = self.sample.copy()
                second[2] += (dx, dy)
                points = self.confirm(second)
                calls = self.check.reject_multiple.call_args_list
                self.assertEqual([c.kwargs["max_side"] for c in calls], [704, 768])
                for c in calls:
                    self.assertIs(c.args[0], self.frame)
                    np.testing.assert_array_equal(c.kwargs["returning"], points[2])

    def test_excessive_bias_on_either_axis_preserves_the_original_check(self):
        for delta in ((-3, 0), (0, 7)):
            with self.subTest(delta=delta):
                self.sample[2] = np.float32([811, 580]) + delta
                points = self.confirm()
                self.assertEqual(self.check.reject_multiple.call_count, 2)
                np.testing.assert_array_equal(self.check.reject_multiple.call_args.kwargs["returning"], points[2])

    def test_neither_a_second_face_nor_a_nose_outside_either_box_gets_a_retry(self):
        for error in (ValueError("多人"), profile._NoseBoundary("框外")):
            for i in range(4):
                with self.assertRaises(type(error)) as caught:
                    self.confirm(reject=[None] * i + [error])
                self.assertIs(caught.exception, error)
                self.assertEqual(self.check.reject_multiple.call_count, i + 1)

    def test_no_second_view_or_conflicting_view_cannot_validate_a_return(self):
        for second in (None, self.sample + np.float32([0, 8])):
            self.check._observe = Mock(side_effect=[self.sample, second])
            self.check.reject_multiple = Mock()
            self.assertIsNone(self.check.confirm(self.frame, self.inset, inset=True, mirrored_inset=True))
            self.check.reject_multiple.assert_not_called()
