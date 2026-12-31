# SPDX-License-Identifier: AGPL-3.0-only
"""A lower-edge live hint with less than a detector pixel between lip corners."""

from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from studio import profile, swap


def mirror(points):
    other = points[[1, 0, 2, 4, 3]]
    other[:, 0] = 1279 - other[:, 0]
    return other


class CompactReturnTests(TestCase):
    def setUp(self):
        self.frame = np.random.default_rng(3).integers(80, 168, (720, 1280, 3), dtype=np.uint8)
        self.hint = np.float32([[494, 535], [498, 535], [466, 580], [495, 635], [497, 635]])
        self.first = np.float32([[489, 535], [503, 535], [466, 580], [491, 635], [501, 635]])
        self.shift = np.float32([[488, 535], [504, 535], [466, 580], [490, 635], [502, 635]])
        self.full = np.float32([[482, 535], [510, 535], [466, 580], [485, 635], [507, 635]])
        self.engine = swap.SwapEngine.__new__(swap.SwapEngine)
        self.engine._live_side = 416
        self.check = self.engine._profile = profile.ProfileCheck.__new__(profile.ProfileCheck)
        self.check.detector = Mock()

    def locate(self, hint, *, insets=None, samples=None, veto=None):
        self.engine._locate = Mock(side_effect=[swap._NarrowEyes(hint), *(insets or [self.first, self.shift])])
        self.check._observe = Mock(side_effect=samples or [self.full, self.full])
        self.check.reject_multiple = Mock(side_effect=veto)
        return self.engine._live_alignment(self.frame, view=self.frame)[0]

    def test_two_inset_phases_and_two_consistent_full_samples_define_the_fit(self):
        estimate = self.locate(self.hint)
        # A small change of the rejected hint must not drag the rendered face.
        np.testing.assert_array_equal(estimate, self.locate(self.hint + [1, 0]))
        calls = self.engine._locate.call_args_list[1:]
        self.assertEqual([(c.kwargs['inset'], c.kwargs['phase']) for c in calls], [(True, 0), (True, 8)])
        self.assertEqual(self.check._observe.call_count, 2)
        self.assertEqual([c.kwargs['max_side'] for c in self.check.reject_multiple.call_args_list], [704, 768])
        for call in self.check.reject_multiple.call_args_list:
            self.assertIs(call.args[0], self.frame)
            self.assertTrue(call.kwargs['small_background'])
            np.testing.assert_array_equal(call.kwargs['returning'], estimate[2])

    def test_mirror_checks_both_fields_and_each_can_veto(self):
        samples = [mirror(self.full)] * 2
        points = self.locate(mirror(self.hint), samples=samples)
        np.testing.assert_allclose(mirror(points), self.locate(self.hint), atol=1e-4)
        for cutoff in range(4):
            with self.assertRaisesRegex(ValueError, "多人"):
                self.locate(mirror(self.hint), samples=samples, veto=[None] * cutoff + [ValueError("多人")])
            calls = self.check.reject_multiple.call_args_list
            self.assertEqual(len(calls), cutoff + 1)
            call = calls[-1]
            self.assertEqual(call.kwargs['max_side'], (704, 768)[cutoff // 2])
            self.assertTrue(call.kwargs['small_background'])
            if cutoff % 2:
                np.testing.assert_array_equal(call.args[0], self.frame[:, ::-1])
                np.testing.assert_array_equal(call.kwargs['returning'], mirror(points)[2])
            else:
                self.assertIs(call.args[0], self.frame)
                np.testing.assert_array_equal(call.kwargs['returning'], points[0])

    def test_inverted_lips_crossed_eyes_tilt_and_insufficient_frame_margins(self):
        for delta in ([0, 10], [0, -20], [-390, 0]):
            with self.assertRaises(swap.DetectionMiss):
                self.locate(self.hint + delta)
            self.engine._locate.assert_called_once()
        for i, delta in ((4, [-3, 0]), (1, [-5, 0]), (1, [-2, 0]), (1, [0, 4]),
                         (4, [0, 5]), (2, [11, 0]), (2, [0, 29])):
            changed = self.hint.copy()
            changed[i] += delta
            with self.assertRaises(swap.DetectionMiss):
                self.locate(changed)
            self.engine._locate.assert_called_once()

    def test_no_retry_of_a_missing_weak_or_conflicting_observation(self):
        for insets in ([swap._NarrowEyes(self.hint)], [ValueError("多人")],
                       [self.first, swap.DetectionMiss("未检测到人脸")], [self.first, self.hint],
                       [self.first, self.shift + [0, 9]], [self.first, self.shift + [0, 13]]):
            with self.assertRaises(ValueError):
                self.locate(self.hint, insets=insets)
            self.check._observe.assert_not_called()
        for samples in ([None], [self.full, None], [self.full, self.full + [0, 7]],
                        [self.full, self.full + [0, 10]], [self.full, ValueError("多人")]):
            with self.assertRaises(ValueError):
                self.locate(self.hint, samples=samples)
            # The missed-profile path may still check for background faces
            # to decide whether even a short hold is unsafe.
            for call in self.check.reject_multiple.call_args_list:
                self.assertEqual(call.kwargs, {'small_background': True})

    def test_a_stronger_inset_must_not_skip_the_small_background_check(self):
        self.check._observe = Mock(return_value=self.full)
        self.check.reject_multiple = Mock(side_effect=ValueError("多人"))
        with self.assertRaisesRegex(ValueError, "多人"):
            self.check.confirm(self.frame, self.full, inset=True)
        self.check._observe.assert_called_once()
        self.check.reject_multiple.assert_called_once_with(self.frame, workers=None, small_background=True)

    def test_nose_must_be_inside_both_boxes_even_if_visible_eye_is_confirmed(self):
        hx, hy = self.full[2]
        self.check.detector.getScoreThreshold.return_value = .60

        def box(side, left):
            # Make the proposed nose a fraction of a sample outside.
            ratio = side / self.frame.shape[1]
            row = np.zeros((1, 15), np.float32)
            row[0, :4] = [hx * ratio + left, hy * ratio - 40, 90, 80]
            row[0, 14] = .91
            return None, row

        for boxes in ([box(704, .1)], [box(704, -2), box(768, .1)]):
            self.check.detector.detect = Mock(side_effect=boxes)
            self.check._observe = Mock(side_effect=[self.full, self.full])
            with self.assertRaises(profile._NoseBoundary):
                self.check.confirm_lower(self.frame, self.hint, self.first, self.shift, 100, 1)
            self.assertEqual(self.check.detector.detect.call_count, len(boxes))

    def test_independent_agreement_cannot_overrule_the_original_location(self):
        self.check._sample_pair = Mock(return_value=(self.full, None))
        for index, shift in ((0, 5), (1, -1)):
            hint = self.hint.copy()
            hint[index, 0] += shift
            self.assertIsNone(self.check.confirm_lower(self.frame, hint, self.first, self.shift, 100, 1))

    def test_foreground_and_current_frame_obstructions_still_block_output(self):
        with patch.object(swap, 'foreground', return_value=object()):
            with self.assertRaises(swap.ObscuredFace):
                self.locate(self.hint)
        self.frame[558:602, 444:488] = 90
        with self.assertRaises(swap.ObscuredFace):
            self.locate(self.hint)
