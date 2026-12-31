# SPDX-License-Identifier: AGPL-3.0-only
"""Bottom-edge profiles with very little eye separation in the inset."""

from unittest import TestCase
from unittest.mock import Mock

import numpy as np

from studio import profile, swap


class LowerEyeSamplingTests(TestCase):
    def setUp(self):
        self.frame = np.zeros((720, 1280, 3), np.uint8)
        self.hint = np.float32([[489, 535], [503, 535], [466, 580], [491, 635], [501, 635]])
        self.fine = self.hint.copy()
        self.fine[:2, 0] = [482, 510]
        self.fine[3:, 0] = [485, 507]
        self.check = profile.ProfileCheck.__new__(profile.ProfileCheck)
        self.check.detector = Mock()
        self.check.reject_multiple = Mock()

    def test_same_frame_eye_support_restores_the_fit_on_either_side(self):
        def mirror(p):
            flipped = p[[1, 0, 2, 4, 3]]
            flipped[:, 0] = 1279 - flipped[:, 0]
            return flipped

        for raw, dense in ((self.hint, self.fine), (mirror(self.hint), mirror(self.fine))):
            initial = profile.agree(raw, dense)
            with self.assertRaises(swap.DetectionMiss):
                swap._align(self.frame, initial, 128)
            self.check._observe = Mock(side_effect=[dense, dense])
            self.check.reject_multiple.reset_mock()
            got = self.check.confirm(self.frame, raw, inset=True)
            _, matrix = swap._align(self.frame, got, 128)
            swap._check_frame_margin(self.frame.shape, got, matrix, False)
            np.testing.assert_array_equal(got[2:], initial[2:])
            np.testing.assert_allclose(got[:2].mean(0), initial[:2].mean(0))
            self.assertLess(np.linalg.norm(got[:2] - initial[:2], axis=1).max(), 1)
            calls = self.check.reject_multiple.call_args_list
            self.assertEqual([c.kwargs['max_side'] for c in calls], [704, 768])
            for c in calls:
                self.assertIs(c.args[0], self.frame)
                self.assertTrue(c.kwargs['small_background'])
                np.testing.assert_array_equal(c.kwargs['returning'], got[2])
            for c in self.check._observe.call_args_list:
                image, origin, basis, anchor, (w, h), *_ = c.args
                corners = np.float32([[0, 0], [0, h-1], [w-1, 0], [w-1, h-1]])
                placed = (corners - anchor) @ basis.T + origin
                self.assertTrue((placed >= 0).all() and (placed < image.shape[1::-1]).all())

    def test_no_new_measurement_for_a_regular_fit_or_missing_chin_space(self):
        for inset, shift in ((False, [0, 0]), (True, [0, -100]),
                             (True, [0, 10]), (True, [-380, 0])):
            raw, dense = (p + np.float32(shift) for p in (self.hint, self.fine))
            self.check._observe = Mock(side_effect=[dense])
            got = self.check.confirm(self.frame, raw, inset=inset)
            np.testing.assert_array_equal(got, profile.agree(raw, dense))
            self.check._observe.assert_called_once()
        self.check.reject_multiple.assert_not_called()

    def test_weight_fades_continuously_and_ignores_low_resolution(self):
        gate = profile._profile(self.hint)
        weights = []
        for width in np.linspace(19, 23, 161):
            mean = profile.agree(self.hint, self.fine)
            mean[:2, 0] = 496 + np.float32([-width / 2, width / 2])
            weights.append(profile._lower_eye_weight(self.frame.shape, self.hint, gate, mean))
            self.assertFalse(profile._lower_eye_weight((720, 1600, 3), self.hint, gate, mean))
        self.assertEqual((weights[0], weights[-1]), (1, 0))
        differences = np.diff(weights)
        self.assertLess(abs(differences).max(), .011)
        self.assertTrue((differences <= 0).all())

    def test_a_weak_second_view_or_a_conflicting_landmark_cannot_supply_width(self):
        shifted = self.fine.copy()
        shifted[2, 0] += 6.1
        for samples in ([None], [self.fine, None], [self.fine, shifted],
                        [self.fine, self.hint], [self.fine, self.fine + [0, 12]]):
            self.check._observe = Mock(side_effect=samples)
            self.assertIsNone(self.check.confirm(self.frame, self.hint, inset=True))
        self.check.reject_multiple.assert_not_called()

    def test_either_full_frame_check_can_veto_recovery(self):
        for veto in ([ValueError("多人")], [None, ValueError("多人")]):
            self.check._observe = Mock(side_effect=[self.fine, self.fine])
            self.check.reject_multiple = Mock(side_effect=veto)
            with self.assertRaisesRegex(ValueError, "多人"):
                self.check.confirm(self.frame, self.hint, inset=True)
            self.assertEqual(self.check.reject_multiple.call_count, len(veto))
