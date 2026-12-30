# SPDX-License-Identifier: AGPL-3.0-only
"""Only confirmed profile observations may receive a rotation precision check."""

from unittest import TestCase
from unittest.mock import Mock

import numpy as np

from studio.profile import ProfileCheck


class ProfileDetailTests(TestCase):
    def setUp(self):
        self.check = ProfileCheck.__new__(ProfileCheck)
        self.check.detector = Mock()
        self.frame = np.zeros((720, 1280, 3), np.uint8)
        self.points = np.float32([[628, 300], [652, 300], [606, 350], [631, 400], [649, 400]])
        self.points[3:, 0] += 12
        self.alt = self.points + [7, 0]

    def sample(self, *observations, primary=None, midscale=False):
        if primary is None:
            primary = self.points
        self.check._observe = Mock(side_effect=observations)
        return self.check._sample_pair(
            self.frame, primary, (100, 1), None, detail=True, midscale=midscale)

    def test_recheck_keeps_the_supersampled_observation_and_the_whole_field(self):
        refined = self.points + [6, 0]
        accepted, pair = self.sample(self.points, self.alt, refined)
        self.assertIs(pair[0], refined)
        self.assertIs(pair[1], self.alt)
        self.assertIsNotNone(accepted)
        calls = self.check._observe.call_args_list
        self.assertEqual(len(calls), 3)
        self.assertEqual(calls[0].args[0].shape, calls[2].args[0].shape)
        for i in (1, 2, 3):
            np.testing.assert_array_equal(calls[0].args[i], calls[2].args[i])

    def test_missing_or_disputed_locations_are_never_retried(self):
        self.assertEqual(self.sample(None), (None, None))
        self.assertEqual(self.sample(self.points, None), (None, None))
        self.assertIsNone(self.sample(self.points, self.points + [16, 0])[0])
        self.assertIsNone(self.sample(self.points, self.alt, primary=self.points - [7, 0])[0])
        self.assertIsNone(self.sample(self.points, self.alt, midscale=True)[0])
        self.assertIsNotNone(self.sample(self.points, self.points)[0])
        vertical = self.points.copy()
        vertical[3:, 0] -= 12
        self.assertIsNone(self.sample(vertical, vertical + [7, 0], primary=vertical)[0])

    def test_replacement_cannot_override_safety_or_precision(self):
        for result in (None, self.points - [10, 0], self.points + [19, 0]):
            self.assertIsNone(self.sample(self.points, self.alt, result)[0])
        with self.assertRaisesRegex(ValueError, '多张'):
            self.sample(self.points, self.alt, ValueError('多张'))
