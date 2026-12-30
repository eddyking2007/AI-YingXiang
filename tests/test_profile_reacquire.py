# SPDX-License-Identifier: AGPL-3.0-only
"""Check the sampling scale independently of the landmark agreement policy."""

from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from studio import profile


class ReacquireTests(TestCase):
    def setUp(self):
        self.check = profile.ProfileCheck.__new__(profile.ProfileCheck)
        self.check.detector = Mock()
        self.frame = np.zeros((720, 1280, 3), np.uint8)

    @staticmethod
    def landmarks(height):
        points = np.float32([[-.12, 0], [.12, 0], [-.34, .5], [-.09, 1], [.09, 1]])
        return points * height + np.float32([640, 320])

    def sample_size(self, observed, gate, *, detail=True, midscale=False):
        self.check._observe = Mock(return_value=None)
        with patch('studio.profile._reduce', wraps=profile._reduce) as resize:
            outcome = self.check._sample_pair(
                self.frame, self.landmarks(observed), (gate, 1), None,
                detail=detail, midscale=midscale)
        self.assertEqual(outcome, (None, None))
        self.check._observe.assert_called_once()
        self.assertIs(resize.call_args.args[0], self.frame)
        return resize.call_args.args[1:3]

    def test_detail_caps_both_measured_heights_without_cropping(self):
        self.assertEqual(self.sample_size(110, 105), (419, 236))
        self.assertEqual(self.sample_size(105, 110), (419, 236))
        self.assertEqual(self.sample_size(104, 104), (443, 249))
        self.assertEqual(self.sample_size(98, 100), (448, 252))

    def test_coarse_and_intermediate_sampling_are_unchanged(self):
        self.assertEqual(self.sample_size(110, 105, detail=False), (341, 192))
        self.assertEqual(self.sample_size(110, 105, midscale=True), (390, 219))

    def test_resizing_never_widens_the_stability_tolerance(self):
        points = self.landmarks(110)
        # 6.4 px would pass if the taller measurement changed the original gate.
        self.check._observe = Mock(side_effect=[points, points + [6.4, 0]])
        result, pair = self.check._sample_pair(self.frame, points, (105, 1), None, detail=True)
        self.assertIsNotNone(pair)
        self.assertIsNone(result)
        self.check._observe = Mock(side_effect=[points, ValueError("多张")])
        with self.assertRaisesRegex(ValueError, '多张'):
            self.check._sample_pair(self.frame, points, (105, 1), None, detail=True)
