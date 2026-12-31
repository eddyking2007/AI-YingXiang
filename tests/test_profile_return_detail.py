# SPDX-License-Identifier: AGPL-3.0-only
"""Check the independent dense sampling phase on a returning profile."""

from unittest import TestCase
from unittest.mock import Mock

import numpy as np

from studio import profile


class ReturnDetailTests(TestCase):
    def setUp(self):
        self.frame = np.zeros((720, 1280, 3), np.uint8)
        self.points = np.float32([[157, 235], [177, 235], [137, 280], [159, 335], [175, 335]])
        self.edge = self.points.copy()
        self.edge[1, 0] += 12.3
        self.good = self.points.copy()
        self.good[1, 0] += 11.5
        self.check = profile.ProfileCheck.__new__(profile.ProfileCheck)
        self.check.detector = Mock()
        self.check.reject_multiple = Mock()

    def attempt(self, offset, dense, mirror=False):
        def orient(points):
            if not mirror or not isinstance(points, np.ndarray):
                return points
            other = points[[1, 0, 2, 4, 3]]
            other[:, 0] = 1279 - other[:, 0]
            return other

        p = orient(self.points)
        anchor = orient(self.points + np.float32([offset, 0]))
        samples = [orient(arr) for arr in (self.edge, self.good, *dense)]
        self.check._observe = Mock(side_effect=samples)
        return self.check.refine_return(self.frame, p, p, anchor, anchor, both_insets=True)

    def test_dense_check_changes_phase_but_preserves_the_entire_field(self):
        for mirror in (False, True):
            for offset, phase in ((0, [16, 15.5]), (2, [16, 16])):
                with self.subTest(mirror=mirror, offset=offset):
                    self.check.reject_multiple.reset_mock()
                    result = self.attempt(offset, (self.good, self.good), mirror)
                    self.assertIsNotNone(result)
                    self.assertEqual(self.check.reject_multiple.call_count, 2)
                    calls = self.check._observe.call_args_list
                    self.assertEqual(len(calls), 4)
                    for i, call in enumerate(calls):
                        image, origin, basis, anchor, (w, h), *_ = call.args
                        np.testing.assert_array_equal(origin % 32, phase if i >= 2 else [15.5, 15.5])
                        corners = np.float32([[0, 0], [0, h-1], [w-1, 0], [w-1, h-1]])
                        placed = (corners - anchor) @ basis.T + origin
                        self.assertTrue((placed >= 0).all())
                        self.assertTrue((placed < image.shape[1::-1]).all())

    def test_dense_check_never_retries_missing_disputed_or_multiple_faces(self):
        for offset in (0, 2):
            for invalid in (None, self.edge, self.points):
                self.assertIsNone(self.attempt(offset, (self.good, invalid)))
            with self.assertRaisesRegex(ValueError, "多人"):
                self.attempt(offset, (self.good, ValueError("多人")))
        self.check.reject_multiple.assert_not_called()
