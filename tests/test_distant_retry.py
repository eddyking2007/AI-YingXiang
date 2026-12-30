# SPDX-License-Identifier: AGPL-3.0-only
"""One disjoint retry for a missed distant face. No use as a primary."""

from unittest import TestCase
from unittest.mock import Mock

import numpy as np

from studio import swap
from studio.profile import ProfileCheck
from tests.test_distant_guard import detections, response


class DistantRetryTests(TestCase):
    def setUp(self):
        self.check = ProfileCheck.__new__(ProfileCheck)
        self.detector = self.check.detector = Mock()
        self.frame = np.zeros((720, 1280, 3), np.uint8)
        self.outputs = detections()
        self.hint(10, 13)

    def hint(self, x, y, *, sibling=0, width=1., score=.05):
        i = 2 * (y * 52 + x) + sibling
        self.outputs[0][i, 0] = score
        self.outputs[3][i] = (width, 1.5, width, 1.5)

    def run_check(self):
        points = swap._landmarks(self.outputs, 416)
        self.check.reject_distant(
            self.frame, self.outputs, 416, points, 416 / 1280, np.zeros(2, np.float32))

    def test_second_window_requires_independent_confirmation(self):
        self.frame[280:360:2, 218:274] = 240
        self.detector.detect.side_effect = [(None, None), response()]
        with self.assertRaisesRegex(ValueError, "多张"):
            self.run_check()
        first, second = self.detector.detect.call_args_list
        self.assertEqual(first.args[0].max(), 0)
        self.assertGreater(second.args[0].max(), 0)
        self.assertEqual(second.args[0].shape, (128, 128, 3))

    def test_flat_or_overlapping_candidates_do_not_trigger_a_retry(self):
        self.detector.detect.return_value = None, None
        self.hint(42, 13)
        self.frame[280:360:2, 1008:1025] = 240
        self.run_check()
        self.detector.detect.assert_called_once()

    def test_only_one_extra_window_even_when_many_have_detail(self):
        self.detector.detect.return_value = None, None
        self.frame[::2, :420] = 190
        for y in (6, 11, 16, 21):
            self.hint(6, y)
        self.run_check()
        self.assertEqual(self.detector.detect.call_count, 2)

    def test_same_center_needs_a_whole_matching_box_and_strong_detection(self):
        _, rows = response()
        rows[0, 8] = 90  # Outside the narrow box but inside the wider sibling.
        self.detector.detect.return_value = None, rows
        self.run_check()
        self.hint(43, 13, sibling=1, width=1.4)
        rows[0, 14] = .75
        self.run_check()
        rows[0, 14] = .86
        with self.assertRaisesRegex(ValueError, "多张"):
            self.run_check()
        self.assertEqual(self.detector.detect.call_count, 3)

    def test_nearby_person_spilling_into_crop_does_not_count_twice(self):
        # Regression for a large turn: a nearby face partially overlaps
        # the window and its nose and mouth are outside the proposal.
        self.hint(43, 13, sibling=1, width=1.3)
        self.frame[280:360:2, 218:274] = 240
        _, rows = response((40, 6, 90, 120))
        rows[0, 4:14] = (89, 39, 118, 35, 113, 60, 96, 81, 123, 77)
        self.detector.detect.return_value = None, rows
        self.run_check()
        self.detector.detect.assert_called_once()
