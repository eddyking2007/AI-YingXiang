# SPDX-License-Identifier: AGPL-3.0-only
"""A denser detector grid must still require independent, single-face observations."""

from unittest import TestCase
from unittest.mock import Mock, patch

import cv2
import numpy as np

from studio import swap
from studio.profile import ProfileCheck


class ExtremeRestartTests(TestCase):
    def setUp(self):
        self.frame = np.random.default_rng(88).integers(40, 200, (720, 1280, 3), dtype=np.uint8)
        self.engine = swap.SwapEngine.__new__(swap.SwapEngine)
        self.engine._profile = Mock()
        self.sample = self.engine._profile._sample_pair
        self.enterContext(patch("studio.swap.foreground", return_value=None))

    @staticmethod
    def points(eye, lip, height=88):
        return np.float32([[-eye, 0], [eye, 0], [-.34, .5],
                           [-lip, 1], [lip, 1]]) * height + np.float32([640, 300])

    def test_denser_grid_needs_a_valid_hint_and_direct_consensus(self):
        valid, hint = self.points(.07, .05), self.points(.04, .03)
        good = self.points(.12, .09)
        check = self.engine._edge_on_alignment
        self.assertIsNone(check(self.frame, hint, hint, 88, 1))
        self.sample.assert_not_called()
        self.sample.return_value = None, (good, good)
        recovered = check(self.frame, valid, hint, 88, 1)
        np.testing.assert_allclose(recovered[0], good)
        self.assertEqual([c.kwargs['midscale'] for c in self.sample.call_args_list], [True, False])
        self.assertTrue(all(c.args[2] == (88, 1) for c in self.sample.call_args_list))
        for fail in [(None, None), (None, (good, good + 8)), (None, (hint, hint))]:
            self.sample.side_effect = [fail]
            self.assertIsNone(check(self.frame, valid, hint, 88, 1))
        self.sample.side_effect = [ValueError("多张")]
        with self.assertRaisesRegex(ValueError, "多张"):
            check(self.frame, valid, hint, 88, 1)

    def test_both_hints_must_have_room_for_32_samples(self):
        check = self.engine._edge_on_alignment
        valid = self.points(.07, .05)
        hint = self.points(.04, .03, 79)
        self.assertIsNone(check(self.frame, valid, hint, 88, 1))
        self.assertIsNone(check(self.frame, self.points(.07, .05, 79), hint, 79, 1))
        self.sample.assert_not_called()

    def test_midscale_keeps_the_whole_field_and_measured_height(self):
        profile = ProfileCheck.__new__(ProfileCheck)
        profile.detector = Mock()
        profile._observe = Mock(return_value=None)
        points = self.points(.07, .05)
        with patch('studio.profile._reduce') as resize:
            resize.side_effect = lambda frame, w, h, workers: cv2.resize(frame, (w, h))
            profile._sample_pair(self.frame, points, (88, 1), None, detail=True, midscale=True)
        self.assertIs(resize.call_args.args[0], self.frame)
        self.assertEqual(resize.call_args.args[1:3], (465, 262))

    def test_off_centre_solid_lip_block_preserves_cover(self):
        good = self.points(.12, .09)
        crop, matrix = swap._align(self.frame, good, 128)
        x, y = np.rint(good[4] @ matrix[:, :2].T + matrix[:, 2]).astype(int)
        crop = self.frame[:128, :128].copy()
        crop[y - 6:y + 7, x - 6:x + 3] = 80
        self.engine._locate_live = Mock(return_value=(good, crop, matrix))
        with self.assertRaises(swap.ObscuredFace):
            self.engine._live_alignment(self.frame, view=self.frame)
