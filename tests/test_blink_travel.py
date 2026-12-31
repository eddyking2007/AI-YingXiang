# SPDX-License-Identifier: AGPL-3.0-only
"""Synthetic eyelid trajectories with fixed, translated and tilted corners."""

from unittest import TestCase
from unittest.mock import patch

import cv2
import numpy as np

from studio import expression as ex
from tests.test_expression import ANCHORS, NEUTRAL, generated, mesh


class BlinkTravelTests(TestCase):
    @staticmethod
    def lids(gap, share, index=0):
        # Units are relative to the 16px corner span. Start from a
        # 0.30 opening, shift both curves without moving the corners.
        live = mesh(4.8, 4.8)
        live[ex._TOP[index], 1] += 16 * (.30 - gap) * (1 - share)
        live[ex._BOTTOM[index], 1] -= 16 * (.30 - gap) * share
        return live

    def test_lower_lid_support_moves_the_closure_up_on_both_sides(self):
        initial = mesh(4.8, 4.8)
        for i in (0, 1):
            live = self.lids(.16, .31, i)
            for angle in (-17, 0, 17):
                matrix = cv2.getRotationMatrix2D((64, 64), angle, .9)

                def transform(p):
                    return p @ matrix[:, :2].T + matrix[:, 2]

                centre = ex._blink_centre(transform(live), transform(initial), i, .16, .30, ANCHORS)
                self.assertAlmostEqual(centre, .69, places=5)

    def test_unreliable_lid_or_profile_keeps_default_trajectory(self):
        initial = mesh(4.8, 4.8)
        live = self.lids(.14, .30)
        outlier = live.copy()
        outlier[ex._BOTTOM[0, 0], 1] += 1
        profile = ANCHORS.copy()
        profile[2, 0] += 11
        for p, a, anchors in ((live, .14, profile), (outlier, .14, ANCHORS),
                              (live, .02, ANCHORS), (live, .28, ANCHORS),
                              (self.lids(.14, .02), .14, ANCHORS)):
            self.assertEqual(ex._blink_centre(p, initial, 0, a, .30, anchors), .87)

    def test_closing_and_reopening_have_no_position_step(self):
        initial = mesh(4.8, 4.8)
        seq = np.linspace(.0, .30, 301)
        path = [ex._blink_centre(self.lids(a, .35), initial, 0, a, .30, ANCHORS) for a in seq]
        self.assertLess(min(path), .7)
        self.assertEqual(max(path), .87)
        self.assertLess(abs(np.diff(path)).max(), .01)

    def test_one_eye_changes_without_warping_the_other_eye_or_mouth(self):
        initial = mesh(4.8, 4.8)
        live = self.lids(.16, .34)
        for scale in (1, 4):
            face = generated(scale)
            saved = face.copy()
            with patch.object(ex, "_blink_centre", return_value=.87):
                prior, _ = ex.retarget(face, live, initial, ANCHORS, NEUTRAL)
            result, _ = ex.retarget(face, live, initial, ANCHORS, NEUTRAL)
            np.testing.assert_array_equal(face, saved)
            np.testing.assert_array_equal(prior[70*scale:], result[70*scale:])
            np.testing.assert_array_equal(prior[:, 64*scale:], result[:, 64*scale:])
            self.assertFalse(np.array_equal(prior, result))
