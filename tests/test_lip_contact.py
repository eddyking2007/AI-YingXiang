# SPDX-License-Identifier: AGPL-3.0-only
"""The profile-to-front handoff must not invent or erase speech."""
from unittest import TestCase

import cv2
import numpy as np

from studio.expression import _CURVES
from studio.lip_contact import closed_contact


def setup(gap=.7):
    p = np.zeros((478, 2), np.float32)
    for indices, sign in zip(_CURVES[2], (-1, 1)):
        p[indices, 0] = np.arange(49, 80, 3)
        p[indices, 1] = 92 + sign * .5 * gap
    live = np.full((128, 128, 3), (91, 120, 155), np.uint8)
    live[91:94, 47:81] = (77, 85, 116)
    face = live.copy()
    face[88:97, 46:82] = (82, 99, 142)
    face[91:94, 55:74] = (155, 175, 184)
    return face, live, p


class ContactTests(TestCase):
    def test_no_stripe_at_contact_or_bleed_into_the_camera(self):
        for scale in (1, 4):
            face, live, p = setup()
            big = face.repeat(scale, 0).repeat(scale, 1)
            saved = [x.copy() for x in (big, live, p)]
            result = closed_contact(big, live, p)
            for a, b in zip((big, live, p), saved):
                np.testing.assert_array_equal(a, b)
            self.assertEqual(result.shape, big.shape)
            self.assertEqual(result.dtype, np.uint8)
            np.testing.assert_array_equal(result[:79*scale], big[:79*scale])
            np.testing.assert_array_equal(result[106*scale:], big[106*scale:])
            np.testing.assert_array_equal(result[:, :43*scale], big[:, :43*scale])
            np.testing.assert_array_equal(result[:, 85*scale:], big[:, 85*scale:])
            # Check *every* restored pixel, including the subpixel seam.
            middle = result[90*scale:95*scale, 59*scale:69*scale, 1]
            self.assertLess(middle.max(), 125)
            self.assertGreater(middle.min(), 75)
            self.assertGreater(np.ptp(middle), 3)
            warmer = live.copy()
            warmer[..., 2] += 7
            np.testing.assert_array_equal(result, closed_contact(big, warmer, p))

    def test_uniform_cheek_and_real_openings_are_not_replaced(self):
        for value in ((178, 187, 209), (12, 23, 45), (91, 120, 155), (77, 77, 77)):
            face, live, points = setup()
            live[91:94, 47:81] = value
            self.assertIs(closed_contact(face, live, points), face)
        for gap in (1.81, 2.5, 6., 10.):
            face, live, points = setup(gap)
            self.assertIs(closed_contact(face, live, points), face)

    def test_one_glint_and_separate_highlights_cannot_trigger_a_warp(self):
        face, live, p = setup()
        for columns in ([64], [52, 58, 64, 70, 76]):
            face[91:94] = (93, 102, 149)
            face[91:94, columns] = (165, 191, 208)
            self.assertIs(closed_contact(face, live, p), face)

    def test_ignore_displaced_reversed_or_malformed_curves(self):
        face, live, p = setup()
        for points in (None, p[:68], p + [0, -45], p + [33, 0], p * np.nan):
            self.assertIs(closed_contact(face, live, points), face)
        for idx in _CURVES[2]:
            q = p.copy()
            q[idx[3], 0] = 42
            self.assertIs(closed_contact(face, live, q), face)

    def test_oblique_curve_moves_with_the_current_mouth_in_both_directions(self):
        face, live, p = setup()
        for angle in (-8, 8):
            m = cv2.getRotationMatrix2D((64., 92.), angle, 1.)
            coords = p @ m[:, :2].T + m[:, 2]
            def turn(x):
                return cv2.warpAffine(x, m, (128, 128), borderMode=cv2.BORDER_REPLICATE)
            source = turn(face)
            output = closed_contact(source, turn(live), coords)
            self.assertLess(int(output[92, 64, 1]), int(source[92, 64, 1]) - 25)
            self.assertLess(np.count_nonzero(cv2.absdiff(output, source)[:, :, 1]), 700)
