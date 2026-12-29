"""Regress dark wedges, moving landmarks and open-mouth shadows without user images."""
from unittest import TestCase

import cv2
import numpy as np

from studio.swap import _correct_corners


def mouth(scale=1, *, left=(49, 91), right=(79, 93), opened=False):
    # Luma near the skin, lip, seam and corner is about 106, 59, 38 and 28.
    a = np.full((128, 128, 3), (81, 99, 129), np.uint8)
    cv2.ellipse(a, (64, 92), (15, 6), 4, 0, 360, (52, 43, 91), -1)
    cv2.line(a, left, right, (32, 30, 55), 1)
    for x, y in (left, right):
        cv2.ellipse(a, (x, y), (3, 1), 0, 0, 360, (23, 22, 40), -1)
    if opened:
        cv2.rectangle(a, (54, 87), (74, 100), (14, 12, 22), -1)
        cv2.rectangle(a, (56, 87), (72, 89), (222, 228, 240), -1)
    return cv2.resize(a, (128 * scale,) * 2, interpolation=cv2.INTER_NEAREST)


class LipCornerTests(TestCase):
    def test_both_scales_lift_corners_but_preserve_skin_and_seam(self):
        for scale in (1, 4):
            with self.subTest(scale=scale):
                before = mouth(scale)
                backup = before.copy()
                result = _correct_corners(before, [(49, 91), (79, 93)])
                np.testing.assert_array_equal(before, backup)
                gray = cv2.cvtColor(result, cv2.COLOR_BGR2GRAY)
                for x, y in ((49, 91), (79, 93)):
                    b, g, r = map(int, result[y*scale, x*scale])
                    self.assertGreater(int(gray[y*scale, x*scale]), 37)
                    self.assertLess(int(gray[y*scale, x*scale]), 55)
                    self.assertGreater(r - g, 17)
                    self.assertLess(b, r)
                self.assertLess(int(gray[92*scale, 64*scale]), int(gray[89*scale, 64*scale]))
                np.testing.assert_array_equal(result[:, :40*scale], before[:, :40*scale])
                np.testing.assert_array_equal(result[:80*scale], before[:80*scale])
                np.testing.assert_array_equal(result[104*scale:], before[104*scale:])

    def test_open_cavity_and_teeth_are_not_filled_in(self):
        for scale in (1, 4):
            a = mouth(scale, opened=True)
            b = _correct_corners(a, [(49, 91), (79, 93)])
            middle = np.s_[87*scale:101*scale, 60*scale:68*scale]
            np.testing.assert_array_equal(b[middle], a[middle])
            self.assertGreater(int(b[91*scale, 49*scale, 2]), int(a[91*scale, 49*scale, 2]))

    def test_corner_positions_follow_tilt_not_a_fixed_row(self):
        corners = [(46, 86), (81, 96)]
        a = mouth(left=corners[0], right=corners[1])
        a[98, 46] = a[86, 81] = 20
        b = _correct_corners(a, corners)
        for x, y in corners:
            self.assertGreater(int(b[y, x, 2]), int(a[y, x, 2]) + 10)
        np.testing.assert_array_equal(b[[98, 86], [46, 81]], a[[98, 86], [46, 81]])

    def test_side_light_and_opening_change_smoothly(self):
        a = mouth()
        a[:, :61] //= 2
        b = _correct_corners(a, [(49, 91), (79, 93)])
        self.assertLess(int(b[91, 49, 1]), int(b[93, 79, 1]))
        moved = _correct_corners(a, [(49.2, 91.1), (78.8, 93.2)])
        self.assertLessEqual(cv2.norm(b, moved, cv2.NORM_INF), 3)

    def test_bad_geometry_and_uniform_dark_face_do_not_grow_highlights(self):
        a = mouth()
        for points in ([(60, 92), (56, 92)], [(59, 92), (66, 92)], [(52, 81), (74, 102)]):
            np.testing.assert_array_equal(_correct_corners(a, points), a)
        for value in (0, 17, 67, 194):
            blank = np.full_like(a, value)
            np.testing.assert_array_equal(_correct_corners(blank, [(49, 91), (79, 93)]), blank)
