# SPDX-License-Identifier: AGPL-3.0-only
from unittest import TestCase

import cv2
import numpy as np

from studio.profile_render import _lash_dot


class LashDotTests(TestCase):
    def setUp(self):
        # A right-facing profile. The far lash sits six pixels below the eye
        # anchor, with a flat exterior immediately to the right.
        self.points = np.float32([[52, 51], [70, 50], [77, 72], [54, 93], [68, 93]])
        self.crop = np.full((128, 128, 3), 194, np.uint8)
        self.crop[:, :73] = (139, 147, 166)
        self.dot = np.s_[56:58, 71:73]
        self.crop[self.dot] = 128
        self.face = self.crop.copy()
        self.face[self.dot] = (74, 83, 95)
        self.face[47:54, 44:60] = 50   # near eye
        self.face[42:45, 68:73] = 56   # brow
        self.face[70:72, 70:73] = 48   # nostril

    def test_lift_only_the_extra_dark_spot_at_both_sizes_and_yaws(self):
        for scale in (1, 4):
            face = cv2.resize(self.face, (128 * scale,) * 2, interpolation=cv2.INTER_NEAREST)
            before = face.copy()
            original = self.crop.copy()
            result = _lash_dot(face, self.crop, self.points)
            np.testing.assert_array_equal(face, before)
            np.testing.assert_array_equal(self.crop, original)
            self.assertEqual(result.dtype, np.uint8)
            delta = result.astype(np.int16) - face
            self.assertTrue(25 <= delta.max() <= 48)
            self.assertGreaterEqual(delta.min(), 0)
            # Preserve hue, the near eye and the entire silhouette outside the spot.
            np.testing.assert_array_equal(delta[:, :, 0], delta[:, :, 1])
            np.testing.assert_array_equal(delta[:, :, 1], delta[:, :, 2])
            y, x = np.nonzero(delta[:, :, 0])
            self.assertTrue(np.all((56 <= y // scale) & (y // scale < 58)))
            self.assertTrue(np.all((71 <= x // scale) & (x // scale < 73)))
            for threshold in (12, 18, 24, 32):
                np.testing.assert_array_equal(face < 194 - threshold, result < 194 - threshold)
            mirrored = self.points[[1, 0, 2, 4, 3]] * [-1, 1] + [127, 0]
            other = _lash_dot(cv2.flip(face, 1), cv2.flip(self.crop, 1), mirrored)
            np.testing.assert_array_equal(cv2.flip(other, 1), result)

    def test_live_pixels_never_supply_the_repair_colour(self):
        tinted = self.crop.copy()
        tinted[self.dot] = (97, 129, 169)
        result = _lash_dot(self.face, self.crop, self.points)
        np.testing.assert_array_equal(_lash_dot(self.face, tinted, self.points), result)
        for shade in (68, 84, 89):
            tinted[self.dot] = shade
            self.assertIs(_lash_dot(self.face, tinted, self.points), self.face)

    def test_skip_busy_disconnected_or_missing_exterior_on_either_side(self):
        for source in (self.crop, self.face):
            for region in (np.s_[:, 82::2], np.s_[:, 80:81], np.s_[:, 73:]):
                changed = source.copy()
                changed[region] = 93
                live = changed if source is self.crop else self.crop
                face = changed if source is self.face else self.face
                self.assertIs(_lash_dot(face, live, self.points), face)
        self.assertIs(_lash_dot(self.face, np.full_like(self.crop, 190), self.points), self.face)

    def test_leave_long_lashes_dark_lines_and_broad_shadows(self):
        for region in (np.s_[56:58, 62:73], np.s_[50:63, 71:73], np.s_[50:63, 65:73]):
            face = self.face.copy()
            face[region] = 70
            self.assertIs(_lash_dot(face, self.crop, self.points), face)

    def test_skip_frontal_extreme_or_out_of_bounds_geometry(self):
        for index, value in ((0, 40), (0, 62), (2, 62)):
            anchors = self.points.copy()
            anchors[index, 0] = value
            self.assertIs(_lash_dot(self.face, self.crop, anchors), self.face)
        for offset in ([50, 0], [0, -48], [0, 70]):
            self.assertIs(_lash_dot(self.face, self.crop, self.points + offset), self.face)
