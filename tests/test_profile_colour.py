# SPDX-License-Identifier: AGPL-3.0-only
from unittest import TestCase

import cv2
import numpy as np

from studio.profile_render import _photo_nose, _profile_tone


class ProfileColourTests(TestCase):
    def setUp(self):
        self.anchors = np.float32([[54, 51], [66, 51], [77, 72], [56, 92], [64, 92]])
        self.crop = np.full((128, 128, 3), (136, 148, 179), np.uint8)
        self.face = self.crop.copy()
        self.face[62:80, 66:82, 2] += 20

    def test_reference_measures_relative_colour_and_rejects_unreliable_skin(self):
        front = np.float32([[46, 51], [82, 51], [64, 72], [48, 92], [80, 92]])
        self.assertEqual(_photo_nose(self.crop, front), 0)
        self.crop[68:77, 60:69, 2] += 15
        self.assertAlmostEqual(_photo_nose(self.crop, front), 15)
        self.assertIsNone(_photo_nose(self.crop, self.anchors))
        self.crop[68:77, 42:51, 2] -= 27
        self.assertIsNone(_photo_nose(self.crop, front))
        for level in (40, 243):
            self.assertIsNone(_photo_nose(np.full_like(self.crop, level), front))

    def test_excess_is_local_and_symmetric_in_both_modes(self):
        for scale in (1, 4):
            face = cv2.resize(self.face, (128 * scale,) * 2, interpolation=cv2.INTER_NEAREST)
            original = face.copy()
            out = _profile_tone(face, self.crop, self.anchors, 0.)
            np.testing.assert_array_equal(face, original)
            self.assertGreater(int(face[71*scale, 73*scale, 2]) - int(out[71*scale, 73*scale, 2]), 5)
            lum = lambda im: cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
            self.assertLessEqual(cv2.norm(lum(out), lum(face), cv2.NORM_INF), 1)
            np.testing.assert_array_equal(out[82*scale:], face[82*scale:])
            np.testing.assert_array_equal(out[:57*scale], face[:57*scale])
            mirrored = self.anchors[[1, 0, 2, 4, 3]].copy()
            mirrored[:, 0] = 127 - mirrored[:, 0]
            other = _profile_tone(cv2.flip(face, 1), cv2.flip(self.crop, 1), mirrored, 0.)
            np.testing.assert_array_equal(out, cv2.flip(other, 1))

    def test_generated_and_authentic_redness_are_distinguished(self):
        for photo in (None, 21.):
            self.assertIs(_profile_tone(self.face, self.crop, self.anchors, photo), self.face)
        self.assertIs(_profile_tone(self.face, self.face, self.anchors, 0.), self.face)
        for level in (36, 247):
            dark_or_clipped = np.full_like(self.crop, level)
            self.assertIs(_profile_tone(self.face, dark_or_clipped, self.anchors, 0.), self.face)
        for pixel in ((238, 238, 238), (12, 26, 90), (45, 81, 185), (174, 201, 255)):
            self.face[70, 73] = pixel
            out = _profile_tone(self.face, self.crop, self.anchors, 0.)
            np.testing.assert_array_equal(out[70, 73], pixel)

    def test_mouth_clearance_and_subpixel_motion(self):
        for corner in (3, 4):
            p = self.anchors.copy()
            p[corner, 1] = 85
            self.assertIs(_profile_tone(self.face, self.crop, p, 0.), self.face)
        p = self.anchors.copy()
        p[:2, 0] = (46, 82)
        self.assertIs(_profile_tone(self.face, self.crop, p, 0.), self.face)
        for index in (0, 1):
            outputs = []
            for step in (.49, .51):
                p = self.anchors.copy()
                p[2, index] += step
                outputs.append(_profile_tone(self.face, self.crop, p, 0.))
            self.assertLessEqual(cv2.norm(*outputs, cv2.NORM_INF), 1)
