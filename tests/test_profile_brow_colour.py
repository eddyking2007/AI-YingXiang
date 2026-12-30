# SPDX-License-Identifier: AGPL-3.0-only
from unittest import TestCase

import cv2
import numpy as np

from studio.profile_render import _photo_eye_colour, _profile_eye_colour


class ProfileBrowColourTests(TestCase):
    def setUp(self):
        self.front = np.float32([[46, 51], [82, 51], [64, 72], [48, 92], [80, 92]])
        self.turn = np.float32([[60, 51], [72, 51], [51, 71], [61, 92], [71, 92]])
        self.crop = np.full((128, 128, 3), (136, 148, 179), np.uint8)
        self.face = self.crop.copy()
        # Nearly equal red and green inside a cold streak over an orange socket.
        self.face[31:42, 64:90] = (173, 161, 162)
        self.face[46:57, 68:94] = (116, 148, 186)

    def test_neutralises_both_directions_without_moving_edges_or_luminance(self):
        flipped = self.turn[[1, 0, 2, 4, 3]].copy()
        flipped[:, 0] = 127 - flipped[:, 0]
        for scale in (1, 4):
            with self.subTest(scale=scale):
                face = cv2.resize(self.face, (128*scale,)*2, interpolation=cv2.INTER_NEAREST)
                before = face.copy()
                out = _profile_eye_colour(face, self.crop, self.turn, 7.)
                other = _profile_eye_colour(face[:, ::-1], self.crop[:, ::-1], flipped, 7.)
                np.testing.assert_array_equal(face, before)
                self.assertLessEqual(cv2.norm(out, other[:, ::-1], cv2.NORM_INF), 1)
                gray = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
                self.assertLessEqual(cv2.norm(gray, cv2.cvtColor(face, cv2.COLOR_BGR2GRAY), cv2.NORM_INF), 1)
                y, x = 36 * scale, 74 * scale
                self.assertLessEqual(abs(int(out[y, x, 0]) - int(gray[y, x])), 4)
                np.testing.assert_array_equal(out[:25*scale], face[:25*scale])
                np.testing.assert_array_equal(out[:, :49*scale], face[:, :49*scale])

    def test_cool_reference_and_matching_live_cast_veto_correction(self):
        photo = self.crop.copy()
        photo[30:42] = (163, 153, 158)
        self.assertIsNone(_photo_eye_colour(photo, self.front))
        self.assertIs(_profile_eye_colour(self.face, self.crop, self.turn, None), self.face)
        self.assertIs(_profile_eye_colour(self.face, self.face, self.turn, 7.), self.face)
        self.assertIs(_profile_eye_colour(self.face, self.crop, self.front, 7.), self.face)
        self.face[46:57] = self.crop[46:57]
        self.assertIs(_profile_eye_colour(self.face, self.crop, self.turn, 7.), self.face)

    def test_preserves_dark_hair_clipped_light_and_saturated_colour(self):
        self.face[36, 73:76] = [(45, 48, 53), (246, 239, 245), (198, 118, 80)]
        out = _profile_eye_colour(self.face, self.crop, self.turn, 7.)
        np.testing.assert_array_equal(out[36, 73:76], self.face[36, 73:76])
        self.assertLess(int(out[37, 74, 0]), 165)

    def test_turn_back_fades_without_a_colour_step(self):
        trace = []
        for span in np.arange(12, 28, .25):
            anchors = self.turn.copy()
            anchors[0, 0] = 72 - span
            anchors[2, 0] = 72 - span / 2 - 15
            out = _profile_eye_colour(self.face, self.crop, anchors, 7.)
            trace.append(int(out[36, 74, 0]))
        self.assertGreaterEqual(trace[-1] - trace[0], 10)
        self.assertEqual(trace[-1], self.face[36, 74, 0])
        self.assertGreaterEqual(min(np.diff(trace)), 0)
        self.assertLessEqual(max(np.diff(trace)), 2)
