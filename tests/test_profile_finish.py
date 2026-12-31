# SPDX-License-Identifier: AGPL-3.0-only
"""Colour and brightness limits on the final profile, after mouth placement."""

from unittest import TestCase

import cv2
import numpy as np

from studio.profile_render import _finish_corner, _photo_socket, _under_eye


def light(image):
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(int)


def flipped(points):
    mirrored = points[[1, 0, 2, 4, 3]].copy()
    mirrored[:, 0] = 127 - mirrored[:, 0]
    return mirrored


class FinishTests(TestCase):
    def setUp(self):
        self.p = np.array([[52, 51], [69, 51], [79, 71], [55, 92], [68, 92]], dtype='d')
        self.live = np.full((128, 128, 3), (94, 100, 130), np.uint8)
        self.reference = (.5, .5)

    def test_corner_and_socket_follow_the_near_side_at_both_resolutions(self):
        for fn, y, x, channel, value, reference in (
                (_finish_corner, 91, 55, 2, 108, self.reference),
                (_under_eye, 58, 46, 0, 72, .10)):
            for scale in (1, 4):
                with self.subTest(fn=fn.__name__, scale=scale):
                    patch = self.live.copy()
                    patch[y-4:y+5, x-5:x+6, channel] = value
                    face = cv2.resize(patch, (128*scale,)*2, interpolation=cv2.INTER_NEAREST)
                    original = face.copy()
                    result = fn(face, self.live, self.p, reference)
                    self.assertGreater(result[y*scale, x*scale, channel], value + 5)
                    np.testing.assert_array_equal(face, original)
                    np.testing.assert_array_equal(result[:54*scale], face[:54*scale])
                    np.testing.assert_array_equal(result[:, 67*scale:], face[:, 67*scale:])
                    self.assertLessEqual(abs(light(face) - light(result)).max(), 1)
                    other = fn(face[:, ::-1], self.live[:, ::-1], flipped(self.p), reference)
                    np.testing.assert_allclose(other[:, ::-1], result, atol=1)

    def test_real_eye_colour_or_missing_evidence_preserves_the_skin(self):
        face = self.live.copy()
        face[54:63, 41:52, 0] = 72
        for frame, ref in ((face, .1), (self.live, None), (self.live, 2.)):
            np.testing.assert_array_equal(_under_eye(face, frame, self.p, ref), face)
        self.assertIsNone(_photo_socket(self.live, self.p))
        front = self.p.copy()
        front[:3, 0] = (46, 82, 64)
        self.assertAlmostEqual(_photo_socket(self.live, front), 0)
        self.assertGreater(_photo_socket(face, front), 0)
        self.assertIsNone(_photo_socket(self.live * 0, front))

    def test_lift_only_an_added_pit_and_keep_a_continuous_crease(self):
        face = self.live.copy()
        face[88:93, 56:61] = (79, 81, 88)
        for live, limit in ((self.live, True), (face, False)):
            fixed = _finish_corner(face, live, self.p, self.reference)
            lift = (light(fixed) - light(face))[90, 58]
            if limit:
                self.assertGreater(lift, 6)
                self.assertLessEqual(lift, 31)
            else:
                self.assertLessEqual(abs(lift), 1)
        face[88:93] = (79, 81, 88)
        fixed = _finish_corner(face, self.live, self.p, self.reference)
        self.assertLessEqual(abs(light(fixed) - light(face)).max(), 1)

    def test_do_not_repaint_beard_lip_colour_teeth_or_unlit_corners(self):
        for color in ((66, 66, 66), (235, 240, 242), (57, 65, 151), (14, 15, 21)):
            face = self.live.copy()
            face[80:103, 48:70] = color
            fixed = _finish_corner(face, self.live, self.p, self.reference)
            np.testing.assert_array_equal(fixed[91, 55], face[91, 55])
        face = self.live.copy()
        face[85:97, 52:60, 2] = 108
        for frame, ref in ((self.live, None), (self.live, (.05, .6)),
                           (self.live[..., ::-1], self.reference)):
            np.testing.assert_array_equal(_finish_corner(face, frame, self.p, ref), face)

    def test_wide_shadow_lifts_on_the_cheek_side_only(self):
        face = self.live.copy()
        face[87:95, 51:67] = (73, 87, 96)
        face[91, 56:65] = (24, 25, 35)
        for scale in (1, 4):
            src = cv2.resize(face, (128*scale,)*2, interpolation=cv2.INTER_NEAREST)
            result = _finish_corner(src, self.live, self.p, self.reference)
            change = light(result) - light(src)
            self.assertGreater(change[90*scale, 53*scale], 2)
            self.assertLessEqual(abs(change[90*scale, 61*scale]), 1)
            np.testing.assert_array_equal(result[91*scale, 56*scale:65*scale],
                                          src[91*scale, 56*scale:65*scale])
