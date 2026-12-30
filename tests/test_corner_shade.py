# SPDX-License-Identifier: AGPL-3.0-only
"""Synthetic lip creases in the generated face's aligned coordinates."""

from unittest import TestCase

import cv2
import numpy as np

from studio import expression as expr


POSE = np.float32([[46, 52], [82, 52], [64, 72], [48, 92], [80, 92]])


def scene(scale, end=80, slope=0):
    points = np.zeros((478, 2), np.float32)
    points[[61, 291, 13, 14]] = [(48, 92-slope), (80, 92+slope), (64, 92), (64, 92)]
    y, x = np.indices((128 * scale,) * 2, dtype=np.float32)
    x, y = (x + .5) / scale - .5, (y + .5) / scale - .5
    distance = abs(y - 92 - slope * (x - 64) / 16)
    skin = np.clip(135 + .5 * (x - 64) + y - 92, 0, 255).astype(np.uint8)
    face = cv2.cvtColor(skin, cv2.COLOR_GRAY2BGR)
    face[(distance <= .75) & (abs(x - 64) <= 16)] = 85
    face[(distance <= .75) & (abs(x - 64) < 9)] = 53
    mask = (distance / 3.8)**2 + ((x - end) / 4.6)**2 < 1
    return face, points, mask


def lift(face, points, pose=POSE, tone=(.8, .8), weight=1.):
    result = face.copy()
    expr._closed_ends(result, points, pose, tone, weight)
    return np.int16(result) - face


class CornerShadowTests(TestCase):
    def test_a_diffuse_wedge_tapers_off_around_the_affected_end_only(self):
        for scale in (1, 4):
            for end, slope in ((48, -2), (80, 2)):
                with self.subTest(scale=scale, end=end):
                    face, points, patch = scene(scale, end, slope)
                    face[patch] = (34, 39, 57)
                    delta = lift(face, points)
                    self.assertGreaterEqual(delta.min(), 0)
                    self.assertLessEqual(delta.max(), 18)
                    self.assertLessEqual(delta[~patch].max(), 4)
                    self.assertFalse(delta[:, :(end-7)*scale].any())
                    self.assertFalse(delta[:, (end+8)*scale:].any())
                    np.testing.assert_array_equal(delta[:, :, 0], delta[:, :, 1])
                    np.testing.assert_array_equal(delta[:, :, 1], delta[:, :, 2])
                    # The edges should fade more than the crease itself.
                    seam = delta[94 * scale + scale // 2, end * scale + scale // 2, 0]
                    self.assertGreater(seam, 0)
                    self.assertGreater(delta[patch].max(), seam)

    def test_normal_gradient_thin_dark_line_and_mild_shadow_are_preserved(self):
        for scale in (1, 4):
            face, points, patch = scene(scale)
            self.assertFalse(lift(face, points).any())
            face[patch] = 100
            self.assertFalse(lift(face, points).any())
            face, points, _ = scene(scale)
            face[92*scale:93*scale, 77*scale:84*scale] = 15
            self.assertFalse(lift(face, points).any())

    def test_no_relief_on_ambiguous_pose_open_mouth_or_dark_reference(self):
        face, points, patch = scene(4)
        face[patch] = 41
        turned = POSE.copy()
        turned[2, 0] += 7
        self.assertTrue(lift(face, points).any())
        for options in (dict(pose=turned), dict(tone=None), dict(tone=(.4, .8)), dict(weight=0.)):
            self.assertFalse(lift(face, points, **options).any())
        points[291, 1] += 7
        self.assertFalse(lift(face, points).any())

    def test_deep_shadow_can_span_both_ends_even_when_centre_is_darkest(self):
        for scale in (1, 4):
            face, points, right = scene(scale)
            left = scene(scale, 48)[2]
            face[left | right] = 56
            delta = lift(face, points)
            self.assertGreater(delta[left].mean(), 3)
            self.assertGreater(delta[right].mean(), 3)
            self.assertFalse(delta[:, 56*scale:72*scale].any())

    def test_bright_opposite_cheek_does_not_bleach_the_shaded_side(self):
        for scale in (1, 4):
            face, points, patch = scene(scale)
            face[patch] = 98
            face[91*scale:94*scale, 56*scale:72*scale] = 107
            # The opposite crease can be brighter than the shaded skin.
            face[:, :55*scale] = 208
            band = np.s_[91*scale:94*scale, 45*scale:54*scale]
            face[band] = 152
            self.assertFalse(lift(face, points).any())
            face[band] = 130
            self.assertGreater(lift(face, points)[patch].mean(), 1.)
            face[band] = 152
            face[patch] = 37
            self.assertGreater(lift(face, points)[patch].mean(), 3.)

    def test_lift_fades_continuously_as_lips_start_to_part(self):
        face, points, patch = scene(4)
        face[patch] = 45
        values = [lift(face, points, weight=v)[patch].mean() for v in np.linspace(0, 1, 21)]
        self.assertTrue((np.diff(values) >= 0).all())
        self.assertLess(np.diff(values).max(), 1.)
