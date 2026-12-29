# SPDX-License-Identifier: AGPL-3.0-only
"""Synthetic subpixel motion of a narrow shadow below a profile nose."""
from unittest import TestCase

import cv2

from studio.profile_render import _profile_shadow
from tests import test_profile_and_occlusion as cases


class NoseShadowMotionTests(TestCase):
    def setUp(self):
        self.scene = cases.ProfileShadowTests()
        self.scene.setUp()

    def test_rounding_the_crop_does_not_move_the_correction(self):
        for scale in (1, 4):
            for mirror in (False, True):
                face = cv2.resize(self.scene.face, (128 * scale,) * 2, interpolation=cv2.INTER_NEAREST)
                crop = self.scene.crop
                if mirror:
                    face, crop = cv2.flip(face, 1), cv2.flip(crop, 1)
                for axis in ('x', 'y', 'y_near_lip'):
                    with self.subTest(scale=scale, mirror=mirror, axis=axis):
                        results = []
                        for offset in (.49, .51):
                            p = self.scene.anchors.copy()
                            if axis == 'x':
                                # Put the streak on the horizontal falloff at full yaw.
                                p[:2, 0] += 5
                                p[2, 0] = 56 + offset
                            else:
                                p[2, 1] = 70 + offset
                                if axis == 'y_near_lip':
                                    p[3:, 1] = 90
                            if mirror:
                                p = p[[1, 0, 2, 4, 3]]
                                p[:, 0] = 127 - p[:, 0]
                            result = _profile_shadow(face, crop, p)
                            self.assertGreater(cv2.norm(result, face, cv2.NORM_INF), 5)
                            results.append(result)
                        self.assertLessEqual(cv2.norm(*results, cv2.NORM_INF), 1)

    def test_lip_clearance_fades_in_only_on_the_safe_side(self):
        face, crop = self.scene.face, self.scene.crop
        p = self.scene.anchors.copy()
        p[2, 1] = 70.5
        p[3:, 1] = 87.49
        self.assertIs(_profile_shadow(face, crop, p), face)
        gains = []
        for y in (87.51, 88, 88.5):
            p[3:, 1] = y
            result = _profile_shadow(face, crop, p)
            gains.append(cv2.norm(result, face, cv2.NORM_INF))
        self.assertLessEqual(gains[0], 1)
        self.assertLess(gains[0], gains[1])
        self.assertLess(gains[1], gains[2])
