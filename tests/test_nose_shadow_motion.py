# SPDX-License-Identifier: AGPL-3.0-only
"""Synthetic subpixel motion of a narrow shadow below a profile nose."""
from unittest import TestCase

import cv2
import numpy as np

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


class ExteriorStreakTests(TestCase):
    """An outline defect can fall in the original background, outside the old mask."""

    def scene(self, scale, *, edge=56, shade=150, first=78, rows=7, width=1,
              background=208, pattern="", mark=False):
        p = np.float32([[61, 51], [72, 52], [52, 70], [62, 93], [72, 93]])
        crop = np.full((128, 128, 3), background, np.uint8)
        crop[:, edge:] = (156, 169, 188)
        if pattern == "vertical":
            crop[:, :edge:2] = 108
        if pattern == "horizontal":
            crop[::2, :edge] = 108
        location = np.s_[first:first + rows, 54:54 + width]
        if mark:
            crop[location] = shade
        face = crop.copy()
        face[location] = shade
        return cv2.resize(face, (128 * scale,) * 2, interpolation=cv2.INTER_NEAREST), crop, p

    def test_generated_streak_on_clear_background_both_directions(self):
        for scale in (1, 4):
            face, crop, p = self.scene(scale)
            before = face.copy()
            result = _profile_shadow(face, crop, p)
            np.testing.assert_array_equal(face, before)
            y, x = np.nonzero(np.any(result != face, axis=2))
            self.assertTrue(len(y))
            self.assertTrue(np.all(x // scale == 54))
            self.assertTrue(np.all((y // scale >= 78) & (y // scale < 85)))
            self.assertTrue(np.all(result >= face))
            self.assertLessEqual(cv2.norm(result, face, cv2.NORM_INF), 48)
            self.assertGreater(cv2.norm(result, face, cv2.NORM_INF), 24)
            mirrored = p[[1, 0, 2, 4, 3]]
            mirrored[:, 0] = 127 - mirrored[:, 0]
            other = _profile_shadow(cv2.flip(face, 1), cv2.flip(crop, 1), mirrored)
            np.testing.assert_array_equal(cv2.flip(other, 1), result)

    def test_protect_live_marks_short_runs_nostril_lip_and_background(self):
        for scale in (1, 4):
            for case in (
                dict(mark=True), dict(mark=True, shade=199), dict(rows=2),
                dict(rows=2, first=77), dict(first=71, rows=5), dict(first=89),
                dict(shade=(118, 146, 166)), dict(shade=85), dict(width=4),
                dict(edge=128), dict(edge=64), dict(background=118),
                dict(pattern="horizontal"), dict(pattern="vertical"),
            ):
                with self.subTest(scale=scale, case=case):
                    face, crop, p = self.scene(scale, **case)
                    np.testing.assert_array_equal(_profile_shadow(face, crop, p), face)

    def test_enhanced_streak_must_stay_connected_to_the_background_segment(self):
        _, crop, p = self.scene(4)
        # A sloping outline covers the top of the streak in the live view.
        crop[77:81, 54:56] = 181
        face = cv2.resize(crop, (512, 512), interpolation=cv2.INTER_NEAREST)
        face[310:345, 216:220] = 141
        connected = _profile_shadow(face, crop, p)
        self.assertGreater(int(connected[318, 217, 0]), 165)
        face[320:323, 216:220] = 185
        isolated = _profile_shadow(face, crop, p)
        self.assertLess(int(isolated[318, 217, 0]), 150)
        self.assertGreater(int(isolated[329, 217, 0]), 165)
        np.testing.assert_array_equal(isolated[:310], face[:310])

    def test_nearer_mouth_corner_and_subpixel_motion(self):
        for scale in (1, 4):
            face, crop, p = self.scene(scale)
            for x in (52.49, 52.51):
                p[2, 0] = x
                for corner in (3, 4):
                    points = p.copy()
                    points[corner, 1] = 87.01
                    np.testing.assert_array_equal(_profile_shadow(face, crop, points), face)
            for edge in (56, 62):
                face, crop, p = self.scene(scale, edge=edge)
                for axis in (0, 1):
                    a, b = p.copy(), p.copy()
                    a[2, axis] += .49
                    b[2, axis] += .51
                    self.assertLessEqual(cv2.norm(_profile_shadow(face, crop, a),
                                                  _profile_shadow(face, crop, b), cv2.NORM_INF), 1)
