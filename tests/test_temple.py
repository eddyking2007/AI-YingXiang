# SPDX-License-Identifier: AGPL-3.0-only
"""Upper blend limits in aligned coordinates, no model required."""
from unittest import TestCase

import cv2
import numpy as np

from studio.swap import _forehead_mask, _match_light, _profile_alpha, _soft_alpha, _temple_mask


class TempleTests(TestCase):
    def setUp(self):
        self.pose = np.float32([[54, 52], [66, 51], [76, 73], [56, 92], [67, 92]])
        self.skin = np.full((128, 128, 3), (104, 128, 156), np.uint8)
        self.alpha = _soft_alpha().copy()
        self.residual = np.zeros_like(self.alpha)

    def test_follows_only_the_near_temple_on_both_sides(self):
        for side in (1, -1):
            pose = self.pose.copy()
            pose[2, 0] = 60 + 16*side
            _, out = _match_light(self.skin, self.skin, pose)
            self.assertGreater(int(out[29, 64-34*side]), int(self.alpha[29, 64-34*side])+80)
            protected = np.s_[:, 64:] if side > 0 else np.s_[:, :64]
            np.testing.assert_array_equal(out[protected], self.alpha[protected])
            np.testing.assert_array_equal(out[:7], self.alpha[:7])
            np.testing.assert_array_equal(out[50:], _profile_alpha(pose, self.residual)[50:])
            np.testing.assert_array_equal(out[:, [0, 127]], self.alpha[:, [0, 127]])
            np.testing.assert_array_equal(_soft_alpha(), self.alpha)

    def test_taper_keeps_frontal_uncertain_and_occluded_poses_exact(self):
        for pose in (None, self.pose + [[-10, 0], [10, 0], [0, 0], [0, 0], [0, 0]],
                     self.pose - [0, 12]):
            _, out = _match_light(self.skin, self.skin, pose)
            np.testing.assert_array_equal(out, _profile_alpha(pose, self.residual))
            np.testing.assert_array_equal(
                _temple_mask(self.skin, self.skin, self.alpha, self.residual, pose), self.alpha)
        steps = []
        for shift in np.arange(-2, 18, .1):
            pose = self.pose.copy()
            pose[2, 0] = 60 + shift
            mask = _temple_mask(self.skin, self.skin, self.alpha, self.residual, pose)
            steps.append(int(mask[30, 30]))
        self.assertGreater(steps[-1]-steps[0], 90)
        self.assertGreaterEqual(np.diff(steps).min(), 0)
        self.assertLessEqual(np.diff(steps).max(), 7)

    def test_contrast_edge_and_live_hair_do_not_get_overpainted(self):
        mismatch = self.residual + 60
        np.testing.assert_array_equal(
            _temple_mask(self.skin, self.skin, self.alpha, mismatch, self.pose), self.alpha)
        hair = self.skin.copy()
        cv2.line(hair, (32, 36), (48, 20), (28, 36, 47), 3)
        plain = _temple_mask(self.skin, self.skin, self.alpha, self.residual, self.pose)
        same = _temple_mask(hair, hair, self.alpha, self.residual, self.pose)
        np.testing.assert_array_equal(same, plain)
        live = _temple_mask(self.skin, hair, self.alpha, mismatch, self.pose)
        np.testing.assert_array_equal(live, self.alpha)
        extra = _temple_mask(hair, self.skin, self.alpha, mismatch, self.pose)
        self.assertLess(int(extra[28, 40]), int(self.alpha[28, 40])//2)
        np.testing.assert_array_equal(extra[50:], self.alpha[50:])

    def test_hairline_response_does_not_flicker_as_the_blend_changes(self):
        model = self.skin.copy()
        model[10:23, 43:78] -= 41
        levels = []
        for level in range(40, 221):
            mask = self.alpha.copy()
            mask[10:23, 43:78] = level
            out = _forehead_mask(model, self.skin, mask, self.pose)
            levels.append(int(out[21, 51]))
        self.assertLess(levels[-1], 22)
        self.assertTrue(np.all((np.diff(levels) >= 0) & (np.diff(levels) <= 1)))
