# SPDX-License-Identifier: AGPL-3.0-only
"""Near-frontal forehead checks without weights or camera access."""

from unittest import TestCase

import numpy as np

from studio.fringe import protect
from studio.swap import _match_light, _soft_alpha
from tests.test_profile_return import pose


class FringeTests(TestCase):
    def setUp(self):
        self.pose = np.array([[45, 52], [81, 51], [67, 70], [50, 93], [76, 93]], dtype=float)
        self.camera = np.full((128, 128, 3), (130, 145, 169), np.uint8)
        self.face = self.camera.copy()
        self.face[10:24, 42:82] -= 40
        self.mask = _soft_alpha().copy()

    def run_guard(self, face, camera):
        return protect(face, camera, self.mask, self.pose)

    def test_rolls_back_only_the_upper_edge_and_reflects_with_the_face(self):
        before = self.face.copy(), self.camera.copy(), self.mask.copy()
        alpha = self.run_guard(self.face, self.camera)
        self.assertEqual(alpha.dtype, self.mask.dtype)
        self.assertTrue(np.all(alpha <= self.mask))
        self.assertLess(int(alpha[22, 64]), 12)
        np.testing.assert_array_equal(alpha[31:], self.mask[31:])
        np.testing.assert_array_equal(alpha[:, :30], self.mask[:, :30])
        mirror = self.pose[[1, 0, 2, 4, 3]]
        mirror[:, 0] = 127 - mirror[:, 0]
        other = protect(self.face[:, ::-1], self.camera[:, ::-1], self.mask[:, ::-1], mirror)
        np.testing.assert_array_equal(other[:, ::-1], alpha)
        for now, saved in zip((self.face, self.camera, self.mask), before):
            np.testing.assert_array_equal(now, saved)

    def test_real_fringe_dark_skin_and_foreground_are_not_new_hair(self):
        hair = self.camera.copy()
        hair[:25, 39:86] = (18, 24, 31)
        hand = self.camera.copy()
        hand[12:42, 43:74] = (102, 133, 174)
        for face, live in ((hair, hair), (self.camera, hair), (hand, hand),
                           (self.camera, hand), (self.camera - 100, self.camera - 92),
                           (self.camera - 45, self.camera)):
            self.assertIs(self.run_guard(face, live), self.mask)
        for area in (np.s_[20:21], np.s_[10:25, 64:65], np.s_[31:38]):
            model = self.camera.copy()
            model[area] = 0
            self.assertIs(self.run_guard(model, self.camera), self.mask)

    def test_a_raised_brow_in_either_image_ends_the_rollback(self):
        for side in (0, 1):
            for y in (24, 26, 29, 36):
                inputs = [self.face.copy(), self.camera.copy()]
                inputs[side][y:y+3, 38:56] = 54
                alpha = self.run_guard(*inputs)
                self.assertLess(int(alpha[21, 66]), 20)
                np.testing.assert_array_equal(alpha[y:, 38:56], self.mask[y:, 38:56])

    def test_one_strand_cannot_make_an_island_on_a_clear_forehead(self):
        self.face[10:26, 42:83] = self.camera[10:26, 42:83] - 50
        for x in range(61, 67):
            face = self.face.copy()
            face[23:26, x] -= 27
            alpha = self.run_guard(face, self.camera)
            self.assertLess(int(alpha[25, x]), 25)
            self.assertLess(np.ptp(alpha[25, 60:67]), 15)

    def test_profile_missing_pose_and_high_eye_position_bypass_the_guard(self):
        edge = self.pose.copy()
        edge[:2, 0] = (52, 70)
        high = self.pose.copy()
        high[0, 1] = 44
        for pose in (None, edge, high):
            self.assertIs(protect(self.face, self.camera, self.mask, pose), self.mask)

    def test_one_level_lighting_steps_do_not_switch_the_band_abruptly(self):
        darkening = []
        for change in range(10, 48):
            face = self.camera.copy()
            face[10:24, 42:82] -= change
            alpha = self.run_guard(face, self.camera)
            darkening.append(change * float(alpha[21, 64]) / 255)
        self.assertGreater(max(darkening), 8)
        self.assertLess(darkening[-1], 1)
        self.assertLess(abs(np.diff(darkening)).max(), 2)

    def test_no_gap_between_frontal_and_profile_hairline_controls(self):
        for sign in (1, -1):
            darkening = []
            for width in np.linspace(17, 34, 69):
                face, alpha = _match_light(self.face, self.camera, pose(width, sign * 12))
                drop = self.camera[22, 64].astype(float) - face[22, 64]
                darkening.append(drop.mean() * alpha[22, 64] / 255)
            self.assertLess(max(darkening), 2)
            self.assertLess(abs(np.diff(darkening)).max(), 1)
