# SPDX-License-Identifier: AGPL-3.0-only
"""A shifted generated hairline must not draw a second one on the forehead."""
from unittest import TestCase

import cv2
import numpy as np

from studio.swap import _forehead_mask, _match_light, _soft_alpha


class ForeheadTests(TestCase):
    def setUp(self):
        self.pose = np.float32([[61, 51], [75, 52], [49, 72], [64, 92], [74, 92]])
        self.crop = np.full((128, 128, 3), (151, 165, 190), np.uint8)
        self.crop[:10] = (65, 70, 82)
        self.face = self.crop.copy()
        self.face[10:23, 54:78] = (116, 127, 130)
        self.face[32:36, 55:78] = 50

    def test_dark_generated_fringe_fades_only_above_the_brows_on_both_sides(self):
        for mirror in (False, True):
            pose = self.pose.copy()
            face, crop = self.face.copy(), self.crop.copy()
            if mirror:
                pose = pose[[1, 0, 2, 4, 3]]
                pose[:, 0] = 127 - pose[:, 0]
                face, crop = cv2.flip(face, 1), cv2.flip(crop, 1)
            saved = face.copy(), crop.copy(), _soft_alpha().copy()
            toned, matte = _match_light(face, crop, pose)
            self.assertLess(int(matte[21, 64]), 24)
            self.assertGreater(int(matte[33, 64]), 246)
            np.testing.assert_array_equal(toned[33, 64], 50)
            for actual, expected in zip((face, crop, _soft_alpha()), saved):
                np.testing.assert_array_equal(actual, expected)

    def test_no_changes_to_real_hair_shadows_mild_mismatch_or_single_strokes(self):
        mask = _soft_alpha()
        for face, camera in ((self.face, self.face), (self.crop, self.face),
                             (self.crop - 26, self.crop), (self.crop - 12, self.crop)):
            self.assertIs(_forehead_mask(face, camera, mask, self.pose), mask)
        for area in (np.s_[21:22, 46:81], np.s_[10:22, 64:65], np.s_[30:34, 53:88]):
            face = self.crop.copy()
            face[area] = 67
            self.assertIs(_forehead_mask(face, self.crop, mask, self.pose), mask)

    def test_obstruction_front_view_and_already_transparent_edge_stay_unchanged(self):
        mask = _soft_alpha()
        for change in ([0, 0, 19], [-9, 9, 0]):
            pose = self.pose.copy()
            pose[:3, 0] += change
            self.assertIs(_forehead_mask(self.face, self.crop, mask, pose), mask)
        self.assertIs(_forehead_mask(self.face, self.crop, mask, None), mask)
        transparent = mask.copy()
        transparent[:24] = 0
        self.assertIs(_forehead_mask(self.face, self.crop, transparent, self.pose), transparent)

    def test_mask_never_expands_or_changes_brows_and_fades_as_head_turns(self):
        mask = _soft_alpha().copy()
        samples = []
        for offset in np.linspace(0, 15, 61):
            pose = self.pose.copy()
            pose[2, 0] = 68 - offset
            result = _forehead_mask(self.face, self.crop, mask, pose)
            self.assertTrue(np.all(result <= mask))
            np.testing.assert_array_equal(result[28:], mask[28:])
            np.testing.assert_array_equal(result[:, :30], mask[:, :30])
            np.testing.assert_array_equal(result[:, 99:], mask[:, 99:])
            samples.append(int(result[21, 64]))
        steps = np.diff(samples)
        self.assertLess(samples[-1], 12)
        self.assertLessEqual(steps.max(), 0)
        self.assertLess(np.max(abs(steps)), 20)
