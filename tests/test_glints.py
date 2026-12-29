# SPDX-License-Identifier: AGPL-3.0-only
from unittest import TestCase

import cv2
import numpy as np

from studio.glints import remove_glints


def geometry():
    mesh = np.zeros((478, 2), np.float32)
    anchors = np.array([(46, 52), (82, 52), (64, 72), (49, 92), (79, 92)], np.float32)
    mesh[[1, 2, 0, 61, 291]] = [(64, 74), (64, 78), (64, 87), (49, 92), (79, 92)]
    return mesh, anchors


def seam(im, points):
    scale = len(im) // 128
    cv2.polylines(im, [np.int32(points) * scale], False, (166, 186, 212), max(1, scale - 1))


class GlintTests(TestCase):
    def test_narrow_hook_and_both_folds(self):
        for s in (1, 4):
            with self.subTest(scale=s):
                im = np.full((128 * s, 128 * s, 3), (67, 82, 115), np.uint8)
                seam(im, [(66, 81), (67, 84), (65, 86)])
                seam(im, [(82, 73), (84, 76), (87, 79)])
                seam(im, [(46, 73), (44, 76), (41, 79)])
                before = im.copy()
                result = remove_glints(im, *geometry())
                np.testing.assert_array_equal(before, im)
                for x, y in [(67, 84), (84, 76), (44, 76)]:
                    self.assertLess(int(result[y*s, x*s, 1]), 128)
                self.assertLess(np.count_nonzero(np.any(im != result, axis=2)), 160 * s * s)
                self.assertFalse(np.any(result > im))

    def test_eyes_nose_mouth_and_forehead_are_unchanged(self):
        for s in (1, 4):
            im = np.full((128 * s, 128 * s, 3), (89, 114, 160), np.uint8)
            for x, y in [(46, 52), (82, 52), (64, 74), (60, 92), (81, 91), (64, 29)]:
                seam(im, [(x - 1, y - 3), (x, y), (x + 1, y + 3)])
            seam(im, [(82, 73), (84, 76), (87, 79)])
            result = remove_glints(im, *geometry())
            self.assertFalse(np.array_equal(result, im))
            np.testing.assert_array_equal(result[:64*s], im[:64*s])
            np.testing.assert_array_equal(result[:, :75*s], im[:, :75*s])
            np.testing.assert_array_equal(result[88*s:], im[88*s:])

    def test_broad_face_lighting_spots_and_texture_are_preserved(self):
        rng = np.random.default_rng(13)
        for s in (1, 4):
            y, x = np.mgrid[:128*s, :128*s] / s
            cheek = np.exp(-((x - 83)**2 + (y - 76)**2) / 38)
            for base in (18, 74, 145):
                gray = base + 76 * cheek + x * 0.15 + rng.uniform(-3, 3, x.shape)
                im = cv2.cvtColor(gray.astype(np.uint8), cv2.COLOR_GRAY2BGR)
                cv2.circle(im, (45*s, 74*s), 2*s, (238, 241, 245), -1)
                cv2.circle(im, (66*s, 83*s), s, (208, 218, 222), -1)
                self.assertIs(remove_glints(im, *geometry()), im)

    def test_no_repair_when_geometry_is_uncertain(self):
        im = np.full((128, 128, 3), 53, np.uint8)
        seam(im, [(66, 81), (67, 84), (65, 86)])
        mesh, anchors = geometry()
        for points, keypoints in [(None, anchors), (mesh[:60], anchors), (mesh, None),
                                  (mesh, anchors + 11), (mesh, anchors * np.nan)]:
            self.assertIs(remove_glints(im, points, keypoints), im)
        mesh[0, 1] = 76
        self.assertIs(remove_glints(im, mesh, anchors), im)
