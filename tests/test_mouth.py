"""Deterministic tests for the lower face. Only generated BGR patches are used."""

import unittest

import cv2
import numpy as np

from studio.swap import _balance_lower_face, _protect_mouth, _detail, _restore


class MouthTests(unittest.TestCase):
    def setUp(self):
        self.face = np.full((128, 128, 3), (132, 155, 197), np.uint8)

    def test_local_skin_shadow_correction_preserves_lip_red_and_eyes(self):
        self.face[80:90, 38:52] = [97, 107, 121]
        self.face[80:90, 75:90] = [80, 80, 169]
        self.face[91:95, 59:69] = 12
        before = self.face.copy()
        out = _balance_lower_face(self.face)
        np.testing.assert_array_equal(before, self.face)
        np.testing.assert_array_equal(before[:72], out[:72])
        np.testing.assert_array_equal(before[112:], out[112:])
        np.testing.assert_array_equal(out[85, 81], before[85, 81])
        np.testing.assert_array_equal(out[93, 64], before[93, 64])
        self.assertGreater(int(out[85, 46, 1]), int(before[85, 46, 1]) + 5)
        self.assertGreater(int(out[85, 46, 2]) - int(out[85, 46, 1]), 14)

    def test_flat_face_is_not_lightened(self):
        np.testing.assert_array_equal(_balance_lower_face(self.face), self.face)
        np.testing.assert_array_equal(_detail(self.face), self.face)

    def test_shadows_limited_at_both_scales_without_bleaching_teeth(self):
        for scale in (1, 4):
            with self.subTest(scale=scale):
                face = self.face.copy()
                face[87:98, 46:83] = 45
                face[89:92, 58:70] = 211
                enhanced = face.copy()
                enhanced[87:98, 46:83] = 12
                enhanced[89:92, 58:70] = 222
                enhanced[48:53, 41:51] = 5
                def expand(x):
                    return cv2.resize(x, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
                base, sharp = expand(face), expand(enhanced)
                result = _protect_mouth(base, sharp)
                corner = result[92 * scale, 49 * scale, 0]
                self.assertGreater(corner, 35)
                self.assertLess(corner, 65)
                self.assertEqual(result[90 * scale, 64 * scale, 0], 222)
                self.assertEqual(result[50 * scale, 45 * scale, 0], 5)
                np.testing.assert_array_equal(base, expand(face))

    def test_real_restoration_path_limits_dark_mouth_overshoot_only(self):
        class StrongShadows:
            def run(self, names, inputs):
                return [np.zeros((1, 3, 512, 512), np.float32)]
        self.face[:] = 64
        out = _restore(StrongShadows(), self.face)
        self.assertGreater(out[92 * 4, 50 * 4, 0], 50)
        self.assertLess(out[51 * 4, 50 * 4, 0], 30)


if __name__ == "__main__":
    unittest.main()
