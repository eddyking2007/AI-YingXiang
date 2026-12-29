"""Deterministic tests for the lower face. Only generated BGR patches are used."""

import unittest

import cv2
import numpy as np

from studio.swap import _balance_lower_face, _protect_mouth, _detail, _restore


class ChinLightTests(unittest.TestCase):
    def setUp(self):
        self.anchors = np.float32([[47, 52], [79, 52], [73, 69], [50, 93], [76, 93]])
        self.live = np.zeros((478, 2), np.float32)
        self.live[[13, 14, 17]] = [[69, 92], [69, 93], [69, 98]]
        self.live[[91, 321]] = [[54, 96], [75, 96]]

    def scene(self, edge=86):
        face = np.full((128, 128, 3), (105, 132, 164), np.uint8)
        face[:, edge:] = (171, 171, 177)
        face[99:105, 62:76] = (75, 87, 113)
        return face

    def jaw_scene(self, shade=(106, 114, 128)):
        # A bright neutral background enters the far cheek sample, while
        # the jaw is still fully inside the face. No central dark band.
        face = np.full((128, 128, 3), (110, 126, 154), np.uint8)
        face[:, 85:] = (162, 171, 177)
        face[91:97, 64:77] = (75, 77, 165)
        face[97:107, 71:81] = shade
        return face

    def test_far_jaw_loses_grey_cast_without_new_light_or_lip_colour(self):
        for mirror in (False, True):
            face = self.jaw_scene()
            anchors, live = self.anchors.copy(), self.live.copy()
            if mirror:
                face = cv2.flip(face, 1)
                anchors = anchors[[1, 0, 2, 4, 3]]
                anchors[:, 0] = 127 - anchors[:, 0]
                live[:, 0] = 127 - live[:, 0]
                live[[91, 321]] = live[[321, 91]]
            old = _balance_lower_face(face)
            actual = _balance_lower_face(face, anchors, live)
            rendered, geometry = _balance_lower_face(face, anchors, live, split=True)
            np.testing.assert_array_equal(rendered, actual)
            np.testing.assert_array_equal(geometry, old)
            x = 52 if mirror else 75
            # Reduce excessive cool lift, preserving the red channel.
            self.assertLessEqual(int(actual[100, x, 1]), int(old[100, x, 1]) - 4)
            self.assertGreaterEqual(actual[100, x, 1], face[100, x, 1])
            self.assertTrue(np.all(actual <= old))
            np.testing.assert_array_equal(actual[:, :, 2], old[:, :, 2])
            np.testing.assert_array_equal(actual[:98], old[:98])
            np.testing.assert_array_equal(actual[105:], old[105:])
            np.testing.assert_array_equal(actual[:, 56:72], old[:, 56:72])

    def test_jaw_skips_side_light_stubble_and_red_lips(self):
        face = self.jaw_scene()
        face[:, 95:] = (65, 76, 93)
        np.testing.assert_array_equal(_balance_lower_face(face, self.anchors, self.live),
                                      _balance_lower_face(face))
        for shade in [(48, 60, 79), (82, 90, 93), (86, 103, 125), (103, 105, 177)]:
            with self.subTest(shade=shade):
                face = self.jaw_scene(shade)
                np.testing.assert_array_equal(_balance_lower_face(face, self.anchors, self.live),
                                              _balance_lower_face(face))

    def test_jaw_requires_reliable_far_lip_landmarks(self):
        face = self.jaw_scene()
        expected = _balance_lower_face(face)
        for missing in (None, self.live[:321]):
            np.testing.assert_array_equal(_balance_lower_face(face, self.anchors, missing), expected)
        for point in [(np.nan, 96), (75, np.nan), (69, 96), (91, 96), (75, 99)]:
            live = self.live.copy()
            live[321] = point
            np.testing.assert_array_equal(_balance_lower_face(face, self.anchors, live), expected)

    def test_geometry_reuses_rendering_when_no_jaw_correction_is_needed(self):
        face = self.scene()
        rendered, geometry = _balance_lower_face(face, split=True)
        self.assertIs(geometry, rendered)
        np.testing.assert_array_equal(rendered, _balance_lower_face(face))

    def test_background_crossing_far_cheek_does_not_switch_off_shadow_relief(self):
        for mirror in (False, True):
            anchors, live = self.anchors.copy(), self.live.copy()
            if mirror:
                anchors = anchors[[1, 0, 2, 4, 3]]
                anchors[:, 0] = 127 - anchors[:, 0]
                live[:, 0] = 127 - live[:, 0]
                live[[91, 321]] = live[[321, 91]]
            levels = []
            for edge in range(82, 92):
                face = self.scene(edge)
                if mirror:
                    face = cv2.flip(face, 1)
                before = face.copy()
                actual = _balance_lower_face(face, anchors, live)
                old = _balance_lower_face(face)
                np.testing.assert_array_equal(face, before)
                # The first two pixels below the lip can turn into a
                # bright contour after enhancement. Never lift them.
                np.testing.assert_array_equal(actual[:101], old[:101])
                np.testing.assert_array_equal(actual[109:], old[109:])
                x = 58 if mirror else 69
                self.assertGreater(int(actual[101, x, 1]), 97)
                levels.append(int(actual[101, x, 1]))
            self.assertLessEqual(max(levels) - min(levels), 1)

    def test_no_new_edge_when_chin_has_no_dark_band(self):
        for slope in (-3, 0, 3):
            face = self.scene()
            for offset in range(10):
                face[98 + offset, 50:80] = np.array([86, 103, 125]) + slope * offset
            np.testing.assert_array_equal(_balance_lower_face(face, self.anchors, self.live),
                                          _balance_lower_face(face))

    def test_skip_open_mouth_unreliable_landmarks_and_frontal_view(self):
        face = self.scene()
        expected = _balance_lower_face(face)
        for x, gap, low in [(63, 1, 98), (73, 6, 103), (73, 1, 91), (73, 1, np.nan)]:
            anchors, live = self.anchors.copy(), self.live.copy()
            anchors[2, 0] = x
            live[14, 1], live[17, 1] = 92 + gap, low
            np.testing.assert_array_equal(_balance_lower_face(face, anchors, live), expected)
        for missing in (None, self.live[:16]):
            np.testing.assert_array_equal(_balance_lower_face(face, self.anchors, missing), expected)

    def test_side_light_alone_and_coloured_lip_are_preserved(self):
        face = self.scene()
        # A cool cheek is still a cheek when the exterior is different.
        face[:, 95:] = (60, 71, 95)
        np.testing.assert_array_equal(_balance_lower_face(face, self.anchors, self.live),
                                      _balance_lower_face(face))
        for shade in [(70, 80, 169), (14, 14, 14)]:
            face = self.scene()
            face[98:107, 61:77] = shade
            np.testing.assert_array_equal(_balance_lower_face(face, self.anchors, self.live)[101, 69], shade)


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
