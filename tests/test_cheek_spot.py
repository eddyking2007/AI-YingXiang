# SPDX-License-Identifier: AGPL-3.0-only
"""A small joint colour and luminance fault on the camera-facing cheek."""
from unittest import TestCase

import cv2
import numpy as np

from studio.profile_render import _cheek_spot


class CheekSpotTests(TestCase):
    def setUp(self):
        self.pose = np.float32([[58, 51], [70, 52], [80, 73], [62, 92], [68, 93]])
        y, x = np.indices((128, 128))
        skin = 95 + .3*(x-45) + .5*(y-73)
        self.frame = np.stack((skin-11, skin, skin+26), -1).astype(np.uint8)
        self.rr = (x-45)**2 + (y-73)**2

    def mark(self, bgr, radius=6):
        amount = np.clip((radius+1-np.sqrt(self.rr))/2, 0, 1)
        return np.clip(self.frame + amount[..., None]*bgr, 0, 255).astype(np.uint8)

    def test_limits_to_visible_cheek_and_both_resolutions(self):
        for scale in (1, 4):
            raw = self.frame.copy()
            face = cv2.resize(self.mark((-16, -28, -17)), (128*scale,)*2)
            before = face.copy()
            result = _cheek_spot(face, raw, self.pose)
            delta = result.astype(int) - face
            b, g, r = delta[73*scale, 45*scale]
            self.assertGreater(g, 15)
            self.assertGreater(g-max(r, b), 4)
            # Bound the reconstruction error over the rim as well as
            # the centre. A bright centre alone can leave a purple ring.
            expected = cv2.resize(raw, (128*scale,)*2)
            np.testing.assert_allclose(result, expected, atol=7)
            self.assertLessEqual(delta.max(), 36)
            self.assertGreaterEqual(delta.min(), -4)
            self.assertFalse(delta[:, 60*scale:].any())
            self.assertFalse(delta[:, :23*scale].any())
            self.assertFalse(delta[:56*scale].any())
            self.assertFalse(delta[90*scale:].any())
            np.testing.assert_array_equal(raw, self.frame)
            np.testing.assert_array_equal(face, before)
            mirror = self.pose[[1, 0, 2, 4, 3]].copy()
            mirror[:, 0] = 127-mirror[:, 0]
            other = _cheek_spot(cv2.flip(face, 1), cv2.flip(raw, 1), mirror)
            np.testing.assert_allclose(cv2.flip(other, 1), result, atol=1)

    def test_leave_camera_marks_single_pixels_blush_and_shadows_alone(self):
        spot = self.mark((-16, -28, -17))
        for frame, face in ((spot, spot.copy()),
                            (self.frame, self.mark((-16, -28, -17), 1)),
                            (self.frame, self.mark((0, -10, 17))),
                            (self.frame, self.mark((-26, -26, -26))),
                            (self.frame, self.mark((-16, -28, -17), 32))):
            np.testing.assert_array_equal(_cheek_spot(face, frame, self.pose), face)

    def test_pose_fades_and_stays_off_for_frontal_or_uncertain_views(self):
        face = self.mark((-16, -28, -17))
        levels = []
        for shift in np.arange(0, 16, .125):
            pose = self.pose.copy()
            pose[2, 0] = 64 + shift
            result = _cheek_spot(face, self.frame, pose)
            levels.append(int(result[73, 45, 1]))
        self.assertGreater(levels[-1]-levels[0], 15)
        self.assertLessEqual(np.max(abs(np.diff(levels))), 2)
        for i, pos in ((1, (98, 51)), (3, (62, 57)), (0, (73, 51))):
            pose = self.pose.copy()
            pose[i] = pos
            self.assertIs(_cheek_spot(face, self.frame, pose), face)
