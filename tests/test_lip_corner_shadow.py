"""Reject small green-black synthesis pits without brightening a real mouth."""
from unittest import TestCase
from unittest.mock import patch

import cv2
import numpy as np

from studio.profile_render import _profile_corner


class CornerShadowTests(TestCase):
    def setUp(self):
        self.anchors = np.float32([[55, 52], [66, 52], [76, 71], [55, 93], [65, 93]])
        self.photo = (.74, .88)
        self.camera = np.full((128, 128, 3), (162, 183, 209), np.uint8)
        self.camera[92:95, 58:66] = (120, 123, 165)
        self.face = np.full_like(self.camera, (145, 167, 188))
        self.face[88:92, 58:66] = (117, 120, 130)
        self.face[89:92, 58:61] = (59, 68, 60)

    def render(self, *, scale=1, mirror=False, shift=0.):
        points = self.anchors.copy()
        points[3:, 0] += shift
        frame, raw = self.face, self.camera
        if mirror:
            frame, raw = cv2.flip(frame, 1), cv2.flip(raw, 1)
            points = points[[1, 0, 2, 4, 3]]
            points[:, 0] = 127 - points[:, 0]
        frame = cv2.resize(frame, (128 * scale,) * 2, interpolation=cv2.INTER_NEAREST)
        out = _profile_corner(frame, points, self.photo, crop=raw)
        with patch("studio.profile_render._corner_notch", return_value=(0., 0.)):
            control = _profile_corner(frame, points, self.photo, crop=raw)
        return (cv2.flip(out, 1), cv2.flip(control, 1)) if mirror else (out, control)

    def test_shifted_green_pit_is_lighter_and_warmer_on_both_sides(self):
        for scale in (1, 4):
            out, control = self.render(scale=scale)
            mirror, _ = self.render(scale=scale, mirror=True)
            np.testing.assert_allclose(mirror, out, atol=1)
            y, x = 90 * scale, 59 * scale
            b, g, r = map(int, out[y, x])
            self.assertGreater(g, int(control[y, x, 1]) + 12)
            self.assertGreater(r, g)
            self.assertLess(g, 120)
            changed = cv2.absdiff(out, control)
            changed[88*scale:93*scale, 57*scale:62*scale] = 0
            self.assertFalse(changed.any())

    def test_leave_speech_makeup_and_real_crease_alone(self):
        def unchanged():
            np.testing.assert_array_equal(*self.render())
        for tone in (None, (.43, .51)):
            self.photo = tone
            unchanged()
        self.photo = (.74, .88)
        for level in (12, 230):
            self.camera[92:95, 59:62] = level
            unchanged()
        self.setUp()
        for color in ((58, 58, 58), (47, 52, 98), (8, 17, 10)):
            self.face[89:92, 58:61] = color
            unchanged()
        self.face[89:92, 54:67] = (59, 68, 60)
        unchanged()

    def test_subpixel_motion_does_not_switch_the_correction_off(self):
        patches = [self.render(shift=x)[0][88:93, 55:64] for x in np.linspace(-.7, .7, 31)]
        self.assertLessEqual(np.abs(np.diff(np.int16(patches), axis=0)).max(), 3)
