"""Reject small green-black synthesis pits without brightening a real mouth."""
from unittest import TestCase
from unittest.mock import patch

import cv2
import numpy as np

from studio.profile_render import _corner_colour, _profile_chroma, _profile_corner, _seam_support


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

    def test_cheek_does_not_hide_green_just_inside_a_moving_corner(self):
        camera = np.full_like(self.camera, (145, 167, 191))
        face = camera.copy()
        face[87:97, 54:65] = (125, 140, 149)
        face[88:92, 56:60] = (99, 104, 98)
        face[93, 56:60] = (10, 15, 13)       # seam
        face[94, 56:60] = (185, 201, 197)    # teeth
        for scale in (1, 4):
            for mirror in (False, True):
                points = self.anchors.copy()
                raw, frame = camera, face
                if mirror:
                    raw, frame = cv2.flip(raw, 1), cv2.flip(frame, 1)
                    points = points[[1, 0, 2, 4, 3]]
                    points[:, 0] = 127 - points[:, 0]
                frame = cv2.resize(frame, (128 * scale,) * 2, interpolation=cv2.INTER_NEAREST)
                reference = _corner_colour(raw, points)
                warmth = []
                for dx in np.linspace(-.75, .75, 31):
                    pose = points.copy()
                    pose[3:, 0] += dx
                    result = _profile_chroma(frame, raw, pose, reference)
                    x = (70 if mirror else 57) * scale
                    _, green, red = map(int, result[90 * scale, x])
                    warmth.append(red - green)
                    np.testing.assert_array_equal(result[93*scale:95*scale, x],
                                                  frame[93*scale:95*scale, x])
                self.assertGreater(min(warmth), 3)
                self.assertLessEqual(max(warmth) - min(warmth), 2)

    def test_warm_lip_with_low_red_contrast_is_not_recoloured(self):
        face = np.full_like(self.camera, (125, 140, 167))
        face[87:97, 54:65] = (105, 110, 114)
        tone = _corner_colour(self.camera, self.anchors)
        self.assertIs(_profile_chroma(face, self.camera, self.anchors, tone), face)

    def test_upper_shadow_relief_respects_the_camera_and_photo(self):
        def extra(colour=(89, 92, 88), live=None, photo=self.photo, scale=1):
            camera = self.camera.copy()
            if live is not None:
                camera[87:92, 56:62] = live
            face = np.full_like(camera, (145, 167, 188))
            face[87:92, 56:62] = colour
            face = cv2.resize(face, (128 * scale,) * 2, interpolation=cv2.INTER_NEAREST)
            out = _profile_corner(face, self.anchors, photo, crop=camera)
            with patch("studio.profile_render._upper_corner_shadow", return_value=0.):
                control = _profile_corner(face, self.anchors, photo, crop=camera)
            return cv2.absdiff(out, control)

        for scale in (1, 4):
            diff = extra(scale=scale)
            self.assertGreater(diff.max(), 5)
            self.assertLessEqual(diff.max(), 12)
            diff[87*scale:92*scale, 56*scale:62*scale] = 0
            self.assertFalse(diff.any())
        for colour in ((94, 94, 94), (105, 105, 139), (126, 93, 84), (10, 15, 7), (178, 205, 201)):
            self.assertFalse(extra(colour).any())
        for live in (10, 100, 225):
            self.assertFalse(extra(live=live).any())
        self.assertFalse(extra(photo=(.34, .40)).any())

    def test_gradual_shading_across_a_closed_seam_does_not_flicker(self):
        camera = np.full_like(self.camera, 100)
        camera[92:95, 53:68] = np.arange(52, 82, 2)[:, None]
        support = []
        for dx in np.linspace(-.75, .75, 61):
            pose = self.anchors.copy()
            pose[3:, 0] += dx
            support.append(_seam_support(camera, pose))
        self.assertGreater(min(support), .1)
        self.assertLess(max(support), .4)
        self.assertLess(np.max(np.abs(np.diff(support))), .05)
