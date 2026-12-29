"""Reproduce side-view artefacts with simple patches, without personal media."""

from unittest import TestCase
from unittest.mock import patch

import cv2
import numpy as np

from studio.profile_render import _lower_lip_light, _profile_corner, _seam_support
from studio.swap import _ARC, _profile_alpha, _soft_alpha


class ProfileContinuityTests(TestCase):
    def setUp(self):
        self.p = np.float32([[54, 51], [66, 51], [77, 72], [56, 93], [64, 93]])
        self.black = np.zeros((128, 128), np.uint8)
        self.c = np.full((128, 128, 3), (97, 103, 133), np.uint8)
        self.c[92:95, 55:67] = (58, 66, 90)
        self.base = np.full_like(self.c, (98, 104, 133))
        self.base[89:99, 53:67] = (66, 69, 87)
        self.photo = (.75, .84)

    def test_lip_relief_follows_a_raised_crease_without_painting_a_low_one(self):
        for scale in (1, 4):
            v, u = np.indices((18 * scale, 24 * scale), dtype=np.float32)
            u, v = (u + .5) / scale - 12.5, (v + .5) / scale - 9.5
            sample = (abs(v - 1) < .51) & (abs(u - 6) < 2)
            for live_y, generated_y in ((-1, -1), (1, 1), (-1, 1), (1, -1)):
                live = 130 - 30 * np.exp(-((v - live_y) / 1.3)**2)
                projected = 110 - 8 * np.exp(-((v - generated_y + .75) / 1.5)**2)
                add = _lower_lip_light(live, projected, u, v, 14, 140, 136, self.photo)
                if live_y == generated_y == -1:
                    self.assertGreater(add[sample].mean(), 7)
                else:
                    self.assertLess(add[sample].mean(), 2)

    def test_turned_mask_extends_only_the_near_cheek(self):
        front = _soft_alpha().copy()
        centered = self.p.copy()
        centered[2, 0] = 60
        for p in (None, _ARC + [8, 0], centered):
            np.testing.assert_array_equal(_profile_alpha(p, self.black), front)
        for direction in (1, -1):
            p = self.p if direction > 0 else self.p[[1, 0, 2, 4, 3]] * [-1, 1] + [127, 0]
            out = _profile_alpha(p, self.black)
            self.assertTrue((out >= front).all())
            self.assertGreater(int(out[67, 64 - 40 * direction]), int(front[67, 64 - 40 * direction]))
            fixed = np.s_[:, 64:] if direction > 0 else np.s_[:, :65]
            np.testing.assert_array_equal(out[fixed], front[fixed])
            np.testing.assert_array_equal(out[:18], front[:18])
            np.testing.assert_array_equal(out[124:], front[124:])
            np.testing.assert_array_equal(out[:, [0, 127]], front[:, [0, 127]])
        np.testing.assert_array_equal(_soft_alpha(), front)

    def test_high_residual_blocks_expansion_and_gradual_turn_does_not_snap(self):
        front = _soft_alpha()
        residual = self.black.copy()
        residual[50:80, 12:32] = 80
        out = _profile_alpha(self.p, residual)
        np.testing.assert_array_equal(out[50:80, 12:32], front[50:80, 12:32])
        levels = []
        for width in np.arange(26, 10, -.25):
            p = self.p.copy()
            p[:2, 0] = [60 - width / 2, 60 + width / 2]
            levels.append(int(_profile_alpha(p, self.black)[67, 24]))
        self.assertGreater(levels[-1] - levels[0], 50)
        self.assertTrue(np.all(np.diff(levels) >= 0))
        self.assertLess(max(np.diff(levels)), 11)

    def test_lower_lip_gets_colour_without_painting_the_line(self):
        for scale in (1, 4):
            for flip in (True, False):
                def orient(image):
                    return cv2.flip(image, 1) if flip else image

                p = self.p if not flip else self.p[[1, 0, 2, 4, 3]] * [-1, 1] + [127, 0]
                f = cv2.resize(orient(self.base), (128 * scale,) * 2, interpolation=cv2.INTER_NEAREST)
                out = orient(_profile_corner(f, p, self.photo, crop=orient(self.c)))
                # Hold the near-corner shading fixed. Only disable the lower lip contribution.
                with patch('studio.profile_render._lower_lip_light',
                           side_effect=lambda live, *args: np.zeros_like(live)):
                    control = orient(_profile_corner(f, p, self.photo, crop=orient(self.c)))
                y, x = 96 * scale, 60 * scale
                delta = out[y, x].astype(int) - control[y, x]
                self.assertGreater(delta[1], 2)
                self.assertGreater(delta[2], delta[1])
                np.testing.assert_array_equal(out[:94 * scale], control[:94 * scale])
                np.testing.assert_array_equal(out[99 * scale:], control[99 * scale:])

    def test_closed_corner_relief_does_not_collapse_at_six_and_a_half_pixels(self):
        levels = []
        for width in (7.2, 6.45, 6.6, 7.1):
            p = self.p.copy()
            p[4, 0] = p[3, 0] + width
            out = _profile_corner(self.base, p, self.photo, crop=self.c)
            levels.append(int(out[93, 56, 1]))
        self.assertLessEqual(max(levels) - min(levels), 3)
        self.assertGreater(min(levels), int(self.base[93, 56, 1]) + 4)
        p[4, 0] = p[3, 0] + 5.9
        self.assertIs(_profile_corner(self.base, p, self.photo, crop=self.c), self.base)

    def test_break_in_slanted_seam_off_the_near_patch_stops_lower_lip_change(self):
        p = self.p.copy()
        p[4] = (78, 96)
        live = self.c.copy()
        cv2.line(live, (56, 93), (78, 96), (58, 66, 90), 2)
        self.assertGreater(_seam_support(live, p), .99)
        for color in (20, 150, 224):
            opened = live.copy()
            opened[90:101, 70:76] = color
            self.assertEqual(_seam_support(opened, p), 0)
        p[:, 0] += 63
        self.assertEqual(_seam_support(np.full_like(live, 102), p), 0)

    def test_no_lift_on_dark_makeup_lit_lower_lip_or_deep_shadow(self):
        v, u = np.indices((18, 24), np.float32)
        u -= 12
        v -= 9
        live = np.where(abs(v) < 2, 75., 108.).astype('f')
        flat = np.full_like(live, 78.)
        for target, photo in ((live, self.photo), (flat, (.41, .47)), (flat * .25, self.photo)):
            lift = _lower_lip_light(live, target, u, v, 9., 106., 106., photo)
            self.assertEqual(float(lift.max()), 0)

    def test_closed_crease_trailing_onto_skin_is_relieved_only_outside_the_lip(self):
        face = self.base.copy()
        face[88:96, 48:53] = (80, 86, 115)
        for scale in (1, 4):
            for flipped in (False, True):
                def orient(im):
                    return cv2.flip(im, 1) if flipped else im

                p = self.p if not flipped else self.p[[1, 0, 2, 4, 3]] * [-1, 1] + [127, 0]
                f = cv2.resize(orient(face), (128 * scale,) * 2, interpolation=cv2.INTER_NEAREST)
                args = (f, p, self.photo)
                out = orient(_profile_corner(*args, crop=orient(self.c)))
                with patch('studio.profile_render._cheek_shadow', return_value=0.):
                    control = orient(_profile_corner(*args, crop=orient(self.c)))
                diff = out.astype(int) - control
                self.assertGreater(diff[91 * scale, 50 * scale, 1], 2)
                self.assertGreaterEqual(diff.min(), 0)
                self.assertLessEqual(diff.max(), 5)
                np.testing.assert_array_equal(diff[:, :, 0], diff[:, :, 2])
                # Exclude the actual corner, upper and lower lips, nose and distant cheek.
                diff[87 * scale:97 * scale, 47 * scale:54 * scale] = 0
                self.assertFalse(diff.any())

    def test_outer_shadow_fades_as_the_visible_lip_widens(self):
        face = self.base.copy()
        face[88:96, 48:53] = (80, 86, 115)
        levels = []
        for width in np.arange(8., 12.125, .125):
            p = self.p.copy()
            p[4, 0] = p[3, 0] + width
            image = _profile_corner(face, p, self.photo, crop=self.c)
            levels.append(int(image[91, 50, 1]))
        self.assertGreater(levels[0], levels[-1] + 2)
        self.assertEqual(levels[-1], face[91, 50, 1])
        self.assertTrue(set(np.diff(levels)) <= {-1, 0})

    def test_outer_shadow_preserves_existing_folds_hair_makeup_and_speech(self):
        face = self.base.copy()
        face[88:96, 48:53] = (80, 86, 115)

        def unchanged(generated, live, points=self.p, tone=self.photo):
            result = _profile_corner(generated, points, tone, crop=live)
            with patch('studio.profile_render._cheek_shadow', return_value=0.):
                control = _profile_corner(generated, points, tone, crop=live)
            np.testing.assert_array_equal(result, control)

        for color in ((77, 79, 85), (53, 55, 123)):
            shaded = face.copy()
            shaded[87:97, 47:54] = color
            unchanged(shaded, self.c)
        wrinkle = self.c.copy()
        wrinkle[88:96, 48:53] = (71, 77, 107)
        unchanged(face, wrinkle)
        unchanged(face, self.c, tone=(.43, .51))
        wide = self.p.copy()
        wide[4, 0] = 70
        unchanged(face, self.c, points=wide)
        for value in (15, 224):
            opened = self.c.copy()
            opened[91:96, 58:62] = value
            unchanged(face, opened)


class ProfileLipMeasurementTests(TestCase):
    def test_lip_contrast_changes_exclude_gaps_and_follow_real_changes(self):
        from tools.check_turns import lip_contrast_changes

        measured = [(10, (20., 16.)), (11, (24., 20.)), (14, (20., 30.)), (15, (20., 12.))]
        self.assertEqual(lip_contrast_changes(measured), [(11, 0.), (15, 18.)])
        self.assertEqual(lip_contrast_changes(measured[1:3]), [])

    def test_flat_output_stays_in_measurement_and_held_pose_does_not(self):
        from types import SimpleNamespace
        from tools.check_turns import profile_lip

        points = np.float32([[54, 51], [66, 51], [77, 72], [56, 93], [64, 93]])
        matrix = np.array([[.5, 0., 0.], [0., .5, 0.]])
        original = np.full((256, 256, 3), (88, 94, 122), np.uint8)
        output = original.copy()
        original[185:187, 106:135] = (54, 58, 83)
        engine = SimpleNamespace(_registration=object(),
                                 _live_alignment=lambda _: (2 * points, None, matrix))
        before, after = profile_lip(engine, original, output)
        self.assertGreater(before, 25)
        self.assertEqual(after, 0)
        self.assertIsNone(profile_lip(engine, output, original))
        points[2, 0] = 60
        self.assertIsNone(profile_lip(engine, original, output))
        points[2, 0] = 77
        engine._registration = None
        self.assertIsNone(profile_lip(engine, original, output))


class ExposureFeedbackTests(TestCase):
    def test_only_clipped_centre_and_widespread_highlights_trigger_hint(self):
        from studio.occlusion import ObscuredFace
        from studio.swap import DetectionMiss, _visibility_message

        clipped = np.full((96, 144, 3), 255, np.uint8)
        white_wall = clipped.copy()
        white_wall[15:81, 36:108] = (103, 124, 149)
        centre_only = 255 - white_wall
        centre_only[15:81, 36:108] = 255
        for error in (DetectionMiss('未找到人脸'), ObscuredFace('面部被遮挡')):
            self.assertIn('曝光', _visibility_message(error, clipped))
            for frame in (white_wall, centre_only, np.full_like(clipped, 231)):
                self.assertEqual(_visibility_message(error, frame), str(error))
        multiple = ValueError('检测到多张人脸')
        self.assertEqual(_visibility_message(multiple, clipped), str(multiple))

    def test_exposure_hint_does_not_accept_or_hold_an_obstruction(self):
        from studio.occlusion import ObscuredFace
        from studio.swap import SwapEngine

        engine = SwapEngine.__new__(SwapEngine)
        engine._latent = np.ones((1, 512), np.float32)
        frame = np.full((128, 128, 3), 255, np.uint8)
        with patch.object(engine, '_live_alignment', side_effect=ObscuredFace('遮挡')):
            self.assertIsNone(engine.process(frame))
        self.assertFalse(engine.tracking_miss)
        self.assertIsNone(engine._registration)
        self.assertIn('曝光', engine.status)
