# SPDX-License-Identifier: AGPL-3.0-only
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock

import cv2
import numpy as np

from studio.expression import photo_lip_colour, profile_close
from studio.motion import ProfileSeam
from studio.profile_render import _photo_eye_colour, _photo_nose, _profile_eye_colour, _profile_tone
from studio.swap import SwapEngine
from tests import test_expression as frontal
from tests.test_profile_close import mesh, scene


class EyeColourTests(TestCase):
    def setUp(self):
        self.front = np.float32([[46, 51], [82, 51], [64, 72], [48, 92], [80, 92]])
        self.left = np.float32([[60, 51], [72, 51], [51, 71], [61, 92], [71, 92]])
        self.crop = np.full((128, 128, 3), (136, 148, 179), np.uint8)
        self.face = self.crop.copy()
        self.face[30:41, 64:90] = (159, 148, 167)
        self.face[46:57, 68:94] = (116, 148, 186)

    def test_reference_rejects_asymmetric_makeup_exposure_and_side_view(self):
        self.assertAlmostEqual(_photo_eye_colour(self.crop, self.front), 0.)
        self.assertIsNone(_photo_eye_colour(self.crop, self.left))
        for level in (35, 247):
            self.assertIsNone(_photo_eye_colour(np.full_like(self.crop, level), self.front))
        self.crop[44:58, 30:49, 0] -= 31
        self.assertIsNone(_photo_eye_colour(self.crop, self.front))

    def test_only_correct_unexplained_colour_not_light_or_geometry(self):
        m = self.left[[1, 0, 2, 4, 3]].copy()
        m[:, 0] = 127 - m[:, 0]
        for scale in (1, 4):
            face = cv2.resize(self.face, (128*scale,)*2, interpolation=cv2.INTER_NEAREST)
            before = face.copy()
            out = _profile_eye_colour(face, self.crop, self.left, 6.)
            flipped = _profile_eye_colour(face[:, ::-1], self.crop[:, ::-1], m, 6.)
            np.testing.assert_array_equal(before, face)
            np.testing.assert_array_equal(out[67*scale:], face[67*scale:])
            np.testing.assert_array_equal(out[:, :55*scale], face[:, :55*scale])
            self.assertGreater(int(out[51*scale, 80*scale, 0]), 123)
            self.assertLessEqual(cv2.norm(flipped[:, ::-1], out, cv2.NORM_INF), 1)
            gray = lambda im: cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
            self.assertLessEqual(cv2.norm(gray(out), gray(face), cv2.NORM_INF), 1)

    def test_photo_live_light_and_eyes_can_veto_correction(self):
        for photo in (None, 52.):
            self.assertIs(_profile_eye_colour(self.face, self.crop, self.left, photo), self.face)
        self.assertIs(_profile_eye_colour(self.face, self.face, self.left, 0.), self.face)
        self.assertIs(_profile_eye_colour(self.face, self.crop, self.front, 0.), self.face)
        for value in ((15, 20, 35), (245, 246, 249), (150, 150, 150), (35, 170, 225)):
            self.face[51, 79] = value
            out = _profile_eye_colour(self.face, self.crop, self.left, 0.)
            np.testing.assert_array_equal(out[51, 79], value)


class ProfileColourTests(TestCase):
    def setUp(self):
        self.anchors = np.float32([[54, 51], [66, 51], [77, 72], [56, 92], [64, 92]])
        self.crop = np.full((128, 128, 3), (136, 148, 179), np.uint8)
        self.face = self.crop.copy()
        self.face[62:80, 66:82, 2] += 20

    def test_reference_measures_relative_colour_and_rejects_unreliable_skin(self):
        front = np.float32([[46, 51], [82, 51], [64, 72], [48, 92], [80, 92]])
        self.assertEqual(_photo_nose(self.crop, front), 0)
        self.crop[68:77, 60:69, 2] += 15
        self.assertAlmostEqual(_photo_nose(self.crop, front), 15)
        self.assertIsNone(_photo_nose(self.crop, self.anchors))
        self.crop[68:77, 42:51, 2] -= 27
        self.assertIsNone(_photo_nose(self.crop, front))
        for level in (40, 243):
            self.assertIsNone(_photo_nose(np.full_like(self.crop, level), front))

    def test_excess_is_local_and_symmetric_in_both_modes(self):
        for scale in (1, 4):
            face = cv2.resize(self.face, (128 * scale,) * 2, interpolation=cv2.INTER_NEAREST)
            original = face.copy()
            out = _profile_tone(face, self.crop, self.anchors, 0.)
            np.testing.assert_array_equal(face, original)
            self.assertGreater(int(face[71*scale, 73*scale, 2]) - int(out[71*scale, 73*scale, 2]), 5)
            lum = lambda im: cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
            self.assertLessEqual(cv2.norm(lum(out), lum(face), cv2.NORM_INF), 1)
            np.testing.assert_array_equal(out[82*scale:], face[82*scale:])
            np.testing.assert_array_equal(out[:57*scale], face[:57*scale])
            mirrored = self.anchors[[1, 0, 2, 4, 3]].copy()
            mirrored[:, 0] = 127 - mirrored[:, 0]
            other = _profile_tone(cv2.flip(face, 1), cv2.flip(self.crop, 1), mirrored, 0.)
            np.testing.assert_array_equal(out, cv2.flip(other, 1))

    def test_generated_and_authentic_redness_are_distinguished(self):
        for photo in (None, 21.):
            self.assertIs(_profile_tone(self.face, self.crop, self.anchors, photo), self.face)
        self.assertIs(_profile_tone(self.face, self.face, self.anchors, 0.), self.face)
        for level in (36, 247):
            dark_or_clipped = np.full_like(self.crop, level)
            self.assertIs(_profile_tone(self.face, dark_or_clipped, self.anchors, 0.), self.face)
        for pixel in ((238, 238, 238), (12, 26, 90), (45, 81, 185), (174, 201, 255)):
            self.face[70, 73] = pixel
            out = _profile_tone(self.face, self.crop, self.anchors, 0.)
            np.testing.assert_array_equal(out[70, 73], pixel)

    def test_mouth_clearance_and_subpixel_motion(self):
        for corner in (3, 4):
            p = self.anchors.copy()
            p[corner, 1] = 85
            self.assertIs(_profile_tone(self.face, self.crop, p, 0.), self.face)
        p = self.anchors.copy()
        p[:2, 0] = (46, 82)
        self.assertIs(_profile_tone(self.face, self.crop, p, 0.), self.face)
        for index in (0, 1):
            outputs = []
            for step in (.49, .51):
                p = self.anchors.copy()
                p[2, index] += step
                outputs.append(_profile_tone(self.face, self.crop, p, 0.))
            self.assertLessEqual(cv2.norm(*outputs, cv2.NORM_INF), 1)


class LipColourTests(TestCase):
    """Compare the same closed-mouth warp with and without photo colour."""

    def setUp(self):
        self.points = frontal.LipLightTests.lips()
        self.anchors = frontal.ANCHORS.copy()

    @staticmethod
    def photo(upper=(64, 80, 128), lower=(82, 96, 152)):
        image = np.full((128, 128, 3), 180, np.uint8)
        image[84:89, 52:77] = upper
        image[95:101, 52:77] = lower
        return image

    @staticmethod
    def render(anchors, live, face, colour, gap=.6, history=None):
        net = Mock()
        net.run.side_effect = mesh(gap), mesh(6.)
        return profile_close(net, live, face, anchors, colour=colour, history=history)

    @staticmethod
    def purple(scale=1, mirror=False):
        anchors, live, face = scene(mirror=mirror)
        if mirror:
            face = cv2.flip(face, 1)
        face[85:89, 56:74] = face[95:100, 56:74] = (102, 90, 145)
        face[85:88, 61:64] = (232, 222, 245)
        # Stripes with a hue similar to each lip must remain outside the mask.
        face[:, 74:] = (100, 90, 118)
        face[::2, 74:] = (165, 166, 186)
        if mirror:
            face = cv2.flip(face, 1)
        return anchors, live, cv2.resize(face, (128 * scale,) * 2, interpolation=cv2.INTER_NEAREST)

    def test_reference_uses_both_lips_without_teeth_or_exposure_bias(self):
        upper, lower = (64, 80, 128), (82, 96, 152)
        def ratios(b, g, r):
            y = .114*b + .587*g + .299*r
            return np.array([b-g, r-g]) / y
        expected = .5 * (ratios(*upper) + ratios(*lower))
        for inner in (0, 255):
            image = self.photo(upper, lower)
            image[89:95, 52:77] = inner
            for crop in (image, image // 2):
                before = crop.copy()
                actual = photo_lip_colour(crop, self.points, self.anchors)
                np.testing.assert_allclose(actual, expected, atol=1e-6)
                np.testing.assert_array_equal(crop, before)

    def test_reject_missing_mesh_bad_landmarks_dark_neutral_or_clipped_lips(self):
        image, points = self.photo(), self.points
        for data, pose in ((None, self.anchors), (points[:-1], self.anchors), (points, self.anchors[:-1]),
                           (points, None)):
            self.assertIsNone(photo_lip_colour(image, data, pose))
        for invalid in (np.inf, np.nan):
            for index in (0, 2, 3):
                pose = self.anchors.copy()
                pose[index, 0] = invalid
                self.assertIsNone(photo_lip_colour(image, points, pose))
            data = points.copy()
            data[13, 1] = invalid
            self.assertIsNone(photo_lip_colour(image, data, self.anchors))
        for value in ((9, 14, 25), (121, 121, 121), (225, 227, 248)):
            self.assertIsNone(photo_lip_colour(self.photo(lower=value), points, self.anchors))
        image[:, :48] = 16
        self.assertIsNone(photo_lip_colour(image, points, self.anchors))

    def test_failed_photo_switch_clears_previous_lip_colour(self):
        engine = SwapEngine.__new__(SwapEngine)
        engine._lip_colour = photo_lip_colour(self.photo(), self.points, self.anchors)
        self.assertIsNotNone(engine._lip_colour)
        engine._locate = Mock(side_effect=ValueError("invalid reference"))
        with self.assertRaises(ValueError):
            engine.set_source(self.photo())
        self.assertIsNone(engine._lip_colour)

    def test_local_reduction_retains_natural_cool_lipstick_and_light(self):
        warm = photo_lip_colour(self.photo(), self.points, self.anchors)
        cool = photo_lip_colour(self.photo((92, 80, 128), (112, 96, 152)), self.points, self.anchors)
        self.assertLess(warm[0], 0)
        self.assertGreater(cool[0], 0)
        for z in (1, 4):
            results = []
            for mirror in (False, True):
                with self.subTest(scale=z, mirror=mirror):
                    a, live, face = self.purple(z, mirror)
                    before = face.copy()
                    base, fixed, natural = [self.render(a, live, face, c) for c in (None, warm, cool)]
                    np.testing.assert_array_equal(face, before)
                    if mirror:
                        base, fixed, natural, face = [cv2.flip(f, 1) for f in (base, fixed, natural, face)]
                    patch = np.s_[94*z:97*z, 64*z:69*z]
                    def blue(f):
                        b, g, _, _ = cv2.mean(f[patch])
                        return b - g
                    self.assertGreater(blue(base), 7)
                    self.assertLess(blue(fixed), blue(base) - 4)
                    self.assertAlmostEqual(blue(natural), blue(base), delta=1)
                    lum, adjusted = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in (base, fixed)]
                    self.assertLessEqual(cv2.norm(lum, adjusted, cv2.NORM_INF), 1)
                    self.assertTrue((lum > 210).any())
                    np.testing.assert_array_equal(fixed[lum > 210], base[lum > 210])
                    np.testing.assert_array_equal(fixed[:, 74*z:], face[:, 74*z:])
                    change = cv2.absdiff(base, fixed)
                    change[81*z:104*z, 53*z:74*z] = 0
                    self.assertFalse(change.any())
                    results.append(fixed)
            np.testing.assert_allclose(*results, atol=1)

    def test_actual_speech_and_visible_teeth_override_colour(self):
        warm = photo_lip_colour(self.photo(), self.points, self.anchors)
        for mirror in (False, True):
            a, live, face = self.purple(mirror=mirror)
            np.testing.assert_array_equal(self.render(a, live, face, warm, gap=5.), face)
            live[91:94, 60:68] = (229, 233, 234)
            np.testing.assert_array_equal(self.render(a, live, face, warm), face)

    def test_exposure_flash_protects_clipped_lips_then_recovers(self):
        warm = photo_lip_colour(self.photo(), self.points, self.anchors)
        a, live, face = self.purple()
        normal = self.render(a, live, face, warm)
        previous = None
        for gain in (1., .1, .5, 2.15, 2.3, 1.):
            with self.subTest(gain=gain):
                x, y = [np.clip(f.astype(np.float32)*gain, 0, 255).astype(np.uint8) for f in (live, face)]
                state = ProfileSeam(previous)
                base = self.render(a, x, y, None, history=ProfileSeam(previous))
                fixed = self.render(a, x, y, warm, history=state)
                previous = SimpleNamespace(rigid=1., seam=state.sample)
                lum, adjusted = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in (base, fixed)]
                self.assertLessEqual(cv2.norm(lum, adjusted, cv2.NORM_INF), 1)
                if gain > 2:
                    clipped = (lum >= 220) & (base.max(axis=2) == 255)
                    self.assertTrue(clipped.any())
                    np.testing.assert_array_equal(fixed[clipped], base[clipped])
                elif gain < .2:
                    self.assertIsNone(state.sample)
                    np.testing.assert_array_equal(fixed, base)
                elif gain == 1:
                    self.assertIsNotNone(state.sample)
                    np.testing.assert_array_equal(fixed, normal)
