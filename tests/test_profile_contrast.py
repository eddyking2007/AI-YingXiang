# SPDX-License-Identifier: AGPL-3.0-only
"""Closed profiles, real openings, and a dim eye beside a dark corner."""
from unittest import TestCase
from unittest.mock import patch

import cv2
import numpy as np

from studio import expression as ex
from tests.test_profile_close import mesh, predict, scene
from tests.test_profile_iris import eye_scene


def closed(span=12, trough=77):
    anchors, camera, face = scene()
    anchors[:2, 0] = [64 - span / 2, 64 + span / 2]
    camera[88:97, 60:70] = (101, 125, 157)
    camera[91:93, 60:70] = (trough - 11, trough, trough + 35)
    face[89:95, 59:74] = (81, 87, 146)
    face[91:94, 63:72] = (164, 181, 194)
    return anchors, camera, face


class LipTests(TestCase):
    def test_crease_one_pixel_short_of_the_corner_both_directions(self):
        for mirror in (False, True):
            for scale in (1, 4):
                anchors, camera, face = closed()
                # The first column of the old six-column probe hits
                # shadow in the cheek, beyond the end of the crease.
                camera[88:97, :64] = (90, 100, 123)
                if mirror:
                    camera, face = cv2.flip(camera, 1), cv2.flip(face, 1)
                    anchors = anchors[[1, 0, 2, 4, 3]]
                    anchors[:, 0] = 127 - anchors[:, 0]
                large = face.repeat(scale, 0).repeat(scale, 1)
                out = predict(camera, large, anchors, mesh(2.1), mesh(11.))
                np.testing.assert_array_equal(large[:71 * scale], out[:71 * scale])
                result = cv2.resize(out, (128, 128), interpolation=cv2.INTER_AREA)
                if mirror:
                    result = cv2.flip(result, 1)
                self.assertLess(result[91:94, 65:70, 1].max(), 123)

    def test_a_single_exposure_step_cannot_flash_the_teeth_back(self):
        for span in (12, 16, 20, 23, 25):
            levels = []
            for level in range(74, 90):
                a, c, f = closed(span, level)
                result = predict(c, f, a, mesh(1.), mesh(9.))
                levels.append(float(result[91:94, 65:70, 1].mean()))
            self.assertLess(max(levels), 115)
            self.assertLess(np.abs(np.diff(levels)).max(), 4)

    def test_two_creases_inner_tooth_and_wide_opening_override_false_camera_mesh(self):
        a, c, f = closed()
        split = c.copy()
        split[88:97, 60:70] = (101, 125, 157)
        split[90:92, 60:70] = split[93:95, 60:70] = (66, 77, 112)
        partial = c.copy()
        partial[91:93, 60:63] = (180, 190, 195)
        for camera in (split, partial):
            self.assertIs(predict(camera, f, a, mesh(1.), mesh(11.)), f)
        for width in (7, 9, 11):
            for colour in ((21, 27, 48), (183, 199, 216), (79, 79, 79)):
                camera = c.copy()
                first = 92 - width // 2
                camera[first:first+width, 57:72] = colour
                self.assertIs(predict(camera, f, a, mesh(1.), mesh(11.)), f)

    def test_true_opening_wins_over_a_narrow_shadow(self):
        for span in (10, 12, 14, 16, 20, 23):
            a, c, f = closed(span)
            for gap in (3.5, 5., 8.):
                self.assertIs(predict(c, f, a, mesh(gap), mesh(11.)), f)

    def test_scattered_reflections_do_not_form_a_tooth_band(self):
        a, c, f = closed()
        f[89:95, 59:74] = (81, 87, 146)
        f[91:94, 63:72:2] = (164, 181, 194)
        self.assertIs(predict(c, f, a, mesh(.5), mesh(11.)), f)


class EyeTests(TestCase):
    def case(self, i):
        a, x, p, face, live, photo = eye_scene(i)
        p += eye_scene(1 - i)[2]
        a[1 - i, 0] -= (1 - 2 * i) * 2
        self.assertEqual(a[1, 0] - a[0, 0], 12)
        # The fold at the corner is dark, but the centre remains blank.
        face[48:57, x-7:x+8] = 125
        col = x + (1 - 2 * i) * 4
        face[48:57, col-1:col+2] = 102
        return a, x, p, face, live, ex.photo_irises(photo, p)

    def test_same_eye_shadow_on_either_corner_and_both_resolutions(self):
        for i in (0, 1):
            a, x, p, image, live, ref = self.case(i)
            for scale in (1, 4):
                face = image.repeat(scale, 0).repeat(scale, 1)
                eye = (i, 1., .17, (.375, p))
                with patch.object(ex, '_profile_measure', return_value=(.27, p)):
                    out = ex.profile_iris(None, live, face, a, eye, ref)
                self.assertLess(out[52*scale, x*scale, 1], 98)
                np.testing.assert_array_equal(out[:48*scale], face[:48*scale])
                np.testing.assert_array_equal(out[57*scale:], face[57*scale:])

    def test_a_real_iris_blink_or_missing_confirmation_cannot_gain_a_pupil(self):
        for i in (0, 1):
            a, x, p, face, live, ref = self.case(i)
            visible = face.copy()
            visible[49:56, x-1:x+2] = 85
            shut = p.copy()
            shut[ex._TOP[1-i]] = shut[ex._BOTTOM[1-i]]
            for target, points, opening in ((visible, p, .36), (face, p, .07), (face, shut, .36)):
                with patch.object(ex, '_profile_measure', return_value=(.27, p)):
                    eye = (i, 1., .17, (opening, points))
                    self.assertIs(ex.profile_iris(None, live, target, a, eye, ref), target)
