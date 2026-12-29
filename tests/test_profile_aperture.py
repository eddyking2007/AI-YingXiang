# SPDX-License-Identifier: AGPL-3.0-only
"""Synthetic side-view eye geometry and generated pixels. No models or devices."""

from unittest import TestCase
from unittest.mock import patch

import cv2
import numpy as np

from studio import expression as expr


def eye(index, angle=0, iris=0):
    """An eyelash seam with an optional dark vertical iris below it."""
    center = (46 if index == 0 else 82, 52)
    c, s = np.cos(angle), np.sin(angle)
    axis = np.array([c, s], np.float32)
    normal = np.array([-s, c], np.float32)
    top, bottom = expr._CURVES[index]
    mesh = np.zeros((478, 2), np.float32)
    u = np.linspace(-1, 1, len(top))[:, None]
    seam = center + u * 8 * axis
    half_gap = 3 * (1 - u**2) * normal
    mesh[top], mesh[bottom] = seam - half_gap, seam + half_gap
    y, x = np.indices((128, 128)) - np.array(center[::-1])[:, None, None]
    right, down = x * c + y * s, y * c - x * s
    crop = np.full((128, 128, 3), 145, np.uint8)
    crop[np.abs(down) < .8] = 85
    crop[(np.abs(right) < 1.5) & (down > 0) & (down < 5)] -= iris
    return crop, mesh


class ProfileApertureTests(TestCase):
    def test_only_a_two_sided_dark_band_preserves_a_slit(self):
        for index in (0, 1):
            for angle in (0, .21, -.21):
                with self.subTest(index=index, angle=angle):
                    closed, points = eye(index, angle)
                    faint, _ = eye(index, angle, 4)
                    visible, _ = eye(index, angle, 72)
                    for crop in (closed, np.full_like(closed, 41)):
                        self.assertEqual(expr._profile_slit(crop, points, index), 0)
                    # Subpixel interpolation of a sloping seam can create
                    # a weak signal. It must stay below the blink minimum.
                    self.assertLess(expr._profile_slit(faint, points, index), .018)
                    self.assertAlmostEqual(expr._profile_slit(visible, points, index), .35)
        edge = np.full_like(closed, 160)
        edge[:, :82] = 83
        self.assertEqual(expr._profile_slit(edge, eye(1)[1], 1), 0)

    def test_curved_lash_in_a_closed_eye_cannot_reopen_it(self):
        crop, points = eye(0)
        y, x = np.indices(crop.shape[:2]) - np.array([52, 46])[:, None, None]
        for bend in (-1, 0, 1, 2):
            for offset in (-.5, 0, .5):
                seam = offset + bend * (1 - (x / 8) ** 2)
                gray = 145 - 100 * np.exp(-.5 * ((y - seam) / .8) ** 2)
                crop[:] = gray[:, :, None]
                self.assertLess(expr._profile_slit(crop, points, 0), .018)

    def test_ambiguous_closure_retains_only_generated_pixels(self):
        for index in (0, 1):
            anchors = np.array([[46, 52], [82, 52], [64, 72], [48, 92], [80, 92]], np.float32)
            sign = 1 - 2 * index
            anchors[1 - index, 0] = anchors[index, 0] + sign * 20
            anchors[2, 0] = anchors[:2, 0].mean() + sign * 16
            crop, points = eye(index, iris=72)
            for scale in (1, 4):
                face = np.full((128, 128, 3), (26, 115, 186), np.uint8)
                x = int(anchors[index, 0])
                face[49:55, x - 2:x + 3] = (20, 40, 50)
                face = cv2.resize(face, (128 * scale,) * 2)
                saved = face.copy()
                with patch.object(expr, '_profile_measure', side_effect=[(.1, points), (.36, points)]), \
                        patch.object(expr, '_reshape', wraps=expr._reshape) as reshape:
                    result = expr.profile_blink(None, crop, face, anchors)
                self.assertAlmostEqual(reshape.call_args.args[3], .35)
                self.assertGreater(cv2.norm(result, face, cv2.NORM_INF), 0)
                np.testing.assert_array_equal(face, saved)
                self.assertLess(int(result[:, :, 0].max()), 40)

    def test_definite_blinks_and_already_closed_outputs_skip_extra_measurement(self):
        crop, points = eye(0, iris=72)
        anchors = np.array([[46, 52], [66, 52], [72, 72], [48, 92], [80, 92]], np.float32)
        face = np.full_like(crop, 120)
        for live, generated in ((.01, .36), (.1, .05), (.1, .11), (.16, .36)):
            with patch.object(expr, '_profile_measure', side_effect=[(live, points), (generated, points)]), \
                    patch.object(expr, '_profile_slit') as slit:
                result = expr.profile_blink(None, crop, face, anchors)
            slit.assert_not_called()
            if generated <= .11:
                self.assertIs(result, face)
