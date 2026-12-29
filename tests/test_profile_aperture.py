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


class BlinkSequenceTests(TestCase):
    def setUp(self):
        self.anchors = np.float32([[46, 52], [57, 52], [66, 72], [50, 92], [68, 92]])
        self.crop, self.points = eye(0, iris=72)

    def blink(self, history, live, generated=.37, scale=1):
        face = cv2.resize(self.crop, (128 * scale, 128 * scale))
        with patch.object(expr, '_profile_measure',
                          side_effect=[(live, self.points), (generated, self.points)]) as measure, \
                patch.object(expr, '_reshape', wraps=expr._reshape) as reshape:
            out = expr.profile_blink(None, self.crop, face, self.anchors, history=history)
        if not reshape.called:
            self.assertIs(out, face)
            return 1., measure.call_count
        self.assertGreater(cv2.norm(out, face, cv2.NORM_INF), 0)
        return reshape.call_args.args[3], measure.call_count

    def test_reopening_is_partial_then_follows_an_immediate_full_opening(self):
        for scale in (1, 4):
            history = []
            self.assertEqual(self.blink(history, .32, scale=scale), (1., 1))
            self.assertLess(self.blink(history, .04, scale=scale)[0], .1)
            part = self.blink(history, .16, scale=scale)[0]
            more = self.blink(history, .26, scale=scale)[0]
            self.assertTrue(.45 < part < more < 1.)
            self.assertEqual(self.blink(history, .32, scale=scale), (1., 1))
            self.assertEqual(history, [.04, .16, .26, .32])

    def test_no_history_or_unreliable_history_cannot_invent_a_blink(self):
        for history in ([], [.31], [.32, .27, .29], [.18, .09], [.36, .09, .18, .23]):
            self.assertEqual(self.blink(history, .24), (1., 1))
        self.assertEqual(self.blink([.32, .09], .23, generated=.21), (1., 2))
        self.assertEqual(self.blink([.32, .09], .16, generated=.06), (1., 2))

    def test_partial_closure_requires_a_drop_from_both_open_readings(self):
        ratio, count = self.blink([.335, .33], .27)
        self.assertEqual(count, 2)
        self.assertTrue(.8 < ratio < .99)
        for gaps in ([.27, .34], [.33, .29], [.31, .30]):
            self.assertEqual(self.blink(gaps, .27), (1., 1))

    def test_missing_measurement_drops_history_without_retry(self):
        history = [.33, .08]
        with patch.object(expr, '_profile_measure', return_value=None) as measure:
            result = expr.profile_blink(None, self.crop, self.crop, self.anchors, history=history)
        self.assertIs(result, self.crop)
        self.assertEqual(history, [])
        measure.assert_called_once()

    def test_prior_gaps_require_matching_recent_geometry(self):
        from studio.motion import Registration
        shape = (720, 1280, 3)
        state = Registration.remember(self.crop, self.anchors, np.eye(2, 3), shape)
        state.lid_gaps = [.33, .08]
        kept = state.recent_gaps(self.anchors, shape)
        self.assertEqual(kept, state.lid_gaps)
        kept.clear()
        self.assertEqual(len(state.lid_gaps), 2)
        self.assertFalse(state.recent_gaps(self.anchors, (480, 640, 3)))
        self.assertFalse(state.recent_gaps(self.anchors + [4, 0], shape))
        state.stamp -= .5
        self.assertFalse(state.recent_gaps(self.anchors, shape))

    def test_mirror_can_confirm_a_falling_lid_only_on_the_same_eye(self):
        for index in (0, 1):
            anchor = np.float32([46 if index == 0 else 82, 52])
            axis = anchor[0] + (1 - 2 * index) * 17
            crop, points = eye(index)
            _, reflected = eye(1 - index)
            other = np.unique(np.ravel(expr._CURVES[1 - index]))
            points[other] = reflected[other]
            points[other, 0] += 2 * axis - anchor[0] - (82 if index == 0 else 46)
            points[other, 1] = 52 + .24 * (points[other, 1] - 52)
            live = (.155, points)
            clean = [.32, .28]
            with self.subTest(index=index):
                value = expr._check_closure(crop, live, anchor, index, clean)
                self.assertAlmostEqual(value, .085)
                self.assertLess(value, .115)
                for prior in ([], [.32], [.31, .07], [.18, .16]):
                    self.assertEqual(expr._check_closure(crop, live, anchor, index, prior), .155)
                iris, _ = eye(index, iris=72)
                self.assertEqual(expr._check_closure(iris, live, anchor, index, clean), .155)
                shifted = points.copy()
                shifted[other, 0] += 7
                self.assertEqual(expr._check_closure(crop, (.155, shifted), anchor, index, clean), .155)
                shifted[other] = 0
                self.assertEqual(expr._check_closure(crop, (.155, shifted), anchor, index, clean), .155)

    def test_side_on_open_eye_needs_current_iris_matching_corners_and_recent_support(self):
        for index in (0, 1):
            anchor = np.float32([46 if index == 0 else 82, 52])
            axis = anchor[0] + (1 - 2 * index) * 17
            crop, points = eye(index, iris=72)
            closed, _ = eye(index)
            _, reflected = eye(1 - index)
            other = np.unique(np.ravel(expr._CURVES[1 - index]))
            points[other] = reflected[other]
            points[other, 0] += 2 * axis - anchor[0] - (82 if index == 0 else 46)
            points[other, 1] = 52 + .54 * (points[other, 1] - 52)

            def check(image=crop, history=(.194,), span=10, gap=.126):
                return expr._check_closure(image, (gap, points), anchor, index, history, span=span)

            with self.subTest(index=index):
                self.assertAlmostEqual(check(), .17)
                with patch.object(expr, "_profile_slit", side_effect=[0., .35]):
                    self.assertAlmostEqual(check(), .17)
                self.assertEqual(check(closed), .126)
                self.assertEqual(check(gap=.09), .09)
                self.assertEqual(check(span=18), .126)
                self.assertEqual(check(history=()), .126)
                self.assertEqual(check(history=(.3, .12)), .126)
                points[other, 0] += 7
                self.assertEqual(check(), .126)
                points[other, 0] -= 7
                points[other, 1] = 52 + .5 * (points[other, 1] - 52)
                self.assertEqual(check(), .126)
