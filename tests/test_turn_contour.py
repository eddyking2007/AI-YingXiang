# SPDX-License-Identifier: AGPL-3.0-only
"""Profile coverage while turning back toward the camera."""

from unittest import TestCase
from unittest.mock import patch

import cv2
import numpy as np

from studio.contour import _follow, follow_turn, orbital_detail, steady
from studio.motion import Registration
from studio.swap import _soft_alpha


def pose(span=27., offset=14.):
    return np.float32([[64-span/2, 52], [64+span/2, 52], [64+offset, 71],
                       [56, 92], [70, 92]])


class TurnContourTests(TestCase):
    def setUp(self):
        self.basic = _soft_alpha().copy()
        self.crop = np.full((128, 128, 3), (108, 140, 166), np.uint8)
        self.face = self.crop - 15

    def render(self, *, face=None, points=None, mask=None):
        return follow_turn(self.face if face is None else face, self.crop,
                           self.basic if mask is None else mask, self.basic,
                           pose() if points is None else points)

    def test_weak_pose_frontal_and_obstruction_are_exact_no_ops(self):
        for p in (None, pose(offset=0), pose(span=40), pose(span=8), pose() - [0, 12]):
            with self.subTest(points=p):
                self.assertIs(follow_turn(self.face, self.crop, self.basic, self.basic, p),
                              self.basic)
                self.assertIs(orbital_detail(self.face, p), self.face)
        np.testing.assert_array_equal(self.render(face=self.crop), self.basic)

    def test_near_brow_and_jaw_continue_past_the_profile_limit(self):
        for side in (1, -1):
            with self.subTest(side=side):
                out = self.render(points=pose(offset=14*side))
                self.assertGreater(int(out[25, 64-29*side]) - int(self.basic[25, 64-29*side]), 38)
                self.assertGreater(int(out[100, 64-28*side]) - int(self.basic[100, 64-28*side]), 48)
                far = np.s_[:, 88:] if side > 0 else np.s_[:, :41]
                np.testing.assert_array_equal(out[far], self.basic[far])
                # Below the brow the far cheek is protected as well.
                away = np.s_[57:, 72:] if side > 0 else np.s_[57:, :57]
                np.testing.assert_array_equal(out[away], self.basic[away])
                np.testing.assert_array_equal(out[:8], self.basic[:8])
                np.testing.assert_array_equal(out[124:], self.basic[124:])
                np.testing.assert_array_equal(out[:, [0, 127]], self.basic[:, [0, 127]])
        np.testing.assert_array_equal(_soft_alpha(), self.basic)

    def test_lighting_and_turn_are_continuous_and_independent_of_order(self):
        def measure(p):
            return self.render(points=p)[[25, 100], [35, 36]].astype(int)

        forward = [measure(pose(span=v)) for v in np.arange(15, 39, .25)]
        backward = [measure(pose(span=v)) for v in np.arange(15, 39, .25)[::-1]]
        np.testing.assert_array_equal(forward, backward[::-1])
        self.assertLessEqual(np.abs(np.diff(forward, axis=0)).max(), 11)
        changes = []
        for step in range(60):
            out = self.render(face=self.crop - step)
            changes.append((int(out[100, 36]) - int(self.basic[100, 36])) * step / 255)
        self.assertLess(max(changes), 16)
        self.assertLess(max(abs(np.diff(changes))), 2)
        self.assertEqual(changes[-1], 0)

    def test_forehead_strand_is_suppressed_without_opening_a_hole_inside_the_brow(self):
        face = self.crop.copy()
        cv2.line(face, (32, 16), (45, 29), (48, 80, 106), 4)
        face[36:41, 33:63] = (49, 62, 89)
        out = self.render(face=face)
        self.assertLess(int(out[26, 42]), int(self.basic[26, 42]) - 20)
        np.testing.assert_array_equal(out[38:41, 41:63], self.basic[38:41, 41:63])
        np.testing.assert_array_equal(out[:, 64:], self.basic[:, 64:])

    def test_ear_texture_only_retracts_extra_coverage(self):
        outer = self.basic.copy()
        outer[45:76, 8:35] = 255
        saved = outer.copy()
        face = self.crop.copy()
        face[45:76:2, 17:25] -= 40
        out = self.render(face=face, mask=outer)
        self.assertLess(float(out[59, 11:22].mean()), 190)
        self.assertTrue((out[50:72] >= self.basic[50:72]).all())
        self.assertLessEqual(np.diff(out[59, 32:8:-1].astype(int)).max(), 2)
        np.testing.assert_array_equal(outer, saved)

    def test_detail_is_bounded_neutral_and_does_not_change_the_lips(self):
        for scale in (1, 4):
            face = self.face.copy()
            face[44:52, 33:60] -= 28
            face[85:95, 40:72] -= 32
            face = cv2.resize(face, (128*scale,)*2, interpolation=cv2.INTER_NEAREST)
            saved = face.copy()
            out = orbital_detail(face, pose())
            diff = out.astype(int) - face
            self.assertGreater(np.abs(diff).max(), 1)
            self.assertLessEqual(np.abs(diff).max(), 10)
            np.testing.assert_array_equal(diff[..., 0], diff[..., 2])
            np.testing.assert_array_equal(out[84*scale:], face[84*scale:])
            np.testing.assert_array_equal(face, saved)


class TurnShadingTests(TestCase):
    def test_blink_motion_does_not_drag_the_old_shadow_onto_still_skin(self):
        flow = np.zeros((64, 64, 2), np.float32)
        flow[..., 1] = -2
        prior = np.full((64, 64), 120, np.float32)
        shade = np.zeros_like(prior)
        shade[28:30] = -10

        def sample(live):
            with patch('cv2.calcOpticalFlowFarneback', side_effect=[flow, -flow]):
                return _follow(live, prior, shade, np.zeros_like(shade))[31, 32]

        # A consistent translation with no blink still follows the flow.
        self.assertLess(sample(prior), -9)
        blink = prior.copy()
        blink[24:28] -= 35
        self.assertGreater(sample(blink), -6)
        blink[30:33] -= 30
        self.assertEqual(sample(blink), 0)

    def setUp(self):
        self.gray = np.random.default_rng(113).integers(70, 165, (128, 128), dtype=np.uint8)
        self.face = cv2.cvtColor(self.gray + 15, cv2.COLOR_GRAY2BGR)
        self.mask = np.full(self.gray.shape, 255, np.uint8)

    def step(self, face, previous=None, gray=None, mask=None, points=None):
        live = self.gray if gray is None else gray
        anchors = pose() if points is None else points
        result, shade = steady(face, live, self.mask if mask is None else mask, anchors, previous)
        return result, Registration(live, anchors, live.shape, 0, rendered=anchors, contour_shade=shade)

    def test_follow_a_pan_without_trailing_it_or_freezing_a_blink(self):
        last = None
        errors = []
        for i in range(14):
            live = np.roll(self.gray, 2 * i, axis=1)
            expected = np.roll(self.face, 2 * i, axis=1)
            area = np.s_[36:58, 28 + 2*i:50 + 2*i]
            frame = expected.copy()
            frame[area] += 6 if i % 2 else 0
            shown, last = self.step(frame, last, live)
            errors.append((shown[area].astype(float) - expected[area]).mean())
            self.assertLessEqual(cv2.norm(frame, shown, cv2.NORM_INF), 5)
            self.assertEqual(last.contour_shade.shape, (64, 64))
            self.assertEqual(last.contour_shade.dtype, np.float32)
        self.assertLess(abs(np.diff(errors)).mean(), 3)
        eye = np.s_[40:60, 32:72]
        live = live.copy()
        live[eye] -= 50
        frame[eye] -= 45
        shown, _ = self.step(frame, last, live)
        np.testing.assert_array_equal(shown[44:56, 36:68], frame[44:56, 36:68])

    def test_opacity_pulse_is_damped_at_both_resolutions(self):
        for scale in (1, 4):
            src = cv2.resize(self.face, (128*scale,)*2, interpolation=cv2.INTER_NEAREST)
            _, last = self.step(src, mask=self.mask - 100)
            before = last.contour_shade.copy()
            out, _ = self.step(src, last)
            self.assertLess(out[50:90].mean(), src[50:90].mean() - 1)
            np.testing.assert_array_equal(last.contour_shade, before)
            np.testing.assert_array_equal(out.astype(int) - src, np.repeat(
                (out.astype(int) - src)[..., :1], 3, axis=2))

    def test_change_of_side_light_or_tracking_starts_with_current_shading(self):
        _, last = self.step(self.face)
        frame = self.face + 8
        for args in (dict(previous=None), dict(previous=last, points=pose(offset=-14)),
                     dict(previous=last, gray=self.gray + 14), dict(previous=last, points=pose(span=40))):
            shown, current = self.step(frame, **args)
            self.assertIs(shown, frame)
            _, fresh = self.step(frame, **{k: v for k, v in args.items() if k != 'previous'})
            np.testing.assert_array_equal(current.contour_shade, fresh.contour_shade)
        with patch('cv2.calcOpticalFlowFarneback', side_effect=cv2.error('test')):
            shown, _ = self.step(frame, last)
            self.assertIs(shown, frame)

    def test_bad_motion_has_no_effect_even_if_the_surface_colour_matches(self):
        _, last = self.step(self.face)
        frame = self.face + 7
        for value in (3., float('nan')):
            flow = np.full((64, 64, 2), value, np.float32)
            with patch('cv2.calcOpticalFlowFarneback', return_value=flow):
                shown, current = self.step(frame, last)
                self.assertIs(shown, frame)
                self.assertTrue(np.isfinite(current.contour_shade).all())
