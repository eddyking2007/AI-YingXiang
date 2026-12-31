# SPDX-License-Identifier: AGPL-3.0-only
"""Check the descriptor sent to synthesis using synthetic frames and poses."""

from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from studio.swap import SwapEngine, _front_agreement, _reference_gain, _reference_input
from tests.test_profile_return import pose


class FrontReferenceTests(TestCase):
    def setUp(self):
        self.engine = SwapEngine.__new__(SwapEngine)
        self.base = np.eye(1, 512, dtype=np.float32)
        self.pair = .96 * self.base + .28 * np.roll(self.base, 1)
        self.engine._latent = self.base.copy()
        self.engine._profile_latent = self.pair.copy()
        self.engine._turn_views = {}
        self.frame = np.full((128, 128, 3), 100, np.uint8)
        self.engine._predict_face = Mock(side_effect=lambda *_: np.full_like(self.frame, 160))
        self.foreground = self.enterContext(patch("studio.swap.foreground", return_value=None))
        # Flow and turn detection share a clock even on a busy test runner.
        clock = SimpleNamespace(monotonic=lambda: 10.)
        self.enterContext(patch("studio.motion.time", clock))
        self.enterContext(patch("studio.swap.time", clock))

    def render(self, anchors, *, detail=False):
        crop = self.frame.copy()
        if detail:
            crop[61:81, 43:64] += 28
        self.engine._live_alignment = Mock(return_value=(anchors, crop, np.eye(2, 3)))
        self.engine._predict_face.reset_mock()
        self.assertIsNotNone(self.engine.process(crop), self.engine.status)
        self.engine._predict_face.assert_called_once()
        return self.engine._predict_face.call_args.args[1]

    def test_missing_or_identical_mirror_keeps_original_descriptor(self):
        for pair in (None, self.base.copy()):
            with self.subTest(missing=pair is None):
                self.engine.reset_tracking()
                self.engine._profile_latent = pair
                np.testing.assert_array_equal(self.render(pose(36, 0)), self.base)

    def test_first_frame_and_ordinary_motion_keep_direction_without_accumulating(self):
        first = self.render(pose(36, 0))
        self.assertGreater(np.linalg.norm(first), np.linalg.norm(self.base))
        np.testing.assert_allclose(first / np.linalg.norm(first), self.base)
        for offset in (1., 0., -1., 0.):
            actual = self.render(pose(36, offset), detail=bool(offset))
            np.testing.assert_allclose(actual, first)
            self.assertAlmostEqual(self.engine._registration.gain, 1.)
            self.assertEqual(self.engine._registration.turn_lead, 0.)
        np.testing.assert_array_equal(self.engine._latent, self.base)
        np.testing.assert_array_equal(self.engine._profile_latent, self.pair)

    def test_nearly_identical_mirror_limits_the_floor(self):
        front = pose(36, 0)
        strong = np.linalg.norm(self.render(front))
        weak = self.base + .01 * np.roll(self.base, 1)
        self.engine._profile_latent = weak / np.linalg.norm(weak)
        self.engine.reset_tracking()
        small = np.linalg.norm(self.render(front))
        self.assertGreater(small, 1.)
        self.assertLess(small, strong)
        self.assertLessEqual(small - 1., np.linalg.norm(self.engine._profile_latent - self.base) + 1e-6)

    def test_weak_beard_estimate_cannot_cancel_the_frontal_or_turn_support(self):
        from tests.test_expression import mesh

        self.engine._mesh = object()
        self.enterContext(patch('studio.expression.measure', return_value=mesh()))
        self.enterContext(patch('studio.expression.profile_eye', return_value=None))
        self.enterContext(patch('studio.expression.profile_close', side_effect=lambda net, crop, face, *a, **kw: face))
        beard = self.enterContext(patch('studio.expression.beard_input'))
        strengths = self.enterContext(patch('studio.swap._turn_strength'))
        for turn in (0., .09):
            strengths.return_value = turn
            for confidence in (0., .0101, .1, .33, .5, .8, 1.):
                self.engine.reset_tracking()
                beard.return_value = (self.frame, confidence)
                x = self.render(pose(36, 0))
                np.testing.assert_allclose(x, self.base * (1 + max(.06, turn, .18 * confidence)))
                self.assertEqual(self.engine._registration.gain, 1.)

    def test_profile_keeps_its_verified_direction_and_strength_on_either_side(self):
        for sign in (-1, 1):
            self.engine.reset_tracking()
            anchors = pose(14, sign * 16)
            view = .96 * self.base + .28 * np.roll(self.base, 2)
            self.engine._turn_views = {sign: view}
            gain = _reference_gain(anchors, initial_view=True)
            expected = _reference_input(self.base, self.engine._turn_reference(anchors, gain), gain)
            np.testing.assert_allclose(self.render(anchors), expected, atol=1e-6)

    def test_centre_pair_needs_two_agreeing_crops_and_nontrivial_mirror(self):
        pair = self.base + .18 * np.roll(self.base, 1)
        pair /= np.linalg.norm(pair)
        views = {-1: pair.copy(), 1: pair.copy()}
        self.assertEqual(_front_agreement(self.base, pair, views), 1.)
        for disputed in ({}, {1: pair}, {-1: pair, 1: np.roll(pair, 4)}):
            self.assertEqual(_front_agreement(self.base, pair, disputed), 0.)
        for unreliable in (None, self.base, -pair):
            self.assertEqual(_front_agreement(self.base, unreliable, views), 0.)

    def test_verified_centre_pair_fades_on_turns_without_extra_predictions(self):
        self.engine._front_support = 1.
        batch = []
        for span in np.linspace(27, 37, 101):
            self.engine.reset_tracking()
            batch.append(self.render(pose(span, 0)))
        ramp = np.concatenate(batch)
        np.testing.assert_array_equal(ramp[0], self.base[0])
        expected = self.base + self.pair
        expected = expected * (1.10 / np.linalg.norm(expected))
        np.testing.assert_allclose(ramp[-1], expected[0], atol=1e-6)
        self.assertTrue(np.all(np.diff(ramp[:, 1]) >= -1e-6))
        self.assertLess(np.linalg.norm(np.diff(ramp, axis=0), axis=1).max(), .006)
        self.assertAlmostEqual(self.engine._registration.gain, 1.)
        # Occlusion cannot inherit the previous frame's frontal support.
        matte = np.zeros(self.frame.shape[:2], np.uint8)
        self.foreground.return_value = matte, (100., 100., 100.)
        np.testing.assert_array_equal(self.render(pose(36, 0)), self.base)

    def test_verified_pair_does_not_jump_at_oblique_view_boundaries(self):
        pair = .98 * self.base + np.float32(np.sqrt(1 - .98 ** 2)) * np.roll(self.base, 1)
        self.engine._profile_latent = pair
        self.engine._turn_views = {-1: pair, 1: pair}
        self.engine._front_support = _front_agreement(self.base, pair, self.engine._turn_views)
        self.assertEqual(self.engine._front_support, 1.)

        # Isolate the descriptor mapping from temporal smoothing. Tiny
        # landmark noise must not drop the mirror contribution in one step.
        for side in (-1, 1):
            for span, shift, dx, dy in ((32., 12., .001, 0.), (31.8, 11., 0., .001)):
                with self.subTest(side=side, span=span, shift=shift):
                    self.engine.reset_tracking()
                    before = self.render(pose(span - dx, side * (shift - dy)))
                    self.engine.reset_tracking()
                    after = self.render(pose(span + dx, side * (shift + dy)))
                    self.assertLess(np.linalg.norm(after - before), .001)

    def test_real_turn_uses_the_larger_boost_instead_of_stacking(self):
        front = pose(36, 0)
        floor = np.linalg.norm(self.render(front))
        for sign in (-1, 1):
            strengths = []
            for pair in (None, self.pair):
                self.engine.reset_tracking()
                self.engine._profile_latent = pair
                self.render(pose(32, sign * 8))
                strengths.append(np.linalg.norm(self.render(front, detail=True)))
            self.assertGreater(strengths[0], floor)
            self.assertAlmostEqual(strengths[1], strengths[0], places=6)
            np.testing.assert_allclose(self.render(front), self.base * floor)

    def test_foreground_disables_support_and_breaks_tracking(self):
        front = pose(36, 0)
        clear = self.render(front)
        matte = np.zeros(self.frame.shape[:2], np.uint8)
        matte[47:58, :62] = 255
        self.foreground.return_value = matte, (210., 90., 40.)
        np.testing.assert_array_equal(self.render(front), self.base)
        self.assertIsNone(self.engine._registration)
        self.foreground.return_value = None
        np.testing.assert_allclose(self.render(front), clear)
