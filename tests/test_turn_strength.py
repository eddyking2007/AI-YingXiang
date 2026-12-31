# SPDX-License-Identifier: AGPL-3.0-only
"""Photo-dependent conditioning must follow a pose without altering its track."""

from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from studio.swap import SwapEngine, _eye_reference, _reference_input, _turn_damping
from tests.test_profile_return import pose


class TurnStrengthTests(TestCase):
    def setUp(self):
        self.engine = SwapEngine.__new__(SwapEngine)
        self.base = np.eye(1, 512, dtype=np.float32)
        self.engine._latent = self.base
        self.engine._profile_latent = self.base.copy()
        self.views = {-1: self.unit(.96, 1), 1: self.unit(.96, 2)}
        self.sample = np.arange(128*128*3, dtype=np.uint8).reshape(128, 128, 3)
        self.predict = self.engine._predict_face = Mock(return_value=self.sample[::-1].copy())
        self.encode = self.engine._encode_photo = Mock()

    def unit(self, similarity, axis=3):
        return self.base * similarity + np.roll(self.base, axis) * np.float32((1 - similarity**2)**.5)

    def test_measure_both_views_without_extra_generation(self):
        self.encode.side_effect = [self.unit(.71), self.unit(.96), self.unit(.92)]
        self.engine._calibrate_turns(self.sample, self.views)
        self.assertEqual(self.predict.call_count, 3)
        self.assertEqual(self.encode.call_count, 3)
        self.assertEqual(set(self.engine._turn_damping), {-1})
        self.assertGreater(self.engine._turn_damping[-1], .5)

    def test_already_matching_or_invalid_probes_leave_strength_unchanged(self):
        for bad in (float('nan'), float('inf'), .5, .94):
            for a, b in ((bad, .7), (.7, bad)):
                self.assertEqual(_turn_damping(a, b), 0.)

    def test_calibration_changes_continuously_near_either_limit(self):
        for axis in (0, 1):
            values = np.stack([np.linspace(.40, 1., 601), np.full(601, .70)])[::1-2*axis]
            amounts = np.array([_turn_damping(a, b) for a, b in values.T])
            self.assertLess(np.max(abs(np.diff(amounts))), .025)
            self.assertTrue(np.all((amounts >= 0) & (amounts < 1)))
            self.assertGreater(amounts.max(), .5)

    def test_exception_and_unreliable_neutral_discard_both_sides(self):
        self.engine._turn_damping = {1: .80}
        self.encode.side_effect = [self.unit(.70), self.unit(.92), RuntimeError("probe")]
        with self.assertRaises(RuntimeError):
            self.engine._calibrate_turns(self.sample, self.views)
        self.assertFalse(self.engine._turn_damping)
        self.encode.side_effect = [self.unit(.70), self.unit(.78)]
        self.engine._calibrate_turns(self.sample, self.views)
        self.assertFalse(self.engine._turn_damping)

    def test_failed_photo_switch_and_plain_photo_cannot_retain_calibration(self):
        self.engine._turn_damping = {-1: .85}
        self.engine._locate = Mock(side_effect=ValueError("photo"))
        with self.assertRaises(ValueError):
            self.engine.set_source(self.sample)
        self.assertFalse(self.engine._turn_damping)
        self.engine._turn_damping = {1: .85}
        self.engine._calibrate_turns(np.zeros_like(self.sample), self.views)
        self.assertFalse(self.engine._turn_damping)
        self.predict.assert_not_called()

    def test_descriptor_direction_is_preserved_without_a_strength_jump(self):
        for dtype in (np.float32, np.float16):
            base = self.base.astype(dtype)
            norms = []
            for gain in np.linspace(1., 1.42, 85):
                plain = _reference_input(base, self.views[1], float(gain))
                revised = _reference_input(base, self.views[1], float(gain), damping=.90)
                self.assertEqual(revised.dtype, dtype)
                if gain <= 1.20:
                    np.testing.assert_array_equal(plain, revised)
                a, b = plain.astype(np.float32), revised.astype(np.float32)
                norms.append(np.linalg.norm(b))
                np.testing.assert_allclose(a/np.linalg.norm(a), b/norms[-1], atol=.0006)
            self.assertGreaterEqual(min(np.diff(norms)), -.001)
            self.assertLess(max(np.diff(norms)), .008)
            self.assertTrue(1.2 < norms[-1] < 1.32)

    def test_direction_lead_is_not_a_reason_to_suppress_the_front(self):
        for profile in (self.views[1], None):
            expected = _reference_input(self.base, profile, 1.17, direction=1.42)
            actual = _reference_input(self.base, profile, 1.17, direction=1.42, damping=.92)
            np.testing.assert_array_equal(expected, actual)

    def test_eye_retry_cannot_amplify_a_clear_iris_or_a_front_view(self):
        vector = self.views[-1]
        plain = SimpleNamespace(iris=np.ones(3), dim=np.ones(2))
        dark = SimpleNamespace(iris=None, dim=np.ones(2))
        for gain, view, amount, shading in (
                (1.42, 1.42, .94, None), (1.42, 1.42, .94, plain),
                (1.42, 1.42, .20, dark), (1.17, 1.42, .94, dark),
                (1.42, 1.10, .94, dark)):
            ref = _reference_input(self.base, vector, gain, direction=view, damping=amount)
            self.assertIs(_eye_reference(ref, self.base, vector, gain, view, amount, shading), ref)

    def test_eye_retry_retains_direction_and_at_most_half_the_removed_strength(self):
        dark = SimpleNamespace(iris=None, dim=np.ones(2))
        for dtype in (np.float32, np.float16):
            base, vector = self.base.astype(dtype), self.views[1].astype(dtype)
            full = _reference_input(base, vector, 1.42).astype(float)
            offsets = []
            for amount in np.linspace(0, .94, 95):
                ref = _reference_input(base, vector, 1.42, damping=float(amount))
                before = ref.copy()
                retry = _eye_reference(ref, base, vector, 1.42, 1.42, float(amount), dark)
                self.assertEqual(retry.dtype, dtype)
                np.testing.assert_array_equal(ref, before)
                offsets.append(np.linalg.norm(retry.astype(float)-ref))
                self.assertLessEqual(offsets[-1], .5 * np.linalg.norm(full-ref) + .001)
            self.assertLess(max(abs(np.diff(offsets))), .006)
            np.testing.assert_allclose(retry, .5 * (full+ref), atol=.001)

    def test_repeated_side_views_do_not_decay_or_change_directions(self):
        e = self.engine
        e._turn_damping = {-1: .85}
        e._turn_views = self.views
        frame = np.full((128, 128, 3), 110, np.uint8)
        self.predict.return_value = np.full_like(frame, 150)
        self.enterContext(patch("studio.swap.foreground", return_value=None))
        for side in (-1, 1):
            e.reset_tracking()
            e._live_alignment = Mock(return_value=(pose(12, side*16), frame, np.eye(2, 3)))
            for _ in range(3):
                self.assertIsNotNone(e.process(frame), e.status)
                self.assertAlmostEqual(e._registration.gain, 1.42)
                actual = self.predict.call_args.args[1]
                self.assertAlmostEqual(float(np.linalg.norm(actual)),
                                       1.52 if side > 0 else 1.52-.85*.32, places=5)
        self.assertEqual(self.predict.call_count, 6)
