"""Synthetic BGR fixtures only. No physical camera or network needed."""

from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from tools.self_check import _portrait
from studio.swap import SwapEngine, _ARC, _align, _choose_provider, _landmarks, _soft_alpha
from studio.swap import _background, _grain_detail, _match_light, _composite, _reference_gain, _reference_input


class SwapTests(unittest.TestCase):
    def setUp(self):
        self.img = np.full((128, 128, 3), 32, np.uint8)
        self.engine = SwapEngine.__new__(SwapEngine)
        self.engine._image = SimpleNamespace(name="picture", type="tensor(float)")
        self.engine._identity = SimpleNamespace(name="person", type="tensor(float)")
        self.engine._live_side = 320
        self.engine._latent = np.full((1, 512), 0.1, np.float32)
        self.engine._swapper = Mock()
        self.engine._locate = Mock(return_value=_ARC + [8, 0])

    def test_camera_boundary_blocks_cut_off_features_on_all_four_edges(self):
        from studio.swap import _check_frame_margin

        for zoom in (1, 2, 4):
            shape = (128 * zoom, 192 * zoom, 3)
            # Rotation must not change the clearance in aligned coordinates.
            matrix = np.float32([[0, -1, 0], [1, 0, 0]]) / zoom
            for axis in (0, 1):
                for reverse in (True, False):
                    points = (_ARC + [8, 0]) * zoom
                    distance = 6 * zoom
                    points[3, axis] = shape[1 - axis] - 1 - distance if reverse else distance
                    with self.assertRaisesRegex(ValueError, "边缘"):
                        _check_frame_margin(shape, points, matrix, True)
                    points[3, axis] += (-1 if reverse else 1) * 6 * zoom
                    _check_frame_margin(shape, points, matrix, False)

    def test_edge_resets_history_and_needs_room_before_reentry(self):
        # This isolates the boundary check from the foreground detector,
        # which can classify a uniform, translated crop as an obstruction.
        self.enterContext(patch("studio.swap.foreground", return_value=None))
        self.engine._swapper.run.return_value = [np.full((1, 3, 128, 128), 0.6, np.float32)]

        def frame(gap):
            points = _ARC + [8, 0]
            points[:, 1] += 127 - gap - max(points[:, 1])
            self.engine._locate.return_value = points
            return self.engine.process(self.img)

        self.assertIsNotNone(frame(15))
        self.assertIsNotNone(frame(8))
        self.assertIsNone(frame(4))
        self.assertIsNone(self.engine._registration)
        self.assertFalse(self.engine.tracking_miss)  # cover now instead of holding
        self.assertIn("边缘", self.engine.status)
        self.assertIsNone(frame(8))
        self.assertIsNotNone(frame(12))
        self.assertEqual(self.engine._swapper.run.call_count, 3)

    def test_reference_stays_normalized_and_gain_does_not_accumulate(self):
        self.engine._recognizer = Mock()
        self.engine._recognizer.get_inputs.return_value = [SimpleNamespace(name="photo")]
        self.engine._projection = np.eye(512, dtype=np.float32)
        vector = np.arange(512, dtype=np.float32)[None]
        for factor in (1, 10, 1):
            self.engine._recognizer.run.return_value = [factor * vector]
            self.engine.set_source(self.img)
            expected = vector / np.linalg.norm(vector)
            np.testing.assert_allclose(self.engine._latent, expected, atol=1e-6)

    def test_mirror_uses_aligned_photo_only_and_clears_on_failure(self):
        base = np.eye(1, 512, dtype=np.float32)
        mirror = np.roll(base, 1) * .436 + base * .9
        self.engine._encode_photo = Mock(side_effect=[base, mirror] * 5 + [base, -base])
        self.img[:, :48] = 90
        self.engine.set_source(self.img)
        first, second, left, left_flip, right, right_flip, *extra = self.engine._encode_photo.call_args_list
        self.engine._locate.assert_called_once()
        np.testing.assert_array_equal(second.args[0], first.args[0][:, ::-1])
        for plain, flipped in ((left, left_flip), (right, right_flip)):
            np.testing.assert_array_equal(flipped.args[0], plain.args[0][:, ::-1])
        np.testing.assert_array_equal(left.args[0][:, :-8], first.args[0][:, 8:])
        np.testing.assert_array_equal(right.args[0][:, 8:], first.args[0][:, :-8])
        self.assertEqual(len(extra), 4)
        for offset, primary in [(0, left), (2, right)]:
            plain, flip = extra[offset:offset + 2]
            np.testing.assert_array_equal(flip.args[0], plain.args[0][:, ::-1])
            self.assertFalse(np.array_equal(plain.args[0], primary.args[0]))
        self.assertEqual(set(self.engine._turn_views), {-1, 1})
        self.assertIsNotNone(self.engine._profile_latent)
        self.assertGreater(self.engine._profile_latent[0, 1], .1)
        self.assertGreater(self.engine._front_support, 0.)
        self.engine.set_source(self.img)
        self.assertEqual(self.engine._front_support, 0.)
        self.assertIsNone(self.engine._profile_latent)
        self.assertFalse(self.engine._turn_views)
        np.testing.assert_array_equal(self.engine._latent, base)
        self.engine._profile_latent = mirror
        self.engine._turn_views = {1: mirror}
        self.engine._front_support = .85
        self.engine._beard_limit, self.engine._chin_level = .9, .65
        self.engine._stubble = object()
        self.engine._locate.side_effect = ValueError("unusable")
        with self.assertRaises(ValueError):
            self.engine.set_source(self.img)
        self.assertIsNone(self.engine._latent)
        self.assertIsNone(self.engine._profile_latent)
        self.assertFalse(self.engine._turn_views)
        self.assertEqual((self.engine._beard_limit, self.engine._chin_level), (0., 0.))
        self.assertIsNone(self.engine._stubble)
        self.assertEqual(self.engine._front_support, 0.)

    def test_turn_reference_is_directional_and_does_not_reencode_live_frames(self):
        base = np.eye(1, 512, dtype=np.float32)
        left = base * .96 + np.roll(base, 1) * .28
        right = base * .96 + np.roll(base, 2) * .28
        encode = Mock(side_effect=[base, base] + [left, left, right, right] * 2)
        self.engine._encode_photo = encode
        self.engine.set_source(self.img)
        for sign, index in [(-1, 1), (1, 2)]:
            anchors = _ARC.copy()
            anchors[2, 0] += sign * 16
            view = self.engine._turn_reference(anchors, 1.42)
            self.assertAlmostEqual(float(np.linalg.norm(view)), 1, places=6)
            self.assertGreater(view[0, index], .15)
            self.assertEqual(view[0, 3-index], 0)
            np.testing.assert_array_equal(self.engine._turn_reference(anchors, 1.24), base)
            ramp = np.concatenate([self.engine._turn_reference(anchors, g)
                                   for g in np.linspace(1.23, 1.41, 91)])
            self.assertTrue((np.diff(ramp[:, index]) >= 0).all())
            self.assertLess(np.linalg.norm(np.diff(ramp, axis=0), axis=1).max(), .005)
            np.testing.assert_allclose(np.linalg.norm(ramp, axis=1), 1, atol=1e-6)
            self.engine.reset_tracking()
            self.assertIs(self.engine._turn_reference(anchors, 1.42), view)
        self.assertEqual(encode.call_count, 10)

    def test_additional_view_requires_same_side_agreement(self):
        base = np.eye(1, 512, dtype=np.float32)
        offset = np.roll(base, 1)
        plain = .96 * base + .28 * offset
        good = .8 * base + .6 * offset
        # Both faces agree with their own reflections and with the centre,
        # but the second contradicts the existing view for this direction.
        opposite = .8 * base - .6 * offset
        self.engine._encode_photo = Mock(side_effect=[base, base] + [plain] * 4 +
                                             [good, good, opposite, opposite])
        self.engine.set_source(self.img)
        left, right = (self.engine._turn_views[k] for k in (-1, 1))
        self.assertGreater(left[0, 1], right[0, 1] + .08)
        self.assertAlmostEqual(float(np.linalg.norm(left)), 1, places=6)
        expected = .75 * plain + .25 * base
        np.testing.assert_allclose(right, expected / np.linalg.norm(expected), atol=1e-6)
        np.testing.assert_array_equal(self.engine._latent, base)

    def test_optional_view_failure_keeps_both_verified_views(self):
        base = np.eye(1, 512, dtype=np.float32)
        self.engine._encode_photo = Mock(side_effect=[base] * 6 + [ValueError("extra"), base, -base])
        with self.assertLogs("studio.swap", level="WARNING"):
            self.engine.set_source(self.img)
        self.assertEqual(set(self.engine._turn_views), {-1, 1})
        for view in self.engine._turn_views.values():
            np.testing.assert_array_equal(view, base)

    def test_disagreeing_or_unavailable_offsets_fall_back_to_aligned_photo(self):
        base = np.eye(1, 512, dtype=np.float32)
        other = np.roll(base, 1)
        self.engine._encode_photo = Mock(side_effect=[base, base, base, -base, other, other])
        self.engine.set_source(self.img)
        self.assertFalse(self.engine._turn_views)
        for shift in (-16, 16):
            anchors = _ARC.copy()
            anchors[2, 0] += shift
            np.testing.assert_array_equal(self.engine._turn_reference(anchors, 1.42), base)
        self.engine._encode_photo = Mock(side_effect=[base, base, ValueError("offset unavailable")])
        with self.assertLogs("studio.swap", level="WARNING"):
            self.engine.set_source(self.img)
        self.assertFalse(self.engine._turn_views)
        np.testing.assert_array_equal(self.engine._profile_latent, base)

    def test_nose_reference_without_mesh_resets_on_replacement_failure(self):
        self.engine._mesh = None
        self.engine._encode_photo = Mock(return_value=np.eye(1, 512, dtype=np.float32))
        self.img[:] = (110, 130, 158)
        self.img[66:79, 59:70, 2] += 10
        self.engine.set_source(self.img)
        self.assertAlmostEqual(self.engine._nose_tone, 10.)
        self.engine._locate.side_effect = ValueError("no face")
        with self.assertRaises(ValueError):
            self.engine.set_source(self.img)
        self.assertIsNone(self.engine._nose_tone)

    @patch("studio.swap.expression.measure")
    @patch("studio.swap.expression.photo_tone")
    def test_only_the_current_photo_sets_lip_light(self, tone, measure):
        self.engine._mesh = Mock()
        self.engine._encode_photo = Mock(return_value=np.eye(1, 512, dtype=np.float32))
        tone.return_value = (.60, .77)
        self.engine.set_source(self.img)
        self.assertEqual(self.engine._lip_tone, tone.return_value)
        self.engine._locate.assert_called_once()
        self.assertEqual(measure.call_args.args[1].shape, (128, 128, 3))
        measure.side_effect = RuntimeError("optional mesh failed")
        with self.assertLogs("studio.swap", level="WARNING"):
            self.engine.set_source(self.img)
        self.assertIsNone(self.engine._lip_tone)
        self.assertIsNotNone(self.engine._latent)
        self.engine._lip_tone = (.55, .65)
        self.engine._locate.side_effect = ValueError("no face")
        with self.assertRaises(ValueError):
            self.engine.set_source(self.img)
        self.assertIsNone(self.engine._lip_tone)

    def test_optional_second_encoding_cannot_disable_a_valid_photo(self):
        base = np.eye(1, 512, dtype=np.float32)
        self.engine._encode_photo = Mock(side_effect=[base, ValueError("invalid mirror")])
        with self.assertLogs("studio.swap", level="WARNING"):
            self.engine.set_source(self.img)
        self.assertIsNone(self.engine._profile_latent)
        np.testing.assert_array_equal(_reference_input(self.engine._latent, None, 1.25),
                                      base * 1.25)

    def test_turn_conditioning_preserves_front_dtype_and_resets_immediately(self):
        for dtype in (np.float16, np.float32):
            base = np.eye(1, 512, dtype=dtype)
            profile = np.roll(base, 1).astype(np.float32) * .28 + base * .96
            results = [_reference_input(base, profile, g) for g in np.linspace(1., 1.42, 85).tolist()]
            self.assertTrue(all(r.dtype == dtype for r in results))
            self.assertLess(max(np.linalg.norm(v-u) for u,v in zip(results, results[1:])), .02)
            self.assertAlmostEqual(float(np.linalg.norm(results[-1])), 1.52, places=2)
            np.testing.assert_array_equal(_reference_input(base, profile, 1.), base)
            np.testing.assert_array_equal(base, results[0])

    def test_profile_gain_is_symmetric_bounded_and_continuous(self):
        for sign in (1, -1):
            anchors = _ARC.copy()
            gains = []
            for span in range(36, 8, -1):
                anchors[0, 0], anchors[1, 0] = 64 - span / 2, 64 + span / 2
                anchors[2, 0] = 64
                self.assertEqual(_reference_gain(anchors), 1)
                anchors[2, 0] += 16 * sign
                gains.append(_reference_gain(anchors))
            self.assertAlmostEqual(gains[-1], 1.25)
            self.assertTrue(np.all(np.diff(gains) >= 0))
            self.assertLess(max(np.diff(gains)), 0.026)

    def test_steady_profile_dampens_small_gain_changes_without_delaying_turns(self):
        profile = np.float32([[55, 52], [73, 52], [80, 71], [61, 93], [72, 93]])
        target = _reference_gain(profile, 1.42)
        for jitter in (-.012, .012):
            prior = target + jitter
            value = _reference_gain(profile, prior)
            self.assertLess(abs(value - prior), .005)
            self.assertLess(abs(value - target), abs(jitter))
        self.assertEqual(_reference_gain(profile, 1.42), target)
        self.assertEqual(_reference_gain(profile, target + .035), target)
        self.assertAlmostEqual(_reference_gain(profile, 1.28), 1.325)
        self.assertEqual(_reference_gain(_ARC + [8, 0], 1.42), 1.)

    def test_stationary_narrow_profiles_dampen_reference_without_blending_pixels(self):
        from studio.swap import _steady_profile_gain

        crop = np.full((128, 128, 3), 126, np.uint8)
        old_gray = crop[:, :, 0].copy()
        for sign in (-1, 1):
            points = np.float32([[59, 52], [69, 52], [64 + 13 * sign, 71], [59, 93], [69, 93]])
            previous = SimpleNamespace(gain=1.333, rendered=points, gray=old_gray)
            moved = points.copy()
            moved[2, 0] -= 1.2 * sign
            raw = _reference_gain(moved, previous.gain)
            filtered = _steady_profile_gain(previous, crop, moved, raw)
            self.assertLess(abs(filtered - previous.gain), .012)
            self.assertLess(raw, filtered)
            self.assertLess(filtered, previous.gain)
            blink = crop.copy()
            blink[42:54] = 40
            blink[86:103] = 55
            self.assertEqual(_steady_profile_gain(previous, blink, moved, raw), filtered)
            for level in (121, 131):
                lit = np.full_like(crop, level)
                self.assertEqual(_steady_profile_gain(previous, lit, moved, raw), filtered)
                self.assertTrue((lit == level).all())
        self.assertTrue((crop == 126).all() and (old_gray == 126).all())

    def test_narrow_profile_gain_outlier_uses_current_motion_evidence(self):
        from studio.swap import _steady_profile_gain

        crop = np.full((128, 128, 3), 126, np.uint8)
        points = np.float32([[59, 52], [69, 52], [77, 71], [59, 93], [69, 93]])
        previous = SimpleNamespace(gain=1.415, rendered=points, gray=crop[:, :, 0].copy(), rigid=1.)
        measured = 1.283
        value = _steady_profile_gain(previous, crop, points, measured)
        self.assertLess(abs(previous.gain - value), .012)
        self.assertLess(value, previous.gain)
        previous.rigid = 0.
        self.assertEqual(_steady_profile_gain(previous, crop, points, measured), measured)
        previous.rigid = 1.
        crop[56:82, 48:84] = 91
        self.assertEqual(_steady_profile_gain(previous, crop, points, measured), measured)

    def test_reference_releases_on_turn_or_mismatch(self):
        from studio.swap import _steady_profile_gain

        crop = np.full((128, 128, 3), 126, np.uint8)
        points = np.float32([[59, 52], [69, 52], [77, 71], [59, 93], [69, 93]])
        previous = SimpleNamespace(gain=1.333, rendered=None, anchors=points, gray=crop[:, :, 0].copy())
        other, widening = points.copy(), points.copy()
        other[2, 0] = 51
        widening[1, 0] = 78
        for view in (other, widening, _ARC + [8, 0]):
            self.assertEqual(_steady_profile_gain(previous, crop, view, 1.27), 1.27)
        self.assertEqual(_steady_profile_gain(previous, crop, points, 1.), 1.)
        previous.gain = 1.42
        self.assertEqual(_steady_profile_gain(previous, crop, points, 1.26), 1.26)
        crop[57:81, 52:80] = 138
        self.assertEqual(_steady_profile_gain(previous, crop, points, 1.37), 1.37)

    def test_profile_gain_pulse_needs_rigid_motion_and_a_stationary_bridge(self):
        from studio.swap import _steady_profile_gain

        crop = np.full((128, 128, 3), 128, np.uint8)
        for side in (-1, 1):
            points = np.float32([[55, 52], [72, 52], [64 + side * 16, 71], [58, 93], [70, 93]])
            previous = SimpleNamespace(gain=1.34, rendered=points, gray=crop[:, :, 0].copy(), rigid=1.)
            result = _steady_profile_gain(previous, crop, points, 1.369)
            self.assertGreater(result, previous.gain)
            self.assertLess(result, 1.353)
            # A new turn, an unrelated patch, or a normal ramp must pass
            # through unchanged even with high confidence in translation.
            changed = crop.copy()
            changed[60:74, 64:72] = 160
            self.assertEqual(_steady_profile_gain(previous, changed, points, 1.369), 1.369)
            other = points.copy()
            other[2, 0] = 64 - side * 16
            self.assertEqual(_steady_profile_gain(previous, crop, other, 1.369), 1.369)
            for value in (1.345, 1.39, 1.25):
                self.assertEqual(_steady_profile_gain(previous, crop, points, value), value)
            previous.rigid = 0.
            self.assertEqual(_steady_profile_gain(previous, crop, points, 1.369), 1.369)

    def test_profile_strength_ramps_up_only_for_a_sustained_turn(self):
        for sign in (1, -1):
            profile = np.float32([[58, 52], [70, 52], [64 + 16 * sign, 71], [61, 93], [72, 93]])
            gains = [1.0]
            for _ in range(14):
                gains.append(_reference_gain(profile, gains[-1]))
            self.assertTrue(np.all(np.diff(gains) >= 0))
            self.assertLessEqual(max(np.diff(gains)), 0.045001)
            self.assertAlmostEqual(gains[-1], 1.42)
            self.assertEqual(_reference_gain(_ARC + [8, 0], gains[-1]), 1)
            self.assertEqual(_reference_gain(profile), 1.25)

    def test_oblique_photo_blend_is_smooth_and_requires_both_pose_cues(self):
        from studio.swap import _oblique_view

        def direction(width, nose, side, angle=1.08):
            points = np.float32([[64-width/2, 52], [64+width/2, 52], [64+nose, 71]])
            return _oblique_view(points, angle, {side: object()})

        for side in (-1, 1):
            self.assertEqual(direction(24, -14*side, side), 1.08)
            self.assertEqual(direction(34, 14*side, side), 1.08)
            self.assertEqual(direction(17, 10*side, side), 1.08)
            self.assertEqual(direction(-1, 14*side, side), 1.08)
            self.assertEqual(direction(18, 15*side, side, 1.41), 1.41)
            self.assertGreater(direction(26, 14*side, side), 1.29)
            self.assertLess(direction(12, 14*side, side), 1.36)
            for sequence in (
                [direction(w, 14*side, side, 1.20) for w in np.linspace(34, 12, 221)],
                [direction(20, x*side, side, 1.20) for x in np.linspace(10, 15, 101)],
            ):
                self.assertGreaterEqual(np.min(np.diff(sequence)), 0)
                self.assertLess(np.max(np.diff(sequence)), .006)

    def test_oblique_view_is_local_and_preserves_strength_and_tracking(self):
        for side in (-1, 1):
            base = np.eye(1, 512, dtype=np.float32)
            view = .96 * base + .28 * np.roll(base, 1)
            self.engine._profile_latent = self.engine._latent = base
            self.engine._turn_views = {side: view}
            self.engine._swapper.run.return_value = [np.full((1, 3, 128, 128), .62, np.float32)]
            half = np.float32([[51, 52], [77, 52], [64 + 14*side, 71], [55, 93], [75, 93]])
            self.engine.reset_tracking()
            for a in (half, _ARC + [8, 0]):
                with patch.object(self.engine, "_live_alignment", return_value=(a, self.img, np.eye(2, 3))):
                    self.assertIsNotNone(self.engine.process(self.img))
                value = self.engine._swapper.run.call_args.args[1]["person"]
                self.assertEqual(self.engine._registration.turn_lead, 0)
                self.assertAlmostEqual(np.linalg.norm(value), _reference_gain(a), places=5)
                if a is half:
                    self.assertGreater(value[0, 1], 0)
                    self.assertLess(value[0, 1], view[0, 1])
                else:
                    np.testing.assert_array_equal(value, base)

    def test_fast_turn_uses_matching_view_without_a_jump_in_strength(self):
        from studio.swap import _turn_direction

        for dtype in (np.float16, np.float32):
            base = np.eye(1, 512, dtype=dtype)
            view = base.astype(np.float32) * .96 + np.roll(base, 1).astype(np.float32) * .28
            for side in (-1, 1):
                profile = np.float32([[58, 52], [70, 52], [64 + side * 16, 71], [61, 93], [72, 93]])
                old = profile.copy()
                old[:2, 0] = [51, 77]
                prev = SimpleNamespace(rendered=old, gain=1.09, turn_lead=0.)
                gain = _reference_gain(profile, prev.gain)
                angle = _turn_direction(profile, prev, gain, {side: view})
                self.assertAlmostEqual(angle, 1.42)
                value = _reference_input(base, view, gain, direction=angle)
                self.assertEqual(value.dtype, dtype)
                np.testing.assert_allclose(value, view * gain, atol=.001)
                self.assertAlmostEqual(float(np.linalg.norm(value.astype(np.float32))), gain, places=3)
                self.assertLess(np.linalg.norm(value), np.linalg.norm(_reference_input(base, view, angle)))

    def test_no_direction_lead_for_unverified_reversing_or_stationary_turns(self):
        from studio.swap import _turn_direction

        profile = np.float32([[58, 52], [70, 52], [80, 71], [61, 93], [72, 93]])
        front = _ARC + [8, 0]
        other = profile.copy()
        other[2, 0] = 48
        for prior, now, key, gain in [(profile, profile, -1, 1.2), (profile, front, 1, 1.0),
                                      (other, profile, 1, 1.2), (front, profile, 1, 1.2),
                                      (profile, profile, 1, 1.17), (profile, profile, 1, 1.14)]:
            prev = SimpleNamespace(rendered=prior, gain=1.155, turn_lead=0.)
            self.assertEqual(_turn_direction(now, prev, gain, {key: self.engine._latent}), gain)

    def test_fast_turn_changes_only_photo_direction_and_never_carries_back_to_front(self):
        base = np.eye(1, 512, dtype=np.float32)
        view = .96 * base + .28 * np.roll(base, 1)
        self.engine._profile_latent = self.engine._latent = base
        self.engine._turn_views = {1: view}
        self.engine._swapper.run.return_value = [np.full((1, 3, 128, 128), .62, np.float32)]
        half = np.float32([[51, 52], [77, 52], [75, 71], [61, 93], [72, 93]])
        side = np.float32([[58, 52], [70, 52], [80, 71], [61, 93], [72, 93]])
        for points, expected in [(half, base), (side, view), (_ARC + [8, 0], base)]:
            with patch.object(self.engine, "_live_alignment", return_value=(points, self.img, np.eye(2, 3))):
                self.assertIsNotNone(self.engine.process(self.img))
            actual = self.engine._swapper.run.call_args.args[1]["person"]
            gain = self.engine._registration.gain
            self.assertLess(gain, 1.2)
            np.testing.assert_allclose(actual, expected * gain, atol=1e-6)
        self.assertEqual(gain, 1.)

    def test_settling_in_profile_does_not_drop_the_direction_for_one_frame(self):
        from studio.swap import _turn_direction

        side = np.float32([[58, 52], [70, 52], [80, 71], [61, 93], [72, 93]])
        prev = SimpleNamespace(rendered=side, gain=1.254, turn_lead=.166)
        views = {1: self.engine._latent, -1: self.engine._latent}
        for gain in (1.254, 1.262, 1.286, 1.299):
            self.assertAlmostEqual(_turn_direction(side, prev, gain, views), 1.42)
        # A real reversal drops the lead even if both sides were verified.
        reverse = side.copy()
        reverse[2, 0] = 48
        self.assertEqual(_turn_direction(reverse, prev, 1.286, views), 1.286)
        returning = side.copy()
        returning[2, 0] = 75
        self.assertEqual(_turn_direction(returning, prev, 1.25, views), 1.25)
        prev.turn_lead = 0.
        self.assertEqual(_turn_direction(side, prev, 1.266, views), 1.266)

    def test_new_detection_does_not_inherit_the_previous_profile_strength(self):
        profile = np.float32([[58, 52], [70, 52], [80, 71], [61, 93], [72, 93]])
        aligned = profile, self.img, np.eye(2, 3)
        self.engine._swapper.run.return_value = [np.full((1, 3, 128, 128), 0.62, np.float32)]
        with patch.object(self.engine, '_live_alignment', return_value=aligned) as detect:
            for gain in (1.25, 1.295):
                self.assertIsNotNone(self.engine.process(self.img))
                self.assertAlmostEqual(self.engine._registration.gain, gain)
                np.testing.assert_allclose(self.engine._swapper.run.call_args.args[1]['person'],
                                           self.engine._latent * gain, atol=1e-6)
            detect.side_effect = ValueError('多张人脸')
            self.assertIsNone(self.engine.process(self.img))
            detect.side_effect = None
            self.assertIsNotNone(self.engine.process(self.img))
            self.assertAlmostEqual(self.engine._registration.gain, 1.25)
            self.engine._registration.stamp -= 1
            self.assertIsNotNone(self.engine.process(self.img))
            self.assertAlmostEqual(self.engine._registration.gain, 1.25)

    def test_start_and_reentry_use_only_the_verified_side_of_the_current_pose(self):
        self.engine._latent = np.eye(1, 512, dtype=np.float32)
        self.engine._profile_latent = self.engine._latent
        self.engine._turn_views = {1: self.engine._latent}
        self.engine._swapper.run.return_value = [np.full((1, 3, 128, 128), .62, np.float32)]
        for side, expected in [(1, 1.42), (-1, 1.25), (1, 1.42), (0, 1.)]:
            profile = np.float32([[58, 52], [70, 52], [64 + side * 16, 71], [61, 93], [72, 93]])
            with patch.object(self.engine, "_live_alignment", return_value=(profile, self.img, np.eye(2, 3))):
                self.assertIsNotNone(self.engine.process(self.img))
                self.assertAlmostEqual(self.engine._registration.gain, expected)
            with patch.object(self.engine, "_live_alignment", side_effect=ValueError("out of view")):
                self.assertIsNone(self.engine.process(self.img))
                self.assertIsNone(self.engine._registration)

    def test_no_missing_model_is_silently_ignored(self):
        with TemporaryDirectory() as root:
            with self.assertRaisesRegex(FileNotFoundError, "det_10g"):
                SwapEngine(root)

    @patch("studio.swap.ort.get_available_providers")
    def test_device(self, available):
        available.return_value = ["DmlExecutionProvider", "CPUExecutionProvider"]
        self.assertEqual(_choose_provider("auto"), "DirectML")
        self.assertEqual(_choose_provider("cpu"), "CPU")
        with self.assertRaises(ValueError):
            _choose_provider("CUDA")

    def test_alignment(self):
        rot = np.array([[0.0, 1.2], [-1.2, 0.0]])
        observed = _ARC @ rot + [136, 24]
        _, m = _align(self.img, observed, 112)
        np.testing.assert_allclose(observed @ m[:, :2].T + m[:, 2], _ARC, atol=1e-4)
        with self.assertRaises(ValueError):
            _align(self.img, np.zeros((5, 2)), 112)

    def test_duplicate_anchors_and_multiple_faces(self):
        s = [np.zeros((128, 1), np.float32) for _ in range(3)]
        boxes = [np.full((128, 4), 1.2, np.float32) for _ in range(3)]
        kp = [np.zeros((128, 10), np.float32) for _ in range(3)]
        outputs = s + boxes + kp
        with self.assertRaisesRegex(ValueError, "没有检测"):
            _landmarks(outputs, 64)
        s[0][18:20] = 0.9
        np.testing.assert_array_equal(_landmarks(outputs, 64), np.full((5, 2), 8))
        s[0][108] = 0.91
        with self.assertRaisesRegex(ValueError, "多张"):
            _landmarks(outputs, 64)

    def test_mask_smooth_edges_and_bgr(self):
        alpha = _soft_alpha()
        self.assertEqual(alpha[64, 64], 255)
        self.assertFalse(alpha[[0, -1]].any() or alpha[:, [0, -1]].any())
        fake = np.zeros((1, 3, 128, 128), np.float32)
        fake[:, 0] = 1
        self.engine._swapper.run.return_value = [fake]
        out = self.engine.process(self.img)
        self.assertIsNotNone(out)
        np.testing.assert_array_equal(out[64, 64], [0, 0, 255])
        np.testing.assert_array_equal(out[0], self.img[0])
        self.assertTrue((self.img == 32).all())

    def test_local_tone_correction_and_taper(self):
        face = np.full_like(self.img, (120, 148, 170))
        crop = np.full_like(face, (146, 164, 185))
        crop[:, 64:] = (104, 131, 145)
        toned, mask = _match_light(face, crop)
        for x in (40, 88):
            self.assertLess(cv2.norm(toned[70, x], crop[70, x]), cv2.norm(face[70, x], crop[70, x]) / 2)
        for x, y in ((46, 52), (82, 52), (64, 71), (50, 92), (78, 92)):
            self.assertEqual(mask[y, x], 255)
        self.assertFalse(mask[:, :19].any())
        self.assertFalse(mask[110:, 32].any())
        self.assertFalse(mask[:10].any())
        crop[:, :32] = 7
        _, occluded = _match_light(face, crop)
        self.assertLess(occluded[65, 26], mask[65, 26])

    def test_texture_limited_to_skin(self):
        gray = np.indices((128, 128)).sum(axis=0) % 2
        original = np.repeat((118 + 14 * gray)[:, :, None], 3, axis=2).astype(np.uint8)
        patch = np.full_like(self.img, 145)
        detail = _grain_detail(original, np.eye(2, 3), (128, 128))
        out = cv2.add(patch, detail, dtype=cv2.CV_8U)
        self.assertLessEqual(cv2.norm(out, patch, cv2.NORM_INF), 7)
        self.assertGreater(np.std(out[66:80, 37:48]), 2)
        for x, y in ((46, 52), (82, 52), (64, 71), (64, 92)):
            np.testing.assert_array_equal(out[y, x], patch[y, x])

    def test_super_resolution_failure_preserves_swap_and_missing_face_guard(self):
        self.engine._restorer = Mock()
        self.engine._restorer.run.return_value = [np.full((1, 3, 512, 512), np.nan, np.float32)]
        self.engine._swapper.run.return_value = [np.full((1, 3, 128, 128), 0.6, np.float32)]
        with self.assertLogs("studio.swap", level="WARNING"):
            result = self.engine.process(self.img)
        self.assertFalse(self.engine.enhancing)
        self.assertIsNotNone(result)
        self.assertGreater(result[64, 64, 0], 120)
        self.engine._locate.side_effect = ValueError("多张人脸")
        self.assertIsNone(self.engine.process(self.img))

    def test_enlarged_patch_and_original_share_pixel_centres(self):
        scaled = np.zeros((128, 128, 3), np.uint8)
        cv2.circle(scaled, (54, 59), 6, (255, 255, 255), -1)
        enlarged = cv2.resize(scaled, (512, 512), interpolation=cv2.INTER_CUBIC)
        img = np.zeros((384, 384, 3), dtype=np.uint8)
        a = np.eye(2, 3) / 3
        low = _composite(img, scaled, a)
        high = _composite(img, enlarged, a)
        def centre(frame):
            m = cv2.moments(frame[:, :, 0])
            return [m["m10"] / m["m00"], m["m01"] / m["m00"]]
        np.testing.assert_allclose(centre(low), centre(high), atol=0.1)

    def test_cropping_empty_edges_preserves_interpolation_and_grain(self):
        rng = np.random.default_rng(65)
        frame = rng.integers(0, 256, (375, 520, 3), dtype=np.uint8)
        alpha = _soft_alpha()
        # The smaller warp initially spans 200px, just above the grain
        # threshold. Trimming its far edge must not turn off the filter.
        for matrix in (np.array([[.65, 0, -75], [0, .65, -52]]),
                       np.array([[.42, .28, -68], [-.28, .42, 49]])):
            bg = _background(frame, matrix, alpha)
            self.assertIsNotNone(bg.detail)
            for side in (128, 512):
                face = rng.integers(0, 256, (side, side, 3), dtype=np.uint8)
                with patch("studio.swap.cv2.boundingRect",
                           side_effect=lambda m: (0, 0, m.shape[1], m.shape[0])):
                    full = _composite(frame, face, matrix, alpha)
                np.testing.assert_array_equal(_composite(frame, face, matrix, alpha), full)
        with self.assertRaisesRegex(ValueError, "未成功替换"):
            _composite(frame, face, matrix, np.zeros_like(alpha))

    def test_same_frame_background_is_exact_for_both_output_resolutions(self):
        rng = np.random.default_rng(59)
        frame = rng.integers(0, 256, (363, 512, 3), dtype=np.uint8)
        before = frame.copy()
        alpha = rng.integers(0, 256, (128, 128), dtype=np.uint8)
        with ThreadPoolExecutor(2) as pool:
            for matrix in (np.eye(2, 3), np.array([[.4, .06, -55], [-.06, .4, 15]])):
                prepared = pool.submit(_background, frame, matrix, alpha)
                for size in (512, 128, 512):
                    face = rng.integers(0, 256, (size, size, 3), dtype=np.uint8)
                    expected = _composite(frame, face, matrix, alpha)
                    out = _composite(frame, face, matrix, alpha, prepared=prepared)
                    np.testing.assert_array_equal(out, expected)
                    self.assertFalse(np.shares_memory(out, frame))
        np.testing.assert_array_equal(frame, before)

    def test_three_quarter_eye_and_generated_mesh_share_one_session_in_order(self):
        from threading import Event

        anchors = np.float32([[50, 51], [77, 51], [76, 72], [52, 91], [74, 91]])
        points = np.zeros((478, 2), np.float32)
        self.engine._live_alignment = Mock(return_value=(anchors, self.img, np.eye(2, 3)))
        self.engine._mesh = Mock()
        self.engine._restorer = Mock()
        self.engine._restorer.run.return_value = [np.full((1, 3, 512, 512), .67, np.float32)]
        events = []
        ready, started = Event(), Event()

        def measure(net, crop):
            events.append("live" if crop is self.img else "generated")
            return points

        def side(*args):
            events.append("eye")
            ready.set()
            started.wait(1)
            events.append("done")

        def swap(*args):
            if not ready.wait(1):
                raise RuntimeError("Profile measurement did not start")
            started.set()
            return [np.full((1, 3, 128, 128), .6, np.float32)]

        self.engine._swapper.run.side_effect = swap
        with ThreadPoolExecutor(2) as pool:
            self.engine._workers = pool
            with (patch("studio.swap.expression.measure", side_effect=measure),
                  patch("studio.swap.expression.profile_eye", side_effect=side)):
                self.assertIsNotNone(self.engine.process(self.img))
        self.assertTrue(self.engine.enhancing)
        self.assertIsNotNone(self.engine._mesh)
        self.assertEqual(events, ["live", "eye", "done", "generated"])

    def test_balanced_profile_mesh_overlaps_one_swap_only(self):
        from threading import Event

        self.engine._mesh = Mock()
        anchors = np.float32([[57, 51], [70, 51], [79, 72], [58, 91], [69, 91]])
        self.engine._live_alignment = Mock(return_value=(anchors, self.img, np.eye(2, 3)))
        ready, started = Event(), Event()

        def measure(*args):
            ready.set()
            started.wait(1)

        def swap(*args):
            if not ready.wait(1):
                raise RuntimeError("Profile measurement did not start")
            started.set()
            return [np.full((1, 3, 128, 128), .6, np.float32)]

        self.engine._swapper.run.side_effect = swap
        with ThreadPoolExecutor(2) as pool:
            self.engine._workers = pool
            with patch("studio.swap.expression.profile_eye", side_effect=measure) as eye:
                self.assertIsNotNone(self.engine.process(self.img))
                eye.assert_called_once()
            with patch("studio.swap.expression.profile_eye", side_effect=RuntimeError("mesh failed")):
                with self.assertLogs("studio.swap", level="WARNING"):
                    self.assertIsNotNone(self.engine.process(self.img))
                self.assertIsNotNone(self.engine._mesh)

    def test_balanced_profile_mesh_settled_even_if_swap_fails(self):
        from concurrent.futures import Future

        self.engine._mesh = Mock()
        self.engine._workers = Mock()
        pending = Future()
        self.engine._workers.submit.return_value = pending
        anchors = np.float32([[57, 51], [70, 51], [79, 72], [58, 91], [69, 91]])
        self.engine._live_alignment = Mock(return_value=(anchors, self.img, np.eye(2, 3)))
        self.engine._swapper.run.side_effect = RuntimeError("swap failed")
        with patch("studio.swap.wait", side_effect=lambda tasks: tasks[0].set_result(None)):
            self.assertIsNone(self.engine.process(self.img))
        self.assertTrue(pending.done())
        self.assertIsNone(self.engine._registration)
        self.assertFalse(self.engine.tracking_miss)

    def test_parallel_background_failure_drops_frame_and_clears_registration(self):
        self.engine._restorer = Mock()
        self.engine._restorer.run.return_value = [np.full((1, 3, 512, 512), .65, np.float32)]
        self.engine._swapper.run.return_value = [np.full((1, 3, 128, 128), .6, np.float32)]
        with ThreadPoolExecutor(2) as pool:
            self.engine._workers = pool
            self.assertIsNotNone(self.engine.process(self.img))
            self.assertIsNotNone(self.engine._registration)
            with patch("studio.swap._background", side_effect=RuntimeError("invalid field")):
                self.assertIsNone(self.engine.process(self.img))
            self.assertIsNone(self.engine._registration)
            self.assertFalse(self.engine.tracking_miss)
            self.assertIsNotNone(self.engine.process(self.img))

    def test_optional_expression_failure_keeps_only_the_synthesized_face(self):
        self.engine._swapper.run.return_value = [np.full((1, 3, 128, 128), 0.62, np.float32)]
        baseline = self.engine.process(self.img)
        self.assertFalse(np.array_equal(baseline, self.img))
        for pool in (None, ThreadPoolExecutor(2)):
            with self.subTest(pool=pool):
                self.engine.reset_tracking()
                self.engine._workers = pool
                self.engine._mesh = Mock()
                self.engine._mesh.run.side_effect = RuntimeError("optional measurement failed")
                with self.assertLogs("studio.swap", level="WARNING"):
                    output = self.engine.process(self.img)
                self.assertIsNone(self.engine._mesh)
                self.assertIsNone(self.engine._registration.residual)
                np.testing.assert_array_equal(output, baseline)
                if pool is not None:
                    pool.shutdown()

    @patch("studio.swap.expression.retarget")
    @patch("studio.swap.expression.measure")
    def test_expression_state_expires_on_miss_pause_and_source_change(self, measure, render):
        self.engine._mesh = Mock()
        self.engine._swapper.run.return_value = [np.full((1, 3, 128, 128), 0.62, np.float32)]
        offset = (np.full((5, 2), 0.3, np.float32), 0.8)
        measure.return_value = np.zeros((478, 2), np.float32)
        self.engine._lip_tone = (.65, .74)
        render.side_effect = lambda face, *args, photo, mesh: (face, offset)
        for history in (None, offset):
            self.assertIsNotNone(self.engine.process(self.img))
            self.assertIs(render.call_args.args[-1], history)
            self.assertIs(render.call_args.kwargs["mesh"], self.engine._mesh)
            self.assertEqual(render.call_args.kwargs["photo"], self.engine._lip_tone)
        self.engine._registration.stamp -= 1
        self.assertIsNotNone(self.engine.process(self.img))
        self.assertIsNone(render.call_args.args[-1])
        self.engine._locate.side_effect = ValueError("多张人脸")
        self.assertIsNone(self.engine.process(self.img))
        self.assertIsNone(self.engine._registration)
        self.assertEqual(measure.call_count, 6)
        self.engine._locate.side_effect = None
        self.assertIsNotNone(self.engine.process(self.img))
        self.assertIsNone(render.call_args.args[-1])
        self.engine._locate.side_effect = ValueError("无法识别照片")
        with self.assertRaises(ValueError):
            self.engine.set_source(self.img)
        self.assertIsNone(self.engine._registration)
        self.assertIsNone(self.engine.process(self.img))

    @patch("studio.swap.expression.profile_blink")
    @patch("studio.swap.expression.retarget")
    @patch("studio.swap.expression.measure", return_value=np.zeros((478, 2), np.float32))
    def test_inference_delay_does_not_split_one_frames_tracking_state(self, measure, render, blink):
        self.engine._mesh = Mock()
        offset = (np.full((5, 2), 0.3, np.float32), 0.8)
        render.side_effect = lambda face, *args, **kwargs: (face, offset)
        blink.side_effect = lambda mesh, crop, face, *args, **kwargs: face
        clock = Mock()
        clock.monotonic.return_value = 1.

        def infer(*args):
            clock.monotonic.return_value += .020
            return [np.full((1, 3, 128, 128), .62, np.float32)]

        self.engine._swapper.run.side_effect = infer
        with patch("studio.motion.time", clock), patch("studio.swap.time", clock):
            self.assertIsNotNone(self.engine.process(self.img))
            for delay, expected in ((.449, offset), (.451, None)):
                self.engine._registration.lid_gaps = [.22]
                clock.monotonic.return_value += delay
                self.assertIsNotNone(self.engine.process(self.img))
                self.assertIs(render.call_args.args[-1], expected)
                self.assertEqual(blink.call_args.kwargs["history"], [.22] if expected else [])
                self.assertEqual(self.engine._registration.stamp, clock.monotonic.return_value)

    def test_measurement_cannot_override_invalid_swap(self):
        self.engine._mesh = Mock()
        self.engine._swapper.run.return_value = [np.full((1, 3, 128, 128), np.nan)]
        with patch("studio.swap.expression.measure", return_value=None), patch("studio.swap.expression.retarget") as render:
            self.assertIsNone(self.engine.process(self.img))
            self.assertIsNone(self.engine._registration)
            render.assert_not_called()

    @patch("studio.swap.expression.measure", return_value=np.zeros((478, 2), np.float32))
    @patch("studio.swap.expression.speech_input")
    def test_generator_echoing_modified_or_original_input_stays_hidden(self, prepare, measure):
        self.engine._mesh = Mock()
        altered = self.img.copy()
        altered[85:100, 54:76] = 96
        prepare.return_value = altered
        for echo in (altered, self.img):
            with self.subTest(conditioned=echo is altered):
                self.engine._swapper.run.return_value = [cv2.dnn.blobFromImage(echo, 1/255, swapRB=True)]
                self.assertIsNone(self.engine.process(self.img))
                self.assertIn("未成功替换", self.engine.status)
                self.assertIsNone(self.engine._registration)

    def test_failures_never_pass_an_original_frame(self):
        self.engine._swapper.run.side_effect = [
            RuntimeError("model error"),
            [np.full((1, 3, 128, 128), np.nan)],
            [np.full((1, 3, 128, 128), 32 / 255)],
        ]
        for _ in range(3):
            self.assertIsNone(self.engine.process(self.img))
        self.engine._locate.side_effect = ValueError("不可用")
        self.assertIsNone(self.engine.process(self.img))
        with self.assertRaises(ValueError):
            self.engine.set_source(self.img)
        self.engine._locate.side_effect = None
        self.assertIsNone(self.engine._latent)
        self.assertIsNone(self.engine.process(self.img))


# Reuse an installation's existing weights without copying them into the checkout.
_MODEL_DIR = Path(os.getenv("AIYINGXIANG_TEST_MODELS") or
                  Path(__file__).resolve().parents[1] / "runtime" / "models")


@unittest.skipUnless(
    all(
        (_MODEL_DIR / name).is_file()
        for name in ("det_10g.onnx", "w600k_r50.onnx", "inswapper_128_fp16.onnx")
    ),
    "No local ONNX weights",
)
class InferenceTests(unittest.TestCase):
    def test_inference_avoids_camera(self):
        engine = SwapEngine(_MODEL_DIR)
        frame = _portrait(0)
        engine.set_source(_portrait(1))
        out = engine.process(frame)
        self.assertIsNotNone(out, engine.status)
        self.assertEqual(out.shape, frame.shape)
        self.assertGreater(cv2.norm(out, frame, cv2.NORM_L1), 1000)
        self.assertIsNone(engine.process(np.hstack([frame[:, 160:480]] * 2)))
        self.assertIn("多张", engine.status)
        self.assertIsNone(engine.process(np.zeros_like(frame)))


if __name__ == "__main__":
    unittest.main()
