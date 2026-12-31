# SPDX-License-Identifier: AGPL-3.0-only
"""Moving synthetic textures only. No face model or camera is needed."""

from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import cv2
import numpy as np

from studio import temporal


class TemporalTests(TestCase):
    def setUp(self):
        rng = np.random.default_rng(741)
        self.gray = cv2.GaussianBlur(rng.integers(64, 178, (128, 128), np.uint8), (3, 3), .65)
        self.face = cv2.merge((self.gray - 9, self.gray, self.gray + 12))

    def prior(self, image=None, rigid=0.):
        source = self.face if image is None else image
        result, tone = temporal.stabilize(source, self.gray, None)
        self.assertIs(result, source)
        self.assertEqual(tone.ndim, 2)
        self.assertLess(tone.size, self.gray.size // 4)
        return SimpleNamespace(gray=self.gray.copy(), tone=tone, rigid=rigid)

    def test_one_frame_brightness_jump_keeps_current_colour_and_edges(self):
        for scale in (1, 4):
            face = cv2.resize(self.face, (128 * scale,) * 2, interpolation=cv2.INTER_NEAREST)
            previous = self.prior(face)
            current = face + 8
            result, _ = temporal.stabilize(current, self.gray, previous)
            delta = current.astype(int) - result
            center = delta[40*scale:88*scale, 40*scale:88*scale]
            self.assertGreater(center.mean(), 4)
            self.assertLessEqual(np.abs(delta).max(), 7)
            np.testing.assert_array_equal(delta[:, :, 0], delta[:, :, 1])
            np.testing.assert_array_equal(delta[:, :, 0], delta[:, :, 2])
            np.testing.assert_array_equal(result[:20*scale], current[:20*scale])
            np.testing.assert_array_equal(current, face + 8)

    def test_tone_follows_the_input_pan_without_an_extra_image(self):
        old = self.face.copy()
        old[45:82, 50:72] += 20
        prior = self.prior(old)
        current = np.roll(old, 5, axis=1)
        gray = np.roll(self.gray, 5, axis=1)
        result, _ = temporal.stabilize(current, gray, prior)
        # A screen-fixed correction would leave bright and dark trails.
        self.assertLess(cv2.absdiff(result, current)[52:74, 46:86].mean(), .25)

    def test_translation_of_a_shared_texture_does_not_invent_detail(self):
        previous = self.prior()
        for shift in (-7, -4, -1, 1, 4, 7):
            gray = np.roll(self.gray, shift, axis=1)
            frame = np.roll(self.face, shift, axis=1)
            result, _ = temporal.stabilize(frame, gray, previous)
            np.testing.assert_array_equal(result[36:92, 36:92], frame[36:92, 36:92])

    def test_local_flash_is_reduced_without_leaving_a_trail(self):
        y, x = np.mgrid[:128, :128].astype(np.float32)
        spot = np.exp(-((x - 57)**2 + (y - 47)**2) / 50)
        current = self.face + np.rint(spot * 9).astype(np.uint8)[:, :, None]
        center = np.s_[45:50, 55:60]
        last = self.prior(rigid=1.)
        response = []
        for image in [current] + [self.face] * 12:
            output, tone = temporal.stabilize(image, self.gray, last)
            last = SimpleNamespace(gray=self.gray, rigid=1., tone=tone)
            response.append(cv2.absdiff(output, self.face)[center].mean())
        self.assertLess(response[0], 4.)
        self.assertLess(max(response[1:]), 3.)
        self.assertEqual(response[-1], 0.)

    def test_alternating_shadow_follows_a_pan_without_flashing_at_full_contrast(self):
        y, x = np.mgrid[:128, :128].astype(np.float32)
        for radius in (4, 6, 8):
            previous = self.prior()
            samples = []
            for j in range(12):
                # The texture moves one pixel per frame. Only the
                # synthetic shadow reverses sign on alternating frames.
                camera = np.roll(self.gray, j, axis=1)
                expected = np.roll(self.face, j, axis=1)
                spot = np.exp(-((x-48-j)**2 + (y-67)**2) / radius**2)
                bias = np.rint(spot*8*(-1)**j).astype(int)
                current = (expected.astype(int) + bias[..., None]).astype(np.uint8)
                result, tone = temporal.stabilize(current, camera, previous, turn=1.)
                _, frontal = temporal.stabilize(current, camera, previous)
                np.testing.assert_array_equal(tone, frontal)
                previous = SimpleNamespace(gray=camera, rigid=0., tone=tone)
                samples.append((result.astype(np.float32)-expected)[spot > .7].mean())
                self.assertLessEqual(cv2.norm(result, current, cv2.NORM_INF), 7.)
            self.assertLess(np.abs(np.diff(samples)).mean(), 4.5)

    def test_temporal_detail_and_contrast_cannot_fill_an_unmatched_patch(self):
        prior = self.prior()
        confidence = np.ones((44, 44), np.float32)
        confidence[16:28, 16:28] = 0.
        current = self.face + 8
        expected = temporal.stabilize(current, self.gray, None)[1]
        with patch.object(temporal, "_track", return_value=(temporal._XY, confidence)):
            result, history = temporal.stabilize(current, self.gray, prior)
        np.testing.assert_array_equal(result[56:72, 56:72], current[56:72, 56:72])
        np.testing.assert_array_equal(history[16:28, 16:28], expected[16:28, 16:28])
        self.assertLess(result[38:46, 38:46].mean(), current[38:46, 38:46].mean())

    def test_not_even_an_extreme_previous_correction_can_accumulate_in_history(self):
        prior = self.prior()
        prior.tone[5:39, 5:39] += 16
        gray = self.gray + 1
        current = self.face + 2
        expected = temporal.stabilize(current, gray, None)[1]
        result, history = temporal.stabilize(current, gray, prior)
        self.assertLessEqual(np.max(abs(history - expected)), 7.)
        self.assertLessEqual(cv2.norm(result, current, cv2.NORM_INF), 7.)
        self.assertGreater(np.max(history - expected), 3.)

    def test_opening_mouth_is_not_filled_from_a_static_cheek(self):
        prior = self.prior()
        gray = self.gray.copy()
        gray[84:98, 48:80] -= 52
        current = self.face + 8
        current[84:98, 48:80] -= 49
        result, _ = temporal.stabilize(current, gray, prior)
        np.testing.assert_array_equal(result[87:95, 52:76], current[87:95, 52:76])
        self.assertLess(result[48:64, 48:80].mean(), current[48:64, 48:80].mean())

    def test_local_expression_cannot_become_a_persistent_brightness_offset(self):
        current = self.face + 8
        last = self.prior()
        for _ in range(16):
            result, tone = temporal.stabilize(current, self.gray, last)
            last = SimpleNamespace(gray=self.gray, tone=tone, rigid=1.)
        np.testing.assert_array_equal(result, current)

    def test_real_exposure_step_on_a_rigid_face_does_not_lag(self):
        previous = self.prior(rigid=.98)
        current = self.face + 12
        gray = self.gray + 4
        with patch.object(temporal, "_track", side_effect=AssertionError("should use current tone")):
            result, tone = temporal.stabilize(current, gray, previous)
        self.assertIs(result, current)
        np.testing.assert_array_equal(tone, temporal.stabilize(current, gray, None)[1])

    def test_cut_untextured_view_and_track_failure_reset_adjustment(self):
        current = self.face + 9
        for gray in (self.gray + 55, np.full_like(self.gray, 122), self.gray):
            with self.subTest(mean=gray.mean()):
                previous = self.prior()
                if gray is self.gray:
                    self.enterContext(patch.object(temporal, "_track", side_effect=cv2.error()))
                result, field = temporal.stabilize(current, gray, previous)
                self.assertIs(result, current)
                np.testing.assert_array_equal(field, temporal.stabilize(current, gray, None)[1])

    def test_lost_tracks_have_undefined_errors_and_cannot_influence_the_return_trip(self):
        def failed(_source, _dest, points, _unused, **kwargs):
            self.assertTrue(np.isfinite(points).all())
            shape = points.shape[:2]
            return (np.full_like(points, np.nan), np.zeros(shape, np.uint8),
                    np.full(shape, np.nan, np.float32))

        previous = self.prior()
        current = self.face + 8
        with patch.object(cv2, "calcOpticalFlowPyrLK", failed), np.errstate(all="raise"):
            result, field = temporal.stabilize(current, self.gray, previous)
        self.assertIs(result, current)
        self.assertTrue(np.isfinite(field).all())

    def test_reversed_track_must_land_back_on_its_own_location(self):
        def inconsistent(_source, _dest, points, _unused, **kwargs):
            shape = points.shape[:2]
            return points + 3, np.ones(shape, np.uint8), np.zeros(shape, np.float32)

        previous = self.prior()
        current = self.face + 8
        with patch.object(cv2, "calcOpticalFlowPyrLK", inconsistent):
            result, _ = temporal.stabilize(current, self.gray, previous)
        self.assertIs(result, current)
