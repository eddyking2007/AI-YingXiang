"""Deterministic registration and side-view safety checks without a camera."""

from unittest import TestCase
from unittest.mock import Mock, patch

import cv2
import numpy as np

from studio.motion import Registration, match_exposure, side_view
from studio.swap import DetectionMiss, SwapEngine, _ARC, _align


class MotionTests(TestCase):
    def setUp(self):
        rng = np.random.default_rng(1234)
        gray = cv2.GaussianBlur(rng.integers(0, 256, (128, 128), np.uint8), (5, 5), 1)
        self.crop = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        self.points = _ARC + np.float32([8, 0])
        self.unit = np.eye(2, 3)
        self.shape = (720, 1280, 3)
        self.history = Registration.remember(self.crop, self.points, self.unit, self.shape)

    def test_correct_small_detector_noise_without_delaying_a_pan(self):
        # Actual motion of +160 px, already observed by the current detector.
        # Its measurement also contains an unwanted 1 px error in each axis.
        noisy = self.unit.copy()
        noisy[:, 2] = [-161, 1]
        current = cv2.warpAffine(self.crop, np.array([[1., 0, -1], [0, 1., 1]]), (128, 128))
        corrected = self.history.refine(current, self.points - noisy[:, 2], noisy, self.shape)
        expected = self.points + [160, 0]
        np.testing.assert_allclose(expected @ corrected[:, :2].T + corrected[:, 2], self.points, atol=0.16)

    def test_rigid_motion_rejects_grid_jitter_even_on_a_large_pan(self):
        # The same pattern follows a large pan. Only the measured face
        # centre changes by another two aligned pixels.
        matrix = np.float64([[1, 0, -162], [0, 1, 0]])
        current = cv2.warpAffine(self.crop, self.unit + [[0, 0, -2], [0, 0, 0]], (128, 128))
        observed = self.points + [162, 0]
        refined = self.history.refine(current, observed, matrix, self.shape)
        self.assertGreater(self.history.rigid, .95)
        projected = (self.points + [160, 0]) @ refined[:, :2].T + refined[:, 2]
        np.testing.assert_allclose(projected, self.points, atol=.18)
        fresh = self.points + [1, 0]
        stable = self.history.render_anchors(fresh)
        np.testing.assert_allclose(stable, self.points + [.25, 0], atol=.05)
        np.testing.assert_equal(self.history.anchors, self.points)
        np.testing.assert_equal(self.history.render_anchors(self.points + 6), self.points + 6)

    def test_blink_speech_or_light_change_releases_extra_smoothing(self):
        for x, y in [(46, 52), (82, 52), (64, 72), (64, 91)]:
            current = self.crop.copy()
            current[y-4:y+4, x-6:x+6] = 0
            self.history.rigid = 1.
            self.history.refine(current, self.points, self.unit, self.shape)
            self.assertEqual(self.history.rigid, 0)
            fresh = self.points + [1, 0]
            self.assertIs(self.history.render_anchors(fresh), fresh)

    def test_global_exposure_change_keeps_motion_without_changing_render_pixels(self):
        before = self.history.gray.copy()
        for ratio in (.96, 1.04):
            now = cv2.convertScaleAbs(self.crop, alpha=ratio)
            unchanged = now.copy()
            self.history = Registration.remember(self.crop, self.points, self.unit, self.shape)
            self.assertIsNotNone(self.history.refine(now, self.points, self.unit, self.shape))
            self.assertGreater(self.history.rigid, .95)
            np.testing.assert_array_equal(now, unchanged)
            np.testing.assert_array_equal(self.history.gray, before)
            memory = Registration.remember(now, self.points, self.unit, self.shape)
            np.testing.assert_array_equal(memory.gray, unchanged[:, :, 0])

    def test_exposure_matching_rejects_a_flash_darkness_and_local_changes(self):
        old = self.history.gray
        for gain in (.72, 1., 1.35):
            new = cv2.convertScaleAbs(old, alpha=gain)
            self.assertIs(match_exposure(old, new), new)
        dark = np.full_like(old, 44)
        self.assertIs(match_exposure(dark - 2, dark), dark)
        blink = cv2.convertScaleAbs(old, alpha=1.035)
        blink[49:55, 40:52] = 40
        side = old.copy()
        side[:, :64] += 9
        for changed in (blink, side):
            self.assertIs(match_exposure(old, changed), changed)
            self.history.refine(cv2.cvtColor(changed, cv2.COLOR_GRAY2BGR), self.points,
                                self.unit, self.shape)
            self.assertEqual(self.history.rigid, 0)

    def test_lighting_with_an_edge_crossing_a_detector_block(self):
        rng = np.random.default_rng(123)
        _, x = np.indices((128, 128))
        texture = cv2.GaussianBlur(rng.normal(0, 100, x.shape), (13, 13), 1.5)
        old = np.clip(texture + np.where(x < 57, 90, 180), 0, 255).astype(np.uint8)
        matrix = self.unit.copy()
        matrix[:, 2] = (2, -1)
        for ratio in (1.03, .97):
            shifted = cv2.warpAffine(old, matrix, (128, 128))
            noisy = shifted * ratio + rng.normal(0, 1.1, old.shape)
            current = np.clip(noisy.round(), 0, 255).astype(np.uint8)
            # The block test alone rejects both. Aligned neighbourhoods
            # agree once the position of the bright edge is factored out.
            self.assertIs(match_exposure(old, current), current)
            history = Registration.remember(cv2.cvtColor(old, cv2.COLOR_GRAY2BGR),
                                            self.points, self.unit, self.shape)
            crop = cv2.cvtColor(current, cv2.COLOR_GRAY2BGR)
            correction = history.refine(crop, self.points, matrix, self.shape)
            self.assertGreater(history.rigid, .9)
            points = self.points @ correction[:, :2].T + correction[:, 2]
            np.testing.assert_allclose(points, self.points, atol=.22)
            np.testing.assert_array_equal(current, crop[:, :, 0])
            for cx, cy in ((44, 53), (82, 53), (65, 71), (68, 91)):
                changed = crop.copy()
                changed[cy-4:cy+4, cx-6:cx+6] = 19
                history.refine(changed, self.points, matrix, self.shape)
                self.assertEqual(history.rigid, 0.)

    def test_conflicting_exposure_alignment_cannot_override_fresh_motion(self):
        from studio.motion import _aligned_exposure

        old = self.history.gray
        first = self.unit.copy()
        first[:, 2] = [2, 0]
        old = old.copy()
        old[:, 94:96] = 215
        current = cv2.warpAffine(cv2.convertScaleAbs(old, alpha=1.03), first, (128, 128))
        with patch("studio.motion._registration", side_effect=[(first, .1, .3), (self.unit, .1, .3)]) as fit:
            self.assertIsNone(_aligned_exposure(old, current, 2.))
            self.assertEqual(fit.call_count, 2)

    def test_subpixel_step_reduces_roll_and_zoom_error_without_following_a_blink(self):
        from studio.motion import _refine_similarity

        raw = np.random.default_rng(1400).integers(0, 256, (128, 128), np.uint8)
        gray = cv2.GaussianBlur(raw, (13, 13), 2.4)
        true = cv2.getRotationMatrix2D((64, 72), 2.3, 1.03)
        true[:, 2] += [1.1, -.6]
        current = cv2.warpAffine(gray, true, (128, 128))
        guess = cv2.getRotationMatrix2D((64, 72), 2.1, 1.026)
        guess[:, 2] += [.9, -.5]
        result, confidence = _refine_similarity(gray, current, guess)
        self.assertGreater(confidence, .9)
        delta = result - true
        error = self.points @ delta[:, :2].T + delta[:, 2]
        self.assertLess(np.max(np.linalg.norm(error, axis=1)), .06)
        current[48:57, 50:62] -= 17
        self.assertEqual(_refine_similarity(gray, current, guess)[1], 0)

    def test_subpixel_fit_rejects_singular_or_excessive_steps(self):
        from studio.motion import _refine_similarity

        flat = np.full((128, 128), 100, np.uint8)
        self.assertEqual(_refine_similarity(flat, flat, self.unit)[1], 0)
        with patch("studio.motion.cv2.solve", return_value=(True, np.float32([.1, 0, .02, 0]))):
            self.assertEqual(_refine_similarity(self.history.gray, self.history.gray, self.unit)[1], 0)

    def test_narrow_profile_needs_observed_motion_to_explain_all_five_points(self):
        raw = np.random.default_rng(1400).integers(0, 256, (128, 128), np.uint8)
        old = cv2.cvtColor(cv2.GaussianBlur(raw, (13, 13), 2.4), cv2.COLOR_GRAY2BGR)
        points = np.float32([[54, 51], [67, 51], [76, 72], [56, 92], [66, 92]])
        for shift, drift, acceptable in [(2.3, 2., True), (0., 4.3, False), (2.3, 3.1, False)]:
            history = Registration.remember(old, points, self.unit, self.shape)
            move = self.unit.copy()
            move[0, 2] = shift
            now = cv2.warpAffine(old, move, (128, 128))
            observed = points + [shift, 0.]
            observed[2, 0] += drift
            result = history.refine(now, observed, self.unit, self.shape, now=history.stamp + .08)
            if acceptable:
                self.assertIsNotNone(result)
                self.assertAlmostEqual(result[0, 2], -shift, delta=.25)
            else:
                self.assertIsNone(result)
                self.assertEqual(history.rigid, 0.)

    def test_dim_eye_retains_only_valid_same_side_confidence(self):
        from studio.motion import DimEye

        self.history.rigid = 1.
        self.history.dim_eye = (0, .28, .9)
        steady = DimEye(self.history)
        self.assertAlmostEqual(steady.observe(0, .27, .1), .844)
        self.assertEqual(steady.sample[:2], (0, .27))
        # A pause in evidence must not keep a retry alive.
        for stopped in (DimEye(None), DimEye(self.history)):
            self.assertEqual(stopped.observe(0, .27, 0.), 0.)
            self.assertIsNone(stopped.sample)
        self.assertIsNone(DimEye(self.history).sample)
        self.assertEqual(DimEye(self.history).observe(1, .27, .1), .1)
        self.assertEqual(DimEye(self.history).observe(0, .37, .1), .1)
        self.history.rigid = .5
        self.assertEqual(DimEye(self.history).observe(0, .27, .1), .1)

    def test_dim_eye_gaze_damps_noise_but_not_a_glance_or_reentry(self):
        from studio.motion import DimEye

        self.history.rigid = 1.
        self.history.dim_eye = (0, .28, .9)
        self.history.dim_position = .42
        self.assertAlmostEqual(DimEye(self.history).gaze(0, .28, .47), .429)
        for side, gap, position in [(0, .28, .7), (1, .28, .47), (0, .34, .47)]:
            self.assertEqual(DimEye(self.history).gaze(side, gap, position), position)
        self.assertIsNone(DimEye(self.history).position)
        self.history.rigid = .2
        self.assertEqual(DimEye(self.history).gaze(0, .28, .47), .47)
        self.assertEqual(DimEye(None).gaze(0, .28, .47), .47)

    def test_previous_render_anchor_is_only_used_with_fresh_support(self):
        self.history.rendered = self.points + [1, 0]
        self.history.refine(self.crop, self.points, self.unit, self.shape)
        np.testing.assert_allclose(self.history.render_anchors(self.points),
                                   self.points + [.75, 0], atol=.02)
        self.history.stamp -= 1
        self.assertIsNone(self.history.refine(self.crop, self.points, self.unit, self.shape))
        self.assertIs(self.history.render_anchors(self.points), self.points)

    def test_detector_roll_can_exceed_translation_limit_during_a_real_pan(self):
        # The image itself moved by 80px. Only the detector's choice of
        # orientation was wrong. The pan must survive the correction.
        for degrees in (-6.5, 6.5):
            matrix = cv2.getRotationMatrix2D((64, 72), degrees, 1.)
            current = cv2.warpAffine(self.crop, matrix, (128, 128))
            matrix[:, 2] -= matrix[:, 0] * 80
            inv = cv2.invertAffineTransform(matrix)
            observed = self.points @ inv[:, :2].T + inv[:, 2]
            corrected = self.history.refine(current, observed, matrix, self.shape)
            self.assertIsNotNone(corrected)
            result = (self.points + [80, 0]) @ corrected[:, :2].T + corrected[:, 2]
            self.assertLess(np.linalg.norm(result - self.points, axis=1).max(), 1.4)

    def test_large_roll_needs_coherent_flow_and_lips(self):
        roll = cv2.getRotationMatrix2D((64, 72), -7, 1.)
        for motion, scatter, lip_error in (
                (roll, .81, 1), (roll, .1, 10),
                (cv2.getRotationMatrix2D((64, 72), -13, 1.), .15, 2),
                (np.float32([[1, 0, 3.3], [0, 1, 0]]), .15, 2)):
            with patch("studio.motion._registration", return_value=(motion, scatter, lip_error)):
                self.assertIsNone(self.history.refine(self.crop, self.points, self.unit, self.shape))

    def test_subpixel_track_scatter_needs_both_eyes_and_mouth_to_agree(self):
        from studio.motion import _rigid_support

        old = self.history.gray
        self.assertGreater(_rigid_support(old, old, self.unit, .47, .5, 3.8), .70)
        self.assertEqual(_rigid_support(old, old, self.unit, .59, .5, 3.8), 0.)
        self.assertEqual(_rigid_support(old, old, self.unit, .47, 2., 3.8), 0.)
        for x in (43, 77):
            blink = old.copy()
            blink[48:54, x:x+10] = 20
            self.assertEqual(_rigid_support(old, blink, self.unit, .47, .5, 3.8), 0.)

    def test_abrupt_expression_or_view_change_uses_only_current_geometry(self):
        lip = self.crop.copy()
        lip[85:100, 48:80] = 16
        self.assertIsNone(self.history.refine(lip, self.points, self.unit, self.shape))
        turned = self.points.copy()
        turned[2] += [7, 1]
        self.assertIsNone(self.history.refine(self.crop, turned, self.unit, self.shape))
        self.assertIsNone(self.history.refine(np.zeros_like(lip), self.points, self.unit, self.shape))

    def test_stale_or_different_resolution_never_tracks(self):
        with patch("studio.motion._registration") as flow:
            self.assertIsNone(self.history.refine(self.crop, self.points, self.unit, (480, 640, 3)))
            self.history.stamp -= 2
            self.assertIsNone(self.history.refine(self.crop, self.points, self.unit, self.shape))
            flow.assert_not_called()

    def test_flow_error_can_fall_back_to_valid_current_detection(self):
        with patch("studio.motion.cv2.calcOpticalFlowPyrLK", side_effect=cv2.error()):
            self.assertIsNone(self.history.refine(self.crop, self.points, self.unit, self.shape))

    def test_miss_multiple_people_bad_inference_and_bad_photo_clear_state(self):
        engine = SwapEngine.__new__(SwapEngine)
        engine._live_side = 416
        engine._latent = object()
        for error in (DetectionMiss("失检"), ValueError("多人"), RuntimeError("推理错误")):
            engine._registration = self.history
            engine._locate = Mock(side_effect=error)
            self.assertIsNone(engine.process(self.crop))
            self.assertIsNone(engine._registration)
        engine._registration = self.history
        engine._locate = Mock(side_effect=ValueError("照片无效"))
        with self.assertRaises(ValueError):
            engine.set_source(self.crop)
        self.assertIsNone(engine._registration)
        self.assertIsNone(engine._latent)

    def test_hold_on_a_miss_needs_detail_near_the_previous_face(self):
        engine = SwapEngine.__new__(SwapEngine)
        engine._live_side = 320
        engine._latent = object()
        engine._locate = Mock(side_effect=DetectionMiss("失检"))
        matrix = np.float32([[1, 0, -128], [0, 1, -48]])
        frame = np.full((240, 384, 3), 127, np.uint8)
        moved = cv2.GaussianBlur(self.crop, (5, 5), 1) + 8
        history = Registration.remember(self.crop, self.points + (128, 48), matrix, frame.shape)
        matrix[:, 2] = 0
        # Content elsewhere in the image cannot justify a frozen preview.
        frame[:128, :128] = self.crop
        for patch, hold in ((self.crop, True), (moved, True), (self.crop[::-1], False),
                            (np.full_like(self.crop, 125), False)):
            frame[58:186, 116:244] = patch
            engine._registration = history
            self.assertIsNone(engine.process(frame))
            self.assertEqual(engine.tracking_miss, hold)
            self.assertIsNone(engine._registration)
        self.assertFalse(Registration.remember(
            self.crop * 0, self.points, self.unit, frame.shape).lost_detail(moved))

    def test_yaw_allowed_in_live_frame_but_not_reference_photo(self):
        points = np.float32([[61, 51], [72, 52], [52, 72], [64, 92], [71, 93]])
        for p in (points, points[[1, 0, 2, 4, 3]] * [-1, 1] + [128, 0]):
            _align(self.crop, p, 128)
            with self.assertRaises(DetectionMiss):
                _align(self.crop, p, 112)

    def test_collapsed_or_crossed_landmarks_fail_closed(self):
        p = np.float32([[-3, -21], [8, -20], [-12, 0], [0, 20], [7, 21]])
        self.assertTrue(side_view(p))
        for index, location in ((1, (2, -20)), (2, (-12, 12)), (2, (12, 0)),
                                (4, (-7, 21)), (4, (7, 27)), (1, (8, -13))):
            invalid = p.copy()
            invalid[index] = location
            self.assertFalse(side_view(invalid))
