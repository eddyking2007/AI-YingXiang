"""Synthetic turns, detector-grid changes and profile lighting. No hardware."""

from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import cv2
import numpy as np

from studio import profile, swap
from studio.motion import Registration, _aligned_exposure
from studio.swap import _reference_gain, _reference_input, _turn_direction, _turn_strength


def pose(width, offset):
    return np.float32([[64 - width / 2, 52], [64 + width / 2, 52], [64 + offset, 70],
                       [59, 93], [69, 93]])


class ProfileReturnTests(TestCase):
    def setUp(self):
        self.frame = np.full((720, 1280, 3), 120, np.uint8)
        self.primary = np.float32([[157, 235], [177, 235], [137, 280], [159, 335], [175, 335]])
        self.narrow = self.primary.copy()
        self.narrow[:2, 0] = [163, 171]
        detail = self.primary.copy()
        detail[:2, 0] = [151, 183]
        self.main = np.zeros((1, 15), np.float32)
        self.main[0, [0, 1, 2, 3, 14]] = [52, 86, 90, 165, .92]
        check = self.check = profile.ProfileCheck.__new__(profile.ProfileCheck)
        check.detector = Mock()
        check.detector.getScoreThreshold.return_value = .60
        check.detector.detect.return_value = None, self.main
        check._sample_pair = Mock(return_value=(profile.agree(self.primary, detail), (detail, detail)))
        check.confirm = Mock(return_value=self.primary)

    def locate(self, *, shifted=False):
        engine = swap.SwapEngine.__new__(swap.SwapEngine)
        engine._profile = self.check
        engine._live_side = swap._LIVE_GPU
        last = self.primary if shifted else swap._NarrowEyes(self.narrow)
        engine._locate = Mock(side_effect=[self.primary, self.primary, last])
        return engine._locate_live(self.frame)

    def test_two_confirmed_insets_recheck_the_whole_field_before_rendering(self):
        self.frame[:] = np.random.default_rng(45).integers(80, 160, self.frame.shape, dtype=np.uint8)
        with patch.object(swap, 'foreground', return_value=None):
            points, _, _ = self.locate(shifted=True)
        np.testing.assert_allclose(points[:2, 0], [155, 179])
        self.assertTrue(self.check._sample_pair.call_args.kwargs['midscale'])
        sizes = self.check.detector.setInputSize.call_args_list
        self.assertEqual([c.args[0] for c in sizes], [(768, 432), (640, 360)])
        self.frame[203:266, 151:208] = 90
        with self.assertRaises(swap.ObscuredFace):
            self.locate(shifted=True)

    def test_distant_face_only_visible_on_second_grid_vetoes_recovery(self):
        other = self.main.copy()
        other[0, [0, 2, 3, 14]] = [470, 18, 23, .08]
        self.check.detector.detect.side_effect = [(None, self.main), (None, np.vstack((self.main, other)))]
        with self.assertRaisesRegex(ValueError, '单人'):
            self.locate(shifted=True)
        self.check.detector.setScoreThreshold.assert_called_with(.60)

    def test_narrow_hint_preserves_eye_centre_while_using_finer_spacing(self):
        p = self.primary
        detail = p.copy()
        detail[:2, 0] = [155, 179]
        self.check._sample_pair.return_value = profile.agree(p, detail), (detail, detail)
        mean = (2 * p + detail) / 3
        with self.assertRaises(swap.DetectionMiss):
            swap._align(self.frame, mean, 128)
        points = self.check.refine_return(self.frame, p, self.narrow, p, p, both_insets=True)
        swap._align(self.frame, points, 128)
        np.testing.assert_allclose(points[:2].mean(0), mean[:2].mean(0))
        np.testing.assert_array_equal(points[2:], mean[2:])
        self.assertLess(points[1, 0] - points[0, 0], 24)
        self.assertEqual(self.check.detector.detect.call_count, 2)

    def test_only_close_live_hints_allow_sampling_from_both_insets(self):
        p = self.primary
        inset = p + [4, 0]
        for distance, expected in ((2, p + [2, 0]), (7, p)):
            self.check.refine_return(self.frame, p, p + [distance, 0], p, inset, both_insets=True)
            np.testing.assert_array_equal(self.check._sample_pair.call_args.args[1], expected)
        self.assertEqual(self.check._sample_pair.call_count, 2)

    def test_centred_sampling_cannot_overrule_an_original_visible_eye_conflict(self):
        p = self.primary
        detail = p.copy()
        detail[1, 0] += 13
        anchor = p + [2, 0]
        self.assertIsNone(profile.agree(p, detail))
        result = profile.agree(anchor, detail)
        self.assertIsNotNone(result)
        self.check._sample_pair.return_value = result, (detail, detail)
        self.assertIsNone(self.check.refine_return(self.frame, p, anchor, p, p + [4, 0], both_insets=True))
        self.check.detector.detect.assert_not_called()

    def test_no_extra_sampling_after_success_missing_or_disputed_observations(self):
        wide = self.primary.copy()
        wide[:2, 0] = [155, 179]
        self.check.confirm.side_effect = [self.primary, wide]
        np.testing.assert_array_equal(self.locate(shifted=True)[0], wide)
        for gap in range(3):
            observations = [self.primary] * 3
            observations[gap] = None
            self.check.confirm.side_effect = observations
            with self.assertRaises(swap.DetectionMiss):
                self.locate(shifted=True)
        self.check._sample_pair.assert_not_called()
        self.check.detector.detect.assert_not_called()

    def test_reconfirmed_view_passes_ordinary_geometry_and_foreground_checks(self):
        with patch.object(swap, 'foreground', return_value=None):
            points, _, _ = self.locate()
        np.testing.assert_allclose(points[:2, 0], [155.5, 178.5])
        self.assertTrue(self.check._sample_pair.call_args.kwargs['detail'])
        self.check.detector.setInputSize.assert_called_with((768, 432))
        with patch.object(swap, 'foreground', return_value=object()), self.assertRaises(swap._NarrowEyes):
            self.locate()

    def test_no_recovery_after_missing_confirmation_or_failed_detail(self):
        self.check.confirm.side_effect = [None, self.primary]
        with self.assertRaises(swap._NarrowEyes):
            self.locate()
        self.check._sample_pair.assert_not_called()
        self.check.confirm.side_effect = None
        _, pair = self.check._sample_pair.return_value
        self.check._sample_pair.return_value = None, pair
        with self.assertRaises(swap._NarrowEyes):
            self.locate()
        self.check.detector.detect.assert_not_called()

    def test_no_second_attempt_for_clipped_or_interior_rejections(self):
        for dx in (-60, 60):
            p = self.primary + [dx, 0]
            self.assertIsNone(self.check.refine_return(self.frame, p, self.narrow + [dx, 0], p, p))
        self.check._sample_pair.assert_not_called()

    def test_weak_distant_person_missing_or_misplaced_main_face_prevent_return(self):
        distant = self.main.copy()
        distant[0, [0, 2, 3, 14]] = [580, 16, 22, .10]
        misplaced = self.main.copy()
        misplaced[0, 0] = 400
        for rows in (None, misplaced, np.vstack((self.main, distant)), np.vstack((self.main, misplaced))):
            self.check.detector.detect.return_value = None, rows
            with self.assertRaises(ValueError) as result:
                self.locate()
            self.assertNotIsInstance(result.exception, (swap.DetectionMiss, swap._NarrowEyes))
            self.check.detector.setScoreThreshold.assert_called_with(.60)
        self.check.detector.detect.side_effect = RuntimeError('detector')
        with self.assertRaises(RuntimeError):
            self.locate()
        self.check.detector.setScoreThreshold.assert_called_with(.60)


class TurnTests(TestCase):
    def test_conditioning_requires_both_a_turn_and_moving_facial_detail(self):
        gray = np.full((128, 128), 110, np.uint8)
        motion = np.repeat(gray[..., None], 3, axis=2)
        motion[61:81, 43:64] += 28
        for sign in (-1, 1):
            previous = SimpleNamespace(gray=gray, anchors=pose(32, sign * 8), rigid=0.)
            now = pose(36, 0)
            self.assertAlmostEqual(_turn_strength(previous, now, motion, 1.), .1)
            self.assertEqual(_turn_strength(previous, now, motion + 12, 1.23), 0.)
            self.assertEqual(_turn_strength(previous, now, np.full_like(motion, 180), 1.), 0.)
            self.assertEqual(_turn_strength(previous, pose(33, sign * 7), motion, 1.), 0.)
            self.assertEqual(_turn_strength(previous, pose(18, sign * 11), motion, 1.), 0.)
            self.assertEqual(_turn_strength(previous, pose(36, -sign * 11), motion, 1.), 0.)
            self.assertEqual(_turn_strength(None, now, motion, 1.), 0.)
            previous.rigid = 1.
            self.assertEqual(_turn_strength(previous, now, motion, 1.), 0.)
            np.testing.assert_array_equal(gray, 110)

    def test_return_does_not_carry_strength_or_respond_to_lids_and_lips_alone(self):
        gray = np.full((128, 128), 110, np.uint8)
        crop = np.repeat(gray[..., None], 3, axis=2)
        crop[40:60] = 40
        crop[82:100] = 220
        prior = SimpleNamespace(gray=gray, anchors=pose(26, 12), rigid=0.)
        now = pose(34, 6)
        self.assertEqual(_turn_strength(prior, now, crop, 1.), 0.)
        crop[63:77, 50:58] += 60
        values = [_turn_strength(prior, now, crop, gain) for gain in (1., 1.12, 1.18, 1.22)]
        self.assertGreater(values[0], 0.)
        self.assertTrue(all(a > b for a, b in zip(values, values[1:])))
        self.assertEqual(_turn_strength(prior, prior.anchors, crop, 1.), 0.)

    def test_rapid_return_eases_the_verified_view_but_not_its_strength(self):
        base = np.float32([[1., 0.]])
        view = np.float32([[.96, .28]])
        for side in (-1, 1):
            previous = SimpleNamespace(rendered=pose(14, side * 14), gain=1.34, turn_lead=.06)
            angle = _turn_direction(pose(24, side * 13), previous, 1.17, {side: view})
            self.assertGreater(angle, 1.20)
            self.assertLess(angle, 1.40)
            value = _reference_input(base, view, 1.17, direction=angle)
            self.assertAlmostEqual(float(np.linalg.norm(value)), 1.17, places=5)
            self.assertGreater(value[0, 1], 0)
            self.assertLess(value[0, 1], view[0, 1] * 1.17)

    def test_return_requires_current_side_evidence_and_a_verified_photo(self):
        previous = SimpleNamespace(rendered=pose(14, 14), gain=1.34, turn_lead=.06)
        for width, offset, key in ((24, -14, -1), (24, 14, -1), (24, 9, 1), (28, 13, 1),
                                   (36, 0, 1)):
            now = pose(width, offset)
            gain = _reference_gain(now, previous.gain)
            self.assertEqual(_turn_direction(now, previous, gain, {key: object()}), gain)

    def test_widening_eyes_in_deep_profile_must_not_drop_the_existing_lead(self):
        # The eyes widen as the detector switches cells, while the nose
        # stays far to one side and the identity ramp is still increasing.
        for side in (-1, 1):
            previous = SimpleNamespace(rendered=pose(11, side * 14), gain=1.226, turn_lead=.167)
            angle = _turn_direction(pose(14, side * 13.7), previous, 1.271, {side: object()})
            self.assertGreater(angle, 1.36)
            previous = SimpleNamespace(rendered=pose(14, side * 14), gain=1.34, turn_lead=.06)
            gain = _reference_gain(previous.rendered, previous.gain)
            self.assertGreater(_turn_direction(previous.rendered, previous, gain, {side: object()}), gain)

    def test_no_repeated_return_when_the_head_has_stopped(self):
        previous = SimpleNamespace(rendered=pose(24, 13), gain=1.17, turn_lead=.16)
        for width in (23, 24, 25, 32):
            now = pose(width, 13)
            gain = _reference_gain(now, previous.gain)
            self.assertEqual(_turn_direction(now, previous, gain, {1: object()}), gain)


class ProfileMotionTests(TestCase):
    def setUp(self):
        rng = np.random.default_rng(77)
        gray = cv2.GaussianBlur(rng.integers(64, 192, (128, 128), np.uint8), (7, 7), 1.3)
        self.image = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        self.unit = np.eye(2, 3)
        self.shape = (720, 1280, 3)

    def test_only_the_hidden_eye_may_jump_across_the_grid_during_a_pan(self):
        for side, hidden in ((-1, 0), (1, 1)):
            points = pose(14, side * 14)
            matrix = self.unit.copy()
            matrix[0, 2] = -79
            current = cv2.warpAffine(self.image, np.float32([[1, 0, 1], [0, 1, 0]]), (128, 128))
            for index in range(5):
                observed = points + [79, 0]
                observed[index, 0] -= side * 4.2
                history = Registration.remember(self.image, points, self.unit, self.shape)
                result = history.refine(current, observed, matrix, self.shape)
                if index != hidden:
                    self.assertIsNone(result)
                    continue
                self.assertIsNotNone(result)
                self.assertAlmostEqual(result[0, 2], -80, delta=.15)
                for x, y in [(45, 52), (82, 52), (64, 72), (68, 91)]:
                    changed = current.copy()
                    changed[y-4:y+4, x-6:x+6] = 40
                    self.assertIsNone(history.refine(changed, observed, matrix, self.shape))

    def test_abrupt_changes_are_not_reinterpreted_as_eye_jitter(self):
        for width, distance, offset in ((36, 4.2, 1), (14, 6., 14), (14, 4.2, 4)):
            points = pose(width, offset)
            other = points.copy()
            other[1, 0] -= distance
            history = Registration.remember(self.image, points, self.unit, self.shape)
            self.assertIsNone(history.refine(self.image, other, self.unit, self.shape))

    def test_moving_bright_edge_can_cancel_a_real_exposure_change(self):
        old = self.image[:, :, 0].copy()
        old[:, :64] -= 35
        old[:, 64:] += 35
        shifted = cv2.warpAffine(old, np.float32([[1, 0, 2], [0, 1, 0]]), (128, 128))
        region = np.s_[36:100, 32:96]
        gain = old[region].mean() / shifted[region].mean()
        current = cv2.convertScaleAbs(shifted, alpha=gain)
        self.assertLess(abs(old[region].mean() - current[region].mean()), .25)
        self.assertIsNone(_aligned_exposure(old, current, 1.5))
        matched = _aligned_exposure(old, current, 1.5, profile=True)
        self.assertIsNotNone(matched)
        self.assertGreater(matched[2], .9)
        current[85:96, 53:76] = 30
        self.assertIsNone(_aligned_exposure(old, current, 1.5, profile=True))
