# SPDX-License-Identifier: AGPL-3.0-only
"""Whole-image secondary-person checks use the worker's auxiliary detector."""

from concurrent.futures import ThreadPoolExecutor
from threading import Event
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from studio import swap
from studio.profile import ProfileCheck


class ProfileVetoTests(TestCase):
    def setUp(self):
        self.check = ProfileCheck.__new__(ProfileCheck)
        self.check.detector = Mock()
        self.frame = np.random.default_rng(1357).integers(60, 200, (720, 1280, 3), dtype=np.uint8)
        self.points = np.float32([[628, 300], [652, 300], [606, 350], [631, 400], [649, 400]])

    def test_full_field_veto_does_not_replace_coordinates_or_change_live_graph(self):
        engine = swap.SwapEngine.__new__(swap.SwapEngine)
        engine._profile = self.check
        engine._live_side = 416
        engine._detector = Mock()
        result = (self.points, *swap._align(self.frame, self.points, 128))
        engine._locate_live = Mock(return_value=result)
        for rows in (None, np.zeros((1, 15), np.float32)):
            self.check.detector.detect.return_value = None, rows
            seen = engine._live_alignment(self.frame, view=self.frame)
            self.assertIs(seen[0], self.points)
        self.check.detector.detect.return_value = None, np.zeros((2, 15), np.float32)
        with self.assertRaisesRegex(ValueError, '多张'):
            engine._live_alignment(self.frame, view=self.frame)
        self.assertEqual(engine._live_side, 416)
        self.assertFalse(engine._detector.mock_calls)
        self.check.detector.setInputSize.assert_called_with((768, 432))
        self.assertEqual(self.check.detector.detect.call_args.args[0].shape, (432, 768, 3))

    def test_following_profile_observation_sets_its_own_input_size(self):
        detector = self.check.detector
        detector.detect.return_value = None, None
        self.check.reject_multiple(self.frame)
        self.check._sample_pair(self.frame, self.points, (100, 1), None, detail=True)
        sizes = [call.args[0] for call in detector.setInputSize.call_args_list]
        self.assertEqual(len(sizes), 2)
        self.assertNotEqual(sizes[0], sizes[1])
        for call, size in zip(detector.detect.call_args_list, sizes):
            self.assertEqual(call.args[0].shape[1::-1], size)

    def test_frontal_face_does_not_pay_for_profile_veto(self):
        engine = swap.SwapEngine.__new__(swap.SwapEngine)
        engine._profile = self.check
        points = swap._ARC * 2.5 + [420, 150]
        engine._locate_live = Mock(return_value=(points, *swap._align(self.frame, points, 128)))
        engine._live_alignment(self.frame, view=self.frame)
        self.check.detector.detect.assert_not_called()

    def test_background_detection_must_finish_before_a_frame_can_be_used(self):
        for early_failure in (False, True):
            with self.subTest(early_failure=early_failure), ThreadPoolExecutor(1) as worker, \
                    ThreadPoolExecutor(1) as caller, patch("studio.swap._composite") as blend, \
                    patch("studio.swap.foreground", return_value=None):
                started, predicted, release, stopped = (Event() for _ in range(4))
                engine = swap.SwapEngine.__new__(swap.SwapEngine)
                engine._profile = self.check
                engine._workers = worker
                engine._latent = np.ones((1, 512), np.float32)
                aligned = (self.points, *swap._align(self.frame, self.points, 128))
                engine._locate_live = Mock(return_value=aligned)

                def detect(_):
                    started.set()
                    release.wait(5)
                    stopped.set()
                    return None, np.zeros((2, 15), np.float32)

                def predict(*args):
                    if not started.wait(2):
                        raise RuntimeError("secondary detector did not start")
                    predicted.set()
                    if early_failure:
                        raise swap.DetectionMiss("miss during generation")
                    return aligned[1].copy()

                self.check.detector.detect.side_effect = detect
                engine._predict_face = predict
                outcome = caller.submit(engine.process, self.frame)
                try:
                    self.assertTrue(predicted.wait(3))
                    self.assertFalse(outcome.done())
                    blend.assert_not_called()
                finally:
                    release.set()
                self.assertIsNone(outcome.result(timeout=3))
                self.assertTrue(stopped.is_set())
                self.assertIsNone(engine._registration)
                self.assertFalse(engine.tracking_miss)
                if not early_failure:
                    self.assertIn("多张", engine.status)
                blend.assert_not_called()
