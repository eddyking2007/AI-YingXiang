# SPDX-License-Identifier: AGPL-3.0-only
"""Turn calibration uses a still image and never a camera frame."""
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from studio.swap import SwapEngine, _ARC


class TurnCalibrationTests(TestCase):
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

    def test_no_unnecessary_predictions(self):
        for image, views in ((self.sample, {}), (np.full_like(self.sample, 89), self.views)):
            self.assertIs(self.engine._calibrate_turns(image, views), views)
        self.predict.assert_not_called()

    def test_keep_consistent_or_unrelated_predictions_and_half_precision_inputs(self):
        self.engine._latent = self.base.astype(np.float16)
        self.encode.side_effect = [self.unit(.9), self.unit(.42)]
        updated = self.engine._calibrate_turns(self.sample, self.views)
        self.assertEqual(self.predict.call_count, 2)
        for (side, view), call, encoded in zip(
                self.views.items(), self.predict.call_args_list, self.encode.call_args_list):
            self.assertIs(updated[side], view)
            image, vector, original = call.args
            self.assertIs(image, self.sample)
            self.assertIs(original, self.sample)
            self.assertEqual(vector.dtype, np.float16)
            np.testing.assert_allclose(vector, 1.5 * view, atol=.001)
            np.testing.assert_array_equal(encoded.args[0], self.predict.return_value[:112, 8:120])

    def test_subpixel_noise_at_confidence_limits_cannot_toggle_an_identity(self):
        self.encode.side_effect = [self.unit(.815), self.unit(.502)]
        updated = self.engine._calibrate_turns(self.sample, self.views)
        for side, view in self.views.items():
            self.assertIs(updated[side], view)
        self.assertEqual(self.predict.call_count, 2)

    def test_calibrate_each_side_independently_without_changing_pose_gain(self):
        saved = {key: value.copy() for key, value in self.views.items()}
        self.encode.side_effect = [self.unit(.65), self.unit(.9), self.unit(.78)]
        result = self.engine._calibrate_turns(self.sample, self.views)
        self.assertEqual(self.predict.call_count, 3)
        for side, vector in result.items():
            self.assertAlmostEqual(float(np.linalg.norm(vector)), 1, places=6)
            self.assertGreater(float(np.sum(vector * saved[side])), .98)
            self.assertGreater(vector[0, 3], 0)
            np.testing.assert_array_equal(self.views[side], saved[side])
        self.assertGreater(result[-1][0, 3], result[1][0, 3])
        self.engine._turn_views = result
        for side in (-1, 1):
            points = _ARC.copy()
            points[2, 0] += side * 14
            self.assertIs(self.engine._turn_reference(points, 1.4), result[side])
            self.assertIs(self.engine._turn_reference(points, 1.2), self.engine._profile_latent)
        self.assertEqual(self.predict.call_count, 3)

    def test_keep_other_side_and_skip_an_unreliable_neutral_result(self):
        self.encode.side_effect = [self.unit(.69), self.unit(.9), self.unit(.95)]
        result = self.engine._calibrate_turns(self.sample, self.views)
        self.assertIs(result[1], self.views[1])
        self.assertIsNot(result[-1], self.views[-1])
        for poor in (self.unit(.7), np.full_like(self.base, np.nan)):
            self.encode.side_effect = [self.unit(.7), poor]
            self.assertIs(self.engine._calibrate_turns(self.sample, self.views), self.views)

    def test_failed_second_side_does_not_publish_a_partial_calibration(self):
        engine = self.engine
        engine._locate = Mock(return_value=_ARC + [8, 0])
        engine._encode_turns = Mock(return_value=self.views)
        engine._mesh = None
        self.encode.side_effect = [self.base, self.base, self.unit(.64), self.unit(.9),
                                   RuntimeError("second side unavailable")]
        with patch("studio.swap._input_type", return_value=np.float32), self.assertLogs(
                "studio.swap", level="WARNING") as logs:
            engine._identity = object()
            engine.set_source(self.sample)
        self.assertTrue(any("转头校准" in line for line in logs.output))
        self.assertIs(engine._turn_views, self.views)
        self.assertEqual(engine.status, "人脸已就绪")
        self.assertIsNone(engine._registration)
