# SPDX-License-Identifier: AGPL-3.0-only
"""White balance must preserve the original camera image and output lighting."""

from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock

import cv2
import numpy as np

from studio import swap


def detection_view(frame):
    return swap._apply_gain(frame, swap._cast_gain(frame))


def chart(gains=(1, 1, 1)):
    ramp = np.tile(np.linspace(50, 200, 128), (128, 1))
    return np.clip(ramp[..., None] * gains, 0, 255).astype(np.uint8)


class DetectionColourTests(TestCase):
    def test_neutral_model_input_restored_output_and_echo_protection(self):
        engine = swap.SwapEngine.__new__(swap.SwapEngine)
        engine._image = SimpleNamespace(name="image", type="tensor(float)")
        engine._identity = SimpleNamespace(name="person", type="tensor(float)")
        engine._swapper = Mock()
        identity = np.eye(1, 512, dtype=np.float32)

        def blob(image):
            return cv2.dnn.blobFromImage(image, 1 / 255, swapRB=True)

        for gains in ((.85, 1.03, 1.18), (1.15, .97, .82)):
            crop = chart(gains)
            balance = swap._cast_gain(crop)
            cue = crop.copy()
            cue[40:45, 60:63] = 50
            neutral = detection_view(crop)
            neutral_cue = swap._apply_gain(cue, balance)
            synthetic = np.full_like(crop, (120, 125, 141))
            engine._swapper.run.return_value = [blob(synthetic)]
            face = engine._predict_face(cue, identity, crop, balance)
            inputs = engine._swapper.run.call_args.args[1]
            self.assertIs(inputs["person"], identity)
            np.testing.assert_allclose(inputs["image"], blob(neutral_cue))
            np.testing.assert_allclose(face, synthetic / balance, atol=2)
            for echo in (neutral_cue, cue, crop, neutral):
                engine._swapper.run.return_value = [blob(echo)]
                with self.assertRaisesRegex(ValueError, "未成功替换"):
                    engine._predict_face(cue, identity, crop, balance)

    def test_only_widespread_warm_and_cool_casts_are_reduced(self):
        for gains in ((.85, 1.03, 1.18), (1.15, .97, .82)):
            image = chart(gains)
            before = image.copy()
            corrected = detection_view(image)
            self.assertEqual(image.shape, corrected.shape)
            self.assertEqual(corrected.dtype, np.uint8)
            self.assertFalse(np.shares_memory(corrected, image))
            self.assertLess(np.ptp(cv2.mean(corrected)[:3]), 2)
            self.assertGreater(np.ptp(cv2.mean(image)[:3]), 30)
            np.testing.assert_array_equal(image, before)
            np.testing.assert_array_equal(detection_view(image[:, ::-1]), corrected[:, ::-1])

    def test_no_correction_for_neutral_unreliable_or_mixed_lighting(self):
        warm = chart((.85, 1.03, 1.18))
        mixed = warm.copy()
        mixed[:64, :64] = chart()[:64, :64]
        for image in (chart(), chart((.96, 1, 1.04)), chart((.8, 1.3, 1.2)),
                      warm // 6, mixed, np.full_like(warm, (105, 120, 150)),
                      np.full_like(warm, 255), warm[:8], warm[:, :, 0], warm.astype(float), None):
            self.assertIs(detection_view(image), image)

    def test_previous_cast_does_not_linger_and_single_frame_gain_is_bounded(self):
        neutral = chart()
        with np.errstate(all="raise"):
            for image in (chart((0, .8, 1.1)), chart((1.2, .7, 0))):
                corrected = detection_view(image)
                self.assertTrue(np.all(corrected >= image * .80 - .51))
                self.assertTrue(np.all(corrected <= image * 1.24 + .51))
                self.assertIs(detection_view(neutral), neutral)

    def test_geometry_uses_one_view_but_crop_resamples_the_original(self):
        engine = swap.SwapEngine.__new__(swap.SwapEngine)
        frame = chart((.85, 1.03, 1.18))
        engine._live_side = 416
        engine._locate = Mock(return_value=swap._ARC + [8, 0])
        p, crop, matrix = engine._live_alignment(frame)
        engine._locate.assert_called_once()
        view, side = engine._locate.call_args.args
        self.assertEqual(side, 416)
        self.assertIsNot(view, frame)
        np.testing.assert_array_equal(p, swap._ARC + [8, 0])
        np.testing.assert_array_equal(crop, swap._sample(frame, matrix, 128))
        self.assertGreater(cv2.norm(crop, swap._sample(view, matrix, 128), cv2.NORM_INF), 10)

    def test_never_fall_back_to_another_colour_on_a_miss_or_multiple_faces(self):
        engine = swap.SwapEngine.__new__(swap.SwapEngine)
        frame = chart((1.15, .97, .82))
        engine._live_side = 416
        engine._profile = Mock()
        for error in (ValueError("多人"), swap.DetectionMiss("未找到人脸")):
            engine._locate = Mock(side_effect=[error, swap._ARC + [8, 0]])
            with self.assertRaisesRegex(type(error), str(error)):
                engine._live_alignment(frame)
            engine._locate.assert_called_once()
            engine._profile.confirm.assert_not_called()
