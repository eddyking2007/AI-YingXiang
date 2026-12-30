"""Synthetic speech checks without local models or a camera."""

from unittest import TestCase
from unittest.mock import Mock, patch

import cv2
import numpy as np

from studio import expression as ex
from tests.test_expression import ANCHORS, generated, mesh


DIM = (.48, .48)


def narrow(gap):
    points = mesh(mouth=gap)
    points[[61, 291], 0] = (52, 76)
    return points


class SpeechInputTests(TestCase):
    def test_wider_dim_opening_is_still_visible_to_the_generator(self):
        crop = generated(1, mouth=6)
        original = crop.copy()
        result = ex.speech_input(crop, narrow(6), ANCHORS, DIM)
        self.assertGreater(np.count_nonzero(result[80:105, 64, 1] < 90),
                           np.count_nonzero(crop[80:105, 64, 1] < 90))
        np.testing.assert_array_equal(result[:76], crop[:76])
        np.testing.assert_array_equal(result[:, :44], crop[:, :44])
        np.testing.assert_array_equal(original, crop)

    def test_new_support_needs_a_narrow_reliable_gap_not_teeth_or_a_smile(self):
        crop = generated(1, mouth=6)
        smile = mesh(mouth=10)
        smile[[61, 291], 0] = (45, 83)
        tilted = ANCHORS.copy()
        tilted[2, 0] += 8
        folded = narrow(9)
        folded[14] = folded[13]
        for points, anchors, tone in (
            (narrow(0), ANCHORS, DIM), (narrow(7), ANCHORS, (.91, .39)),
            (narrow(6), ANCHORS, (.56, .59)),
            (narrow(7), ANCHORS, (.2, .19)), (narrow(7), tilted, DIM),
            (smile, ANCHORS, DIM), (folded, ANCHORS, DIM),
        ):
            self.assertIs(ex.speech_input(crop, points, anchors, tone), crop)


class MouthMotionTests(TestCase):
    def render(self, image, net, *, source=.09, target=.15, ratio=.54, weight=1.):
        return ex._retarget_mouth(image, mesh(mouth=5), ANCHORS, DIM, source, target, ratio, weight, net)

    def test_check_uses_the_first_result_but_resamples_the_untouched_mouth(self):
        for scale in (1, 4):
            pristine = generated(scale, mouth=6)
            observed = []

            def reshape(img, pts, i, ratio, weight, tone):
                np.testing.assert_array_equal(pristine, img)
                self.assertIsInstance(ratio, float)
                observed.append(ratio)
                img.fill(len(observed))

            net = object()
            with patch.object(ex, '_reshape', reshape), patch.object(ex, 'measure', return_value=mesh(mouth=1)) as read:
                out = self.render(pristine.copy(), net)
            self.assertEqual(len(observed), 2)
            self.assertLess(observed[0], observed[1])
            self.assertLessEqual(observed[1], observed[0] * 1.55)
            read.assert_called_once()
            self.assertIs(read.call_args.args[0], net)
            np.testing.assert_array_equal(read.call_args.args[1], np.ones((128, 128, 3), np.uint8))
            self.assertTrue((out == 2).all())

    def test_large_overexpansion_is_reduced_even_if_a_second_measurement_is_unavailable(self):
        with patch.object(ex, '_reshape') as reshape:
            self.render(generated(1), None, source=.12, target=.038, ratio=4.2)
        ratio = reshape.call_args.args[3]
        self.assertTrue(.12 / .038 < ratio < 4.2)

    def test_closed_unreliable_and_small_adjustments_skip_extra_inference(self):
        net = Mock()
        for params in (dict(source=0), dict(target=0), dict(ratio=1.04), dict(weight=0)):
            self.render(generated(1), net, **params)
        net.run.assert_not_called()

    def test_low_light_can_hide_a_gap_even_without_a_size_change(self):
        for gap, expected in ((.10, 1), (.01, 0), (.25, 0)):
            with patch.object(ex, '_reshape') as shape, patch.object(
                    ex, 'measure', return_value=mesh(mouth=1)) as read:
                ex._retarget_mouth(generated(1), mesh(mouth=4), ANCHORS,
                                   (.31, .33), gap, gap, 1., 1., object())
            self.assertEqual(read.call_count, expected)
            if expected:
                self.assertGreater(shape.call_args.args[3], 1.)
            else:
                self.assertEqual(shape.call_count, 1)

    def test_missing_unreliable_and_failed_measurements_keep_first_pass(self):
        invalid = mesh()
        invalid[13] = (64, -90)
        for scale in (1, 4):
            img = generated(scale, mouth=6)
            expected = self.render(img.copy(), None)
            self.assertGreater(cv2.norm(img, expected, cv2.NORM_INF), 0)
            with patch.object(ex, 'measure', side_effect=[None, invalid, RuntimeError('mesh unavailable')]):
                for _ in range(3):
                    np.testing.assert_array_equal(self.render(img.copy(), object()), expected)

    def test_mesh_receives_only_generated_pixels_at_both_resolutions(self):
        for scale in (1, 4):
            face = generated(scale, mouth=6)
            saved = face.copy()
            net = object()
            with patch.object(ex, 'measure', return_value=mesh(mouth=1)) as read:
                out, state = ex.retarget(face, mesh(mouth=3), mesh(mouth=6), ANCHORS, DIM, mesh=net)
            self.assertIsNotNone(state)
            read.assert_called_once()
            self.assertIs(read.call_args.args[0], net)
            self.assertEqual(read.call_args.args[1].shape, (128, 128, 3))
            np.testing.assert_array_equal(face, saved)
            np.testing.assert_array_equal(out[:68*scale], saved[:68*scale])
