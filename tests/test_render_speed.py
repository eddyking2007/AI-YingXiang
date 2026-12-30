"""Pixel and work-area checks for composing a cropped matte."""

from concurrent.futures import Future
from unittest import TestCase

import cv2
import numpy as np

from studio.swap import _background, _composite, _grain_detail


class CroppedBlendTests(TestCase):
    def test_texture_has_the_same_filter_neighbours_on_all_four_edges(self):
        rng = np.random.default_rng(76)
        # Full-range noise triggers the strong-edge veto, masking seam errors.
        frame = rng.integers(112, 136, (321, 540, 3), np.uint8)[:, 10:-10]
        inv = np.float64([[2.6, -.29, 55.25], [.29, 2.6, -8.75]])
        full = _grain_detail(frame, inv, (520, 321))
        for left, top, right, bottom in ((103, 40, 313, 194), (1, 2, 170, 317),
                                         (188, 12, 519, 321), (94, 0, 289, 127)):
            expected = full[top:bottom, left:right]
            self.assertGreater(cv2.norm(expected, cv2.NORM_INF), 0)
            actual = _grain_detail(frame, inv, (right, bottom), offset=(left, top))
            np.testing.assert_array_equal(actual, expected)

    def test_a_tiny_matte_keeps_the_original_sampling_origin_and_no_op_check(self):
        frame = np.full((220, 260, 3), 100, np.uint8)
        matrix = np.float64([[1, 0, -65], [0, 1, -42]])
        alpha = np.zeros((128, 128), np.uint8)
        alpha[77, 69] = 255
        bg = _background(frame, matrix, alpha)
        self.assertEqual(bg.weight.shape, (1, 1, 3))
        self.assertEqual(bg.outside.shape, bg.weight.shape)
        self.assertIsNone(bg.detail)
        ready = Future()
        ready.set_result(bg)
        face = np.full((128, 128, 3), 248, np.uint8)
        face[77, 69] = (42, 155, 203)
        expected = frame.copy()
        expected[77 + 42, 69 + 65] = face[77, 69]
        np.testing.assert_array_equal(_composite(frame, face, matrix, prepared=ready), expected)
        face[77, 69] = 101
        with self.assertRaisesRegex(ValueError, '未成功替换'):
            _composite(frame, face, matrix, prepared=ready)
