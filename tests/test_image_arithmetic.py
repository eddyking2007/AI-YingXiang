"""Check pixel equivalence of the fast image paths without loading a model."""

from unittest import TestCase
from unittest.mock import Mock, patch

import cv2
import numpy as np

from studio import expression, swap


class ImageArithmeticTests(TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(59)

    def test_smoothstep_preserves_precision_and_does_not_mutate_views(self):
        for dtype in (float, np.float32, np.float64):
            values = np.array([-np.inf, -.1, 0, .11, .49, .76, 1, 1.01, np.inf, np.nan], dtype=dtype)
            values.flags.writeable = False
            for x in [*map(dtype, values), np.array(values[3]), values[::-2], values.reshape(2, 5)]:
                t = np.clip(x, 0, 1)
                expected = t * t * (3 - 2 * t)
                actual = swap._smoothstep(x)
                self.assertIs(type(actual), type(expected))
                self.assertEqual(actual.dtype, expected.dtype)
                np.testing.assert_array_equal(actual, expected)
                self.assertFalse(np.shares_memory(actual, x))

    def test_lip_lighting_matches_full_rows_near_both_edges(self):
        source = self.rng.integers(24, 224, (512, 512, 3), dtype=np.uint8)
        points = np.zeros((478, 2), np.float32)
        for center in (80., 91.35, 105.):
            for ids, offset in zip(expression._OUTER_LIPS + expression._CURVES[2], (-4, 4, -.2, .2)):
                t = np.linspace(-1, 1, len(ids), dtype=np.float32)
                points[ids] = np.column_stack((64 + 16 * t, center + offset * (1 - t**2)))
            for closed in (0., .85):
                actual, expected = source.copy(), source.copy()
                args = points, (.78, .72), .93, closed
                with patch.object(expression, "_lip_rows", return_value=slice(None)):
                    expression._light_lips(expected, *args)
                self.assertFalse(np.array_equal(source, expected))
                expression._light_lips(actual, *args)
                np.testing.assert_array_equal(actual, expected)

    def test_planar_restoration_preserves_rgb_order_and_mouth_chroma(self):
        face = self.rng.integers(0, 256, (128, 128, 3), dtype=np.uint8)
        planes = self.rng.random((1, 3, 512, 512), dtype=np.float32)
        net = Mock()
        net.run.return_value = [planes]
        bgr = cv2.cvtColor(planes[0].transpose(1, 2, 0), cv2.COLOR_RGB2BGR)
        base = cv2.resize(face, (512, 512), interpolation=cv2.INTER_CUBIC)
        mixed = cv2.addWeighted(base, 0.38, bgr, 255 * 0.62, 0, dtype=cv2.CV_8U)
        with patch.object(swap, "_bgr_field", side_effect=lambda x: x[:, :, None]):
            expected = swap._protect_mouth(base, mixed)
        np.testing.assert_array_equal(swap._restore(net, face), expected)

    def test_matching_preserves_all_channels_and_the_matte(self):
        face = self.rng.integers(45, 195, (128, 128, 3), dtype=np.uint8)
        crop = cv2.add(face, (37, -35, 17))
        with patch.object(swap, "_bgr_field", side_effect=lambda x: x[:, :, None]):
            expected = swap._match_light(face, crop)
        self.assertFalse(np.array_equal(expected[0], face))
        for actual, reference in zip(swap._match_light(face, crop), expected):
            np.testing.assert_array_equal(actual, reference)

    def test_separable_corners_match_dense_coordinates_on_a_tilt(self):
        corners = [(47.63, 87.2), (80.35, 96.17)]
        for scale in (1, 4):
            with self.subTest(scale=scale):
                size = 128 * scale
                face = self.rng.integers(0, 220, (size, size, 3), dtype=np.uint8)
                y, x = np.indices((40 * scale, 64 * scale), dtype=np.float32)
                dense = 31.5 + (x + .5) / scale, 71.5 + (y + .5) / scale
                with patch.object(swap, "_lip_grid", return_value=dense):
                    expected = swap._correct_corners(face, corners)
                self.assertFalse(np.array_equal(expected, face))
                np.testing.assert_array_equal(swap._correct_corners(face, corners), expected)

    def test_high_resolution_lip_rows_match_full_blur_and_preserve_input(self):
        patch = self.rng.integers(0, 256, (192, 264, 3), dtype=np.uint8)
        before = patch.copy()
        y, x = np.indices(patch.shape[:2], np.float32)
        fraction = (x - 132) / 112 + .5
        position = (y - 96 + .15 * x) / 4
        for aperture in (0., 8.):
            upper = np.full_like(x, -aperture)
            lower = np.full_like(x, aperture)
            args = upper, lower, 4, .87, (.83, .23)
            result = expression._lip_light(patch, fraction, position, *args)
            # The first column is entirely outside the horizontal support.
            # Mark it as central vertically to force computation of every row.
            full = position.copy()
            full[:, 0] = 0.
            expected = expression._lip_light(patch, fraction, full, *args)
            self.assertFalse(np.array_equal(result, patch))
            np.testing.assert_array_equal(result, expected)
            np.testing.assert_array_equal(patch, before)
            self.assertFalse(np.shares_memory(result, patch))

    def test_enamel_shadow_neutralizes_green_in_bgr_order(self):
        # A uniform band with full cavity and cast weights, no edge relief.
        patch = np.full((12, 16, 3), (120, 195, 145), dtype=np.uint8)
        field = np.ones(patch.shape[:2], np.float32)
        result = expression._lip_light(patch, field * .5, field * 2, -4 * field,
                                       4 * field, 1, .8, (1., 0.))
        gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY).astype(np.float32)
        adjustment = gray[:, :, None] - patch - 115 * .9
        adjustment += np.array([-1, -6 - 12 * .8, 12 + 12], np.float32)
        expected = cv2.add(patch, adjustment * .8, dtype=cv2.CV_8U)
        np.testing.assert_array_equal(result, expected)

    def test_grain_gain_for_every_possible_eight_bit_edge(self):
        span = np.arange(256, dtype=np.uint8).reshape(16, 16)
        expected = swap._smoothstep((50 - span.astype(np.float32)) / 25) * (0.86 / 255)
        np.testing.assert_array_equal(cv2.LUT(span, swap._grain_gain()), expected)

    def test_closed_lip_corner_matches_full_enamel_path_at_boundary(self):
        for scale in (1, 4):
            size = (48 * scale, 66 * scale)
            face = self.rng.integers(0, 256, (*size, 3), dtype=np.uint8)
            y, x = np.indices(size, dtype=np.float32)
            fraction = (x / scale - 33) / 28 + .5
            pos = (y + .08 * x) / scale - 24
            upper = np.zeros_like(pos)
            for gap in (0., .7):
                lower = np.full_like(pos, gap)
                args = scale, .83, (.78, .24)
                actual = expression._lip_light(face, fraction, pos, upper, lower, *args)
                # A larger gap outside the horizontal support forces the
                # full colour logic without contributing to any output.
                lower[:, 0] = 3.
                expected = expression._lip_light(face, fraction, pos, upper, lower, *args)
                self.assertFalse(np.array_equal(actual, face))
                np.testing.assert_array_equal(actual, expected)

    def test_tone_curves_match_every_eight_bit_input(self):
        image = np.arange(256, dtype=np.uint8).reshape(16, 16)
        level = image.astype(np.float32)
        step = swap._smoothstep
        expected = (
            step((level - 48) / 92) * step((252 - level) / 30),
            step((level - 20) / 38), step((255 - level) / 145),
            step((55 - level) / 28), step((124 - level) / 64),
            10 * step((82 - level) / 68),
        )
        curves = swap._light_curves() + swap._mouth_curves()
        self.assertEqual(len(curves), len(expected))
        for curve, values in zip(curves, expected):
            np.testing.assert_array_equal(cv2.LUT(image, curve), values)
