# SPDX-License-Identifier: AGPL-3.0-only
"""Use synthetic feature vectors and lids. Never open a camera."""
from unittest import TestCase
from unittest.mock import Mock

import numpy as np

from studio import expression, swap
from tests.test_lowlight import dim_scene
from tests.test_profile_return import pose


class ClosedPortraitTests(TestCase):
    def setUp(self):
        self.base = np.eye(1, 512, dtype=np.float32)
        self.views = {-1: self.vector(.96, 1), 1: self.vector(.96, 2)}

    def vector(self, score, index):
        return self.base * score + np.roll(self.base, index) * np.float32(np.sqrt(1 - score**2))

    def choose(self, offset=13, gaps=(.06, .06), views=None, width=28):
        _, points, *_ = dim_scene(0)
        for i, gap in enumerate(gaps):
            if gap is None:
                points[expression._ENDS[i]] = 0
            else:
                points[expression._TOP[i], 1] = 52 - 7 * gap
                points[expression._BOTTOM[i], 1] = 52 + 7 * gap
        return swap._closed_photo(points, pose(width, offset), self.base,
                                  self.views if views is None else views)

    def test_photo_direction_selects_crop_even_if_video_turns_the_other_way(self):
        for sign in (-1, 1):
            source = self.choose(sign * 13, (.06, None) if sign > 0 else (None, .06))
            self.assertEqual(source.amount, 1)
            np.testing.assert_array_equal(source.front, self.views[-sign])
            self.assertGreater(float((source.turn * source.front).sum()), .90)
            self.assertGreater(float((source.turn * self.base).sum()), .86)
            reference = self.base * 1.48
            for dtype in (np.float16, np.float32):
                original = reference.astype(dtype)
                steps = [source.apply(original, v) for v in np.linspace(1., 1.50, 201)]
                self.assertTrue(all(x.dtype == dtype for x in steps))
                self.assertLess(np.linalg.norm(np.diff(steps, axis=0), axis=2).max(), .02)
                np.testing.assert_allclose(steps[-1], source.turn, atol=.001)
                self.assertAlmostEqual(float(np.linalg.norm(steps[0])), 1., places=3)
                retry = source.retry(steps[-1])
                self.assertEqual(retry.dtype, dtype)
                np.testing.assert_allclose(retry, .83 * source.turn, atol=.001)
                np.testing.assert_array_equal(original, reference.astype(dtype))

    def test_foreshortened_far_lid_alone_cannot_override_the_photo(self):
        for offset, gaps in ((13, (None, .06)), (-13, (.06, None))):
            with self.subTest(offset=offset):
                self.assertIsNone(self.choose(offset, gaps))

    def test_visible_open_lid_front_photo_and_unverified_crops_remain_untouched(self):
        for gaps in ((.27, .06), (.06, .23), (None, None), (.26, None)):
            self.assertIsNone(self.choose(gaps=gaps))
        for views in ({}, {-1: self.base}, {1: self.base, -1: self.vector(.82, 3)}):
            self.assertIsNone(self.choose(views=views))
        for offset in (-3, 0, 3):
            self.assertIsNone(self.choose(offset))
        self.assertIsNone(self.choose(8, (.06, None)))
        self.assertIsNone(swap._closed_photo(None, pose(28, 13), self.base, self.views))

    def test_partial_opening_and_photo_angle_fade_without_a_hard_switch(self):
        def strength(gap, offset):
            source = self.choose(offset, (gap, gap))
            return 0 if source is None else source.amount
        for series in ([strength(g, 13) for g in np.linspace(.07, .17, 101)],
                       [strength(.06, v) for v in np.linspace(13, 4, 101)]):
            self.assertAlmostEqual(series[0], 1.)
            self.assertEqual(series[-1], 0.)
            self.assertLessEqual(max(np.diff(series)), 0.)
            self.assertLess(max(abs(np.diff(series))), .03)

    def test_failed_replacement_drops_photo_specific_conditioning(self):
        engine = swap.SwapEngine.__new__(swap.SwapEngine)
        engine._closed_photo = self.choose()
        engine._locate = Mock(side_effect=ValueError("no face"))
        with self.assertRaises(ValueError):
            engine.set_source(np.zeros((128, 128, 3), dtype=np.uint8))
        self.assertIsNone(engine._closed_photo)
        self.assertIsNone(engine._latent)
