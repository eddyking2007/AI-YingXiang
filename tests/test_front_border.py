# SPDX-License-Identifier: AGPL-3.0-only
"""Check the transition between generated skin and the camera at small yaw."""

from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from studio import contour
from studio.swap import _soft_alpha
from tests.test_profile_return import pose


class FrontBorderTests(TestCase):
    def setUp(self):
        self.basic = _soft_alpha().copy()
        self.crop = np.full((128, 128, 3), (100, 129, 158), np.uint8)
        self.toned = self.crop + 8
        self.pose = pose(36, 0)

    def border(self, pose, mask=None):
        return contour.follow_front(self.toned, self.crop,
                                    self.basic if mask is None else mask, self.basic, pose)

    def test_edge_stays_gradual_and_full_coverage_is_unchanged(self):
        out = self.border(self.pose)
        self.assertEqual(out.dtype, np.uint8)
        self.assertTrue(np.all(out >= self.basic))
        self.assertGreater(int(out[64, 22]), 120)
        self.assertLess(abs(np.diff(out.astype(float), axis=0)).max(), 46)
        self.assertLess(abs(np.diff(out.astype(float), axis=1)).max(), 46)
        for edge in (out[:3], out[-3:], out[:, :3], out[:, -3:]):
            self.assertFalse(edge.any())
        np.testing.assert_array_equal(_soft_alpha(), self.basic)

    def test_do_not_extend_into_hair_glasses_or_masked_areas(self):
        self.crop[43:89, 8:25] = 20
        self.toned[5:24, 35:92] = 50
        self.crop[55:59, 100:117] = 0
        mask = self.basic.copy()
        mask[95:112, 29:41] = 0
        saved = [x.copy() for x in (self.toned, self.crop, mask)]
        out = self.border(self.pose, mask)
        for region in (np.s_[47:80, 10:25], np.s_[5:24, 44:85], np.s_[55:59, 101:115],
                       np.s_[95:112, 29:41]):
            np.testing.assert_array_equal(out[region], mask[region])
        for x, old in zip((self.toned, self.crop, mask), saved):
            np.testing.assert_array_equal(x, old)

    def test_turn_and_occlusion_do_not_switch_the_matte_abruptly(self):
        for p in (None, pose(19, 14), pose(38, -14)):
            self.assertIs(self.border(p), self.basic)
        for sign in (-1, 1):
            line = np.array([self.border(pose(36 - dx, sign * dx))[64, 24]
                             for dx in np.linspace(0, 15, 151)], dtype=float)
            self.assertTrue(np.all(np.diff(line) <= 0))
            self.assertLess(abs(np.diff(line)).max(), 8)

    def test_preexisting_cheek_coverage_cannot_wrap_around(self):
        mask = self.basic.copy()
        mask[70, 22] = 253
        self.assertGreaterEqual(int(self.border(self.pose, mask)[70, 22]), 253)

    def test_brow_tips_and_lids_keep_their_current_frame(self):
        base = self.basic.copy()
        base[36:41, 34:37] = 120
        base[36:41, 91:94] = 120
        out = contour.follow_front(self.toned, self.crop, base, base, self.pose)
        for x in (35, 92):
            self.assertEqual(out[38, x], 120)
        gray = np.full((128, 128), 92, np.uint8)
        old = np.full((128, 128, 3), 120, np.uint8)
        _, shade = contour.steady(old, gray, out, self.pose, None)
        previous = SimpleNamespace(rendered=self.pose, gray=gray, contour_shade=shade)
        now = old + 10
        result, _ = contour.steady(now, gray, out, self.pose, previous)
        for x in (45, 82):
            np.testing.assert_array_equal(result[49:54, x-5:x+6], now[49:54, x-5:x+6])
        self.assertLess(result[67, 27, 0], now[67, 27, 0])

    def test_front_history_limits_outer_brightness_without_holding_the_expression(self):
        gray = np.full((128, 128), 92, np.uint8)
        old = np.full((128, 128, 3), 120, np.uint8)
        alpha = self.border(self.pose)
        _, shade = contour.steady(old, gray, alpha, self.pose, None)
        previous = SimpleNamespace(rendered=self.pose, gray=gray, contour_shade=shade)
        for scale in (1, 4):
            now = np.full((128*scale, 128*scale, 3), 130, np.uint8)
            result, _ = contour.steady(now, gray, alpha, self.pose, previous)
            self.assertTrue(0 < int(now.min()) - int(result.min()) <= 5)
            center = np.s_[55*scale:72*scale, 55*scale:72*scale]
            np.testing.assert_array_equal(result[center], now[center])
            self.assertIs(contour.steady(now, gray, alpha, self.pose, None)[0], now)
            self.assertIs(contour.steady(now, gray + 35, alpha, self.pose, previous)[0], now)
            with patch.object(contour, "_follow", return_value=None):
                self.assertIs(contour.steady(now, gray, alpha, self.pose, previous)[0], now)
