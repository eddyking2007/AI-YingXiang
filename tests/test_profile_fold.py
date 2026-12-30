# SPDX-License-Identifier: AGPL-3.0-only
"""Test contact artifacts in generated coordinates, without a camera or model."""
from unittest import TestCase

import cv2
import numpy as np

from studio.expression import _profile_fold


class ProfileFoldTests(TestCase):
    def render(self, scale, *, fill=(73, 81, 110), edit=None, strength=1.):
        yy, xx = np.indices((44 * scale, 42 * scale), np.float32)
        u = (xx + .5) / scale - 22.5
        v = (yy + .5) / scale - 21.5
        line = np.full_like(v, 21)
        raw = np.full((*v.shape, 3), fill, np.float32)
        if edit is not None:
            edit(raw, u, v)
        pair = []
        for direction in (1, -1):
            image = raw[:, ::direction].copy()
            weight = np.full_like(v, strength)
            _profile_fold(image, 112., u[:, ::direction], v, line, -12., weight, direction, scale)
            pair.append(image[:, ::direction].copy())
        np.testing.assert_allclose(*pair, atol=1e-4)
        return u, v, raw, pair[0]

    def test_ridge_below_the_seam_does_not_erase_the_contact_line(self):
        def ridge(a, x, y):
            a[(abs(x + 5) < 4) & (abs(y - 2) < .8)] += 16

        for scale in (1, 4):
            x, y, raw, out = self.render(scale, edit=ridge)
            before, after = [cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) for im in (raw, out)]
            bright = (abs(x + 5) < 3) & (abs(y - 2) < .45)
            seam = (abs(x + 5) < 3) & (abs(y) < .45)
            self.assertGreater(float(np.mean(before[bright] - after[bright])), 6)
            self.assertGreater(float(np.mean(before[seam] - after[seam])), 1)
            np.testing.assert_array_equal(raw[abs(y) > 10], out[abs(y) > 10])

    def test_dull_upper_tip_uses_the_interior_not_the_background(self):
        def dull(a, x, y):
            a[(x > 2) & (x < 5) & (y < -1) & (y > -7)] = [66, 68, 76]
            a[x >= 5] = [220, 190, 198]

        for scale in (1, 4):
            x, y, raw, out = self.render(scale, edit=dull)
            tip = (abs(x - 3) < .7) & (abs(y + 4) < 1.)
            self.assertGreater(float(np.mean(out[tip, 2] - raw[tip, 2])), 9)
            self.assertLess(float(np.max(out[tip, 0])), 76)
            np.testing.assert_array_equal(out[x >= 5], raw[x >= 5])

    def test_vertical_corner_shadow_requires_brighter_neighbors_on_both_sides(self):
        def dip(a, x, y):
            a[(abs(x + 12) < .9) & (abs(y) < 6)] -= 14

        def edge(a, x, y):
            a[x < -11] -= 14

        for scale in (1, 4):
            x, y, raw, out = self.render(scale, edit=dip)
            zone = (abs(x + 12) < .45) & (abs(y + 4) < .55)
            self.assertGreater(float((out - raw)[zone, 1].mean()), 6)
            _, _, raw, out = self.render(scale, edit=edge)
            np.testing.assert_allclose(out[zone, 1], raw[zone, 1], atol=.01)

    def test_no_strength_neutral_scene_darkness_and_exposure_clipping(self):
        for scale in (1, 4):
            for colour, strength in (((73, 81, 110), 0.), ((75, 75, 75), 1.),
                                     ((5, 10, 34), 1.), ((156, 172, 255), 1.)):
                _, _, raw, out = self.render(scale, fill=colour, strength=strength)
                np.testing.assert_array_equal(out, raw)
