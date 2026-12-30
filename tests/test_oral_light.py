"""Local mouth shading on synthetic patches, including skipped speech frames."""

from unittest import TestCase

import cv2
import numpy as np

from studio import expression


def lit(scale, tone, *, skin=144, tooth=180, weight=1., ratio=1.):
    patch = np.full((48 * scale, 66 * scale, 3), skin, np.uint8)
    patch[20 * scale:28 * scale] = tooth
    y, x = (np.indices(patch.shape[:2], dtype=np.float32) + .5) / scale
    original = patch.copy()
    out = expression._lip_light(patch, (x - 19) / 28, y - 24, x * 0 - 4, x * 0 + 4,
                                scale, weight, tone, ratio=ratio)
    np.testing.assert_array_equal(original, patch)
    return cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)


class OralLightTests(TestCase):
    def test_dim_speech_limits_shade_only_in_the_projected_opening(self):
        for scale in (1, 4):
            def sample(ratio):
                return lit(scale, (.32, .31), ratio=ratio)

            sealed, small, wide = (sample(r) for r in (.1, .6, 1.4))
            np.testing.assert_array_equal(sealed, wide)
            change = small.astype(int) - wide
            self.assertGreater(change.max(), 7)
            self.assertGreaterEqual(change.min(), 0)
            self.assertLessEqual(change.max(), 13)
            y, x = np.nonzero(change)
            self.assertTrue(((y >= 20 * scale) & (y < 28 * scale)).all())
            self.assertTrue(((x >= 19 * scale) & (x < 47 * scale)).all())

    def test_limited_shade_preserves_dark_pixels_and_bright_teeth(self):
        for s in (1, 4):
            for tone, tooth in (((.33, .31), 41), ((.66, .39), 166), ((.40, .75), 185)):
                small, wide = [lit(s, tone, tooth=tooth, ratio=r) for r in (.5, 1.4)]
                np.testing.assert_array_equal(small, wide)

    def test_intermediate_shadow_does_not_jump_across_the_tooth_row(self):
        # A stable upper band and a small change in lower light used to
        # move the shadow through the centre by more than 70 grey levels.
        for s in (1, 4):
            a, b, c = [lit(s, (.76, t)).astype(int) for t in (.54, .46, .56)]
            lip = np.s_[20*s:28*s, 30*s:36*s]
            change = np.minimum(a - b, c - b)[lip]
            self.assertGreater(change.max(), 5)
            self.assertLess(change.max(), 30)
            self.assertGreater(b[21*s, 33*s], b[25*s, 33*s] + 55)
            self.assertTrue((a[lip] <= c[lip]).all())

    def test_already_dim_opening_and_bright_smile_are_not_darkened(self):
        for s in (1, 4):
            for tone, tooth in [((.74, .50), 72), ((1., 1.), 195)]:
                out = lit(s, tone, tooth=tooth)
                self.assertTrue((out[20*s:28*s, 30*s:36*s] == tooth).all())

    def test_bright_upper_teeth_keep_their_edge_when_lower_teeth_disappear(self):
        for s in (1, 4):
            upper = np.s_[20*s:24*s, 30*s:36*s]
            bright = lit(s, (.93, .51))
            self.assertGreater(bright[upper].min(), 172)
            self.assertLess(bright[26*s, 33*s], 130)
            # Similar light on both rows is evidence for dim enamel.
            even = lit(s, (.64, .61))
            self.assertGreater(even[25*s, 33*s], 160)

    def test_generated_exposure_and_tooth_detail_survive_in_partial_shadow(self):
        for s in (1, 4):
            def sample(skin, tooth):
                return int(lit(s, (.76, .55), skin=skin, tooth=tooth)[25*s, 33*s])

            self.assertGreater(sample(175, 175), sample(108, 175) + 16)
            self.assertGreater(sample(144, 200), sample(144, 160) + 15)

    def test_change_never_extends_past_lips_or_into_corners(self):
        for s in (1, 4):
            a, b = [lit(s, (.75, t)) for t in (.32, .70)]
            y, x = np.nonzero(a != b)
            self.assertGreater(len(x), 0)
            self.assertTrue(((y >= 20*s) & (y < 28*s)).all())
            self.assertTrue(((x >= 19*s) & (x < 47*s)).all())
            np.testing.assert_array_equal(lit(s, (.75, .32), weight=0), lit(s, (1., 1.), weight=0))
