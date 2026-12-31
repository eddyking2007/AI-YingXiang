# SPDX-License-Identifier: AGPL-3.0-only
"""Synthetic boundaries and camera motion, without external files."""

from unittest import TestCase

import cv2
import numpy as np

from studio.contour import upper_transition
from studio.swap import _soft_alpha
from tests.test_profile_return import pose


class UpperBoundaryTests(TestCase):
    def setUp(self):
        self.live = np.full((128, 128, 3), 125, np.uint8)
        self.mask = _soft_alpha().copy()
        self.face = self.live + 10

    def blend(self, image, mask=None):
        return upper_transition(image, self.live, self.mask if mask is None else mask,
                                self.mask, pose(13, 16))

    def test_local_growth_preserves_lower_face_border_and_opaque_features(self):
        before = self.mask.copy()
        out = self.blend(self.face)
        self.assertGreater(int(out[31, 29]) - int(before[31, 29]), 100)
        self.assertTrue(np.all(out >= before))
        np.testing.assert_array_equal(out[68:], before[68:])
        np.testing.assert_array_equal(out[:5], before[:5])
        for col in (slice(0, 7), slice(-6, None)):
            np.testing.assert_array_equal(out[:, col], before[:, col])
        np.testing.assert_array_equal(self.mask, before)
        np.testing.assert_array_equal(self.face, self.live + 10)
        self.assertIs(upper_transition(self.face, self.live, before, before, None), before)
        np.testing.assert_array_equal(self.blend(self.live), before)

    def test_no_expansion_across_rejected_hairline_or_isolated_highlights(self):
        veto = self.mask.copy()
        veto[31, 29] = 0
        out = self.blend(self.face, veto)
        np.testing.assert_array_equal(out[27:36, 25:34], veto[27:36, 25:34])
        for colour in (36, 241):
            for w in (1, 3, 7):
                image = self.face.copy()
                cv2.line(image, (20, 43), (40, 20), (colour,)*3, w)
                stripe = image[:, :, 0] == colour
                np.testing.assert_array_equal(self.blend(image)[stripe], self.mask[stripe])

    def test_faint_boundary_cannot_reappear_after_withdrawal(self):
        for y, x in ((47, 22), (50, 21), (50, 107), (47, 106)):
            initial = int(self.mask[y, x])
            self.assertTrue(0 < initial < 18)
            values = []
            for value in range(initial + 1):
                thin = self.mask.copy()
                thin[y, x] = value
                values.append(int(self.blend(self.face, thin)[y, x]))
            self.assertEqual(values[0], 0)
            self.assertGreater(values[-1], initial)
            self.assertLessEqual(np.max(np.abs(np.diff(values))), 5)

    def test_opposite_turns_have_mirrored_coverage(self):
        def reflect(a):
            # After alignment the mask and the anchor pair have x=64 as
            # their axis. x=0 has no counterpart inside this crop.
            return cv2.copyMakeBorder(a[:, :0:-1].copy(), 0, 0, 1, 0, cv2.BORDER_REPLICATE)

        rng = np.random.default_rng(117)
        image = self.face - rng.integers(0, 7, self.face.shape, dtype=np.uint8)
        out = self.blend(image)
        other = upper_transition(reflect(image), reflect(self.live), reflect(self.mask),
                                 reflect(self.mask), pose(13, -16))
        np.testing.assert_array_equal(out, reflect(other))

    def test_slow_exposure_ramp_cannot_introduce_a_hard_light_edge(self):
        shades = []
        for delta in range(-60, 61):
            mask = self.blend(np.full_like(self.live, 125 + delta))
            shades.append((mask.astype(float)-self.mask)*delta/255)
        self.assertLess(np.max(np.abs(shades)), 10)
        self.assertLess(np.abs(np.diff(shades, axis=0)).max(), 1.25)
