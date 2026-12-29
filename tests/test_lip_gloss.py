# SPDX-License-Identifier: AGPL-3.0-only
"""Synthetic lower-lip highlights, without a model or camera."""

from unittest import TestCase
from unittest.mock import Mock

import cv2
import numpy as np

from studio.swap import _lip_gloss, _restore


class LipGlossTests(TestCase):
    def setUp(self):
        self.live = np.zeros((478, 2), np.float32)
        self.live[[13, 14, 17]] = [[58.25, 91.8], [58.25, 92], [58, 98]]
        self.base = np.full((512, 512, 3), (131, 150, 181), np.uint8)
        self.base[368:371, 180:290] = (83, 93, 122)
        self.ridge = np.s_[376:385, 200:268]
        self.enhanced = self.base.copy()
        self.enhanced[self.ridge] = (148, 166, 190)

    def test_tapers_added_glare_in_place_and_preserves_original_gloss(self):
        # Put identical highlights above, below and on either side of the lip.
        face = self.enhanced.copy()
        for area in (np.s_[358:366, 200:268], np.s_[395:404, 200:268],
                     np.s_[376:385, 179:188], np.s_[376:385, 280:289]):
            face[area] = (148, 166, 190)
        saved = face.copy()
        base = self.base.copy()
        self.assertIs(_lip_gloss(base, face, self.live), face)
        np.testing.assert_array_equal(base, self.base)
        delta = saved.astype(np.int16) - face
        self.assertGreater(int(delta[380, 234, 1]), 8)
        self.assertGreater(int(face[380, 234, 2]) - int(face[380, 234, 1]), 27)
        self.assertTrue(np.all(face[self.ridge] >= base[self.ridge]))
        self.assertGreaterEqual(int(delta.min()), 0)
        self.assertLessEqual(int(delta.max()), 18)
        delta[self.ridge] = 0
        self.assertFalse(delta.any())

    def test_keeps_enamel_saturated_colour_and_shadow_beside_glare(self):
        for before, after in (((181, 190, 225), (215, 223, 228)),
                              ((80, 115, 186), (106, 144, 200)),
                              ((51, 71, 105), (69, 88, 111))):
            with self.subTest(colour=after):
                base, face = self.base.copy(), self.enhanced.copy()
                area = np.s_[378:383, 229:238]
                base[area], face[area] = before, after
                saved = face.copy()
                _lip_gloss(base, face, self.live)
                np.testing.assert_array_equal(face[area], saved[area])
                self.assertLess(int(face[380, 245, 1]), int(saved[380, 245, 1]))

    def test_requires_both_extra_light_and_colour_loss(self):
        for colour in ((147, 166, 197), (129, 148, 172), (131, 150, 181)):
            with self.subTest(colour=colour):
                face = self.base.copy()
                face[self.ridge] = colour
                saved = face.copy()
                _lip_gloss(self.base, face, self.live)
                np.testing.assert_array_equal(face, saved)

    def test_open_or_unreliable_mouth_and_fast_path_are_untouched(self):
        cases = [None, self.live[:468], self.live.ravel()]
        for i, pt in ((13, (58, 89)), (13, (58, 94)), (14, (5, 92)),
                      (17, (58, 91)), (17, (58, 104)), (14, (58, np.nan))):
            live = self.live.copy()
            live[i] = pt
            cases.append(live)
        for live in cases:
            face = self.enhanced.copy()
            _lip_gloss(self.base, face, live)
            np.testing.assert_array_equal(face, self.enhanced)
        for a, b in ((1, 4), (4, 1), (4, 4)):
            face = self.enhanced[::b, ::b].copy()
            _lip_gloss(self.base[::a, ::a], face, self.live)
            np.testing.assert_array_equal(face, self.enhanced[::b, ::b])

    def test_mirror_symmetry_and_subpixel_motion(self):
        live = self.live.copy()
        live[:, 0] = 127 - live[:, 0]
        mirror = cv2.flip(self.enhanced, 1)
        _lip_gloss(cv2.flip(self.base, 1), mirror, live)
        out = _lip_gloss(self.base, self.enhanced.copy(), self.live)
        np.testing.assert_array_equal(out, cv2.flip(mirror, 1))
        for axis in (0, 1):
            pair = []
            for offset in (.49, .51):
                live = self.live.copy()
                live[:, axis] += (58, 92)[axis] + offset - live[14, axis]
                pair.append(_lip_gloss(self.base, self.enhanced.copy(), live))
            self.assertLessEqual(cv2.norm(*pair, cv2.NORM_INF), 1)

    def test_restore_uses_the_current_mesh_only(self):
        net = Mock()
        restored = self.base.copy()
        restored[self.ridge] = (160, 176, 195)
        net.run.return_value = [cv2.dnn.blobFromImage(restored, 1 / 255, swapRB=True)]
        small = self.base[::4, ::4].copy()
        first = _restore(net, small)
        closed = _restore(net, small, self.live)
        self.assertGreater(int(first[380, 234, 1]) - int(closed[380, 234, 1]), 8)
        np.testing.assert_array_equal(_restore(net, small), first)
