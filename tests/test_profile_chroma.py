"""Visible lip chroma should follow the chosen photo without changing luma."""

import unittest
from unittest.mock import Mock

import cv2
import numpy as np

from studio.profile_render import _corner_colour, _profile_chroma
from studio.swap import SwapEngine


def scene(scale=1, colour=(74, 85, 79), mirrored=False):
    points = np.float32([[54, 52], [68, 52], [77, 72], [56, 92], [65, 92]])
    raw = np.full((128, 128, 3), (85, 100, 129), np.uint8)
    face = raw.copy()
    face[86:96, 52:60] = colour
    face[91, 56:61] = (10, 15, 13)       # dark seam
    face[92, 58:60] = (185, 201, 197)    # bright enamel
    if mirrored:
        points[:, 0] = 127 - points[:, 0]
        points = points[[1, 0, 2, 4, 3]]
        raw, face = cv2.flip(raw, 1), cv2.flip(face, 1)
    return cv2.resize(face, (128 * scale,) * 2, interpolation=cv2.INTER_NEAREST), raw, points


class ProfileChromaTests(unittest.TestCase):
    def test_recover_both_sides_at_both_render_sizes(self):
        for scale in (1, 4):
            for mirror in (False, True):
                face, raw, points = scene(scale, mirrored=mirror)
                source = _corner_colour(raw, points)
                before = face.copy()
                result = _profile_chroma(face, raw, points, source)
                np.testing.assert_array_equal(before, face)
                for view in (face, result):
                    self.assertEqual(view.shape, before.shape)
                change = cv2.absdiff(cv2.cvtColor(face, cv2.COLOR_BGR2GRAY),
                                     cv2.cvtColor(result, cv2.COLOR_BGR2GRAY))
                self.assertLessEqual(change.max(), 1)
                oriented = cv2.flip(result, 1) if mirror else result
                b, g, r = np.int16(oriented[89 * scale, 55 * scale])
                self.assertGreater(r - g, 7)
                self.assertLessEqual(abs((g - b) - 11), 1)
                np.testing.assert_array_equal(oriented[91 * scale, 57 * scale], [10, 15, 13])
                np.testing.assert_array_equal(oriented[92 * scale, 58 * scale], [185, 201, 197])
                untouched = cv2.absdiff(result, face)
                if mirror:
                    untouched = cv2.flip(untouched, 1)
                untouched[82*scale:102*scale, 46*scale:66*scale] = 0
                self.assertFalse(untouched.any())

    def test_colour_and_geometry_vetoes(self):
        face, raw, points = scene()
        natural = _corner_colour(raw, points)
        for colour in ((76, 76, 76), (65, 85, 122), (115, 91, 80), (12, 15, 13)):
            untouched = scene(colour=colour)[0]
            self.assertIs(_profile_chroma(untouched, raw, points, natural), untouched)
        green = np.full_like(raw, (85, 115, 84))
        frontal = points.copy()
        frontal[:2, 0] = 46, 82
        for view, pose, tone in ((green, points, natural), (raw, points, None),
                                 (raw, points, _corner_colour(green, points)),
                                 (raw, frontal, natural)):
            self.assertIs(_profile_chroma(face, view, pose, tone), face)

    def test_gradual_sampling_does_not_flash(self):
        face, raw, points = scene(4)
        tone = _corner_colour(raw, points)
        values = []
        for offset in np.linspace(-.75, .75, 31):
            pose = points.copy()
            pose[3, 0] += offset
            y = _profile_chroma(face, raw, pose, tone)
            values.append(y[346:380, 209:239])
        self.assertLessEqual(np.max(np.abs(np.diff(np.int16(values), axis=0))), 2)

    def test_bad_photo_clears_previous_corner_colour(self):
        engine = SwapEngine.__new__(SwapEngine)
        engine._corner_colour = (.24, .30)
        engine._locate = Mock(side_effect=ValueError("invalid reference"))
        with self.assertRaises(ValueError):
            engine.set_source(scene()[1])
        self.assertIsNone(engine._corner_colour)
