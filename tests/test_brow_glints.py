# SPDX-License-Identifier: AGPL-3.0-only
"""Synthetic generated brows and lids, in aligned 128-space."""

from unittest import TestCase

import cv2
import numpy as np

from studio import expression as expr
from tests.test_expression import ANCHORS, NEUTRAL, mesh


def features(gap=6., slope=0.):
    points = mesh(gap, gap)
    for i, (top, bottom) in enumerate(expr._BROWS):
        center = ANCHORS[i, 0]
        points[top] = np.column_stack((center + np.arange(-12, 13, 6), [39, 38, 37, 38, 39]))
        points[bottom] = points[top] + (0, 4)
        upper, lower = expr._CURVES[i]
        indices = top + bottom + upper + lower[1:-1]
        points[indices, 1] += slope * (points[indices, 0] - center)
    return points


def reflection(scale, center=46, slope=0.):
    face = np.full((128, 128, 3), (76, 103, 129), np.uint8)
    face[38:42, center-10:center+11] = 56
    face[39:41, center-1:center+2] = 24
    x = np.arange(center - 6, center + 7)
    face[np.rint(45 + slope * (x - center)).astype(int), x] = (147, 174, 200)
    return cv2.resize(face, (128 * scale,) * 2, interpolation=cv2.INTER_NEAREST)


class BrowGlintTests(TestCase):
    def test_retarget_reduces_reflection_and_split_on_generated_face_only(self):
        for scale in (1, 4):
            for x in (46, 82):
                with self.subTest(scale=scale, x=x):
                    face = reflection(scale, x)
                    original = face.copy()
                    result, _ = expr.retarget(face, mesh(), features(), ANCHORS, NEUTRAL)
                    np.testing.assert_array_equal(face, original)
                    self.assertLess(int(result[45*scale, x*scale, 1]), 151)
                    self.assertGreater(int(result[40*scale, x*scale, 1]), 24)
                    np.testing.assert_array_equal(result[:35*scale], face[:35*scale])
                    other = (128 - x) * scale
                    band = np.s_[:65*scale, other-15*scale:other+15*scale]
                    np.testing.assert_array_equal(result[band], face[band])
                    result, _ = expr.retarget(face, features(), mesh(), ANCHORS, NEUTRAL)
                    np.testing.assert_array_equal(result[:65*scale], face[:65*scale])

    def test_slanted_open_and_closed_lids_are_protected(self):
        for scale in (1, 4):
            for gap, slope in [(0, .18), (6, -.18)]:
                with self.subTest(scale=scale, gap=gap, slope=slope):
                    points = features(gap, slope)
                    face = reflection(scale, slope=slope)
                    y, x = np.indices(face.shape[:2])
                    lid = points[expr._CURVES[0][0]]
                    level = np.interp((x + .5) / scale - .5, *lid.T)
                    distance = (y + .5) / scale - .5 - level
                    face[(np.abs(distance) <= .5) & (np.abs(x / scale - 46) <= 8)] = 218
                    original = face.copy()
                    expr._brow_glints(face, points, ANCHORS)
                    self.assertLess(int(face[45*scale, 46*scale, 1]), 151)
                    safe = distance >= -.75
                    np.testing.assert_array_equal(face[safe], original[safe])

    def test_broad_lighting_and_single_bright_speck_are_unchanged(self):
        for scale in (1, 4):
            y, x = np.indices((128*scale, 128*scale), np.float32) / scale
            gray = 90 + .3*x + 74*np.exp(-((x-46)**2 + (y-45)**2) / 40)
            face = cv2.cvtColor(gray.astype(np.uint8), cv2.COLOR_GRAY2BGR)
            face[38*scale:42*scale, 37*scale:54*scale] = 33
            face[45*scale, 82*scale] = 255
            before = face.copy()
            expr._brow_glints(face, features(), ANCHORS)
            np.testing.assert_array_equal(face, before)

    def test_folded_out_of_bounds_or_profile_measurements_do_not_apply(self):
        original = reflection(4)
        for index, value in [(70, (28, 39)), (105, (46, 28)), (66, (42, 38)),
                             (52, (46, 35)), (159, (46, 58)), (105, (46, np.nan))]:
            points = features()
            points[index] = value
            result, _ = expr.retarget(original, mesh(), points, ANCHORS, NEUTRAL)
            np.testing.assert_array_equal(result[:260], original[:260])
        anchors = ANCHORS.copy()
        anchors[2, 0] += 10
        face = original.copy()
        expr._brow_glints(face, features(), anchors)
        np.testing.assert_array_equal(face, original)
