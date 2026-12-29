# SPDX-License-Identifier: AGPL-3.0-only
"""Synthetic checks for a dark crease extending beyond the visible lip corner."""

from unittest import TestCase

import cv2
import numpy as np

from studio.profile_render import _closed_wing


class ClosedCornerTests(TestCase):
    def setUp(self):
        self.anchors = np.float32([[50, 51], [78, 51], [76, 72], [51.5, 92], [75, 92]])
        self.live = np.zeros((478, 2), np.float32)
        self.live[[61, 291, 13, 14]] = [[54.25, 92], [75, 92], [69, 91.5], [69, 92]]
        self.crop = np.full((128, 128, 3), (115, 132, 166), np.uint8)
        self.crop[92, 54:76] = (64, 74, 103)
        self.face = self.crop.copy()
        self.face[90:95, 48:57] = (75, 88, 118)
        self.face[92, 48:57] = (53, 64, 91)

    def test_relieves_outer_shadow_but_keeps_the_seam_and_far_corner(self):
        anchors = self.anchors[[1, 0, 2, 4, 3]].copy()
        anchors[:, 0] = 127 - anchors[:, 0]
        live = self.live.copy()
        live[:, 0] = 127 - live[:, 0]
        live[[61, 291]] = live[[291, 61]]
        for scale in (1, 4):
            with self.subTest(scale=scale):
                face = cv2.resize(self.face, (128 * scale,) * 2, interpolation=cv2.INTER_NEAREST)
                original = face.copy()
                out = _closed_wing(face, self.crop, self.anchors, self.live)
                other = _closed_wing(cv2.flip(face, 1), cv2.flip(self.crop, 1), anchors, live)
                np.testing.assert_array_equal(face, original)
                np.testing.assert_array_equal(out, cv2.flip(other, 1))
                delta = out.astype(np.int16) - original
                self.assertGreater(int(delta[91 * scale, 52 * scale, 1]), 6)
                self.assertLessEqual(int(delta[92 * scale:93 * scale].max()), 3)
                self.assertGreaterEqual(int(delta.min()), 0)
                delta[87 * scale:98 * scale, 47 * scale:56 * scale] = 0
                self.assertFalse(delta.any())

    def test_open_mouth_front_view_and_edge_on_faces_are_untouched(self):
        for gap in (2, 6, -2):
            live = self.live.copy()
            live[14, 1] = live[13, 1] + gap
            self.assertIs(_closed_wing(self.face, self.crop, self.anchors, live), self.face)
        for eyes, nose in (((46, 82), 64), ((55, 73), 76)):
            anchors = self.anchors.copy()
            anchors[:2, 0], anchors[2, 0] = eyes, nose
            self.assertIs(_closed_wing(self.face, self.crop, anchors, self.live), self.face)

    def test_broad_shadow_is_detected_even_when_the_camera_seam_is_darker(self):
        crop = self.crop.copy()
        # A thin, very dark lip line on the input. The output has a lighter
        # minimum but its shadow spans five rows and spreads onto the cheek.
        crop[91:93, 47:56] = (45, 53, 85)
        face = self.crop.copy()
        face[90:95, 48:57] = (71, 83, 113)
        for scale in (1, 4):
            before = cv2.resize(face, (128 * scale,) * 2, interpolation=cv2.INTER_NEAREST)
            after = _closed_wing(before, crop, self.anchors, self.live)
            diff = after.astype(np.int16) - before
            self.assertGreater(diff[92 * scale, 52 * scale, 1], 2)
            self.assertLessEqual(diff.max(), 16)
            # No extra red tint, even on highlights around the dark area.
            np.testing.assert_array_equal(diff[:, :, 0], diff[:, :, 1])
            np.testing.assert_array_equal(diff[:, :, 2], diff[:, :, 1])
            np.testing.assert_array_equal(_closed_wing(before, face, self.anchors, self.live), before)

    def test_real_crease_dark_lips_lipstick_and_neutral_shadows_are_preserved(self):
        self.assertIs(_closed_wing(self.face, self.face, self.anchors, self.live), self.face)
        for colour in ((10, 17, 41), (51, 65, 145), (76, 76, 76), (230, 233, 237)):
            with self.subTest(colour=colour):
                face = self.face.copy()
                face[90:95, 48:57] = colour
                np.testing.assert_array_equal(_closed_wing(face, self.crop, self.anchors, self.live), face)

    def test_invalid_or_inconsistent_mesh_is_ignored(self):
        for live in (None, np.empty((0, 2)), self.live[:468], self.live.ravel()):
            self.assertIs(_closed_wing(self.face, self.crop, self.anchors, live), self.face)
        for index, point in ((61, (np.nan, 92)), (14, (69, np.inf)), (61, (54, 10)),
                             (61, (71, 92)), (100, (0, np.nan))):
            live = self.live.copy()
            live[index] = point
            self.assertIs(_closed_wing(self.face, self.crop, self.anchors, live), self.face)

    def test_subpixel_motion_across_rounding_boundary_does_not_flash(self):
        for axis in (0, 1):
            pair = []
            for step in (.49, .51):
                live = self.live.copy()
                live[61, axis] = (54, 92)[axis] + step
                pair.append(_closed_wing(self.face, self.crop, self.anchors, live))
            self.assertLessEqual(cv2.norm(*pair, cv2.NORM_INF), 1)

    def test_visible_corner_fades_before_mesh_measurement_stops(self):
        from studio.expression import visibility

        for path in ([(28, yaw) for yaw in (12, 13, 14, 15, 15.95, 16)],
                     [(width, 12) for width in (26, 25, 24.7, 24.4, 24.04, 24)]):
            lift = []
            for width, yaw in path:
                anchors = self.anchors.copy()
                anchors[:2, 0] = [64 - width / 2, 64 + width / 2]
                anchors[2, 0] = 64 + yaw
                out = _closed_wing(self.face, self.crop, anchors, self.live)
                lift.append(cv2.norm(self.face, out, cv2.NORM_INF))
                if not visibility(anchors):
                    self.assertIs(out, self.face)
            self.assertGreater(lift[0], 6)
            self.assertTrue(np.all(np.diff(lift) <= 0))
            self.assertLess(lift[3], lift[0] / 2)
            self.assertEqual(lift[-2:], [0, 0])
