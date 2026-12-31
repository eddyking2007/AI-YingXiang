# SPDX-License-Identifier: AGPL-3.0-only
"""Synthetic edge returns. No camera, weights or external images."""

from unittest import TestCase
from unittest.mock import Mock

import cv2
import numpy as np

from studio import swap
from studio.video import FrameGuard


class ProfilePanelTests(TestCase):
    def setUp(self):
        self.engine = swap.SwapEngine.__new__(swap.SwapEngine)
        self.frame = np.full((360, 640, 3), 130, np.uint8)
        self.crop = np.random.default_rng(42).integers(140, 165, (128, 128, 3), dtype=np.uint8)
        self.pose = np.float32([[58, 50], [70, 50], [50, 70], [59, 90], [70, 90]])

    def locate(self, crop, *, mirror=False, interior=False):
        anchors = self.pose.copy()
        if mirror:
            anchors = anchors[[1, 0, 2, 4, 3]]
            anchors[:, 0] = 127 - anchors[:, 0]
            crop = cv2.flip(crop, 1)
        origin = np.float32([190 if interior else 0, 40])
        points = anchors * 2 + origin
        matrix = np.column_stack((np.eye(2) / 2, -origin / 2))
        self.engine._locate_live = Mock(return_value=(points, crop, matrix))
        return self.engine._live_alignment(self.frame, view=self.frame)

    def test_shifted_panels_cross_the_visible_features_on_both_sides(self):
        for mirror in (False, True):
            for i in (1, 2, 4):
                for tone in (0, 90, 255):
                    crop = self.crop.copy()
                    x, y = self.pose[i].astype(int)
                    # The estimated corner drifts seven pixels towards the edge.
                    crop[y-9:y+9, x-2:x+16] = tone
                    with self.subTest(mirror=mirror, feature=i, tone=tone):
                        for interior in (True, False):
                            with self.assertRaises(swap.ObscuredFace):
                                self.locate(crop, mirror=mirror, interior=interior)

    def test_do_not_reject_black_borders_exposure_or_small_reflections(self):
        for base in (10, 120, 245):
            crop = np.full_like(self.crop, base)
            self.locate(crop)
            crop[80:98, :74] = 0
            self.locate(crop)
        for tone in (0, 255):
            crop = self.crop.copy()
            crop[47:54, 67:74] = tone
            crop[81:99, 50:68] = tone  # far corner only
            self.locate(crop)
        crop = self.crop.copy()
        crop[81:100, 61:80] = 150
        self.locate(crop)

    def test_corner_pushed_just_outside_a_small_panel(self):
        for tone in (0, 90, 255):
            crop = self.crop.copy()
            # The visible corner is at x=70. The panel ends at x=68,
            # leaving an interpolated pixel and the estimated lip clear.
            crop[84:96, 57:69] = tone
            for mirror in (False, True):
                with self.subTest(tone=tone, mirror=mirror):
                    with self.assertRaises(swap.ObscuredFace):
                        self.locate(crop, mirror=mirror)

    def test_checks_original_pixels_after_colour_corrected_detection(self):
        original = self.crop.copy()
        original[81:99, 61:79] = (65, 92, 71)
        self.engine._locate_live = Mock(return_value=(self.pose, self.crop, np.eye(2, 3)))
        with self.assertRaises(swap.ObscuredFace):
            self.engine._live_alignment(original, view=self.crop)

    def test_interpolated_edge_and_moderate_contrast_panel(self):
        # A dark panel can shift the tracked lip almost to the panel edge.
        patch = self.crop.copy()
        patch[81:99, 70:88] = 0
        patch[81:99, 70] = (13, 14, 17)
        with self.assertRaises(swap.ObscuredFace):
            self.locate(patch)
        # A less distinct object can still have a clean perimeter.
        patch = np.full_like(self.crop, 158)
        patch[81:99, 61:79] = 134
        with self.assertRaises(swap.ObscuredFace):
            self.locate(patch)

    def test_compressed_panel_clears_history_instead_of_replaying_last_frame(self):
        crop = self.crop.copy()
        crop[82:99, 63:80] = 90 + crop[82:99, 63:80] % 4
        with self.assertRaises(swap.ObscuredFace):
            self.locate(crop)
        self.engine._registration = object()
        self.engine._latent = object()
        self.assertIsNone(self.engine.process(self.frame))
        self.assertIn("遮挡", self.engine.status)
        self.assertFalse(self.engine.tracking_miss)
        self.assertIsNone(self.engine._registration)
        cover, prior = object(), object()
        guard = FrameGuard(cover)
        self.assertIs(guard.select(prior, False, "", 0., "preview")[0], prior)
        shown, _ = guard.select(None, self.engine.tracking_miss, self.engine.status, .01, "preview")
        self.assertIs(shown, cover)
        self.assertIsNone(guard.previous)
