# SPDX-License-Identifier: AGPL-3.0-only
"""Local nose correction on synthetic geometry and pixels only."""

from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import cv2
import numpy as np

from studio import swap
from studio.profile_render import _nose_motion, _profile_tip


def landmarks(turn=8, span=36):
    return np.float32([[64 - span / 2, 52], [64 + span / 2, 52],
                       [64 + turn, 72], [50, 92], [78, 92]])


def marker(scale, points):
    """Blue nose spot, green horizontal bands and red detail across the entire face."""
    y, x = (np.indices((128 * scale,) * 2, np.float32) + .5) / scale - .5
    cx, cy = points[2]
    spot = 240 * np.exp(-((x - cx)**2 + (y - cy)**2) / 5)
    return np.dstack((spot, y * 1.8 + 5, (x * 17 + y * 11) % 251)).astype(np.uint8)


def center(image):
    m = cv2.moments(image[:, :, 0])
    return np.array([m['m10'], m['m01']]) / m['m00']


class ProfileTipTests(TestCase):
    def setUp(self):
        self.points = np.float32([[57, 51], [70, 51], [79, 72], [58, 91], [69, 91]])
        self.live = np.full((128, 128, 3), 175, np.uint8)
        self.live[:, :74] = (88, 100, 129)
        self.live[66:74, 74:79] = (100, 105, 130)
        self.face = self.live.copy()
        self.face[77, 75:84] = 144

    def test_clear_only_the_spur_in_both_directions_at_both_sizes(self):
        for scale in (1, 4):
            for tone in [(15, 30, 46), (56, 75, 82), (100, 117, 133), (115, 115, 115)]:
                with self.subTest(scale=scale, tone=tone):
                    self.face[76, 76:83] = tone
                    face = self.face.repeat(scale, 0).repeat(scale, 1)
                    before = face.copy()
                    result = _profile_tip(face, self.live, self.points)
                    np.testing.assert_array_equal(before, face)
                    np.testing.assert_array_equal(before[:77*scale], result[:77*scale])
                    np.testing.assert_array_equal(before[78*scale:], result[78*scale:])
                    np.testing.assert_array_equal(before[:, :74*scale], result[:, :74*scale])
                    self.assertGreater(int(result[77*scale:78*scale, 77*scale:81*scale].max()), 151)
                    mirrored = self.points[[1, 0, 2, 4, 3]].copy()
                    mirrored[:, 0] = 127 - mirrored[:, 0]
                    flipped = _profile_tip(face[:, ::-1], self.live[:, ::-1], mirrored)
                    np.testing.assert_array_equal(flipped[:, ::-1], result)

    def test_keep_real_marks_isolated_dots_and_patterned_backgrounds(self):
        textured = self.live.copy()
        textured[:, 86::2] = 115
        dot = self.live.copy()
        dot[77, 79] = 144
        for generated, live, anchors in [(self.face, self.face, self.points),
                                         (dot, self.live, self.points),
                                         (self.face, textured, self.points),
                                         (self.face, self.live, landmarks())]:
            for scale in (1, 4):
                face = generated.repeat(scale, 0).repeat(scale, 1)
                np.testing.assert_array_equal(_profile_tip(face, live, anchors), face)


class NoseMotionTests(TestCase):
    def test_frontal_tiny_motion_and_unreliable_projection_skip_the_warp(self):
        face = marker(1, landmarks())
        with patch.object(cv2, 'remap') as remap:
            for turn, span in ((0, 36), (.1, 36), (-.1, 36), (8, 24), (8, 18),
                               (8, 46), (8, 48), (16, 36), (-16, 36)):
                with self.subTest(turn=turn, span=span):
                    self.assertIs(_nose_motion(face, landmarks(turn, span)), face)
            remap.assert_not_called()

    def test_missing_nonfinite_crossed_or_misplaced_points_are_ignored(self):
        face = marker(1, landmarks())
        p = landmarks()
        invalid = [None, p[:3], p.T, p[[1, 0, 2, 3, 4]], p[[0, 1, 2, 4, 3]]]
        for x in (42, 85, 86):
            shifted = p.copy()
            shifted[:, 0] += x - p[2, 0]
            invalid.append(shifted)
        for i, axis, value in ((0, 1, np.nan), (1, 0, np.inf), (2, 0, -np.inf),
                               (3, 1, np.nan), (4, 0, np.nan),
                               (2, 1, 63), (2, 1, 80), (1, 1, 73), (3, 1, 72)):
            altered = p.copy()
            altered[i, axis] = value
            invalid.append(altered)
        for i, points in enumerate(invalid):
            with self.subTest(case=i):
                self.assertIs(_nose_motion(face, points), face)

    def test_midline_follows_both_eyes_and_lips_instead_of_image_center(self):
        points = landmarks(turn=2)
        points[3:, 0] += 4
        for offset in (-6, 0, 6):
            shifted = points + np.float32([offset, 0])
            face = marker(1, shifted)
            self.assertIs(_nose_motion(face, shifted), face)

    def test_horizontal_correction_is_local_bounded_and_towards_the_midline(self):
        for scale in (1, 4):
            for turn in (-10, 10):
                with self.subTest(scale=scale, turn=turn):
                    points = landmarks(turn)
                    face = marker(scale, points)
                    saved = face.copy()
                    result = _nose_motion(face, points)
                    dx, dy = (center(result) - center(face)) / scale
                    self.assertGreater(-np.sign(turn) * dx, .5)
                    self.assertLessEqual(abs(dx), 1.35 + .04)
                    self.assertAlmostEqual(dy, 0, delta=.02)
                    self.assertEqual(result.dtype, face.dtype)
                    self.assertFalse(np.shares_memory(face, result))
                    np.testing.assert_array_equal(face, saved)
                    np.testing.assert_array_equal(points, landmarks(turn))
                    np.testing.assert_array_equal(result[:, :, 1], face[:, :, 1])
                    # Eye and lip rows, plus both sides of the silhouette, are pinned.
                    for part in (np.s_[:59*scale], np.s_[85*scale:],
                                 np.s_[:, :35*scale], np.s_[:, 93*scale:]):
                        np.testing.assert_array_equal(result[part], saved[part])

    def test_projection_fades_smoothly_and_flat_colour_stays_flat(self):
        p = landmarks()
        face = marker(1, p)
        shifts = [center(face)[0] - center(_nose_motion(face, landmarks(span=s)))[0]
                  for s in (24, 26, 28, 30, 32)]
        self.assertTrue(np.all(np.diff(shifts) > 0), shifts)
        face[:] = (43, 91, 147)
        np.testing.assert_array_equal(_nose_motion(face, p), face)

    def test_mirroring_the_frame_and_landmarks_mirrors_the_correction(self):
        for scale in (1, 4):
            with self.subTest(scale=scale):
                p = landmarks(6.25)
                p[2, 1] += .375
                mirror = p[[1, 0, 2, 4, 3]].copy()
                mirror[:, 0] = 127 - mirror[:, 0]
                face = marker(scale, p)
                result = _nose_motion(face, p)
                mirrored = _nose_motion(cv2.flip(face, 1), mirror)
                np.testing.assert_allclose(cv2.flip(result, 1), mirrored, atol=1)

    def test_swap_skips_nose_warp_when_foreground_is_present(self):
        # Exercise the real branch with a fake network and an opaque foreground marker.
        engine = swap.SwapEngine.__new__(swap.SwapEngine)
        engine._image = SimpleNamespace(name='image', type='tensor(float)')
        engine._identity = SimpleNamespace(name='identity', type='tensor(float)')
        engine._latent = np.ones((1, 512), np.float32)
        engine._swapper = Mock()
        engine._swapper.run.return_value = [np.full((1, 3, 128, 128), .6, np.float32)]
        frame = np.full((128, 128, 3), 42, np.uint8)
        engine._live_alignment = Mock(return_value=(landmarks(), frame, np.eye(2, 3)))
        with patch.object(swap, 'foreground', side_effect=[object(), None]), \
                patch.object(swap, 'draw_foreground', side_effect=lambda image, obj: image) as draw, \
                patch.object(swap, '_nose_motion', wraps=_nose_motion) as warp:
            self.assertIsNotNone(engine.process(frame))
            draw.assert_called_once()
            warp.assert_not_called()
            self.assertIsNotNone(engine.process(frame))
            warp.assert_called_once()
            np.testing.assert_allclose(warp.call_args.args[1], landmarks())
