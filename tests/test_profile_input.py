# SPDX-License-Identifier: AGPL-3.0-only
"""A repeated profile correction may carry a measurement, never eye pixels."""
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import cv2
import numpy as np

from studio import expression as ex
from studio.motion import DimEye
from tests.test_profile_aperture import eye
from tests.test_profile_recovery import scene


class ProfileInputTests(TestCase):
    def test_only_successful_recovery_arms_the_following_frame(self):
        for i in (0, 1):
            anchors, points, camera, face, second = scene(i)
            second[:46] = face[:46]
            live = i, 1., .17, (.32, points)
            for recovered, expected in ((.15, None), (.27, None), (.30, (i, .32)), (.43, None), (None, None)):
                dim = DimEye(None)
                retry = (recovered, points) if recovered is not None else None
                with (patch.object(ex, "_profile_measure", side_effect=[(.18, points), retry]),
                      patch.object(ex, "_profile_slit", return_value=.35)):
                    out = ex.recover_profile_eye(None, camera, face, anchors, live,
                                                 lambda _: second.copy(), dim=dim)
                self.assertEqual(dim.contrast, expected)
                self.assertEqual(out is face, recovered is None or recovered <= .18)

    def test_preparation_uses_current_camera_texture_and_not_the_static_photo(self):
        for i in (0, 1):
            anchors, points, camera, _, _ = scene(i)
            previous = SimpleNamespace(rigid=1., eye_contrast=(i, .32))
            live = i, 1., .17, (.32, points)
            dim = DimEye(None)
            with (patch.object(ex, "_open_lid_agreement", return_value=1.),
                  patch.object(ex, "_open_signal", return_value=.35)):
                for picture in (camera, cv2.add(camera, (20, 20, 20, 0))):
                    original = picture.copy()
                    out = ex.profile_input(picture, anchors, live, previous, dim)
                    x = int(anchors[i, 0])
                    self.assertTrue(np.any(out[50:58, x-4:x+4] != picture[50:58, x-4:x+4]))
                    np.testing.assert_array_equal(out[76:], picture[76:])
                    np.testing.assert_array_equal(original, picture)
                    self.assertEqual(dim.contrast, (i, .32))

    def test_old_opening_cannot_force_a_cue_in_dim_light_or_after_a_brow_change(self):
        anchors, points, camera, face, second = scene()
        previous = SimpleNamespace(rigid=1., eye_contrast=(0, .32))
        live = 0, 1., .17, (.32, points)
        dim = DimEye(None)
        dark = camera // 2
        with (patch.object(ex, "_open_lid_agreement", return_value=1.),
              patch.object(ex, "_open_signal", return_value=.35)):
            self.assertIs(ex.profile_input(dark, anchors, live, previous, dim), dark)
        centre = points[ex._ENDS[0]].mean(0)
        second[:46] = face[:46]
        self.assertTrue(ex._stable_brow(face, second, centre))
        second[32:40, 51:61] = 195
        self.assertFalse(ex._stable_brow(face, second, centre))
        self.assertFalse(ex._stable_brow(face, second, [8, 8]))
        self.assertIsNone(dim.contrast)

    def test_loss_blink_turn_disagreement_and_weak_signal_cancel(self):
        anchors, points, camera, _, _ = scene()
        for gap, prior, rigid, signal, agree in (
            (.10, (0, .31), 1., .35, 1.), (.30, None, 1., .35, 1.),
            (.30, (1, .31), 1., .35, 1.), (.30, (0, .31), .4, .35, 1.),
            (.30, (0, .20), 1., .35, 1.), (.30, (0, .31), 1., .06, 1.),
            (.30, (0, .31), 1., .35, 0.),
        ):
            dim = DimEye(None)
            live = 0, 1., .17, (gap, points)
            prev = SimpleNamespace(rigid=rigid, eye_contrast=prior)
            with (patch.object(ex, "_open_signal", return_value=signal),
                  patch.object(ex, "_open_lid_agreement", return_value=agree)):
                self.assertIs(ex.profile_input(camera, anchors, live, prev, dim), camera)
                self.assertIsNone(dim.contrast)
                self.assertIs(ex.profile_input(camera, anchors, None, prev, dim), camera)

    def test_recheck_only_reduces_excess_opening_on_the_visible_eye(self):
        for i in (0, 1):
            camera, points = eye(i, .07, 96)
            _, opposite = eye(1-i, .07, 96)
            points += opposite
            x = 46 if i == 0 else 82
            anchors = scene(i)[0]
            anchors[:, 0] += x - anchors[i, 0]
            live = i, 1., .17, (.30, points)
            for scale in (1, 4):
                face = cv2.resize(camera, (128*scale,)*2)
                original = face.copy()
                with (patch.object(ex, "_profile_measure", return_value=(.39, points)),
                      patch.object(ex, "_open_signal", return_value=.35)):
                    result = ex.finish_profile_eye(None, camera, face, anchors, live)
                np.testing.assert_array_equal(original, face)
                y, u = np.nonzero(np.any(result != face, axis=2))
                self.assertTrue(len(y))
                self.assertLess(abs(y / scale - 52).max(), 16)
                self.assertLess(abs(u / scale - x).max(), 17)
                for value in (None, (.20, points), (.30, points), (.55, points)):
                    with patch.object(ex, "_profile_measure", return_value=value):
                        self.assertIs(ex.finish_profile_eye(None, camera, face, anchors, live), face)

    def test_a_blink_or_reopening_is_not_measured_or_compressed_again(self):
        camera, points = eye(1, 0, 90)
        points += eye(0)[1]
        anchors = scene(1)[0]
        live = 1, 1., .17, (.32, points)
        with (patch.object(ex, "_open_lid_agreement", return_value=1.),
              patch.object(ex, "_open_signal", return_value=.35),
              patch.object(ex, "_profile_measure") as probe):
            for history in ((.10, .32), (.39, .32), (.33, .30, .12, .32)):
                for reinforced in (True, False):
                    result = ex.finish_profile_eye(
                        None, camera, camera, anchors, live, history=history, reinforced=reinforced)
                    self.assertIs(result, camera)
            probe.assert_not_called()
