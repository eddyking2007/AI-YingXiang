# SPDX-License-Identifier: AGPL-3.0-only
"""Exercise the 128 px model space and restored eye without a camera."""
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import cv2
import numpy as np

from studio import expression as ex, swap


def eye_scene(index=1):
    anchors = np.float32([[57, 52], [71, 52], [48 if index else 80, 70], [55, 91], [73, 91]])
    x = int(anchors[index, 0])
    points = np.zeros((478, 2), np.float32)
    points[ex._ENDS[index]] = [(x-8, 52), (x+8, 52)]
    points[ex._TOP[index]] = [(x-3, 49), (x, 49), (x+3, 49)]
    points[ex._BOTTOM[index]] = [(x-3, 55), (x, 55), (x+3, 55)]
    i = 468 + 5*index
    points[i:i+5] = [(x, 52), (x+3, 52), (x, 49), (x-3, 52), (x, 55)]
    white = np.full((128, 128, 3), 92, np.uint8)
    white[49:56, x-4:x+5] = 177
    camera = white.copy()
    camera[49:56, x-1:x+2] = 71
    photo = white.copy()
    photo[49:56, x-2:x+3] = (59, 79, 113)
    return anchors, x, points, white, camera, photo


class IrisTests(TestCase):
    def test_fast_closure_needs_two_drops_and_no_visible_iris(self):
        anchors, _, pts, face, live, _ = eye_scene()
        measurement = Mock()
        measurement.result.return_value = (1, 1., .23, (.103, pts))

        def compression(history, signal=0., generated=.138):
            with patch.object(ex, "_profile_measure", return_value=(generated, pts)), \
                    patch.object(ex, "_check_closure", return_value=.103), \
                    patch.object(ex, "_profile_slit", return_value=signal), \
                    patch.object(ex, "_reshape") as reshape:
                ex.profile_blink(None, live, face, anchors, measured=measurement, history=history)
                self.assertEqual(history[-1], .103)
                return reshape.call_args.args[3] if reshape.called else 1.

        baseline = compression([])
        self.assertLess(compression([.32, .22]), baseline - .1)
        self.assertEqual(compression([.32, .22], signal=.5), baseline)
        self.assertEqual(compression([.12, .11]), baseline)
        self.assertEqual(compression([.32, .08]), baseline)
        self.assertEqual(compression([.32, .22], generated=.095), 1.)

    def test_only_washed_out_eye_in_both_directions_and_resolutions(self):
        for i in (0, 1):
            anchors, x, pts, white, live, photo = eye_scene(i)
            shading = ex.photo_irises(photo, pts)
            self.assertEqual(set(shading), {i})
            self.assertFalse(np.shares_memory(shading[i].iris, photo))
            for scale in (1, 4):
                face = cv2.resize(white, (128*scale,)*2, interpolation=cv2.INTER_NEAREST)
                before = face.copy()
                with patch.object(ex, "_profile_measure", return_value=(.32, pts)):
                    out = ex.profile_iris(None, live, face, anchors, (i, 1., .17, (.34, pts)), shading)
                np.testing.assert_array_equal(face, before)
                self.assertLess(int(out[52*scale, x*scale, 0]), 150)
                self.assertTrue(np.all(out <= face))
                mask = np.ones(out.shape[:2], bool)
                mask[48*scale:57*scale, (x-6)*scale:(x+6)*scale] = False
                np.testing.assert_array_equal(out[mask], face[mask])

    def test_iris_on_return_in_shadow_needs_relative_light_and_clear_gaze(self):
        for i in (0, 1):
            anchors, x, pts, white, live, photo = eye_scene(i)
            iris = ex.photo_irises(photo, pts)
            eye = (i, 1., .22, (.34, pts))
            # The near eye is stationary as the far eye comes back into view.
            anchors[1 - i, 0] += (1 - 2 * i) * 13
            dim = np.rint(white * .64).astype(np.uint8)
            dim[57:65] = 133
            with patch.object(ex, "_profile_measure", return_value=(.21, pts)):
                correct = ex.profile_iris(None, live, dim, anchors, eye, iris)
                self.assertLess(int(correct[52, x, 0]), int(dim[52, x, 0]) - 10)
                bright_cheek = dim.copy()
                bright_cheek[57:65] = 205
                pupil = dim.copy()
                pupil[49:56, x-1:x+2] = 34
                for src, result in ((white, dim), (live, bright_cheek), (live, pupil)):
                    self.assertIs(ex.profile_iris(None, src, result, anchors, eye, iris), result)
                anchors[1 - i, 0] += (1 - 2 * i) * 5
                self.assertIs(ex.profile_iris(None, live, dim, anchors, eye, iris), dim)

    def test_blink_unreliable_gaze_existing_pupil_or_weak_photo_skips(self):
        a, x, p, white, live, photo = eye_scene()
        iris = ex.photo_irises(photo, p)
        self.assertIsNone(ex.photo_irises(white, p))
        self.assertIsNone(ex.photo_irises(photo, None))
        self.assertIsNone(ex.photo_irises(photo, p * np.nan))
        shut = p.copy()
        shut[ex._TOP[1]] = shut[ex._BOTTOM[1]]
        self.assertIsNone(ex.photo_irises(photo, shut))
        for src, face, ref, gap, generated in (
            (white, white, iris, .4, .3), (live, white, iris, .08, .4),
            (live, white, iris, .4, .09), (live, live, iris, .4, .4),
            (live, white, None, .4, .4), (live, white, iris, .4, None),
        ):
            measure = (generated, p) if generated else None
            with patch.object(ex, "_profile_measure", return_value=measure):
                out = ex.profile_iris(None, src, face, a, (1, 1., .17, (gap, p)), ref)
            self.assertIs(out, face)

    def test_zoom_reversible_and_bounded_for_both_directions(self):
        anchors, *_ = eye_scene()
        self.assertIsNone(swap._profile_zoom(swap._ARC))
        zoom = swap._profile_zoom(anchors)
        self.assertAlmostEqual(zoom[0, 0], 1.08, places=6)
        center = np.float32([64, 68, 1])
        np.testing.assert_allclose(zoom @ center, center[:2])
        anchors[2, 0] = 80
        np.testing.assert_array_equal(swap._profile_zoom(anchors), zoom)
        anchors[2, 0] = 64
        self.assertIsNone(swap._profile_zoom(anchors))

    def test_rejects_echo_of_zoomed_or_rebalanced_frame_before_inverse(self):
        a, _, _, _, camera, _ = eye_scene()
        zoom = swap._profile_zoom(a)
        gain = np.float32([1.15, 1., .86])
        enlarged = cv2.warpAffine(camera, zoom, (128, 128), flags=cv2.INTER_CUBIC)
        e = swap.SwapEngine.__new__(swap.SwapEngine)
        e._image = SimpleNamespace(name="image", type="tensor(float)")
        e._identity = SimpleNamespace(name="person")
        e._swapper = Mock()
        for echo in (camera, enlarged, swap._apply_gain(enlarged, gain)):
            e._swapper.run.return_value = [cv2.dnn.blobFromImage(echo, 1 / 255, swapRB=True)]
            with self.assertRaisesRegex(ValueError, "未成功替换"):
                e._predict_face(camera, None, camera, gain, zoom)
