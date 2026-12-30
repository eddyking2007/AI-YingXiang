# SPDX-License-Identifier: AGPL-3.0-only
"""Low-contrast profile eyes without a camera, models or personal images."""
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from studio import expression as ex


def dim_scene(index):
    anchors = np.float32([[57, 52], [71, 52], [48 if index else 80, 70], [55, 91], [73, 91]])
    points = np.zeros((478, 2), np.float32)
    x = int(anchors[index, 0])
    # The mirrored probe places the two estimates 34 px apart.
    for i, cx in ((index, x), (1-index, x + (1-2*index)*34)):
        points[ex._ENDS[i]] = [(cx-7, 52), (cx+7, 52)]
        points[ex._TOP[i]] = [(cx-3, 50), (cx, 50), (cx+3, 50)]
        points[ex._BOTTOM[i]] = [(cx-3, 54), (cx, 54), (cx+3, 54)]
        points[468+5*i] = (cx, 52)
    crop = np.full((128, 128, 3), 95, np.uint8)
    crop[50:56, x-1:x+2] = 89
    face = np.full_like(crop, (78, 100, 123))
    retry = np.full_like(crop, (220, 137, 196))
    retry[51:55, x-2:x+3] = (22, 33, 64)
    return anchors, points, crop, face, retry


class LowLightTests(TestCase):
    def test_only_generated_luminance_changes_and_both_directions_work(self):
        for i in (0, 1):
            anchors, points, crop, face, retry = dim_scene(i)
            self.assertEqual(ex._profile_slit(crop, points, i), 0.)
            outputs = []
            for camera in (crop, crop + 14):
                saved = camera.copy()
                render = Mock(return_value=retry.copy())
                with patch.object(ex, "_profile_measure", side_effect=[(.08, points), (.27, points)]):
                    out = ex.recover_profile_eye(None, camera, face, anchors, (i, 1., .2, (.27, points)), render)
                render.assert_called_once()
                np.testing.assert_array_equal(camera, saved)
                np.testing.assert_array_equal(out[75:], face[75:])
                difference = out.astype(np.int16) - face
                self.assertGreater(np.abs(difference).max(), 5)
                self.assertLessEqual(np.ptp(difference, axis=2).max(), 1)
                outputs.append(out)
            np.testing.assert_array_equal(*outputs)

    def test_blinks_flat_shadows_and_conflicting_measurements_never_retry(self):
        a, p, image, face, _ = dim_scene(0)
        shut = p.copy()
        shut[ex._TOP[1]] = shut[ex._BOTTOM[1]]
        flat = np.full_like(image, 93)
        for crop, gap, mesh in ((image, .07, p), (image, .21, p), (image, .27, shut),
                                (flat, .27, p), (image + 65, .27, p)):
            render = Mock()
            with patch.object(ex, "_profile_measure") as measure:
                out = ex.recover_profile_eye(None, crop, face, a, (0, 1., .2, (gap, mesh)), render)
            self.assertIs(out, face)
            measure.assert_not_called()
            render.assert_not_called()

    def test_preserve_an_open_prediction_and_reject_a_displaced_pupil(self):
        a, p, image, face, retry = dim_scene(1)
        moved = p.copy()
        moved[473, 0] += 4
        for first, attempts in ((.22, 0), (.09, 1)):
            render = Mock(return_value=retry.copy())
            with patch.object(ex, "_profile_measure", side_effect=[(first, p), (.27, moved)]):
                out = ex.recover_profile_eye(None, image, face, a, (1, 1., .2, (.27, p)), render)
            self.assertIs(out, face)
            self.assertEqual(render.call_count, attempts)
