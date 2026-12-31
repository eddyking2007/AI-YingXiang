# SPDX-License-Identifier: AGPL-3.0-only
"""Eye motion on steep turns, using just artificial strips of colour."""
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from studio import expression as ex
from tests.test_lowlight import dim_scene


class EyeMotionTests(TestCase):
    def test_relax_lid_agreement_only_for_a_supported_opening(self):
        for i in (0, 1):
            a, p, crop, _, _ = dim_scene(i)
            x = int(a[i, 0])

            def confidence(frame, gap=.335):
                return ex._dim_opening(frame, p, i, a[i], gap)

            # Reflected gap is ~.26. At .335 a faint disc may corroborate
            # an open lid. A blink or a large disagreement still takes priority.
            self.assertGreater(confidence(crop), .5)
            for gap in (.08, .22, .36):
                self.assertEqual(confidence(crop, gap), 0)
            for width in (1, 3):
                for rows in (1, 2):
                    for y in range(49, 56):
                        noise = np.full_like(crop, 95)
                        left = x - width // 2
                        noise[y:y+rows, left:left+width] = 66
                        self.assertEqual(confidence(noise), 0)
            p[ex._TOP[1-i]] = p[ex._BOTTOM[1-i]]
            self.assertEqual(confidence(crop), 0)

    def test_dim_support_fades_at_both_exposure_limits(self):
        for i in (0, 1):
            a, p, crop, _, _ = dim_scene(i)
            scores = [ex._dim_opening(crop - 89 + v, p, i, a[i], .335)
                      for v in range(40, 124)]
            self.assertEqual(scores[0], 0)
            self.assertGreater(max(scores), .5)
            self.assertEqual(scores[-1], 0)
            self.assertLess(abs(np.diff(scores)).max(), .10)

    def test_small_opening_gain_recovers_texture_but_not_flat_colour(self):
        for i in (0, 1):
            a, p, crop, face, _ = dim_scene(i)
            x = int(a[i, 0])
            saved = face.copy()
            flat = np.full_like(face, 115)
            texture = flat.copy()
            texture[49:56, x-1:x+2] = 50

            def recover(picture, landmarks):
                with patch.object(ex, "_profile_measure", side_effect=[(.107, p), (.126, landmarks)]):
                    return ex.recover_profile_eye(None, crop, face, a, (i, 1., .2, (.27, p)),
                                                  lambda _: picture)

            result = recover(texture, p)
            self.assertLess(int(result[52, x, 1]), 90)
            np.testing.assert_array_equal(result[80:], saved[80:])
            np.testing.assert_array_equal(recover(flat, p), saved)
            wrong = p.copy()
            wrong[468+5*i, 0] += 4
            self.assertIs(recover(texture, wrong), face)
            np.testing.assert_array_equal(face, saved)

    def test_no_shade_step_at_the_end_of_a_bright_slit(self):
        a, p, crop, face, _ = dim_scene(0)
        face[:] = 132
        crop[:] = 160
        crop[50:54, 56:59] = 147
        p[ex._TOP[1], 1] = 49.5
        p[ex._BOTTOM[1], 1] = 54.5
        refs = {0: ex._EyeShading(np.full((31, 31), .32, np.float32), None)}
        eye = (0, 1., .2, (.34, p))
        levels = []
        for gap in np.linspace(.21, .25, 81):
            with patch.object(ex, "_profile_measure", return_value=(gap, p)):
                out = ex.profile_iris(None, crop, face, a, eye, refs)
            levels.append(int(out[52, 57, 1]))
        self.assertLess(max(levels), 120)
        self.assertLessEqual(abs(np.diff(levels)).max(), 2)

    def test_consistent_centre_with_fainter_camera_scan_does_not_flash(self):
        a, p, crop, face, _ = dim_scene(0)
        face[:] = 132
        crop[:] = 160
        crop[50:54, 56:59] = 147
        p[ex._TOP[1], 1] = 49.5
        p[ex._BOTTOM[1], 1] = 54.5
        refs = {0: ex._EyeShading(np.full((31, 31), .32, np.float32), None)}
        eye = (0, 1., .2, (.34, p))
        levels = []
        for weight in (1., .45, .75, 0.):
            with (patch.object(ex, "_profile_measure", return_value=(.167, p)),
                  patch.object(ex, "_profile_gaze", return_value=(.47, 7, weight))):
                out = ex.profile_iris(None, crop, face, a, eye, refs)
            levels.append(int(out[52, 57, 1]))
        self.assertLessEqual(np.ptp(levels[:3]), 4)
        self.assertLess(max(levels[:3]), 115)
        self.assertEqual(levels[-1], 132)

    def test_only_compensate_lagging_shade_with_matching_camera_evidence(self):
        shade = np.ones((33, 65), np.float32)
        shade[:, 23:42] = .32
        for i in (0, 1):
            a, p, _, face, _ = dim_scene(i)
            face[:] = 115
            x = int(a[i, 0])

            def centre(goal, measured, rendered):
                pts = p.copy()
                pts[468+5*i, 0] = x + (rendered - .5) * 14
                out = ex._shade_opening(face, pts, i, shade, goal, measured, 115, .18,
                                        .32, 1., dark_photo=True)
                weights = np.maximum(115. - out[52, :, 1], 0)
                return np.average(np.arange(128) - x, weights=weights)

            for sign in (1, -1):
                goal = .5 + sign*.07
                aligned = centre(goal, goal, goal)
                lagging = centre(goal, goal, .5)
                self.assertAlmostEqual(aligned, sign*.98, delta=.12)
                self.assertTrue(.25 < (lagging-aligned)*sign < .85)
                self.assertAlmostEqual(centre(goal, 1-goal, goal), centre(goal, 1-goal, .5))
