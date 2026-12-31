# SPDX-License-Identifier: AGPL-3.0-only
"""Lighting samples at the hidden cheek, without model weights."""

from unittest import TestCase

import numpy as np

from studio.light import profile_weights
from studio.swap import _match_light, _samples, _soft_alpha


def mirrored(points):
    out = points[[1, 0, 2, 4, 3]].copy()
    out[:, 0] = 127 - out[:, 0]
    return out


class ProfileLightTests(TestCase):
    def setUp(self):
        self.pose = np.float32([[54, 52], [68, 52], [77, 71], [62, 92], [70, 92]])
        self.face = np.full((128, 128, 3), (115, 140, 165), np.uint8)
        self.wall = np.s_[58:86, 81:]
        self.live = self.face.copy()
        self.live[self.wall] = (190, 196, 202)

    def measured(self, pose, live=None, face=None, weights=None):
        a = self.face if face is None else face
        b = self.live if live is None else live
        w = _samples() if weights is None else weights
        return profile_weights(a, b, b.astype(np.float32) - a, w, pose)

    def test_one_level_wall_change_cannot_relight_a_stationary_nose(self):
        # The first colour differs by exactly 75 in one channel. The
        # adjacent colour crosses the valid-sample boundary.
        for bgr, channel, step in [((190, 196, 202), 0, 1), ((40, 84, 128), 0, -1),
                                   ((140, 65, 165), 1, -1), ((150, 160, 240), 2, 1)]:
            for order, pose in ((1, self.pose), (-1, mirrored(self.pose))):
                for offset in (0, step):
                    with self.subTest(bgr=bgr, order=order, offset=offset):
                        wall = list(bgr)
                        wall[channel] += offset
                        self.live[self.wall] = wall
                        result, _ = _match_light(self.face, self.live[:, ::order], pose)
                        np.testing.assert_array_equal(result, self.face)

    def test_mirrored_paths_agree_and_never_restore_a_rejected_sample(self):
        weights = _samples().copy()
        weights[67:77, ::2] = 0
        saved = [v.copy() for v in (self.live, self.face, weights, self.pose)]
        actual = self.measured(self.pose, weights=weights)
        other = self.measured(mirrored(self.pose), self.live[:, ::-1],
                              self.face[:, ::-1], weights[:, ::-1])
        np.testing.assert_array_equal(actual, other[:, ::-1])
        np.testing.assert_array_equal(actual[:, :78], weights[:, :78])
        self.assertEqual(actual.dtype, np.float32)
        self.assertTrue(np.all((0 <= actual) & (actual <= weights)))
        self.assertGreater(weights[self.wall].sum(), 80)
        self.assertEqual(actual[self.wall].sum(), 0)
        for value, original in zip((self.live, self.face, weights, self.pose), saved):
            np.testing.assert_array_equal(value, original)

    def test_foreground_stops_the_path_and_real_side_light_is_retained(self):
        # The cheek is bright too, but a strand separates it from the wall.
        self.live[58:86, 100:103] = (34, 49, 57)
        np.testing.assert_array_equal(self.measured(self.pose), _samples())
        flat = self.face - 27
        np.testing.assert_array_equal(self.measured(self.pose, flat), _samples())
        self.live[:] = self.face
        self.live[58:86, 70:81] += 43
        np.testing.assert_array_equal(self.measured(self.pose), _samples())

    def test_either_image_can_show_the_exterior_and_tip_samples_are_preserved(self):
        self.live[58:86, 75:81] = self.live[71, 84]
        for a, b in ((self.live, self.face), (self.face, self.live)):
            actual = self.measured(self.pose, a, b)
            np.testing.assert_array_equal(actual[:, :78], _samples()[:, :78])
            self.assertGreater(actual[71, 78], actual[71, 79])
            self.assertEqual(actual[71, 80], 0)
            self.assertEqual(actual[self.wall].sum(), 0)

    def test_frontal_occluded_and_implausible_poses_do_not_change_sampling(self):
        wide = self.pose.copy()
        wide[:2, 0] = [46, 80]
        centred = self.pose.copy()
        centred[2, 0] = 62
        for p in (None, wide, centred, self.pose - [0, 12], self.pose[[1, 0, 2, 4, 3]]):
            self.assertIs(self.measured(p), _samples())

    def test_subpixel_pose_steps_do_not_switch_the_cheek_on_or_off(self):
        for field in ('span', 'tip', 'height'):
            samples = []
            for step in np.arange(-.25, 30, .125):
                p = self.pose.copy()
                if field == 'span':
                    p[:2, 0] = (61 - step / 2, 61 + step / 2)
                elif field == 'tip':
                    p[2, 0] = 61 + step
                else:
                    p[:2, 1] = 35 + step
                samples.append(self.measured(p)[71, 81])
            self.assertEqual(min(samples), 0, field)
            self.assertEqual(max(samples), 1, field)
            self.assertLess(abs(np.diff(samples)).max(), .07, field)

    def test_one_spurious_background_sample_cannot_enable_a_weak_fit(self):
        y, x = np.nonzero(_samples()[:42])
        self.live[:] = 0
        self.live[y[:179], x[:179]] = self.face[y[:179], x[:179]] + 27
        self.live[self.wall] = (191, 197, 203)
        for blue in (191, 190):
            self.live[71, 83, 0] = blue
            result, mask = _match_light(self.face, self.live, self.pose)
            np.testing.assert_array_equal(result, self.face)
            np.testing.assert_array_equal(mask, _soft_alpha())

    def test_clipping_either_end_of_a_camera_channel_fades_out_before_rejection(self):
        for base, start, green, red in [((230, 150, 110), 218, 173, 108),
                                        ((30, 145, 110), 0, 161, 95)]:
            self.face[:] = self.live[:] = base
            steps = []
            for blue in range(start, start + 38):
                self.live[self.wall] = (blue, green, red)
                out, _ = _match_light(self.face, self.live, self.pose)
                steps.append(out[58:85, 47:80].astype(int))
                if blue in (5, 6, 249, 250):
                    np.testing.assert_array_equal(out, self.face)
            self.assertLessEqual(np.abs(np.diff(steps, axis=0)).max(), 2)

    def test_weak_illumination_and_matte_ease_in_together(self):
        y, x = np.nonzero(_samples()[:42])
        self.live[:] = 0
        colour, alpha = [], []
        for n in range(179, 262):
            self.live[y[:n], x[:n]] = self.face[y[:n], x[:n]] + 27
            result, mask = _match_light(self.face, self.live, self.pose)
            colour.append(result.astype(int))
            alpha.append(mask.astype(int))
        for data, limit in ((colour, 3), (alpha, 16)):
            np.testing.assert_array_equal(data[0], data[1])
            self.assertGreater(np.abs(data[-1] - data[0]).max(), 20)
            self.assertLessEqual(np.abs(np.diff(data, axis=0)).max(), limit)

        # Obstructions take the original non-profile branch.
        self.live[y[180:], x[180:]] = 0
        result, _ = _match_light(self.face, self.live, None)
        self.assertGreater(np.abs(result.astype(int) - self.face).max(), 20)
