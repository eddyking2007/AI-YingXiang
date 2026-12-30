# SPDX-License-Identifier: AGPL-3.0-only
"""Partial faces returning along the lower edge, using synthetic geometry."""

from unittest import TestCase
from unittest.mock import Mock

import numpy as np

from studio import swap
from studio.profile import ProfileCheck
from studio.video import FrameGuard
from tests.test_exit_corner import _project


# Each tuple contains aligned landmarks and the apparent bottom clearance.
# In each case the detector has moved a cropped mouth back into view.
CASES = (
    # A wide eye pair with close-set lip corners.
    ([[44, 51], [84, 53], [68, 72], [52, 91], [79, 91]], 12),
    # A profile with a foreshortened mouth and a low nose.
    ([[58, 53], [70, 49], [78, 73], [65, 93], [72, 90]], 15),
    # The visible jaw is much shorter than the eye-to-nose distance.
    ([[53, 51], [75, 49], [77, 74], [59, 93], [75, 91]], 20),
    # Apparent front view despite strong yaw, or a collapsed jaw.
    ([[48, 50], [80, 52], [51, 74], [49, 92], [71, 93]], 22),
    ([[52, 51], [77, 51], [47, 77], [48, 90], [66, 91]], 22),
)


class ReentryTurnTests(TestCase):
    def test_foreshortened_profile_facing_away_can_reenter_one_frame_sooner(self):
        pose = [[57, 49], [71, 52], [48, 74], [59, 89], [69, 92]]
        collapsed = [*pose[:3], [60, 89], [68, 92]]
        inward = [*pose[:2], [80, 74], *pose[3:]]
        for mirror in (True, False):
            for zoom in (1, 2.5):
                opts = dict(zoom=zoom, mirror=mirror, roll=40 if mirror else -40)
                with self.subTest(**opts):
                    swap._check_frame_margin(*_project(pose, bottom=19, **opts), False)
                    for anchors, edge in ((pose, dict(bottom=17)), (pose, dict(bottom=19, side=12)),
                                          (collapsed, dict(bottom=19)), (inward, dict(bottom=19))):
                        with self.assertRaisesRegex(ValueError, "边缘"):
                            swap._check_frame_margin(*_project(anchors, **edge, **opts), False)

    def test_horizontal_exit_checks_vertical_clearance_independently_of_side(self):
        folded = [[48, 51], [80, 52], [69, 69.5], [52, 94], [77, 93]]
        sheared = [[48, 52], [80, 50], [70, 68], [51, 94], [78, 89]]
        for mirror in (False, True):
            opts = dict(mirror=mirror, roll=88 if mirror else -88)
            for tracked in (False, True):
                for pose in (folded, sheared):
                    with self.assertRaisesRegex(ValueError, "边缘"):
                        swap._check_frame_margin(*_project(pose, bottom=19, **opts), tracked)
                    swap._check_frame_margin(*_project(pose, bottom=35, side=26, **opts), tracked)
                swap._check_frame_margin(*_project(swap._ARC + [8, 0], bottom=19, **opts), tracked)

    def test_rolled_upper_exit_needs_both_skew_and_a_short_lower_face(self):
        distorted = [[45, 57], [83, 47], [64, 74], [50, 92], [78, 87]]
        balanced = [*distorted[:2], [64, 70], *distorted[3:]]
        for mirror in (False, True):
            opts = dict(mirror=mirror, roll=55 if mirror else -55)
            with self.assertRaisesRegex(ValueError, "边缘"):
                swap._check_frame_margin(*_project(distorted, top=17, **opts), True)
            swap._check_frame_margin(*_project(balanced, top=17, **opts), True)
            swap._check_frame_margin(*_project(distorted, top=17, mirror=mirror), True)

    def test_rolled_corner_uses_the_direction_of_the_nose_shift(self):
        tilted = [[46, 52], [82, 51], [70, 72], [50, 94], [78, 90]]
        opposite = [*tilted[:2], [58, 72], *tilted[3:]]
        for mirror in (False, True):
            for zoom in (.8, 2.5):
                opts = dict(zoom=zoom, roll=72 if mirror else -72, mirror=mirror)
                for tracked in (False, True):
                    for edge in (dict(bottom=15), dict(bottom=27, side=13)):
                        with self.subTest(**opts, **edge, tracked=tracked):
                            with self.assertRaisesRegex(ValueError, "边缘"):
                                swap._check_frame_margin(*_project(tilted, **edge, **opts), tracked)
                            swap._check_frame_margin(*_project(opposite, **edge, **opts), tracked)
                    swap._check_frame_margin(*_project(tilted, bottom=21, **opts), tracked)
                    swap._check_frame_margin(*_project(tilted, side=13, **opts), tracked)

    def test_narrow_profile_needs_extra_room_only_when_the_eye_line_tilts(self):
        profile = [[56, 50], [72, 55], [50, 77], [59, 92], [70, 94]]
        for mirror in (False, True):
            opts = dict(mirror=mirror, roll=35 if mirror else -35)
            for tracked in (False, True):
                with self.assertRaisesRegex(ValueError, "边缘"):
                    swap._check_frame_margin(*_project(profile, bottom=19, **opts), tracked)
                swap._check_frame_margin(*_project(profile, bottom=23, **opts), tracked)
                swap._check_frame_margin(*_project(profile, bottom=19, mirror=mirror), tracked)

    def test_short_face_requires_a_compressed_mouth_before_widening_the_margin(self):
        short = [[44, 53], [84, 53], [68, 72], [49, 90], [78, 90]]
        normal = [*short[:3], [48, 90], [80, 90]]
        for tracked in (False, True):
            with self.assertRaisesRegex(ValueError, "边缘"):
                swap._check_frame_margin(*_project(short, bottom=10.5), tracked)
            swap._check_frame_margin(*_project(normal, bottom=10.5), tracked)
            swap._check_frame_margin(*_project(short, bottom=12), tracked)

    def test_implausible_eye_estimate_on_a_sideways_face(self):
        inverted = [[46, 51], [82, 52], [63, 61], [50, 92], [78, 93]]
        sheared = [[46, 57], [82, 46], [63, 72], [50, 98], [78, 86]]
        for pose, edge, angle in ((inverted, dict(bottom=16), 108), (sheared, dict(top=30), 79)):
            for mirror in (True, False):
                opts = dict(mirror=mirror, roll=angle if mirror else -angle)
                with self.assertRaisesRegex(ValueError, "边缘"):
                    swap._check_frame_margin(*_project(pose, **edge, **opts), True)
                swap._check_frame_margin(*_project(swap._ARC + [8, 0], **edge, **opts), True)
                swap._check_frame_margin(*_project(pose, **opts), False)

    def test_eye_pushed_down_at_top_cannot_reconfirm_a_missing_face(self):
        # During an exit, successive detections can put the missing eye
        # progressively farther inside. Neither may count as a good frame.
        compressed = [[46, 54], [82, 50], [66, 62], [50, 93], [78, 91]]
        balanced = [*compressed[:2], [66, 72], *compressed[3:]]
        for mirror in (False, True):
            for zoom in (.8, 2.5):
                opts = dict(zoom=zoom, mirror=mirror, roll=70 if mirror else -70)
                for margin in (12, 21, 36):
                    with self.subTest(**opts, top=margin):
                        for tracked in (False, True):
                            with self.assertRaisesRegex(ValueError, "边缘"):
                                swap._check_frame_margin(*_project(compressed, top=margin, **opts), tracked)
                            swap._check_frame_margin(*_project(balanced, top=margin, **opts), tracked)
                swap._check_frame_margin(*_project(compressed, top=46, **opts), False)

    def test_balanced_face_only_loses_tracking_allowance_on_tilted_top_exit(self):
        pose = [[46, 54], [82, 50], [66, 72], [50, 93], [78, 91]]
        with self.assertRaisesRegex(ValueError, "边缘"):
            swap._check_frame_margin(*_project(pose, top=8, roll=-45), True)
        swap._check_frame_margin(*_project(pose, top=12, roll=-45), True)
        swap._check_frame_margin(*_project(pose, top=8, roll=-15), True)
        swap._check_frame_margin(*_project(pose, top=8, roll=45), True)

    def test_feature_clipping_uses_current_positions_and_spares_small_highlights(self):
        engine = swap.SwapEngine.__new__(swap.SwapEngine)
        frame = np.full((128, 128, 3), 128, np.uint8)
        pose = np.float32([[62, 50], [78, 50], [50, 70], [61, 91], [73, 91]])
        for tone in (0, 255):
            for centers in ((2,), (0, 1)):
                crop = frame.copy()
                engine._locate_live = Mock(return_value=(pose, crop, np.eye(2, 3)))
                for i in centers:
                    x, y = map(int, pose[i])
                    crop[y - 2:y + 3, x - 2:x + 3] = tone
                engine._live_alignment(frame)
                for i in centers:
                    x, y = map(int, pose[i])
                    crop[y - 6:y + 7, x - 6:x + 7] = tone
                with self.assertRaises(swap.ObscuredFace):
                    engine._live_alignment(frame)

    def test_a_distorted_lower_face_needs_clearance_only_at_the_bottom(self):
        for pose, gap in CASES:
            for zoom, roll in ((.85, -28), (1.7, 0), (3, 25)):
                for mirror in (False, True):
                    opts = dict(zoom=zoom, roll=roll, mirror=mirror)
                    with self.subTest(pose=pose, **opts):
                        for tracked in (False, True):
                            with self.assertRaisesRegex(ValueError, "边缘"):
                                swap._check_frame_margin(*_project(pose, bottom=gap, **opts), tracked)
                            swap._check_frame_margin(*_project(pose, bottom=26, **opts), tracked)
                            swap._check_frame_margin(*_project(pose, side=gap, **opts), tracked)

    def test_a_balanced_jaw_keeps_the_existing_tracking_allowance(self):
        for pose in (swap._ARC + [8, 0], [[54, 50], [76, 50], [79, 70], [58, 91], [76, 91]]):
            for mirror in (False, True):
                swap._check_frame_margin(*_project(pose, bottom=13, mirror=mirror), False)
        swap._check_frame_margin(*_project(swap._ARC + [8, 0], bottom=8, roll=-22), True)

    def test_partial_return_never_counts_as_the_first_confirmation(self):
        engine = swap.SwapEngine.__new__(swap.SwapEngine)
        engine._latent = np.ones((1, 512), np.float32)
        engine._swapper = Mock()
        waiting, previous, complete = object(), object(), object()
        guard = FrameGuard(waiting)
        guard.select(previous, False, "", 0, "preview")
        for index, (pose, gap) in enumerate(CASES, 1):
            shape, points, matrix = _project(pose, bottom=gap, roll=-25)
            engine._live_alignment = Mock(return_value=(points, None, matrix))
            result = engine.process(np.zeros(shape, np.uint8))
            self.assertIsNone(result)
            self.assertIsNone(engine._registration)
            self.assertFalse(engine.tracking_miss)
            self.assertIn("边缘", engine.status)
            shown, _ = guard.select(result, engine.tracking_miss, engine.status, index / 20, "preview")
            self.assertIs(shown, waiting)
        engine._swapper.run.assert_not_called()
        self.assertIs(guard.select(complete, False, "", .3, "preview")[0], waiting)
        self.assertIs(guard.select(complete, False, "", .35, "preview")[0], complete)


class InsetProfileTests(TestCase):
    def setUp(self):
        self.frame = np.zeros((720, 1280, 3), np.uint8)
        self.pose = np.float32([[130, 510], [150, 510], [90, 575], [150, 630], [165, 630]])
        self.wide = self.pose.copy()
        self.wide[[0, 3], 0] -= 40
        self.model = ProfileCheck.__new__(ProfileCheck)
        self.model.detector = Mock()

    def run_check(self, samples, *, inset=True, pose=None):
        self.model._observe = Mock(side_effect=samples)
        return self.model.confirm(self.frame, self.pose if pose is None else pose, inset=inset)

    def test_only_a_confirmed_inset_may_recheck_the_hidden_side(self):
        far = [self.wide, self.wide]
        self.assertIsNone(self.run_check(far, inset=False))
        self.assertIsNone(self.run_check(far, pose=self.pose - [45, 0]))
        self.assertIsNone(self.run_check(far, pose=self.pose + [300, -200]))
        result = self.run_check([*far, self.pose, self.pose])
        np.testing.assert_array_equal(result, self.pose)
        calls = self.model._observe.call_args_list
        self.assertEqual(len(calls), 4)
        self.assertGreater(calls[2].args[0].shape[1], calls[0].args[0].shape[1])
        self.assertIsNone(self.run_check([self.wide, self.wide + [16, 0]]))

    def test_every_sample_must_be_confident_and_single(self):
        good = [self.wide, self.wide, self.pose, self.pose]
        for index in range(len(good)):
            self.assertIsNone(self.run_check([*good[:index], None]))
            with self.assertRaisesRegex(ValueError, "多张"):
                self.run_check([*good[:index], ValueError("多张")])
        self.assertIsNone(self.run_check([*good[:2], self.wide, self.pose]))
        self.assertIsNone(self.run_check([*good[:3], self.wide]))
        self.assertIsNone(self.run_check([*good[:3], self.pose + [9, 0]]))
