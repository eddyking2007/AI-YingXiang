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
