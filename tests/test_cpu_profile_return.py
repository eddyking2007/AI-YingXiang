# SPDX-License-Identifier: AGPL-3.0-only
"""CPU profile realignment. Synthetic observations only, no model or device."""

from unittest import TestCase
from unittest.mock import Mock

import numpy as np

from studio import profile, swap


class CpuProfileReturnTests(TestCase):
    def setUp(self):
        self.frame = np.zeros((720, 1280, 3), np.uint8)
        self.engine = swap.SwapEngine.__new__(swap.SwapEngine)
        self.engine._live_side = 320
        self.engine._locate = Mock()
        self.check = self.engine._profile = Mock()
        self.profile = np.float32([[390, 250], [410, 250], [370, 295], [392, 350], [408, 350]])
        self.wider = self.profile.copy()
        self.wider[:2, 0] = [388, 412]

    def test_recheck_keeps_entire_field_and_independently_confirms_nose(self):
        for frame in (self.frame, self.frame.transpose(1, 0, 2)):
            self.engine._locate.reset_mock()
            self.engine._locate.side_effect = [self.profile, self.profile]
            self.check.confirm.side_effect = [self.profile, self.wider]
            points, _, _ = self.engine._locate_live(frame)
            np.testing.assert_array_equal(points, self.wider)
            first, second = self.engine._locate.call_args_list
            self.assertIs(first.args[0], frame)
            self.assertIs(second.args[0], frame)
            self.assertEqual(second.args[1], 320)
            self.assertEqual(second.kwargs, dict(inset=True, phase=0))
            self.assertTrue(self.check.confirm.call_args.kwargs["inset"])
            veto = self.check.reject_multiple.call_args
            self.assertIs(veto.args[0], frame)
            np.testing.assert_array_equal(veto.kwargs["returning"], points[2])
            self.assertEqual(veto.kwargs["max_side"], 640)

    def test_no_extra_pass_after_success_or_invalid_first_observation(self):
        for hint in (self.wider, swap.DetectionMiss("弱"), swap._NoCandidate(),
                     swap._NarrowEyes(self.profile), ValueError("多人")):
            self.engine._locate.reset_mock()
            self.engine._locate.side_effect = [hint]
            if hint is self.wider:
                points, _, _ = self.engine._locate_live(self.frame)
                np.testing.assert_array_equal(points, hint)
            else:
                with self.assertRaises(type(hint)):
                    self.engine._locate_live(self.frame)
            self.engine._locate.assert_called_once()
        self.check.confirm.assert_not_called()
        self.check.reject_multiple.assert_not_called()

    def test_ordinary_confirmation_takes_priority(self):
        self.engine._locate.side_effect = [self.profile]
        self.check.confirm.return_value = self.wider
        points, _, _ = self.engine._locate_live(self.frame)
        np.testing.assert_array_equal(points, self.wider)
        self.engine._locate.assert_called_once()
        self.check.reject_multiple.assert_not_called()

    def test_returning_profile_can_shift_in_extra_cpu_padding_only(self):
        hint, confirmed = self.profile - [240, 0], self.wider - [240, 0]
        self.engine._locate.side_effect = [hint, hint, hint]
        self.check.confirm.side_effect = [hint, hint, confirmed]
        points, _, _ = self.engine._locate_live(self.frame)
        np.testing.assert_array_equal(points, confirmed)
        first, inset, shifted = self.engine._locate.call_args_list
        self.assertEqual([c.args[1] for c in (first, inset, shifted)], [320, 416, 416])
        self.assertEqual(inset.kwargs, dict(inset=True, phase=0))
        self.assertEqual(shifted.kwargs, dict(inset=True, phase=8))
        self.assertEqual(self.engine._live_side, 320)

    def test_lower_return_verifies_nose_then_checks_the_whole_background(self):
        # The mouth is 80 px from the bottom, with 100 px between eyes
        # and lips. Keep ordinary CPU live sampling on the first pass.
        hint, result = self.profile + [0, 289], self.wider + [0, 289]
        self.engine._locate.side_effect = [hint, hint]
        self.check.confirm.side_effect = [None, result]
        # Non-flat pixels at every anchor avoid simulating an occluder.
        self.frame[::2] = 229
        points, _, _ = self.engine._live_alignment(self.frame, view=self.frame)
        np.testing.assert_array_equal(points, result)
        self.assertEqual([c.args[1] for c in self.engine._locate.call_args_list], [320, 416])
        nose, background = self.check.reject_multiple.call_args_list
        self.assertIs(nose.args[0], self.frame)
        self.assertEqual(nose.kwargs["max_side"], 704)
        np.testing.assert_array_equal(nose.kwargs["returning"], result[2])
        self.assertIs(background.args[0], self.frame)
        self.assertEqual(background.kwargs, dict(small_background=True))

    def test_lower_return_requires_margin_on_both_estimates(self):
        hint = self.profile + [0, 289]
        for unsafe in (hint + [0, 6], hint - [320, 0], self.profile - [0, 175]):
            self.engine._locate.side_effect = [unsafe]
            self.check.confirm.side_effect = [None]
            with self.assertRaises(swap.DetectionMiss):
                self.engine._locate_live(self.frame)
        # Consistent but now just too close to the bottom after refinement.
        self.engine._locate.side_effect = [hint, hint]
        self.check.confirm.side_effect = [None, self.wider + [0, 295]]
        with self.assertRaises(swap.DetectionMiss):
            self.engine._locate_live(self.frame)
        self.check.reject_multiple.assert_not_called()

    def test_lower_return_does_not_retry_a_missing_nose_or_second_person(self):
        hint, result = self.profile + [0, 289], self.wider + [0, 289]
        for error in (profile._NoseBoundary("框外"), ValueError("多人")):
            self.check.reject_multiple.reset_mock()
            self.check.reject_multiple.side_effect = error
            self.engine._locate.side_effect = [hint, hint]
            self.check.confirm.side_effect = [None, result]
            with self.assertRaisesRegex(ValueError, str(error)) as raised:
                self.engine._locate_live(self.frame)
            self.assertEqual(isinstance(raised.exception, swap.DetectionMiss),
                             isinstance(error, profile._NoseBoundary))
            self.check.reject_multiple.assert_called_once()

    def test_subpixel_box_miss_cannot_render_or_hide_a_second_face(self):
        check = self.engine._profile = profile.ProfileCheck.__new__(profile.ProfileCheck)
        check.detector = Mock()
        check.detector.getScoreThreshold.return_value = .60
        check.confirm = Mock()
        # On the 640px check, the proposed nose is at x=185.
        for width, other, transient in ((74.5, False, True), (73, False, False), (74.5, True, False)):
            rows = np.zeros((2 if other else 1, 15), np.float32)
            rows[0, [0, 1, 2, 3, 14]] = [110, 80, width, 150, .87]
            if other:
                rows[1, [0, 1, 2, 3, 14]] = [490, 142, 19, 25, .05]
            check.detector.detect.return_value = None, rows
            self.engine._locate.side_effect = [self.profile, self.profile]
            check.confirm.side_effect = [None, self.wider]
            with self.assertRaises(ValueError) as rejected:
                self.engine._locate_live(self.frame)
            self.assertEqual(isinstance(rejected.exception, swap.DetectionMiss), transient)
            if other:
                self.assertIn("单人", str(rejected.exception))

    def test_small_background_veto_also_runs_on_an_ordinary_edge_fit(self):
        check = self.engine._profile = profile.ProfileCheck.__new__(profile.ProfileCheck)
        check.detector = Mock()
        check.detector.getScoreThreshold.return_value = .60
        check.confirm = Mock()
        self.engine._locate.side_effect = [self.wider - [240, 0]] * 4
        rows = np.zeros((2, 15), np.float32)
        rows[0, [0, 1, 2, 3, 14]] = [42, 101, 79, 144, .86]
        rows[1, [0, 1, 2, 3, 14]] = [507, 198, 16, 22, .10]
        check.detector.detect.return_value = None, rows
        with self.assertRaisesRegex(ValueError, "单人"):
            self.engine._live_alignment(self.frame, view=self.frame)
        check.detector.setInputSize.assert_called_once_with((768, 432))
        check.detector.setScoreThreshold.assert_called_with(.60)
        # Neither an overlapping duplicate nor an empty secondary pass
        # overrides an otherwise valid primary observation.
        rows[1, 0] = 62
        self.engine._live_alignment(self.frame, view=self.frame)
        check.detector.detect.return_value = None, None
        self.engine._live_alignment(self.frame, view=self.frame)
        rows[1, 14] = np.nan
        check.detector.detect.return_value = None, rows
        with self.assertRaisesRegex(ValueError, "未能确认"):
            self.engine._live_alignment(self.frame, view=self.frame)
        check.confirm.assert_not_called()

    def test_mirrored_camera_is_checked_against_the_original_pixels(self):
        def mirror(points):
            flipped = points[[1, 0, 2, 4, 3]]
            flipped[:, 0] = self.frame.shape[1] - 1 - flipped[:, 0]
            return flipped

        self.frame[:, :10] = 240
        self.engine._locate.side_effect = [mirror(self.profile), self.profile]
        self.check.confirm.side_effect = [None, mirror(self.wider)]
        points, _, _ = self.engine._locate_live(self.frame)
        np.testing.assert_array_equal(points, mirror(self.wider))
        np.testing.assert_array_equal(self.engine._locate.call_args.args[0], self.frame[:, ::-1])
        self.assertIs(self.check.reject_multiple.call_args.args[0], self.frame)

    def test_not_enough_room_or_resolution_for_independent_recheck(self):
        self.check.confirm.return_value = None
        for frame, hint in ((self.frame[:, :720], self.profile),
                            (self.frame, self.profile * .7),
                            (self.frame, self.profile - [320, 0])):
            self.engine._locate.reset_mock()
            self.engine._locate.side_effect = [hint]
            with self.assertRaises(swap.DetectionMiss):
                self.engine._locate_live(frame)
            self.engine._locate.assert_called_once()
        self.check.reject_multiple.assert_not_called()

    def test_one_cpu_inset_never_overrides_missing_disputed_or_multiple_people(self):
        for hint, observed in ((self.profile, None), (self.profile + [14, 0], self.wider),
                               (self.profile, self.wider + [11, 0]), (self.profile, self.profile)):
            self.engine._locate.side_effect = [self.profile, hint]
            self.check.confirm.side_effect = [None, observed]
            with self.assertRaises(swap.DetectionMiss):
                self.engine._locate_live(self.frame)
        self.check.reject_multiple.assert_not_called()
        self.engine._locate.side_effect = [self.profile, self.profile]
        self.check.confirm.side_effect = [None, self.wider]
        self.check.reject_multiple.side_effect = ValueError("多人")
        with self.assertRaisesRegex(ValueError, "多人"):
            self.engine._locate_live(self.frame)
