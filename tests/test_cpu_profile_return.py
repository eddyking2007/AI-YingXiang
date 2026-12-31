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

    def test_last_half_pixel_is_for_the_hint_only(self):
        # At a 100 px eye-to-mouth distance the last pixel covers the
        # requested 75 px clearance, but its centre falls short by .25.
        hint = self.profile + [0, 294.25]
        for refined, valid in ((self.wider + [0, 294], True),
                               (self.wider + [0, 294.25], False)):
            self.engine._locate.side_effect = [hint, hint]
            self.check.confirm.side_effect = [None, refined]
            if valid:
                points, _, _ = self.engine._locate_live(self.frame)
                np.testing.assert_array_equal(points, refined)
            else:
                with self.assertRaises(swap.DetectionMiss):
                    self.engine._locate_live(self.frame)
        self.check.reject_multiple.assert_called_once()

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

    def test_failed_inset_cannot_hold_over_a_panel_or_distant_person(self):
        self.engine._inset_alignment = Mock(side_effect=swap.DetectionMiss("不稳定"))
        self.engine._locate.return_value = self.profile
        self.check.confirm.return_value = None
        view = np.full_like(self.frame, 155)
        self.frame[:] = view
        self.frame[227:273, 387:433] = 20
        with self.assertRaises(swap.ObscuredFace):
            self.engine._live_alignment(self.frame, view=view)
        self.check.reject_multiple.assert_not_called()
        self.check.reject_multiple.side_effect = ValueError("多人")
        with self.assertRaisesRegex(ValueError, "多人"):
            self.engine._live_alignment(view, view=view)
        self.check.reject_multiple.assert_called_once_with(view, small_background=True)
        # With no obstruction, retain the ordinary transient miss.
        self.check.reject_multiple.side_effect = None
        with self.assertRaises(swap.DetectionMiss):
            self.engine._live_alignment(view, view=view)

    def test_lower_inset_needs_full_chin_space_and_two_confirmations(self):
        self.frame[:] = np.random.default_rng(7).integers(90, 180, self.frame.shape, dtype=np.uint8)
        hint = self.profile + [0, 280]
        self.engine._locate.side_effect = [hint] * 3
        self.check.confirm.return_value = hint
        self.check.refine_return.return_value = self.wider + [0, 280]
        points, *_ = self.engine._locate_live(self.frame)
        np.testing.assert_array_equal(points, self.check.refine_return.return_value)
        self.assertTrue(self.check.refine_return.call_args.kwargs["lower"])
        for inset, shift in ((False, 280), (True, 282)):
            p = self.profile + [0, shift]
            self.engine._locate.side_effect = [p] * 3
            self.check.confirm.side_effect = [p, p if inset else None, p]
            with self.assertRaises(swap.DetectionMiss):
                self.engine._locate_live(self.frame)
        self.check.refine_return.assert_called_once()

    def test_denser_pair_can_resolve_a_subpixel_visible_eye_conflict(self):
        check = profile.ProfileCheck.__new__(profile.ProfileCheck)
        check.reject_multiple = Mock()
        hint = self.profile - [240, 0]
        outlier, valid = hint.copy(), hint.copy()
        outlier[1, 0] += 12.3
        valid[1, 0] += 11.5
        self.assertIsNone(profile.agree(hint, outlier))
        dense = profile.agree(hint, valid)
        self.assertIsNotNone(dense)
        first = None, (outlier, valid)
        check._sample_pair = Mock(side_effect=[first, (dense, (valid, valid))])

        def attempt():
            return check.refine_return(self.frame, hint, hint, hint, hint, both_insets=True)

        points = attempt()
        np.testing.assert_allclose(points, (hint + hint + valid) / 3)
        self.assertEqual(check.reject_multiple.call_count, 2)
        check.reject_multiple.reset_mock()
        for alternate in ((None, None), (dense, (valid, outlier)), (hint, (hint, hint))):
            check._sample_pair.side_effect = [first, alternate]
            self.assertIsNone(attempt())
        for missing_or_unstable in (None, (outlier, outlier), (outlier, hint)):
            check._sample_pair.side_effect = [(None, missing_or_unstable)]
            self.assertIsNone(attempt())
        check.reject_multiple.assert_not_called()


class WeakBackgroundTests(TestCase):
    def setUp(self):
        self.frame = np.full((720, 1280, 3), 100, np.uint8)
        self.check = profile.ProfileCheck.__new__(profile.ProfileCheck)
        self.detector = self.check.detector = Mock()
        self.detector.getScoreThreshold.return_value = .60
        self.rows = np.float32([
            [100, 70, 92, 160, 131, 123, 156, 123, 148, 152, 133, 184, 154, 184, .86],
            [401, 233, 20, 30, 408, 245, 414, 245, 408, 252, 407, 267, 413, 262, .012],
        ])
        self.dense = self.rows[:1].copy()
        self.dense[:, :14] *= 1.25

    def verify(self, *, local=None, dense=None):
        self.detector.detect.side_effect = [(None, self.rows), (None, local), (None, dense)]
        self.check.reject_multiple(self.frame, small_background=True)

    def test_only_a_clear_local_window_and_same_single_face_restore_output(self):
        self.verify(dense=self.dense)
        self.assertEqual([c.args[0] for c in self.detector.setInputSize.call_args_list],
                         [(768, 432), (192, 192), (960, 540)])
        self.detector.setScoreThreshold.assert_called_with(.60)

    def test_separate_large_faces_just_below_threshold_veto_but_duplicates_do_not(self):
        self.rows[1, 2:4] = (80, 110)
        for score in (.59, .88):
            self.rows[:, 14] = (score, .59)
            with self.assertRaisesRegex(ValueError, "单人"):
                self.verify()
            self.detector.setScoreThreshold.assert_called_with(.60)
        self.rows[1, :2] = self.rows[0, :2] + 8
        self.verify()
        self.rows[:, 14] = .59
        self.verify()

    def test_never_ignore_other_observations_or_shifted_foreground(self):
        moved = self.dense.copy()
        moved[:, 8] += 25
        for dense in (None, moved, np.vstack((self.dense, self.rows[1]))):
            with self.assertRaisesRegex(ValueError, "单人"):
                self.verify(dense=dense)
            self.detector.setScoreThreshold.assert_called_with(.60)
        with self.assertRaisesRegex(ValueError, "单人"):
            self.verify(local=self.rows[1:], dense=self.dense)
        self.detector.setScoreThreshold.assert_called_with(.60)

    def test_valid_geometry_texture_and_stronger_proposals_remain_vetoes(self):
        original = self.rows.copy()
        for index, value in ((11, 261), (14, .03), (1, 2)):
            self.rows[:] = original
            self.rows[1, index] = value
            with self.assertRaisesRegex(ValueError, "单人"):
                self.verify(dense=self.dense)
        self.rows[:] = original
        self.frame[403:412, 675:690] = 128
        with self.assertRaisesRegex(ValueError, "单人"):
            self.verify(dense=self.dense)
        self.assertEqual(self.detector.detect.call_count, 4)

    def test_hair_can_expand_a_small_background_face_beyond_four_cells(self):
        self.rows[1, 14] = .022
        for height in (32.4, 34.3, 40.):
            self.rows[1, 3] = height
            with self.assertRaisesRegex(ValueError, "单人"):
                self.verify(dense=self.dense)
        self.assertEqual(self.detector.detect.call_count, 3)

    def test_recheck_is_not_available_to_two_suspects_or_nose_confirmation(self):
        self.detector.detect.return_value = None, self.rows
        with self.assertRaisesRegex(ValueError, "单人"):
            self.check.reject_multiple(self.frame, returning=np.array([234, 250]))
        other = self.rows[1].copy()
        other[[0, 4, 6, 8, 10, 12]] += 128
        self.rows = np.vstack((self.rows, other))
        with self.assertRaisesRegex(ValueError, "单人"):
            self.verify(dense=self.dense)
        self.assertEqual(self.detector.detect.call_count, 2)
