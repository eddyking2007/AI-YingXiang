# SPDX-License-Identifier: AGPL-3.0-only
"""Synthetic checks for the independent, whole-frame profile observations."""

from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from studio import swap


class ProfileSamplingTests(TestCase):
    def setUp(self):
        self.frame = np.random.default_rng(86).integers(40, 200, (720, 1280, 3), dtype=np.uint8)
        self.hint = np.float32([[636, 300], [644, 300], [606, 350], [637, 400], [643, 400]])
        self.good = np.float32([[628, 300], [652, 300], [606, 350], [631, 400], [649, 400]])
        self.engine = swap.SwapEngine.__new__(swap.SwapEngine)
        self.engine._profile = Mock()
        self.engine._live_side = 416
        self.sample = self.engine._profile._sample_pair
        self.pair = (None, (self.good, self.good))
        self.enterContext(patch("studio.swap.foreground", return_value=None))

    def run_pair(self, *observations):
        self.sample.side_effect = observations
        return self.engine._edge_on_alignment(self.frame, self.hint, self.hint, 100, 1)

    def test_hints_never_become_render_points(self):
        self.engine._locate = Mock(side_effect=[swap._NarrowEyes(self.hint)] * 2)
        self.sample.side_effect = [self.pair, self.pair]
        points, _, _ = self.engine._live_alignment(self.frame)
        np.testing.assert_allclose(points, self.good)
        self.assertEqual([a.kwargs["detail"] for a in self.sample.call_args_list], [True, False])
        self.assertTrue(all(a.args[0].shape == self.frame.shape for a in self.sample.call_args_list))

    def test_missing_disagreeing_or_multiple_observations_stop_recovery(self):
        for failure in [(None, None), (None, (self.good, self.good + 8)),
                        (None, (self.hint, self.hint)), (None, (self.good + 32, self.good + 32))]:
            self.assertIsNone(self.run_pair(failure, self.pair))
            self.assertIsNone(self.run_pair(self.pair, failure))
        for observations in ([ValueError("多张")], [self.pair, ValueError("多张")]):
            with self.assertRaisesRegex(ValueError, "多张"):
                self.run_pair(*observations)

    def test_a_rejected_valid_hint_cannot_be_overridden_by_two_observations(self):
        # A pair can be available even when it disagrees with a valid
        # profile. Only a hint too narrow for agree() is a special case.
        check = self.engine._edge_on_alignment
        self.assertIsNone(check(self.frame, self.good, self.good, 100, 1))
        self.sample.assert_not_called()
        self.sample.return_value = self.pair
        self.assertIsNone(check(self.frame, self.good, self.good, 100, 1, self.good))
        self.sample.assert_called_once()

    def test_translating_eye_pair_needs_intermediate_support_at_both_scales(self):
        fine, coarse = self.good.copy(), self.good.copy()
        fine[:2, 0] += 7
        coarse[:2, 0] -= 7
        samples = [(None, (p, p)) for p in (fine, coarse)]
        points, _, _ = self.run_pair(*samples, self.pair)
        np.testing.assert_allclose(points, self.good)
        self.assertEqual(self.sample.call_count, 3)
        self.assertTrue(self.sample.call_args.kwargs["detail"])
        for invalid in [(None, None), (None, (self.good, self.good + 6)),
                        (None, (fine, fine)), (None, (coarse, coarse))]:
            self.assertIsNone(self.run_pair(*samples, invalid))
        with self.assertRaisesRegex(ValueError, "多张"):
            self.run_pair(*samples, ValueError("多张"))

    def test_one_displaced_eye_or_unstable_mouth_never_triggers_a_retry(self):
        for indices in ([1], [0, 1, 3, 4]):
            other = self.good.copy()
            other[indices, 0] += 14
            self.sample.reset_mock()
            self.assertIsNone(self.run_pair(self.pair, (None, (other, other))))
            self.assertEqual(self.sample.call_count, 2)

    def test_compressed_obstruction_has_a_flat_core_inside_a_contrasting_patch(self):
        matrix = swap._align(self.frame, self.good, 128)[1]
        anchors = self.good @ matrix[:, :2].T + matrix[:, 2]
        for i in (1, 2, 4):
            crop = self.frame[:128, :128].copy()
            x, y = np.rint(anchors[i]).astype(int)
            core = crop[y - 4:y + 5, x - 4:x + 5]
            core[:] = 96 + core % 3
            self.engine._locate_live = Mock(return_value=(self.good, crop, matrix))
            with self.assertRaises(swap.ObscuredFace):
                self.engine._live_alignment(self.frame, view=self.frame)

    def test_the_final_alignment_still_rejects_an_implausibly_short_eye_pair(self):
        compressed = self.good.copy()
        compressed[:2, 0] = (634, 646)
        compressed[3:, 0] = (635, 645)
        pair = (None, (compressed, compressed))
        self.assertIsNone(self.run_pair(pair, pair))

    def test_no_auxiliary_access_at_edges_or_for_an_inconsistent_hint(self):
        for hint in (self.hint - [550, 0], self.hint - [0, 220],
                     self.hint[[1, 0, 2, 3, 4]], self.hint[[0, 1, 2, 4, 3]]):
            self.assertIsNone(self.engine._edge_on_alignment(self.frame, hint, hint, 100, 1))
        self.sample.assert_not_called()

    def test_visible_eye_nose_or_lip_without_texture_prevents_recovery(self):
        matrix = swap._align(self.frame, self.good, 128)[1]
        anchors = self.good @ matrix[:, :2].T + matrix[:, 2]
        for i in (1, 2, 4):
            crop = self.frame[:128, :128].copy()
            x, y = np.rint(anchors[i]).astype(int)
            crop[y - 6:y + 7, x - 6:x + 7] = 110
            self.engine._locate_live = Mock(return_value=(self.good, crop, matrix))
            with self.assertRaises(swap.ObscuredFace):
                self.engine._live_alignment(self.frame, view=self.frame)

    def test_low_light_is_not_a_flat_obstruction(self):
        matrix = swap._align(self.frame, self.good, 128)[1]
        crop = self.frame[:128, :128] // 64
        self.engine._locate_live = Mock(return_value=(self.good, crop, matrix))
        points, _, _ = self.engine._live_alignment(self.frame, view=self.frame)
        np.testing.assert_array_equal(points, self.good)
