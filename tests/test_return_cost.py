# SPDX-License-Identifier: AGPL-3.0-only
"""Repeated full-field checks of one captured frame. No model or camera."""

from concurrent.futures import ThreadPoolExecutor
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from studio import profile, swap


class ReturnFieldTests(TestCase):
    def setUp(self):
        self.frame = np.random.default_rng(45).integers(80, 160, (720, 1280, 3), dtype=np.uint8)
        self.nose = np.float32([137, 280])
        self.main = np.zeros((1, 15), np.float32)
        self.main[0, [0, 1, 2, 3, 14]] = [52, 86, 90, 165, .92]
        self.check = profile.ProfileCheck.__new__(profile.ProfileCheck)
        self.detector = self.check.detector = Mock()
        self.detector.getScoreThreshold.return_value = .60
        self.detector.detect.return_value = None, self.main

    def locate(self):
        # Two confirmed inset fits both need refinement at the left edge.
        p = np.float32([[157, 235], [177, 235], [137, 280], [159, 335], [175, 335]])
        wider = p.copy()
        wider[:2, 0] = [151, 183]
        self.check._sample_pair = Mock(return_value=(profile.agree(p, wider), (wider, wider)))
        self.check.confirm = Mock(return_value=p)
        engine = swap.SwapEngine.__new__(swap.SwapEngine)
        engine._profile = self.check
        engine._live_side = 320
        engine._locate = Mock(side_effect=[p, p, p])
        with patch.object(swap, 'foreground', return_value=None):
            return engine._live_alignment(self.frame, view=self.frame)[0]

    def test_four_vetoes_run_on_two_grids_without_sharing_between_captures(self):
        with patch.object(self.check, 'reject_multiple', wraps=self.check.reject_multiple) as veto:
            np.testing.assert_allclose(self.locate()[:2, 0], [155, 179])
        self.assertEqual([c.kwargs.get('max_side', 768) for c in veto.call_args_list], [768, 640, 640, 768])
        self.assertEqual([c.args[0].shape[1] for c in self.detector.detect.call_args_list], [768, 640])
        self.detector.detect.return_value = None, None
        with self.assertRaisesRegex(ValueError, '未能确认'):
            self.locate()
        self.assertEqual(self.detector.detect.call_count, 3)

    def test_stricter_small_background_veto_can_still_reject_the_same_rows(self):
        # The 36 px background proposal is weak enough to permit the
        # initial nose check. Only the final background veto rejects it.
        distant = self.main.copy()
        distant[0, [0, 2, 3, 14]] = [560, 30, 36, .03]
        self.detector.detect.side_effect = [(None, np.vstack((self.main, distant))), (None, self.main)]
        with self.assertRaisesRegex(ValueError, '单人'):
            self.locate()
        self.assertEqual(self.detector.detect.call_count, 2)
        # A rejection must also expire this frame's observations.
        self.detector.detect.side_effect = None
        self.check.reject_multiple(self.frame, small_background=True)
        self.assertEqual(self.detector.detect.call_count, 3)

    def test_positive_location_rechecked_and_engine_owned_rows_copied(self):
        with profile._one_alignment():
            self.check.reject_multiple(self.frame, returning=self.nose)
            self.main[0, 2] = 500
            with self.assertRaisesRegex(ValueError, '侧脸位置'):
                self.check.reject_multiple(self.frame, returning=np.float32([480, 280]))
        self.detector.detect.assert_called_once()

    def test_mirror_regular_threshold_and_nested_captures_are_separate(self):
        with profile._one_alignment():
            self.check.reject_multiple(self.frame, returning=self.nose)
            self.check.reject_multiple(self.frame[:, ::-1], returning=self.nose)
            self.check.reject_multiple(self.frame)
            with profile._one_alignment():
                self.check.reject_multiple(self.frame, returning=self.nose)
            self.check.reject_multiple(self.frame, returning=self.nose)
        self.assertEqual(self.detector.detect.call_count, 4)

    def test_worker_and_exception_cannot_pass_rows_to_another_capture(self):
        with profile._one_alignment(), ThreadPoolExecutor(max_workers=1) as pool:
            self.check.reject_multiple(self.frame, returning=self.nose)
            pool.submit(self.check.reject_multiple, self.frame, returning=self.nose).result()
        self.assertEqual(self.detector.detect.call_count, 2)
        self.detector.detect.side_effect = RuntimeError('detector')
        with self.assertRaisesRegex(RuntimeError, 'detector'):
            self.locate()
        self.detector.setScoreThreshold.assert_called_with(.60)
        self.detector.detect.side_effect = None
        self.locate()
        self.assertEqual(self.detector.detect.call_count, 5)
