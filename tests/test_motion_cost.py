# SPDX-License-Identifier: AGPL-3.0-only
"""Work per frame during a turn, without a camera or inference models."""

from concurrent.futures import Future, ThreadPoolExecutor
from threading import Event
from unittest import TestCase
from unittest.mock import Mock, patch

import cv2
import numpy as np

from studio import motion, swap


class ExposureTrialsTests(TestCase):
    def test_trials_share_corners_but_never_a_fit_of_different_pixels(self):
        old = np.random.default_rng(235).integers(50, 170, (128, 128), np.uint8)
        changed = old.copy()
        changed[73, 61] += 1
        with (patch.object(cv2, 'goodFeaturesToTrack', wraps=cv2.goodFeaturesToTrack) as corners,
              patch.object(motion, '_registration', wraps=motion._registration) as register):
            fit = motion._motion_trials(old)
            first = fit(old)
            self.assertIsNotNone(first)
            fit(changed)
            self.assertIs(fit(old.copy()), first)
        corners.assert_called_once()
        self.assertEqual(register.call_count, 2)
        self.assertIs(register.call_args_list[0].args[2], register.call_args_list[1].args[2])

    def test_rejected_profile_fit_is_repeated_only_on_the_next_capture(self):
        crop = np.full((128, 128, 3), 110, np.uint8)
        points = np.float32([[56, 52], [70, 52], [78, 71], [58, 92], [68, 92]])
        args = crop, points, np.eye(2, 3), (720, 1280, 3)
        history = motion.Registration.remember(*args)
        with patch.object(motion, '_registration', wraps=motion._registration) as register:
            for n in (1, 2):
                self.assertIsNone(history.refine(*args, now=history.stamp + .08 * n))
                self.assertEqual(register.call_count, n)
                self.assertEqual(history.rigid, 0.)


class PlanePlacementTests(TestCase):
    def test_serial_and_split_pixels_match_on_rotation_and_clipping(self):
        rng = np.random.default_rng(57)
        frame = rng.integers(0, 256, (440, 680, 3), np.uint8)
        with (ThreadPoolExecutor(2) as pool, patch.object(swap, '_PARALLEL_PLANES', True),
              patch.object(cv2, 'getNumThreads', return_value=1)):
            for center, angle in (((326.25, 231.75), -18), ((609.75, 239.25), 28)):
                m = cv2.getRotationMatrix2D(center, angle, .31)
                m[:, 2] += 64 - np.array(center)
                ready = Future()
                ready.set_result(swap._background(frame, m, None))
                for n in (128, 512):
                    face = rng.integers(0, 256, (n, n, 3), np.uint8)
                    expected = swap._composite(frame, face, m, prepared=ready)
                    actual = swap._composite(frame, face, m, prepared=ready, workers=pool)
                    np.testing.assert_array_equal(actual, expected)

    def test_small_large_replicated_and_unsupported_warps_use_the_existing_path(self):
        face = np.zeros((128, 128, 3), np.uint8)
        workers = Mock()
        with patch.object(cv2, 'getNumThreads', return_value=4):
            for enabled, area, border in ((True, 160, 0), (True, 360, 0), (True, 285, 1), (False, 285, 0)):
                with patch.object(swap, '_PARALLEL_PLANES', enabled):
                    swap._place_face(face, np.eye(2, 3), (area, area), border, workers)
        workers.submit.assert_not_called()

    def test_failed_warp_waits_for_all_dispatched_planes(self):
        started, failed, release, finished = (Event() for _ in range(4))
        face = np.empty((128, 128, 3), np.uint8)
        face[:] = (7, 19, 29)

        def warp(plane, *args, **kwargs):
            if plane[0, 0] == 7:
                started.wait(3)
                failed.set()
                raise RuntimeError('plane')
            if plane[0, 0] == 19:
                started.set()
                release.wait(5)
                finished.set()
            return plane

        with (ThreadPoolExecutor(2) as pool, ThreadPoolExecutor(1) as caller,
              patch.object(swap, '_PARALLEL_PLANES', True), patch.object(cv2, 'warpAffine', warp)):
            result = caller.submit(swap._place_face, face, np.eye(2, 3), (280, 280), cv2.BORDER_CONSTANT, pool)
            try:
                self.assertTrue(started.wait(3) and failed.wait(3))
                self.assertFalse(result.done())
            finally:
                release.set()
            with self.assertRaisesRegex(RuntimeError, 'plane'):
                result.result(timeout=3)
            self.assertTrue(finished.is_set())

    def test_no_change_still_blocks_output(self):
        frame = np.full((520, 640, 3), 134, np.uint8)
        m = np.float64([[.4, 0, -64], [0, .4, -40]])
        with (ThreadPoolExecutor(2) as pool, patch.object(swap, '_PARALLEL_PLANES', True),
              self.assertRaisesRegex(ValueError, '未成功替换')):
            swap._composite(frame, frame[:128, :128], m, workers=pool)
