# SPDX-License-Identifier: AGPL-3.0-only
"""Current-frame motion can run during generation without advancing history."""

from concurrent.futures import Future, ThreadPoolExecutor
from threading import Event, get_ident
from unittest import TestCase
from unittest.mock import Mock, patch

import cv2
import numpy as np

from studio import contour, swap, temporal
from studio.motion import Registration
from tests.test_turn_contour import pose


class FlowOverlapTests(TestCase):
    def setUp(self):
        rng = np.random.default_rng(54)
        gray = cv2.GaussianBlur(rng.integers(60, 180, (128, 128), np.uint8), (3, 3), .7)
        self.frame = cv2.merge((gray - 6, gray, gray + 10))
        self.anchors = pose(36., 0.)
        self.engine = swap.SwapEngine.__new__(swap.SwapEngine)
        self.engine._latent = np.ones((1, 512), np.float32)
        self.engine._live_alignment = Mock(return_value=(self.anchors, self.frame, np.eye(2, 3)))
        self.engine._predict_face = Mock(return_value=self.frame + 13)
        self.foreground = self.enterContext(patch.object(swap, "foreground", return_value=None))
        self.pool = self.enterContext(ThreadPoolExecutor(1))

    def render(self):
        out = self.engine.process(self.frame)
        self.assertIsNotNone(out, self.engine.status)
        return out

    def test_first_frame_then_both_matches_overlap_inference_on_one_worker(self):
        self.engine._workers = self.pool
        started, release, finished = Event(), Event(), Event()
        order = []
        track_texture, track_border = temporal._track, contour._track

        def texture(*args):
            started.set()
            self.assertTrue(release.wait(3))
            order.append(get_ident())
            return track_texture(*args)

        def border(*args):
            order.append(get_ident())
            result = track_border(*args)
            finished.set()
            return result

        def generate(*args):
            self.assertTrue(started.wait(3))
            release.set()
            self.assertTrue(finished.wait(3))
            return self.frame + 17

        with patch.object(temporal, "_track", texture), patch.object(contour, "_track", border):
            self.render()
            self.assertFalse(started.is_set())
            self.engine._predict_face.side_effect = generate
            self.render()
        self.assertEqual(len(order), 2)
        self.assertNotEqual(order[0], get_ident())
        self.assertEqual(order[0], order[1])

    def test_prepared_and_serial_fields_are_identical_on_turn_and_change_of_light(self):
        base = cv2.cvtColor(self.frame, cv2.COLOR_BGR2GRAY)
        mask = swap._soft_alpha()
        for scale in (1, 4):
            for points in (self.anchors, pose(), pose(offset=-14)):
                prior = Registration(base, points, base.shape, 0., rendered=points,
                                     tone=np.full((44, 44), 10, np.float32),
                                     contour_shade=np.full((64, 64), 10, np.float32))
                for light in (0, 27):
                    gray = np.roll(base + light, 1, axis=1)
                    face = cv2.resize(self.frame + 16, (128 * scale,) * 2)
                    texture = self.pool.submit(temporal.prepare, gray, prior)
                    border = self.pool.submit(contour.prepare, gray, points, prior)
                    x, a = temporal.stabilize(face, gray, prior, turn=.7)
                    y, b = temporal.stabilize(face, gray, prior, turn=.7, prepared=texture.result())
                    np.testing.assert_array_equal(x, y)
                    np.testing.assert_array_equal(a, b)
                    x, a = contour.steady(x, gray, mask, points, prior)
                    y, b = contour.steady(y, gray, mask, points, prior, prepared=border.result())
                    np.testing.assert_array_equal(x, y)
                    np.testing.assert_array_equal(a, b)

    def test_failed_matches_are_not_retried_and_expired_tracks_are_not_used(self):
        self.engine._workers = self.pool
        self.render()
        with (patch.object(temporal, "_track", side_effect=cv2.error()) as texture,
              patch.object(contour, "_track", side_effect=cv2.error()) as border):
            self.render()
            self.engine._registration.stamp -= 1.
            self.render()
            self.foreground.return_value = object()
            with patch.object(swap, "draw_foreground", side_effect=lambda face, _: face):
                self.render()
            self.assertIsNone(self.engine._registration)
            texture.assert_called_once()
            border.assert_called_once()

    def test_veto_and_failed_generation_drain_motion_and_clear_history(self):
        self.engine._workers = self.pool
        for veto in (False, True):
            self.render()
            started, predicted, release, stopped = (Event() for _ in range(4))

            def track(*args):
                started.set()
                release.wait(5)
                stopped.set()

            def generate(*args):
                self.assertTrue(started.wait(3))
                predicted.set()
                if not veto:
                    raise RuntimeError("generation failed")
                return self.frame + 15

            def locate(_, *, view, checks):
                if veto:
                    check = Future()
                    check.set_exception(ValueError("多张人脸"))
                    checks.append(check)
                return self.anchors, self.frame, np.eye(2, 3)

            with (ThreadPoolExecutor(1) as caller, patch.object(temporal, "_track", track),
                  patch.object(self.engine, "_predict_face", generate),
                  patch.object(self.engine, "_live_alignment", locate),
                  patch.object(swap, "_composite") as blend):
                result = caller.submit(self.engine.process, self.frame)
                try:
                    self.assertTrue(predicted.wait(3))
                    self.assertFalse(result.done())
                finally:
                    release.set()
                self.assertIsNone(result.result(timeout=3))
                self.assertTrue(stopped.is_set())
                blend.assert_not_called()
                self.assertFalse(self.engine.tracking_miss)
                self.assertIsNone(self.engine._registration)
                if veto:
                    self.assertIn("多张", self.engine.status)
