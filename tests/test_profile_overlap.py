# SPDX-License-Identifier: AGPL-3.0-only
"""Camera probes share a mesh while the separate face model runs."""
from concurrent.futures import ThreadPoolExecutor
from threading import Event, get_ident
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from studio import expression
from studio.motion import ProfileSeam
from studio.swap import SwapEngine
from tests.test_profile_close import mesh, predict, scene


class ProfileOverlapTests(TestCase):
    def setUp(self):
        anchors, self.live, self.face = scene()
        self.engine = SwapEngine.__new__(SwapEngine)
        self.engine._latent = np.eye(1, 512, dtype=np.float32)
        self.engine._mesh = self.net = Mock()
        self.engine._live_alignment = Mock(return_value=(anchors, self.live, np.eye(2, 3)))
        self.engine._predict_face = Mock(return_value=self.face.copy())

    def render(self, eye=None):
        with (ThreadPoolExecutor(2) as pool, patch("studio.swap.foreground", return_value=None),
              patch.object(expression, "profile_eye", side_effect=eye, return_value=None) as probe):
            self.engine._workers = pool
            result = self.engine.process(self.live)
        probe.assert_called_once()
        self.assertIs(self.engine._mesh, self.net)
        return result

    def test_eye_then_lip_share_worker_before_generated_lip_is_checked(self):
        measured, release = Event(), Event()
        log = []

        def eye(*args):
            log.append(("eye", get_ident()))

        def measure(*args):
            if not measured.is_set():
                log.append(("live", get_ident()))
                measured.set()
                if not release.wait(2):
                    raise RuntimeError("face prediction did not overlap")
                return mesh(.6)
            log.append(("rendered", get_ident()))
            return mesh(6)

        def predict_face(*args):
            if not measured.wait(2):
                raise RuntimeError("live measurement did not overlap")
            log.append(("prediction", get_ident()))
            release.set()
            return self.face.copy()

        self.net.run.side_effect = measure
        self.engine._predict_face.side_effect = predict_face
        self.assertIsNotNone(self.render(eye))
        worker = log[0][1]
        self.assertNotEqual(worker, get_ident())
        self.assertEqual(log, [("eye", worker), ("live", worker), ("prediction", get_ident()),
                               ("rendered", get_ident())])
        self.assertIsNotNone(self.engine._registration.seam)

    def test_camera_rejection_is_not_remeasured_after_prediction(self):
        self.net.run.side_effect = [mesh(6)]
        self.assertIsNotNone(self.render())
        self.net.run.assert_called_once()
        self.assertIsNone(self.engine._registration.seam)

    def test_eye_failure_does_not_disable_lip_correction(self):
        self.net.run.side_effect = [mesh(.6), mesh(6)]
        with self.assertLogs("studio.swap", level="WARNING"):
            self.assertIsNotNone(self.render(RuntimeError("eye")))
        self.assertIsNotNone(self.engine._registration.seam)
        self.assertEqual(self.net.run.call_count, 2)

    def test_lip_failure_still_delivers_eye_to_blink_check(self):
        token = object()
        self.net.run.side_effect = RuntimeError("lip")
        with (patch.object(expression, "recover_profile_eye", return_value=self.face.copy()),
              patch.object(expression, "profile_blink", return_value=self.face.copy()) as blink,
              self.assertLogs("studio.swap", level="WARNING")):
            self.assertIsNotNone(self.render(lambda *args: token))
        self.assertIs(blink.call_args.kwargs["measured"].result(), token)
        self.net.run.assert_called_once()
        self.assertIsNone(self.engine._registration.seam)

    def test_failed_prediction_cannot_publish_a_live_seam(self):
        self.net.run.side_effect = [mesh(.6)]
        self.engine._predict_face.side_effect = RuntimeError("swap")
        self.assertIsNone(self.render())
        self.net.run.assert_called_once()
        self.assertIsNone(self.engine._registration)

    def test_camera_only_precomputation_preserves_pixels_and_history(self):
        for scale in (1, 4):
            for mirror in (False, True):
                with self.subTest(scale=scale, mirror=mirror):
                    anchors, live, face = scene(scale, mirror)
                    serial, parallel = ProfileSeam(None), ProfileSeam(None)
                    expected = predict(live, face.copy(), anchors, mesh(.6), mesh(6), history=serial)
                    self.assertFalse(np.array_equal(expected, face))
                    self.net.run.side_effect = [mesh(.6), mesh(6)]
                    with patch.object(expression, "profile_eye", return_value=None):
                        _, lip = expression.profile_samples(self.net, live, anchors, parallel)
                    self.assertIsNone(parallel.sample)
                    result = expression.profile_close(
                        self.net, live, face, anchors, measured=lip, history=parallel)
                    np.testing.assert_array_equal(result, expected)
                    self.assertEqual(parallel.sample, serial.sample)
