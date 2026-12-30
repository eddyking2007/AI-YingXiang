# SPDX-License-Identifier: AGPL-3.0-only
"""Exercise the original timeline and the real guard with synthetic observations."""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from studio import motion, swap
from tools import check_turns as turns


class ReferenceMotionTests(TestCase):
    def setUp(self):
        self.meter = turns.ReferenceMotion()
        self.matrix = np.eye(2, 3)
        self.frame = np.full((128, 128, 3), 60, np.uint8)
        self.output = self.frame + 20
        self.camera = Mock()
        self.camera.read.return_value = True, self.frame
        self.engine = Mock(_latent=np.array([[2., 0.]]), _mesh=None, provider="CPU",
                           tracking_miss=False, status="missing")
        self.engine._encode_photo.side_effect = lambda im: (
            np.array([[0., 4.]]) if im[56, 56, 0] == 60 else np.array([[3., 4.]])
        )
        self.steps = []
        self.clock = []

        def process(frame):
            self.clock.append((swap.time.monotonic(), motion.time.monotonic()))
            step = self.steps.pop(0) if self.steps else "ok"
            self.engine.tracking_miss = step == "miss"
            if step in ("miss", "cover"):
                return None
            if step == "no-matrix":
                return self.output
            return swap._composite(frame, self.output, self.matrix)

        self.engine.process.side_effect = process
        self.enterContext(patch.object(turns.cv2, "VideoCapture", return_value=self.camera))
        self.enterContext(patch.object(turns, "fit", side_effect=lambda image, _: image))
        self.enterContext(patch.object(turns, "marked", side_effect=lambda image, _: image + 50))
        self.composite = self.enterContext(patch.object(swap, "_composite", side_effect=lambda f, img, m: img))

    def test_shared_live_matrix_with_arcface_crop_and_no_second_detection(self):
        self.frame[15, 22] = 13
        self.output[15, 22] = 55
        self.matrix[:, 2] = [3, 2]
        turns.replay(self.engine, "synthetic", 10, 1, 25, False, reference=self.meter)
        self.assertIs(swap._composite, self.composite)
        self.engine._live_alignment.assert_not_called()
        self.assertIsNone(self.meter.last)
        self.assertIsNone(self.meter.matrix)
        self.assertEqual(self.meter.scores, [(10, .6, .8)])
        for call, expected in zip(self.engine._encode_photo.call_args_list, (13, 55), strict=True):
            crop = call.args[0]
            self.assertEqual(crop.shape, (112, 112, 3))
            np.testing.assert_array_equal(crop[17, 17], expected)

    def test_cover_confirmation_hold_and_missing_geometry_split_tracks(self):
        self.steps = ["ok", "miss", "ok", "ok", "cover", "ok", "ok", "no-matrix", "ok"]
        states, _, _ = turns.replay(self.engine, "synthetic", 12, 9, 25, False, reference=self.meter)
        self.assertEqual(states, ["new", "hold", "new", "new", "cover", "confirm", "new", "new", "new"])
        self.assertEqual([r[0] for r in self.meter.scores], [12, 14, 15, 18, 20])
        self.assertEqual(self.engine._encode_photo.call_count, 10)
        self.assertEqual(self.meter.changes, [(14, 15, 0.)])

    def test_invalid_matrices_and_features_break_adjacency(self):
        def read(index, matrix):
            self.meter.matrix = matrix
            self.meter.observe(self.engine, index, self.frame, self.output)

        read(1, self.matrix)
        for idx, invalid in enumerate((None, np.zeros((2, 3)), np.full((2, 3), np.nan), np.eye(2)), 2):
            read(idx, invalid)
        self.assertEqual(self.engine._encode_photo.call_count, 2)
        read(6, self.matrix)
        self.engine._encode_photo.side_effect = [[1., 0.], [np.inf, 0.], [0., 0.],
                                                [0., 1.], [1., 0.], [0., 1.], [-1., 0.]]
        for idx in range(7, 11):
            read(idx, self.matrix)
        self.assertEqual([r[0] for r in self.meter.scores], [1, 6, 9, 10])
        self.assertEqual(self.meter.changes, [(9, 10, 2.)])
        with redirect_stdout(StringIO()) as out:
            self.assertEqual(turns._report_reference(self.meter), 0)
        self.assertIn("最低 -1.00000，第 10 帧", out.getvalue())
        self.assertIn("最大 2.00000，第 9 → 10 帧", out.getvalue())

    def test_skip_gap_uses_source_clock_and_resets_measurement_at_camera_deadline(self):
        turns.replay(self.engine, "synthetic", 10, 4, 20, False, reference=self.meter,
                     skip_frames=range(12, 20))
        self.assertEqual(self.clock, [(t / 20, t / 20) for t in (0, 1, 10, 11)])
        self.assertEqual(self.engine.reset_tracking.call_count, 2)
        self.assertEqual(self.meter.changes, [(10, 11, 0.), (20, 21, 0.)])

    def test_cli_validates_source_before_loading_models(self):
        with patch.object(turns, "SwapEngine") as factory:
            for flags in ([], ["--source", "missing.jpg"]):
                with redirect_stderr(StringIO()) as err, self.assertRaises(SystemExit):
                    turns.main([__file__, "--measure-reference", *flags])
                self.assertIn("--source", err.getvalue())
            factory.assert_not_called()

    def test_cli_reports_original_positions_for_fixed_and_variable_steps(self):
        with (patch.object(turns, "SwapEngine", return_value=self.engine),
              patch.object(turns, "verify", return_value=True), patch.object(turns, "read_image"),
              patch.object(turns, "_portrait") as fallback):
            for flags, ticks in ((["--frame-step", "2"], [10, 12, 14]),
                                 (["--skip-frames", "11,12"], [10, 13, 14])):
                self.clock.clear()
                with redirect_stdout(StringIO()) as out:
                    rc = turns.main([__file__, "--source", __file__, "--measure-reference",
                                     "--fps", "25", "--count", "3", "--start", "10", *flags])
                self.assertEqual(rc, 0)
                self.assertEqual(self.clock, [((n - 10) / 25,) * 2 for n in ticks])
                for phrase in ("可测 3/3 帧", "相邻可测 2/2 对", "最低 0.60000，第 10 帧",
                               "最高 0.80000，第 10 帧", f"第 10 → {ticks[1]} 帧", "不是识别概率", "非独立模型"):
                    self.assertIn(phrase, out.getvalue())
            fallback.assert_not_called()

    def test_default_replay_does_not_call_the_encoder_or_wrap_compositing(self):
        turns.replay(self.engine, "synthetic", 0, 3, 20, False)
        self.engine._encode_photo.assert_not_called()
        self.assertIs(self.composite, swap._composite)
        with redirect_stdout(StringIO()):
            self.assertEqual(turns._report_reference(self.meter), 1)

    def test_offscreen_alignment_cannot_measure_padding_as_an_observation(self):
        self.matrix[0, 2] = -300
        turns.replay(self.engine, "synthetic", 0, 3, 20, False, reference=self.meter)
        self.assertEqual(self.meter.scores, [])
        self.engine._encode_photo.assert_not_called()
