# SPDX-License-Identifier: AGPL-3.0-only
"""Fixed-interval source sampling with synthetic frames and no device access."""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import time
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from studio import motion, swap
from tools import check_turns as turns


class FlickerStepTests(TestCase):
    def setUp(self):
        self.camera = Mock()
        self.index = 0
        self.end = 100
        self.changes = set()

        def seek(prop, index):
            self.assertEqual(prop, turns.cv2.CAP_PROP_POS_FRAMES)
            self.index = index
            return True

        def grab():
            self.index += 1
            return self.index <= self.end

        def read():
            height = 129 if self.index in self.changes else 128
            frame = np.full((height, 128, 3), self.index + 60, np.uint8)
            return grab(), frame

        self.camera.set.side_effect = seek
        self.camera.grab.side_effect = grab
        self.camera.read.side_effect = read
        self.engine = Mock(tracking_miss=True, status="missing")
        self.engine.process.side_effect = lambda frame: frame + 10
        self.engine._live_alignment.side_effect = lambda f: (np.zeros((5, 2)), f, np.eye(2, 3))
        self.enterContext(patch.object(turns.cv2, "VideoCapture", return_value=self.camera))
        self.enterContext(patch.object(turns, "fit", side_effect=lambda f, _: f[:128]))
        self.enterContext(patch.object(turns, "marked", side_effect=lambda f, _: f))
        self.meter = turns.Flicker()

    def replay(self, count=3, fps=12, **options):
        return turns.replay(self.engine, "synthetic", 10, count, fps, False, flicker=self.meter, **options)

    def test_count_is_sample_count_and_render_cost_does_not_age_history(self):
        clocks = []

        def render(frame):
            seen = swap.time.monotonic()
            saved = motion.Registration.remember(frame, np.zeros((5, 2)), np.eye(2, 3), frame.shape)
            clocks.append((seen, saved.stamp))
            return frame + 10

        self.engine.process.side_effect = render
        with patch.object(turns, "time") as wall:
            wall.monotonic.side_effect = range(6)  # One second per render.
            states, _, costs = self.replay(frame_step=2)
        self.assertEqual(clocks, [(0, 0), (1/6, 1/6), (2/6, 2/6)])
        self.assertEqual(costs, [1000., 1000.])
        self.assertEqual(states, ["new"] * 3)
        self.assertEqual([c.args[0][0, 0, 0] for c in self.engine.process.call_args_list], [70, 72, 74])
        self.assertEqual(self.index, 15)
        self.assertEqual(self.meter.values, [(12, 0.), (14, 0.)])
        self.engine.reset_tracking.assert_called_once()
        self.assertIs(swap.time, time)
        self.assertIs(motion.time, time)

    def test_hold_expiry_confirmation_and_cover_all_break_pairs(self):
        def render(frame):
            self.engine.tracking_miss = self.engine.process.call_count != 7
            return None if self.engine.process.call_count in (3, 7) else frame + 10

        self.engine.process.side_effect = render
        states, failures, _ = self.replay(count=10, frame_step=2)
        self.assertEqual(states, ["new", "new", "hold", "confirm", "new", "new",
                                  "cover", "confirm", "new", "new"])
        self.assertEqual(failures, {"missing": 2})
        self.assertEqual(self.meter.values, [(12, 0.), (20, 0.), (28, 0.)])

    def test_a_gap_at_threshold_or_larger_resets_each_sample(self):
        for step in (9, 10):
            with self.subTest(step=step):
                self.engine.reset_tracking.reset_mock()
                self.replay(fps=20, frame_step=step)
                self.assertEqual(self.engine.reset_tracking.call_count, 3)
                self.assertEqual(self.meter.values, [])

    def test_size_change_breaks_track_even_after_normalizing_the_resolution(self):
        self.changes.update([12, 14])
        self.replay(fps=5, frame_step=2)
        self.assertEqual(self.engine.reset_tracking.call_count, 2)
        self.assertEqual(self.meter.values, [(14, 0.)])

    def test_seeded_noise_and_cast_match_same_frames_of_dense_run(self):
        options = dict(exposure_seed=42, cast="alternate")
        self.replay(count=5, **options)
        dense = [c.args[0] for c in self.engine.process.call_args_list]
        self.assertEqual([i for i, _ in self.meter.values], [11, 12, 13, 14])
        self.engine.process.reset_mock()
        self.meter = turns.Flicker()
        self.replay(frame_step=2, **options)
        sparse = [c.args[0] for c in self.engine.process.call_args_list]
        np.testing.assert_array_equal(sparse, dense[::2])

    def test_missing_skipped_or_selected_input_reports_source_index_and_restores_clocks(self):
        for self.end in (13, 14):
            with self.subTest(end=self.end):
                self.camera.release.reset_mock()
                with self.assertRaisesRegex(ValueError, f"第 {self.end} 帧"):
                    self.replay(frame_step=2)
                self.camera.release.assert_called_once()
                self.assertIs(swap.time, time)
                self.assertIs(motion.time, time)

    def test_cli_reports_original_indices_and_elapsed_time(self):
        self.engine.process.side_effect = lambda f: None if f[0, 0, 0] == 74 else f + int(f[0, 0, 0])
        with (patch.object(turns, "SwapEngine", return_value=self.engine),
              patch.object(turns, "verify", return_value=True), patch.object(turns, "_portrait"),
              redirect_stdout(StringIO()) as out):
            status = turns.main([__file__, "--measure-flicker", "--start", "10", "--count", "4",
                                 "--fps", "12", "--frame-step", "2"])
        self.assertEqual(status, 0)
        for label in ("原片第 10–16 帧", "模拟采样 6 fps", "位置 14–16", "0.333 秒",
                      "可测 1/3", "第 10 → 12 帧", "原片和合成画面的运动差异", "++=?"):
            self.assertIn(label, out.getvalue())

    def test_invalid_step_or_mode_is_rejected_before_engine_creation(self):
        with patch.object(turns, "SwapEngine") as engine:
            for flags in (["0", "--measure-flicker"], ["-1", "--measure-flicker"],
                          ["2"], ["2", "--return-at", "4"], ["2", "--measure-expression"]):
                with self.subTest(flags=flags), self.assertRaises(SystemExit), redirect_stderr(StringIO()) as err:
                    turns.main([__file__, "--frame-step", *flags])
                self.assertIn("--frame-step", err.getvalue())
            engine.assert_not_called()
