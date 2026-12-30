# SPDX-License-Identifier: AGPL-3.0-only
"""Irregular sampling on synthetic, numbered frames."""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from studio import motion, swap
from tools import check_turns as turns


class FlickerSkipTests(TestCase):
    def setUp(self):
        self.camera = Mock()

        def seek(prop, index):
            self.cursor = index
            return True

        def grab():
            self.cursor += 1
            return True

        def read():
            frame = np.full((128, 128, 3), self.cursor % 100, np.uint8)
            return grab(), frame

        self.camera.set.side_effect = seek
        self.camera.grab.side_effect = grab
        self.camera.read.side_effect = read
        self.engine = Mock(status="missing", tracking_miss=True)
        self.engine.process.side_effect = lambda f: f + 12
        self.engine._live_alignment.side_effect = lambda f: (np.zeros((5, 2)), f, np.eye(2, 3))
        self.enterContext(patch.object(turns.cv2, "VideoCapture", return_value=self.camera))
        self.enterContext(patch.object(turns, "fit", side_effect=lambda f, _: f))
        self.enterContext(patch.object(turns, "marked", side_effect=lambda f, _: f))

    def test_variable_intervals_drive_both_clocks_and_actual_frame_pairs(self):
        selected = [2764, 2765, 2768, 2770, 2772, 2773, 2777, 2778, 2780,
                    2781, 2784, 2786, 2788, 2789, 2793, 2794, 2796, 2797]
        skipped = [2766, 2767, 2769, 2771, 2774, 2775, 2776, 2779,
                   2782, 2783, 2785, 2787, 2790, 2791, 2792, 2795]
        clocks = []

        def render(frame):
            clocks.append((swap.time.monotonic(), motion.time.monotonic()))
            return frame * 2

        self.engine.process.side_effect = render
        meter = turns.Flicker()
        turns.replay(self.engine, "synthetic", 2764, 18, 25, True, flicker=meter, skip_frames=skipped)
        self.assertEqual(clocks, [((i - 2764) / 25,) * 2 for i in selected])
        self.assertEqual(meter.frames, selected)
        self.assertEqual(meter.values, [(b, b - a) for a, b in zip(selected, selected[1:])])
        self.assertEqual([t for t, _ in meter.motion], selected[1:])
        self.assertEqual(self.cursor, 2798)
        self.engine.reset_tracking.assert_called_once()

    def test_only_long_interval_resets_track_and_measurement(self):
        meter = turns.Flicker()
        turns.replay(self.engine, "synthetic", 10, 4, 20, False, flicker=meter, skip_frames=range(12, 20))
        self.assertEqual(meter.frames, [10, 11, 20, 21])
        self.assertEqual(self.engine.reset_tracking.call_count, 2)
        self.assertEqual(meter.values, [(11, 0.), (21, 0.)])
        self.assertEqual([t for t, _ in meter.motion], [11, 21])

    def test_expired_hold_reconfirms_without_joining_a_pair_across_it(self):
        self.engine.process.side_effect = lambda f: None if f[0, 0, 0] == 11 else f + 12
        meter = turns.Flicker()
        states, _, _ = turns.replay(self.engine, "synthetic", 10, 5, 20, False,
                                     flicker=meter, skip_frames=(12, 13, 14, 16, 17))
        self.assertEqual(meter.frames, [10, 11, 15, 18, 19])
        self.assertEqual(states, ["new", "hold", "confirm", "new", "new"])
        self.assertEqual(meter.values, [(19, 0.)])
        with redirect_stdout(StringIO()) as out:
            turns.report_interruptions(states, 20, frames=meter.frames)
        self.assertIn("位置 11–15（从 0 开始），按模拟时钟约 0.350 秒", out.getvalue())

    def test_seeded_changes_match_the_same_input_positions_in_a_dense_run(self):
        def images(count, skips):
            self.engine.process.reset_mock()
            turns.replay(self.engine, "synthetic", 10, count, 25, False, flicker=turns.Flicker(),
                         skip_frames=skips, exposure_seed=37, cast="alternate")
            return np.stack([c.args[0] for c in self.engine.process.call_args_list])

        dense = images(8, ())
        np.testing.assert_array_equal(dense[[0, 1, 4, 6, 7]], images(5, (12, 13, 15)))

    def test_cli_reports_real_pairs_and_independent_peaks_after_unmeasurable_flow(self):
        errors = [(1., 1.), (4., 2.), None, (2., 5.)]
        with (patch.object(turns, "SwapEngine", return_value=self.engine),
              patch.object(turns, "verify", return_value=True), patch.object(turns, "_portrait"),
              patch.object(turns, "_flow_error", side_effect=errors), redirect_stdout(StringIO()) as out):
            status = turns.main([__file__, "--measure-flicker", "--start", "10", "--count", "5",
                                 "--fps", "25", "--skip-frames", "15,13,12"])
        self.assertEqual(status, 0)
        for label in ("跳过原片帧号 [12, 13, 15]", "实际采样帧号（从 0 开始） [10, 11, 14, 16, 17]",
                      "可测 3/4", "有效原片帧对 [(10, 11), (11, 14), (16, 17)]",
                      "最大 4.000，第 11 → 14 帧", "最大 5.000，第 16 → 17 帧"):
            self.assertIn(label, out.getvalue())

    def test_invalid_or_incompatible_skips_fail_before_opening_a_clip(self):
        with patch.object(turns, "SwapEngine") as engine:
            for flags in (["11"], ["11", "--measure-expression"],
                          ["11", "--measure-flicker", "--frame-step", "2"],
                          *([s, "--measure-flicker"] for s in ("9", "10", "13", "11,14", "11,11", "11,", "a"))):
                with self.subTest(flags=flags), self.assertRaises(SystemExit), redirect_stderr(StringIO()) as err:
                    turns.main([__file__, "--start", "10", "--count", "3", "--skip-frames", *flags])
                self.assertIn("--skip-frames", err.getvalue())
            engine.assert_not_called()
            self.camera.read.assert_not_called()
