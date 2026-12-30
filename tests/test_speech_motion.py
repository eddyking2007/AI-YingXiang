# SPDX-License-Identifier: AGPL-3.0-only
"""Speech timing with synthetic landmarks and no model, camera or download."""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from studio import swap
from tools import check_turns as turns


def mouth(gaps, width=32., angle=0.):
    if gaps is None:
        return None
    u = np.float32([np.cos(angle), np.sin(angle)])
    v = np.float32([-u[1], u[0]])
    points = np.full((478, 2), [64, 90], np.float32)
    points[[61, 291]] += np.float32([[-.5], [.5]]) * width * u
    points[[87, 14, 317]] += np.array(gaps, np.float32).reshape(-1, 1) * width * v
    return points


class SpeechMotionTests(TestCase):
    def test_gap_uses_absolute_normal_separation_at_three_inner_lip_positions(self):
        for angle in (0., -.48, .48):
            for width in (22., 45.):
                points = mouth([-.03, .2, .13], width, angle)
                self.assertAlmostEqual(turns._speech_gap(points), .12, places=5)
        for invalid in (None, np.zeros((2, 2)), mouth(np.nan), mouth(.1, 15), mouth(.1, 61),
                        mouth(.1, angle=.85), mouth([0, -.07, .1]), mouth([.81, .1, .2])):
            self.assertIsNone(turns._speech_gap(invalid))

    def test_boundary_cases_use_only_eligible_denominators_and_never_join_tracks(self):
        tracks = [[(1, .04, .085), (2, .085, .04)],
                  [(7, .06, .02), (8, .06, .07), (9, .06, .02)],
                  [(11, .01, .10), (12, .035, .086)]]
        meter = SimpleNamespace(frames=range(1, 13), tracks=tracks)
        with redirect_stdout(StringIO()) as out:
            self.assertEqual(turns._report_speech(meter), 0)
        for label in ("可测 7/12 帧", "连续可测 4/11 对", "1/10 组三帧",
                      "误张嘴 3/3，原片帧号 [1, 11, 12]", "误闭嘴 1/1，原片帧号 [2]",
                      "反向开合 1/2，原片帧对 [(1, 2)]", "1/1，原片三帧 [(7, 8, 9)]"):
            self.assertIn(label, out.getvalue())

    def run_speech(self, readings, *flags, miss=(), count=None):
        frame = np.full((128, 128, 3), 110, np.uint8)
        camera = Mock()
        camera.read.return_value = True, frame
        engine = Mock(tracking_miss=True, status="missing")
        matrix = np.float64([[1, 0, .3], [0, 1, .4]])
        times = []

        def render(image):
            times.append(swap.time.monotonic())
            if len(times) in miss:
                return None
            return swap._composite(image, image + 12, matrix)

        engine.process.side_effect = render
        points = [mouth(g) for pair in readings for g in pair]
        original = swap._composite
        with (patch.object(turns, "SwapEngine", return_value=engine),
              patch.object(turns, "verify", return_value=True), patch.object(turns, "_portrait"),
              patch.object(turns.cv2, "VideoCapture", return_value=camera),
              patch.object(turns, "fit", side_effect=lambda f, _: f),
              patch.object(turns, "marked", side_effect=lambda f, _: f),
              patch.object(swap, "_composite", side_effect=lambda f, face, m: face),
              patch.object(turns, "_sample", wraps=turns._sample) as sample,
              patch.object(turns.expression, "measure", side_effect=points) as measure,
              patch.object(turns, "_flow_error") as flow, redirect_stdout(StringIO()) as out):
            rc = turns.main([__file__, "--measure-speech", "--count", str(count or len(readings)), *flags])
        self.assertIs(swap._composite, original)
        self.assertEqual(measure.call_count, len(points))
        self.assertEqual(sample.call_count, len(points))
        for call in sample.call_args_list:
            np.testing.assert_array_equal(call.args[1], matrix)
        engine._live_alignment.assert_not_called()
        flow.assert_not_called()
        camera.release.assert_called_once()
        return rc, out.getvalue(), times

    def test_variable_speech_reports_false_closure_at_original_frame(self):
        rc, report, times = self.run_speech(
            [(.08, .08), (.10, .09), (.09019, .03466), (.12, .11)],
            "--start", "4235", "--fps", "25", "--skip-frames", "4236,4239,4240,4241")
        self.assertEqual(rc, 0)
        self.assertEqual(times, [0, 2/25, 3/25, 7/25])
        self.assertIn("[4235, 4237, 4238, 4242]", report)
        self.assertIn("误闭嘴 1/3，原片帧号 [4238]", report)
        self.assertIn("第 4238 帧，原片开度 0.09019，成片开度 0.03466", report)

    def test_fixed_stride_and_mirror_locate_opposite_motion_and_reversal(self):
        rc, report, times = self.run_speech(
            [(.02231, .02174), (.11934, .16980), (.22588, .12606)],
            "--mirror", "--start", "2384", "--fps", "25", "--frame-step", "2")
        self.assertEqual(rc, 0)
        self.assertEqual(times, [0, 2/25, 4/25])
        self.assertIn("反向开合 1/2，原片帧对 [(2386, 2388)]", report)
        self.assertIn("1/1，原片三帧 [(2384, 2386, 2388)]", report)

    def test_hold_missing_mesh_and_camera_gap_break_the_motion_track(self):
        a, b = (.09, .17), (.18, .10)
        rc, report, _ = self.run_speech(
            [a, b, (None, .07), a, b], "--fps", "20", "--skip-frames", "5,6,7,8,9,10,11,12",
            miss=(2,), count=6)
        self.assertEqual(rc, 0)
        self.assertIn("+=++++", report)
        self.assertIn("可测 4/6 帧，连续可测 0/5 对，0/4 组三帧", report)
        self.assertIn("没有新画面或无法测量的原片帧号 [1, 3]", report)
        self.assertIn("反向开合 0/0", report)

    def test_unmeasurable_speech_cannot_pass(self):
        rc, report, _ = self.run_speech([(.1, None), (None, .2)], "--without-expression")
        self.assertEqual(rc, 1)
        self.assertIn("内唇开度可测 0/2", report)
        with (patch.object(turns, "SwapEngine", return_value=Mock(_mesh=None)),
              patch.object(turns, "verify", return_value=True), self.assertRaises(SystemExit),
              redirect_stderr(StringIO()) as err):
            turns.main([__file__, "--measure-speech"])
        self.assertIn("未加载表情检测模型", err.getvalue())
