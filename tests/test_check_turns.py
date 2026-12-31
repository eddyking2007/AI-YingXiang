"""Synthetic profile replay checks. No models, cameras or source clips required."""

from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from tools import check_turns as turns


class ShakeExposureTests(TestCase):
    def test_jump_in_light_and_motion_preserves_size_and_source(self):
        frame = np.full((90, 144, 3), 100, np.uint8)
        frame[42:48, 69:75] = 200
        for index, shade in ((0, 98), (8, 77), (9, 109), (22, 93)):
            result = turns._shake_exposure(frame, index)
            self.assertEqual(result.shape, frame.shape)
            self.assertEqual(result.dtype, frame.dtype)
            self.assertEqual(result[0, 0, 0], shade)
            self.assertFalse(np.shares_memory(frame, result))
            y, x = np.where(result[:, :, 0] > 1.5 * shade)
            self.assertAlmostEqual(y.mean(), 44.5 + 12 * np.cos(.42 * index), delta=.6)
            self.assertAlmostEqual(x.mean(), 71.5 + 28 * np.sin(.53 * index), delta=.6)

    def test_sampling_keeps_exposure_and_motion_tied_to_input_time(self):
        camera = Mock()
        frame = np.full((90, 144, 3), 100, np.uint8)
        frame[:, 60:70] = 180
        camera.read.return_value = True, frame
        engine = Mock(tracking_miss=False, status="ok")
        engine.process.side_effect = lambda x: x - 20
        meter = Mock()
        with (patch.object(turns.cv2, "VideoCapture", return_value=camera),
              patch.object(turns, "fit", side_effect=lambda f, _: f),
              patch.object(turns, "marked", side_effect=lambda f, _: f)):
            turns.replay(engine, "clip", 120, 9, 12, True, flicker=meter,
                         skip_frames=(127,), shake_exposure=True)
        self.assertEqual(camera.grab.call_count, 1)
        self.assertEqual(meter.observe.call_count, 9)
        for call, i in zip(meter.observe.call_args_list, [*range(7), 8, 9]):
            self.assertEqual(call.args[1], 120 + i)
            np.testing.assert_array_equal(call.args[2], turns._shake_exposure(frame[:, ::-1], i))
        camera.release.assert_called_once()

    def test_reject_unrelated_motion_modes(self):
        for mode in ("--motion-cycle", "--motion-wide", "--motion-exposure", "--sweep-edges"):
            with self.assertRaises(SystemExit), redirect_stderr(StringIO()) as error:
                turns.main([__file__, "--shake-exposure", mode])
            self.assertIn("--shake-exposure 只适用", error.getvalue())


class IrisTests(TestCase):
    def test_offsets_follow_the_visible_eye_and_ignore_scale_and_translation(self):
        from tests.test_lowlight import dim_scene

        for i in (0, 1):
            anchors, points, image, face, _ = dim_scene(i)
            points[468 + 5*i] += (1.4, -.7)
            pair = [(.30, points), (.10, points * 1.2 - 7)]
            engine = Mock()
            engine._registration.anchors = anchors
            with (patch.object(turns, "_sample", side_effect=[image, face]),
                  patch.object(turns.expression, "_profile_measure", side_effect=pair)):
                side, live, generated = turns.profile_eye(engine, None, image, face, iris=True)
            self.assertEqual(side, i)
            np.testing.assert_allclose(live[1], [.1, -.05], atol=1e-6)
            np.testing.assert_allclose(generated[1], live[1], atol=1e-6)
            points[468 + 5*i, 0] = np.nan
            self.assertIsNone(turns._iris_offset((.30, points), i))
            self.assertIsNone(turns._iris_offset((.30, points*0), i))

    def test_missing_side_changes_blinks_and_holds_break_motion_pairs(self):
        opened = (.28, np.zeros(2))
        squint = (.10, np.array([.03, .04]))
        baseline = (0, opened, opened)
        slip = (0, opened, squint)
        rows = [baseline, slip, (1, opened, opened), (1, None, opened), baseline,
                (0, squint, opened), slip, baseline]
        with redirect_stdout(StringIO()) as log:
            result = turns._report_iris(["new"]*7 + ["hold", "new"], rows, 80)
        self.assertEqual(result, 0)
        self.assertIn("虹膜中心偏差（眼宽）样本 6", log.getvalue())
        self.assertIn("缺少定位 1 帧 [83]", log.getvalue())
        self.assertIn("相邻帧偏差变化（眼宽）样本 1，平均 0.05000，最大 0.05000，原片帧号 81",
                      log.getvalue())
        with self.assertRaises(ValueError):
            turns._report_iris(["new"], [], 10)
        with redirect_stdout(StringIO()):
            self.assertEqual(turns._report_iris(["new"], [None], 10), 1)


class ProfileGapTests(TestCase):
    def test_motion_uses_identical_offsets_subtracts_speech_and_breaks_at_cuts(self):
        a, b, c = (1, -.5), (1, 3.), (-1, 3.)
        rows = [{a: (5, 0), b: (1, 2)}, {b: (4, 5)}, {b: (4, 3)}, {c: (1, 1)},
                {c: (1, 9)}, {}, {c: (1, 8)}, {c: (1, 4)}, {c: (1, 1)}]
        states = ["new"] * 4 + ["hold"] + ["new"] * 3 + ["cover", "new", "confirm", "new"]
        with redirect_stdout(StringIO()) as output:
            turns._report_gap_motion(states, rows, 500)
        text = output.getvalue()
        self.assertIn("连续可比 2/11 对", text)
        self.assertIn("均值 1.000", text)
        self.assertIn("最大 2.000，第 501 → 502 帧", text)

    def test_missing_shared_offsets_are_not_zero_motion(self):
        rows = [{(1, -.5): (1, 5)}, {(1, 3.): (1, 1)}]
        with redirect_stdout(StringIO()) as output:
            turns._report_gap_motion(["new", "new"], rows, 0)
        self.assertIn("连续可比 0/1 对", output.getvalue())
        self.assertNotIn("均值", output.getvalue())

    def test_only_positions_valid_in_both_views_are_compared(self):
        anchors = np.float32([[55, 55], [72, 55], [78, 74], [63, 88], [82, 90]])
        frame = np.zeros((128, 128, 3), np.uint8)
        for direction in (1, -1):
            anchors[2, 0] = 63 + 15 * direction
            points = [None if n is None else (0, 0, 0, n)
                      for n in (10, None, 1, 4, None, 8, 2, 3)]
            with (patch.object(turns, "_alignment", return_value=(anchors, frame, np.eye(2, 3))),
                  patch.object(turns.expression, "_side_lip", side_effect=points) as detect):
                self.assertEqual(turns.profile_gap(None, None, frame, frame), (1.5, 3.5, 2))
                self.assertEqual(detect.call_args.args[2:4], (82 if direction == 1 else 63, direction))

    def test_unrelated_measurements_do_not_produce_zero_error(self):
        anchors = np.float32([[55, 55], [72, 55], [78, 74], [63, 88], [82, 90]])
        frame = np.zeros((128, 128, 3), np.uint8)
        gap = (0, 0, 0, 2)
        samples = [gap, None, None, gap, gap, (0, 0, 0, np.nan), None, None]
        with (patch.object(turns, "_alignment", return_value=(anchors, frame, np.eye(2, 3))),
              patch.object(turns.expression, "_side_lip", side_effect=samples)):
            self.assertIsNone(turns.profile_gap(None, None, frame, frame))
        with redirect_stdout(StringIO()) as output:
            self.assertEqual(turns._report_profile_gap(["new"], [None], 0), 1)
        self.assertNotIn("误差均值", output.getvalue())

    def test_gap_cli_reports_original_frame_number_despite_interruptions(self):
        def replay(*args, observe, **kwargs):
            for _ in range(3):
                observe("original", "output")
            return ["new", "hold", "cover", "new", "confirm", "new"], {}, [0, 0]

        with (patch.object(turns, "SwapEngine"), patch.object(turns, "verify", return_value=True),
              patch.object(turns, "_portrait"), patch.object(turns, "replay", side_effect=replay),
              patch.object(turns, "profile_gap", side_effect=[(1, 1, 4), None, (4, 1, 1)]),
              redirect_stdout(StringIO()) as output):
            self.assertEqual(turns.main([__file__, "--measure-profile-gap", "--start", "30", "--count", "6"]), 0)
        for text in ("可比 2/6", "新画面中不可比 1", "没有新画面 3", "均值 1.500", "第 35 帧", "共同位置 1/4"):
            self.assertIn(text, output.getvalue())


class InterruptionTests(TestCase):
    def test_longer_return_gap_after_first_recovery_includes_pending_frames(self):
        states = ["new"] * 41
        states[3:7] = ["cover", "confirm", "cover", "confirm"]
        states[29:38] = ["hold", "hold", "confirm", "cover", "cover",
                         "confirm", "cover", "cover", "confirm"]
        self.assertEqual(turns.longest_interruption(states), (31, 38))
        self.assertEqual(turns.longest_interruption(states, include_hold=True), (29, 38))
        output = StringIO()
        with redirect_stdout(output):
            turns.report_interruptions(states, 12)
        self.assertIn("最长 7 帧，位置 31–37", output.getvalue())
        self.assertIn("最长 9 帧，位置 29–37", output.getvalue())

    def test_zero_and_trailing_interruptions(self):
        for sequence in ([], ["new"], ["hold", "new", "hold"]):
            self.assertEqual(turns.longest_interruption(sequence), (0, 0))
        self.assertEqual(turns.longest_interruption(["new", "cover", "confirm"]), (1, 3))

    def test_motion_records_what_the_user_sees_separately_from_generation(self):
        engine = Mock(status="重新定位", tracking_miss=True)
        engine._live_alignment.return_value = (np.float32([[640, 360]] * 5), None, None)
        frame = np.full((720, 1280, 3), 110, np.uint8)
        engine.process.side_effect = lambda image: (
            None if engine.process.call_count in (2, 3, 4) else np.full_like(image, 40))
        states = []
        missed, _ = turns.motion_cycle(engine, frame, states=states, fps=12)
        self.assertEqual([k for k, _ in missed], [1, 2, 3])
        self.assertEqual(states[:6], ["new", "hold", "hold", "cover", "confirm", "new"])
        self.assertEqual(len(states), 29)


class FlickerTests(TestCase):
    def test_same_edit_cancels_input_light_but_not_extra_flash(self):
        gray = np.full((128, 128), 100, np.uint8)
        first = (gray, gray + 17)
        self.assertEqual(turns._flow_error(first, (gray + 40, gray + 57)), 0.)
        self.assertEqual(turns._flow_error(first, (gray + 40, gray + 32)), 25.)

    def test_follow_input_motion_and_reject_inconsistent_flow(self):
        gray = np.full((128, 128), 100, np.uint8)
        edited = gray.copy()
        edited[53:85, 45:63] = 180
        shifted = np.roll(edited, 5, axis=1)
        flow = np.zeros((128, 128, 2), np.float32)
        flow[:, :, 0] = 5
        with patch.object(turns.cv2, "calcOpticalFlowFarneback",
                          side_effect=[flow, -flow, flow, flow]) as calc:
            self.assertEqual(turns._flow_error((gray, edited), (gray, shifted)), 0.)
            self.assertIsNone(turns._flow_error((gray, edited), (gray, shifted)))
            for call in calc.call_args_list:
                self.assertIs(call.args[0], gray)
                self.assertIs(call.args[1], gray)

    def test_gap_or_missing_alignment_cannot_generate_a_difference(self):
        frame = np.full((128, 128, 3), 100, np.uint8)
        aligned = (None, frame, np.eye(2, 3, dtype=np.float32))
        meter = turns.Flicker()
        with patch.object(turns, "_alignment", side_effect=[aligned, aligned, None, aligned, aligned, aligned]):
            for i in [10, 12, 13, 14, 15, 16, 17]:
                meter.observe(None, i, frame, None if i == 15 else frame + i)
        self.assertEqual(meter.values, [(17, 1.)])
        self.assertEqual(meter.motion, [(17, 0.)])

    def test_motion_error_cannot_realign_or_hide_a_brightness_flash(self):
        light = np.full((128, 128), 100, np.uint8)
        before, after = (light, light + 18), (light, light + 7)
        still = np.zeros((128, 128, 2), np.float32)
        synthetic = still + np.float32([3, -4])
        with patch.object(turns.cv2, "calcOpticalFlowFarneback",
                          side_effect=[still, still, synthetic]) as estimate:
            self.assertEqual(turns._flow_error(before, after, compare_motion=True), (11., 5.))
            self.assertIs(estimate.call_args.args[0], before[1])
            self.assertIs(estimate.call_args.args[1], after[1])

    def test_matching_translation_and_a_second_independent_movement(self):
        rng = np.random.default_rng(81)
        raw = rng.integers(40, 210, (128, 128), dtype=np.uint8)
        moved = np.roll(raw, 2, axis=1)
        self.assertEqual(turns._flow_error((raw, raw), (moved, moved), compare_motion=True), (0., 0.))
        _, distance = turns._flow_error((raw, raw), (moved, np.roll(moved, 2, axis=0)), compare_motion=True)
        self.assertAlmostEqual(distance, 2., delta=.1)

    def test_unreliable_input_is_skipped_before_comparing_the_generated_flow(self):
        pair = (np.zeros((128, 128), np.uint8),) * 2
        drift = np.ones((128, 128, 2), np.float32)
        with patch.object(turns.cv2, "calcOpticalFlowFarneback",
                          side_effect=[drift, drift]) as estimate:
            self.assertIsNone(turns._flow_error(pair, pair, compare_motion=True))
            self.assertEqual(estimate.call_count, 2)


class ReturnTests(TestCase):
    def test_cast_modes_have_known_levels_and_do_not_overwrite_the_input(self):
        image = np.full((8, 8, 3), 128, np.uint8)
        for mode, color in (("warm", [108, 131, 151]), ("cool", [147, 124, 104])):
            for i in (0, 2, 16, 18, 19):
                np.testing.assert_array_equal(turns._vary_cast(image, i, mode), image)
            for i in (6, 12, 25):
                np.testing.assert_array_equal(turns._vary_cast(image, i, mode)[0, 0], color)
        for i, mode in enumerate(["warm"] * 3 + ["cool"] * 3 + ["warm"]):
            np.testing.assert_array_equal(turns._vary_cast(image, i, "alternate"),
                                          turns._vary_cast(image, 6, mode))
        self.assertTrue((image == 128).all())

    def test_cast_replay_survives_interruption_and_uses_source_frame_clock(self):
        camera = Mock()
        image = np.full((12, 24, 3), 180, np.uint8)
        camera.read.return_value = True, image
        engine = Mock(tracking_miss=True, status="missing", _registration=None)
        engine.process.side_effect = lambda x: x - 20 if x[5, 5, 0] else None
        observed = []
        with (patch.object(turns.cv2, "VideoCapture", return_value=camera),
              patch.object(turns, "fit", side_effect=lambda frame, _: frame),
              patch.object(turns, "marked", side_effect=lambda frame, _: frame)):
            states, _, _ = turns.replay(engine, "clip", 15, 5, 12, False, returns=[17],
                                        cast="alternate", observe=lambda x, _: observed.append(x))
        self.assertEqual(states, ["new", "new", "confirm", "new", "new"])
        np.testing.assert_array_equal(observed, [turns._vary_cast(image, i, "alternate")
                                                  for i in (0, 1, 3, 4)])
        camera.release.assert_called_once()

    def test_cast_rejects_non_replay_modes(self):
        for mode in ("--motion-cycle", "--motion-wide", "--motion-exposure", "--sweep-edges"):
            with self.assertRaises(SystemExit), redirect_stderr(StringIO()) as error:
                turns.main([__file__, "--cast", "alternate", mode])
            self.assertIn("--cast 只适用", error.getvalue())

    def test_custom_exposure_applies_to_video_and_preserves_return_timing(self):
        camera = Mock()
        frames = [np.full((20, 20, 3), v, np.uint8) for v in (110, 165, 190)]
        camera.read.side_effect = [(True, f) for f in frames]
        engine = Mock(tracking_miss=True, status="lost", _registration=None)
        engine.process.side_effect = lambda x: x - 20 if x[5, 5, 0] else None
        observed = []
        with (patch.object(turns.cv2, "VideoCapture", return_value=camera),
              patch.object(turns, "fit", side_effect=lambda frame, _: frame),
              patch.object(turns, "marked", side_effect=lambda frame, _: frame)):
            states, _, _ = turns.replay(engine, "clip", 5, 3, 12, False, returns=[6],
                                        exposure_seed=0, observe=lambda x, _: observed.append(x))
        self.assertEqual(states, ["new", "confirm", "new"])
        rng = np.random.default_rng(0)
        expected = [turns._vary_exposure(x, i, rng) for i, x in enumerate(frames)]
        np.testing.assert_array_equal(observed, [expected[0], expected[2]])
        self.assertEqual(engine.process.call_count, 9)

    def test_exposure_seed_rejects_unknown_combinations(self):
        for flags in (["-1"], ["0", "--motion-cycle"], ["0", "--motion-wide"], ["2", "--sweep-edges"]):
            with self.assertRaises(SystemExit), redirect_stderr(StringIO()) as error:
                turns.main([__file__, "--exposure-seed", *flags])
            self.assertIn("--exposure-seed 需要", error.getvalue())

    def test_exposure_motion_repeats_noise_and_compares_signed_changes_only(self):
        image = np.full((128, 192, 3), 114, np.uint8)

        def run(seed):
            samples, positions = [], []
            engine = Mock(status="中断")
            engine._live_alignment.return_value = (np.float32([[640, 360]] * 5), None, None)

            def process(frame):
                step = len(samples)
                samples.append(frame[340:350, 630:640, 0].copy())
                if step == 3:
                    return None
                return frame - (10 if step < 3 else 15 if step < 11 else 30)

            engine.process.side_effect = process
            missed, changes = turns.motion_cycle(engine, image, positions=positions, exposure_seed=seed)
            self.assertEqual(missed, [(3, "中断")])
            self.assertEqual(positions, [1, 2, *range(5, 17)])
            self.assertEqual(changes, [15. if k == 11 else 0. for k in positions])
            self.assertGreater(np.std(samples[0]), .5)
            self.assertGreater(np.ptp(np.mean(samples, axis=(1, 2))), 9)
            return np.stack(samples)

        first = run(0)
        np.testing.assert_array_equal(first, run(0))
        self.assertFalse(np.array_equal(first, run(1)))

    def test_motion_cycle_reports_drop_without_comparing_across_it(self):
        image = np.full((128, 192, 3), 114, np.uint8)
        engine = Mock(status="角度过大")
        engine._live_alignment.return_value = (np.float32([[640, 360]] * 5), None, None)

        def process(frame):
            if engine.process.call_count == 6:
                return None
            return np.full_like(frame, 55 if engine.process.call_count <= 5 else 175)

        engine.process.side_effect = process
        positions = []
        missed, changes = turns.motion_cycle(engine, image, positions=positions)
        self.assertEqual(missed, [(5, "角度过大")])
        self.assertEqual(changes, [0.] * 26)
        self.assertEqual(positions, [*range(1, 5), *range(7, 29)])
        self.assertEqual(engine.process.call_count, 29)
        engine.reset_tracking.assert_called_once()

    def test_wide_motion_reverses_direction_and_skips_missing_neighbors(self):
        image = np.full((720, 1280, 3), 85, np.uint8)
        image[355:366, 635:646] = 255
        engine = Mock(status="临界侧脸")
        engine._live_alignment.return_value = (np.float32([[640, 360]] * 5), None, None)
        centers = []

        def process(frame):
            y, x = np.nonzero(frame[:, :, 0] > 190)
            centers.append(x.mean())
            return None if len(centers) == 21 else np.full_like(frame, 62)

        engine.process.side_effect = process
        positions = []
        missed, changes = turns.motion_cycle(engine, image, positions=positions, wide=True)
        self.assertEqual(missed, [(20, "临界侧脸")])
        np.testing.assert_allclose([centers[10], centers[30]], [790, 490], atol=.2)
        self.assertEqual(changes, [0.] * 38)
        self.assertEqual(positions, [*range(1, 20), *range(22, 41)])
        with self.assertRaises(ValueError):
            turns.motion_cycle(engine, image, wide=True, exposure_seed=1)

    def test_motion_peak_after_gap_refers_to_actual_steps(self):
        image = np.full((128, 192, 3), 114, np.uint8)
        engine = Mock(status="角度过大")
        engine._live_alignment.return_value = (np.float32([[640, 360]] * 5), None, None)

        def process(frame):
            step = engine.process.call_count - 1
            if step in (3, 4, 8):
                return None
            return np.full_like(frame, 45 if step < 22 else 65)

        engine.process.side_effect = process
        positions = []
        _, changes = turns.motion_cycle(engine, image, positions=positions)
        self.assertEqual(positions[int(np.argmax(changes))], 22)
        self.assertEqual(max(changes), 20.)

    def test_motion_cycle_reports_unusable_start_before_rendering(self):
        engine = Mock()
        engine._live_alignment.side_effect = ValueError("未找到人脸")
        with self.assertRaisesRegex(ValueError, "起始帧定位失败.*未找到人脸"):
            turns.motion_cycle(engine, np.full((128, 192, 3), 128, np.uint8))
        engine.process.assert_not_called()

    def test_motion_cycle_rejects_render_beyond_known_bounds(self):
        engine = Mock()
        engine._live_alignment.return_value = (np.float32([[1260, 360]] * 5), None, None)
        engine.process.side_effect = lambda image: np.zeros_like(image)
        with self.assertRaisesRegex(RuntimeError, "位置 1 .*已出界"):
            turns.motion_cycle(engine, np.full((128, 192, 3), 128, np.uint8))
        self.assertEqual(engine.process.call_count, 2)

    def test_motion_cycle_rejects_copied_camera_output(self):
        engine = Mock()
        engine._live_alignment.return_value = (np.float32([[640, 360]] * 5), None, None)
        engine.process.side_effect = lambda image: image.copy()
        with self.assertRaisesRegex(RuntimeError, "未成功替换"):
            turns.motion_cycle(engine, np.full((128, 192, 3), 128, np.uint8))

    def test_sweep_flags_detection_when_reference_features_have_left_the_frame(self):
        frames = [np.full((120, 160, 3), 52, np.uint8)] * 35
        points = [np.float32([[50, 40], [110, 40], [80, 60], [55, 80], [105, 80]])] * 35
        for direction in range(4):
            engine = Mock(status="", tracking_miss=False)
            engine.process.side_effect = lambda f: np.full_like(f, 84) if (f == 52).any() else None
            states, clipped = turns.edge_path(engine, frames, points, direction)
            self.assertTrue(clipped)
            self.assertTrue(states.startswith("+++"))
            self.assertEqual(states[14:18], "----")
            self.assertTrue(states[18:].lstrip("-").startswith("?+"))
            self.assertEqual(len(states), 35)

    def test_sweep_uses_the_same_12_hz_clock_for_tracking_and_display(self):
        from studio import motion, swap

        frames = [np.full((80, 100, 3), 52, np.uint8)] * 35
        points = [np.float32([[50, 30]] * 5)] * 35
        real = swap.time, motion.time, turns.time.monotonic
        engine = Mock(status="", tracking_miss=False)
        seen = []

        def process(image):
            self.assertIs(turns.time.monotonic, real[2])
            seen.append((swap.time.monotonic(), motion.time.monotonic()))

        engine.process.side_effect = process
        guard = turns.FrameGuard(object())
        with patch.object(turns, "FrameGuard", return_value=guard), \
                patch.object(guard, "select", wraps=guard.select) as select:
            turns.edge_path(engine, frames, points, 0)
        stamps = [i / 12 for i in range(35)]
        self.assertEqual(seen, list(zip(stamps, stamps)))
        self.assertEqual([c.args[3] for c in select.call_args_list], stamps)
        self.assertEqual((swap.time, motion.time), real[:2])
        engine.process.side_effect = RuntimeError("interrupted")
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            turns.edge_path(engine, frames, points, 1)
        self.assertEqual((swap.time, motion.time), real[:2])

    def test_sweep_requires_complete_reference_and_closes_video(self):
        camera = Mock()
        camera.read.return_value = False, None
        with patch.object(turns.cv2, "VideoCapture", return_value=camera):
            with self.assertRaisesRegex(ValueError, "35"):
                turns.sweep_edges(Mock(), "video", 0, False)
        camera.release.assert_called_once()

    def test_sweep_cannot_count_a_copy_of_the_camera_as_recovery(self):
        frames = [np.full((80, 100, 3), 52, np.uint8)] * 35
        points = [np.float32([[50, 30]] * 5)] * 35
        engine = Mock(status="", tracking_miss=False)
        engine.process.side_effect = lambda f: f.copy()
        with self.assertRaisesRegex(RuntimeError, "未成功替换"):
            turns.edge_path(engine, frames, points, 0)

    def test_sweep_separates_first_recovery_from_a_later_stable_run(self):
        for tail, expected in (("---", (None, None)), ("?+=", (1, None)),
                               ("-?++++", (2, 2)), ("-?+=-?+++", (2, 6))):
            self.assertEqual(turns.return_positions(tail, 0), expected)
        self.assertEqual(turns.return_positions("+" * 35), (18, 18))

    def test_sweep_fails_a_relapse_even_with_three_good_frames_at_the_end(self):
        camera = Mock()
        camera.read.return_value = True, np.full((80, 100, 3), 52, np.uint8)
        engine = Mock()
        engine._live_alignment.return_value = (np.float32([[50, 30]] * 5), None, None)
        for gap in ("+", "=", "-", "?"):
            states = "+++" + "-" * 17 + "?+" + gap + "+" * 12
            output = StringIO()
            with patch.object(turns.cv2, "VideoCapture", return_value=camera), \
                    patch.object(turns, "fit", side_effect=lambda frame, size: frame), \
                    patch.object(turns, "edge_path", return_value=(states, [])), redirect_stdout(output):
                status = turns.sweep_edges(engine, "video", 100, False)
            self.assertEqual(status, int(gap != "+"))
            self.assertIn("首次显示原片帧 121", output.getvalue())
            self.assertIn(f"持续显示起点 {121 if gap == '+' else 123}", output.getvalue())

    def test_tracker_sees_empty_frames_before_confirmation_at_original_frame_numbers(self):
        image = np.full((24, 32, 3), 175, np.uint8)
        camera = Mock()
        camera.read.return_value = True, image
        engine = Mock(tracking_miss=True, status="missing", _registration=None)

        def process(frame):
            if frame[8, 8, 0] == 0:
                return None
            return frame - 60

        engine.process.side_effect = process
        with (patch.object(turns.cv2, "VideoCapture", return_value=camera),
              patch.object(turns, "fit", side_effect=lambda frame, _: frame),
              patch.object(turns, "marked", side_effect=lambda frame, _: frame)):
            result, failures, _ = turns.replay(engine, "test", 101, 7, 12, True, returns=[102, 105])
        self.assertEqual(result, ["new", "confirm", "new", "new", "confirm", "new", "new"])
        self.assertFalse(failures)
        self.assertEqual(camera.read.call_count, 7)
        self.assertEqual(engine.process.call_count, 7 + 2 * 6)
        engine.reset_tracking.assert_called_once()
        camera.release.assert_called_once()

    def test_real_loss_cannot_be_hidden_by_the_injected_one(self):
        image = np.zeros((24, 32, 3), np.uint8)
        engine = Mock(tracking_miss=True, status="missing", _registration=None)
        engine.process.return_value = image
        with self.assertRaisesRegex(RuntimeError, "误判"):
            turns._leave(engine, image, turns.FrameGuard(object()), 2, 12)
        engine.process.return_value = None
        engine._registration = object()
        with self.assertRaisesRegex(RuntimeError, "沿用"):
            turns._leave(engine, image, turns.FrameGuard(object()), 2, 12)

    def test_recovery_requires_a_new_frame_in_each_segment(self):
        engine = Mock()
        with (patch.object(turns, "SwapEngine", return_value=engine),
              patch.object(turns, "verify", return_value=True), patch.object(turns, "_portrait"),
              patch.object(turns, "replay") as replay, redirect_stdout(StringIO()) as out):
            args = [__file__, "--start", "30", "--count", "6", "--return-at", "34", "--return-at", "31"]
            replay.return_value = ["new", "confirm", "new", "new", "confirm", "cover"], {}, [1, 2]
            self.assertEqual(turns.main(args), 1)
            self.assertIn("第 34 帧重新入镜，本段未恢复", out.getvalue())
            self.assertEqual(replay.call_args.kwargs["returns"], [31, 34])
            replay.return_value[0][-1] = "new"
            self.assertEqual(turns.main(args), 0)
            self.assertIn("第 35 帧首次恢复", out.getvalue())


def _profile(index=0):
    points = np.float32([[50, 52], [73, 52], [82, 72], [55, 91], [72, 91]])
    if index:
        points = points[[1, 0, 2, 4, 3]]
        points[:, 0] = 127 - points[:, 0]
    return points


def _mesh_output(index, aperture):
    # Only the visible eye has valid landmarks in the symmetric 128px view.
    points = np.zeros((478, 3), np.float32)
    center = 63.5 - (1 - 2 * index) * 17 * 1.10
    ends = turns.expression._ENDS[index]
    points[ends, :2] = [[center - 8, 52], [center + 8, 52]]
    for curve, side in ((turns.expression._TOP, -1), (turns.expression._BOTTOM, 1)):
        points[curve[index], 0] = [center - 3, center, center + 3]
        points[curve[index], 1] = 52 + side * 8 * aperture
    return (points * 2 + 1).reshape(1, 1, 1, 1434), np.array([10.0])


class CornerTests(TestCase):
    @staticmethod
    def mesh(center=64, width=40):
        points = np.zeros((478, 2), np.float32)
        angle = np.arange(len(turns._FACE_OVAL)) * 2 * np.pi / len(turns._FACE_OVAL)
        points[turns._FACE_OVAL, 0] = center + width * np.sin(angle)
        points[turns._FACE_OVAL, 1] = 64 - 52 * np.cos(angle)
        points[61], points[291] = (48, 93), (80, 93)
        points[[13, 14]] = [64, 93]
        return points

    def test_camera_grid_only_preserves_seam_and_follows_mirroring(self):
        src = np.full((128, 128, 3), 130, np.uint8)
        dst = src.copy()
        # Same seam darkness at both corners, but a broad shadow at left.
        src[93, 44:85] = 70
        dst[91:96, 44:48] = 90
        dst[93, 44:85] = 70
        points = self.mesh()
        anchors = np.float32([[47, 52], [79, 52], [70, 69], [50, 93], [76, 93]])
        with (patch.object(turns, "_alignment", return_value=(anchors, src, np.eye(2, 3))),
              patch.object(turns.expression, "measure", return_value=points) as measure):
            self.assertEqual(turns.corner_shadows(None, None, src, dst), [[0, 0], [40, 0]])
            measure.assert_called_once_with(None, src)
            points[[61, 291], 0] = [47, 79]
            self.assertEqual(turns.corner_shadows(None, None, src[:, ::-1], dst[:, ::-1]),
                             [[0, 0], [0, 40]])
            points[14, 1] += 4
            self.assertIsNone(turns.corner_shadows(None, None, src, dst))
            points[14, 1], points[61, 0], points[291, 0] = 93, 1, 126
            self.assertIsNone(turns.corner_shadows(None, None, src, dst))

    def test_hidden_corner_is_missing_even_when_the_mesh_invents_a_cheek(self):
        image = np.full((128, 128, 3), 120, np.uint8)
        anchors = np.float32([[47, 52], [79, 52], [63, 69], [48, 93], [80, 93]])
        with (patch.object(turns, "_alignment", return_value=(anchors, image, np.eye(2, 3))),
              patch.object(turns.expression, "measure", return_value=self.mesh())):
            for shift, side in ((10, 1), (-10, 0)):
                anchors[2, 0] = 63 + shift
                scores = np.asarray(turns.corner_shadows(None, None, image, image))
                self.assertTrue(np.isnan(scores[:, side]).all())
                np.testing.assert_array_equal(scores[:, 1-side], [0, 0])

    def test_skin_samples_must_stay_inside_the_face_and_the_video(self):
        image = np.full((128, 128, 3), 120, np.uint8)
        anchors = np.float32([[47, 52], [79, 52], [63, 69], [48, 93], [80, 93]])
        points = self.mesh(center=53)
        # Right seam still inside the cheek, lower comparison strip on the wall.
        oval = points[turns._FACE_OVAL]
        self.assertGreater(turns.cv2.pointPolygonTest(oval, (84, 93), True), 1)
        self.assertLess(turns.cv2.pointPolygonTest(oval, (84, 100), True), 0)
        matrix = np.eye(2, 3)
        with (patch.object(turns, "_alignment", return_value=(anchors, image, matrix)),
              patch.object(turns.expression, "measure", return_value=points)):
            scores = turns.corner_shadows(None, None, image, image)
            np.testing.assert_equal(scores, [[0, np.nan], [0, np.nan]])
            points[:] = self.mesh()
            matrix[0, 2] = 46
            scores = turns.corner_shadows(None, None, image, image)
            np.testing.assert_equal(scores, [[np.nan, 0], [np.nan, 0]])
            points[:] = 0
            self.assertIsNone(turns.corner_shadows(None, None, image, image))

    def test_missing_side_breaks_only_its_own_sequence(self):
        def replay(*args, observe, returns, exposure_seed, cast):
            for _ in range(4):
                observe(None, None)
            return ["new"] * 4, {}, [0, 0]

        readings = [[[1, 2], [2, 30]], [[1, np.nan], [6, np.nan]],
                    [[1, 3], [7, 2]], [[1, 4], [8, 5]]]
        with (patch.object(turns, "SwapEngine"), patch.object(turns, "verify", return_value=True),
              patch.object(turns, "_portrait"), patch.object(turns, "replay", side_effect=replay),
              patch.object(turns, "corner_shadows", side_effect=readings),
              redirect_stdout(StringIO()) as stdout):
            self.assertEqual(turns.main([__file__, "--measure-corners", "--start", "528", "--count", "4"]), 0)
        report = stdout.getvalue()
        self.assertIn("画面左嘴角可测 4/4", report)
        self.assertIn("画面右嘴角可测 3/4", report)
        self.assertIn("相邻 3 对画面左嘴角最大变化 4.00，第 528 → 529 帧", report)
        self.assertIn("相邻 1 对画面右嘴角最大变化 2.00，第 530 → 531 帧", report)
        self.assertNotIn("nan", report.lower())

    def test_reports_absolute_frame_and_skips_lost_or_held_samples(self):
        def replay(*args, observe, returns, exposure_seed, cast):
            for _ in range(5):
                observe(None, None)
            return ["new", "hold", "new", "new", "new", "new"], {}, [0, 0]

        readings = [[[2, 4], [2, 6]], [[2, 4], [7, 8]], None, [[2, 4], [4, 4]], [[6, 5], [7, 8]]]
        with (patch.object(turns, "SwapEngine"), patch.object(turns, "verify", return_value=True),
              patch.object(turns, "_portrait"), patch.object(turns, "replay", side_effect=replay),
              patch.object(turns, "corner_shadows", side_effect=readings),
              redirect_stdout(StringIO()) as stdout):
            self.assertEqual(turns.main([__file__, "--measure-corners", "--start", "50", "--count", "6"]), 0)
        report = stdout.getvalue()
        self.assertIn("画面左嘴角平均绝对误差 2.00，输出减原片最大值 5.00，第 52 帧", report)
        self.assertIn("相邻 1 对画面右嘴角最大变化 3.00", report)


class CornerCoreTests(TestCase):
    def setUp(self):
        self.anchors = np.float32([[46, 52], [82, 52], [64, 69], [49, 92], [79, 92]])
        self.matrix = np.eye(2, 3, dtype=np.float32)
        self.points = CornerTests.mesh()
        for i, (x, y) in enumerate(self.anchors[:2]):
            self.points[turns.expression._ENDS[i]] = [[x - 7, y], [x + 7, y]]
            self.points[turns.expression._TOP[i]] = [x, y - 1]
            self.points[turns.expression._BOTTOM[i]] = [x, y + 1]
        self.points[[1, 61, 291]] = self.anchors[2:]
        self.points[[191, 95]] = [53, 92]
        self.points[[415, 324]] = [75, 92]
        self.points[turns.expression._TOP[2]] = [[60, 92], [64, 92], [68, 92]]
        self.points[turns.expression._BOTTOM[2]] = [[60, 92], [64, 92], [68, 92]]
        self.points[[0, 17]] = [[64, 87], [64, 97]]
        self.source = self.image(80, 90, 100)

    @staticmethod
    def image(left, middle, right):
        image = np.full((128, 128, 3), 160, np.uint8)
        image[91:94, 49:56] = left
        image[91:94, 56:73] = middle
        image[91:94, 73:80] = right
        return image

    def measure(self, target, image=None, *, metric=turns.corner_cores):
        alignment = self.anchors, self.source, self.matrix
        with (patch.object(turns, "_alignment", return_value=alignment),
              patch.object(turns.expression, "measure", side_effect=[self.points, target])):
            return metric(None, None, self.source, self.source if image is None else image)

    def test_corner_area_follows_each_grid_and_uses_local_light(self):
        # Each corner has a different background, and the output shifts by
        # five pixels. Compare coverage, not the single darkest pixel.
        self.source[:] = 170
        self.source[:, 64:] = 95
        self.source[91:94, 48:51] = 130
        face = self.source.copy()
        face[89:96, 46:53] = 130
        face[89:96, 76:83] = 73  # Exactly 22 levels below the right cheek.
        shifted = self.points + np.float32([2, -5])
        raw, out = self.measure(shifted, np.roll(face, (-5, 2), axis=(0, 1)), metric=turns.corner_area)
        self.assertGreater(raw[0], 0)
        self.assertGreater(out[0], raw[0])
        self.assertEqual([raw[1], out[1]], [0., 0.])
        face[88:97, 75:84] = 72
        self.assertEqual(self.measure(self.points, face, metric=turns.corner_area)[1][1], 100.)
        self.assertAlmostEqual(self.measure(self.points, face, metric=turns.corner_area)[1][0], out[0])

    def test_corner_area_skips_open_mouth_obstruction_and_missing_skin(self):
        with patch.object(turns.expression, "measure") as detect:
            self.assertIsNone(turns.corner_area(Mock(_registration=None), None, self.source, self.source))
            detect.assert_not_called()
        bad = self.points.copy()
        bad[14, 1] += 4
        self.assertIsNone(self.measure(bad, metric=turns.corner_area))
        # Keep the corners visible but move one skin strip outside the frame.
        self.matrix[0, 2] = 47
        values = np.asarray(self.measure(self.points, metric=turns.corner_area))
        self.assertTrue(np.isnan(values[:, 0]).all())
        self.assertTrue(np.isfinite(values[:, 1]).all())
        self.matrix[1, 2] = 87
        self.assertIsNone(self.measure(self.points, metric=turns.corner_area))

    def test_corner_area_cli_reports_units_missing_sides_and_true_adjacent_frames(self):
        def replay(*args, observe, **kwargs):
            for _ in range(3):
                observe(None, None)
            return ["new", "hold", "new", "new"], {}, [0, 0]

        args = [__file__, "--measure-corner-area", "--start", "30", "--count", "4"]
        values = [[[1, np.nan], [99, np.nan]], [[2, 3], [4, 5]], [[3, np.nan], [7, np.nan]]]
        with (patch.object(turns, "SwapEngine"), patch.object(turns, "verify", return_value=True),
              patch.object(turns, "_portrait"), patch.object(turns, "replay", side_effect=replay),
              patch.object(turns, "corner_area", side_effect=values + [None]*3),
              redirect_stdout(StringIO()) as stdout, redirect_stderr(StringIO())):
            with self.assertRaises(SystemExit):
                turns.main(args + ["--measure-corner-cores"])
            self.assertEqual(turns.main(args), 0)
            self.assertEqual(turns.main(args), 1)
        text = stdout.getvalue()
        self.assertIn("百分点", text)
        self.assertIn("画面左嘴角暗区占比中位数", text)
        self.assertIn("画面右嘴角可测 1/4", text)
        self.assertIn("画面左嘴角最大变化 2.00，第 32 → 33 帧", text)
        self.assertIn("画面右嘴角无连续可测帧", text)
        self.assertIn("画面左嘴角可测 0/4", text)
        self.assertNotIn("nan", text.lower())

    def test_signed_darkness_follows_the_output_grid_and_ignores_a_single_dot(self):
        face = np.roll(self.image(60, 90, 110), (-5, 2), axis=(0, 1))
        face[87, 54] = 0
        shifted = self.points + np.float32([2, -5])
        self.assertEqual(self.measure(shifted, face), [[10, -10], [30, -20]])
        self.assertEqual(self.measure(self.points, self.image(125, 125, 65)), [[10, -10], [0, 60]])

    def test_measures_the_outer_tip_of_the_lip_but_not_a_dark_cheek(self):
        face = self.image(90, 90, 90)
        face[90:95, 43:49] = 10
        face[91:94, 77:80] = 60
        self.assertEqual(self.measure(self.points, face), [[10, -10], [0, 30]])

    def test_rejects_side_view_obstruction_open_or_folded_mouth_and_bad_position(self):
        with patch.object(turns.expression, "measure") as measure:
            self.assertIsNone(turns.corner_cores(Mock(_registration=None), None, self.source, self.source))
            measure.assert_not_called()
        self.anchors[2, 0] += 8
        self.assertIsNone(self.measure(self.points))
        self.anchors[2, 0] -= 8
        for invalid in (None, self.points[:468], self.points + np.float32([0, 7])):
            self.assertIsNone(self.measure(invalid))
        for i, point in ((14, (64, 96)), (87, (60, 96)), (191, (42, 92)),
                         (13, (64, np.nan)), (17, (64, 91))):
            bad = self.points.copy()
            bad[i] = point
            self.assertIsNone(self.measure(bad))
        closed = self.points.copy()
        self.points[14, 1] += 3
        self.assertIsNone(self.measure(closed))

    def test_missing_pixels_do_not_count_as_zero(self):
        self.matrix[0, 2] = 52
        result = self.measure(self.points)
        self.assertTrue(np.isnan(np.asarray(result)[:, 0]).all())
        self.assertTrue(np.isfinite(np.asarray(result)[:, 1]).all())
        self.matrix[0, 2] = 64
        self.assertIsNone(self.measure(self.points))

    def test_report_does_not_bridge_holds_or_an_unmeasurable_corner(self):
        def replay(*args, observe, returns, exposure_seed, cast):
            for _ in range(4):
                observe(None, None)
            return ["new", "hold", "cover", "new", "new", "new"], {}, [0, 0]

        readings = [[[2, 1], [42, 60]], [[2, 1], [4, 7]],
                    [[2, np.nan], [0, np.nan]], [[2, 1], [1, 30]]]
        with (patch.object(turns, "SwapEngine"), patch.object(turns, "verify", return_value=True),
              patch.object(turns, "_portrait"), patch.object(turns, "replay", side_effect=replay),
              patch.object(turns, "corner_cores", side_effect=readings),
              redirect_stdout(StringIO()) as stdout):
            self.assertEqual(turns.main([__file__, "--measure-corner-cores", "--start", "60", "--count", "6"]), 0)
        report = stdout.getvalue()
        self.assertIn("画面左嘴角核心可测 4/6", report)
        self.assertIn("画面右嘴角核心可测 3/6", report)
        self.assertIn("相邻 2 对画面左嘴角核心最大变化 4.00，第 63 → 64 帧", report)
        self.assertIn("画面右嘴角核心无连续可测帧", report)
        self.assertNotIn("nan", report.lower())

    def test_cli_requires_mesh_and_rejects_another_metric(self):
        args = [__file__, "--measure-corner-cores"]
        with (patch.object(turns, "verify", return_value=True), patch.object(turns, "SwapEngine") as engine,
              redirect_stderr(StringIO()) as stderr):
            with self.assertRaises(SystemExit):
                turns.main(args + ["--measure-corners"])
            engine.assert_not_called()
            engine.return_value._mesh = None
            with self.assertRaises(SystemExit):
                turns.main(args)
        self.assertIn("未加载表情检测模型", stderr.getvalue())

    def test_cli_no_valid_corner_is_not_a_zero_score(self):
        def replay(*args, observe, returns, exposure_seed, cast):
            observe(None, None)
            return ["new", "hold"], {}, [0, 0]

        with (patch.object(turns, "SwapEngine"), patch.object(turns, "verify", return_value=True),
              patch.object(turns, "_portrait"), patch.object(turns, "replay", side_effect=replay),
              patch.object(turns, "corner_cores", return_value=None),
              redirect_stdout(StringIO()) as stdout):
            self.assertEqual(turns.main([__file__, "--measure-corner-cores", "--count", "2"]), 1)
        self.assertIn("画面左嘴角核心可测 0/2", stdout.getvalue())
        self.assertNotIn("暗度中位数", stdout.getvalue())


class ChinTests(TestCase):
    def test_separates_shadow_from_bright_halo_and_ignores_a_dot(self):
        for width, level, expected in [(1, 0, (0, 0)), (11, 95, (15, 0)), (11, 131, (0, 21))]:
            patch = np.full((26, 33, 3), 110, np.uint8)
            patch[12:14, 5:5+width] = level
            self.assertEqual(turns._chin_edges(patch), expected)

    def test_uses_the_input_mesh_only_and_skips_out_of_frame_samples(self):
        image = np.full((128, 128, 3), 128, np.uint8)
        output = image.copy()
        output[100, 55:73] = 78
        points = np.zeros((478, 2), dtype=np.float32)
        points[17] = (64, 98)
        anchors = np.float32([[47, 52], [79, 52], [70, 69], [50, 93], [76, 93]])
        aligned = (anchors, image, np.eye(2, 3, dtype=np.float32))
        with (patch.object(turns, "_alignment", return_value=aligned),
              patch.object(turns.expression, "measure", return_value=points) as measure):
            self.assertEqual(turns.chin_edges(None, None, image, output), [(0, 0), (50, 0)])
            measure.assert_called_once_with(None, image)
            points[17] = (2, 99)
            self.assertIsNone(turns.chin_edges(None, None, image, output))

    def test_holds_and_lost_mesh_break_continuity(self):
        def replay(*args, observe, returns, exposure_seed, cast):
            for _ in range(5):
                observe("input", "output")
            return ["new", "hold", "new", "new", "new", "new"], {}, [0, 0]

        readings = [[(5, 4), (22, 9)], [(5, 4), (2, 3)], None, [(6, 2), (21, 9)], [(7, 4), (19, 10)]]
        with (patch.object(turns, "SwapEngine"), patch.object(turns, "verify", return_value=True),
              patch.object(turns, "_portrait"), patch.object(turns, "replay", side_effect=replay),
              patch.object(turns, "chin_edges", side_effect=readings),
              redirect_stdout(StringIO()) as stdout):
            args = [__file__, "--measure-chin", "--start", "73", "--count", "6"]
            self.assertEqual(turns.main(args), 0)
            report = stdout.getvalue()
            self.assertIn("可测唇下区域 4/6", report)
            self.assertIn("相邻 1 对暗带最大变化 3.00", report)
            self.assertIn("相邻 1 对亮边最大变化 1.00", report)
            self.assertIn("第 77 → 78 帧", report)


class ProfileColourTests(TestCase):
    def test_signed_colour_difference_uses_matching_mirrored_regions(self):
        image = np.full((128, 128, 3), 120, np.uint8)
        image[68:73, 74:81, 2] -= 10
        out = image.copy()
        out[68:73, 74:81, 2] += 22
        out[:, :, 1] += 14  # Uniform tint cancels in the regional contrast.
        transform = np.eye(2, 3, dtype=np.float32)
        for side in (0, 1):
            engine = Mock()
            engine._live_alignment.return_value = _profile(side), None, transform
            step = 1 - 2 * side
            pair = turns.profile_colour(engine, image[:, ::step], out[:, ::step])
            self.assertEqual(pair, (-10., 12.))

    def test_skips_obstruction_frontal_and_truncated_samples(self):
        image = np.full((128, 128, 3), 120, np.uint8)
        engine = Mock()
        engine._registration = None
        self.assertIsNone(turns.profile_colour(engine, image, image))
        engine._live_alignment.assert_not_called()
        engine._registration = object()
        for x in (62, 124):
            points = _profile()
            points[2, 0] = x
            engine._live_alignment.return_value = points, None, np.eye(2, 3, dtype=np.float32)
            self.assertIsNone(turns.profile_colour(engine, image[:, :114], image[:, :114]))

    def test_colour_cli_uses_new_frames_and_adjacent_pairs_only(self):
        def replay(*args, observe, returns, exposure_seed, cast):
            for _ in range(3):
                observe("input", "output")
            return ["new", "hold", "new", "new"], {}, [0, 0]

        with (patch.object(turns, "SwapEngine"), patch.object(turns, "verify", return_value=True),
              patch.object(turns, "_portrait"), patch.object(turns, "replay", side_effect=replay),
              patch.object(turns, "profile_colour", side_effect=[(1, 24), (1, 8), (3, 9)]),
              redirect_stdout(StringIO()) as stdout):
            args = [__file__, "--measure-profile-colour", "--start", "73", "--count", "4"]
            self.assertEqual(turns.main(args), 0)
            report = stdout.getvalue()
            self.assertIn("可测鼻尖 3/4", report)
            self.assertIn("相邻 1 对红绿通道差的平均变化 1.00", report)
            self.assertIn("第 75 → 76 帧", report)


class NoseWingTests(TestCase):
    def test_fixed_regions_mirror_and_subtract_original_colour_and_global_tint(self):
        before = np.full((128, 128, 3), 120, np.uint8)
        # Nose at (82, 72). Existing red wing and a cooler cheek.
        before[72:77, 66:72, 2] += 11
        before[67:77, 57:64, 1] += 5
        after = before.copy()
        after[:, :, 1] += 18
        after[72:77, 66:72, 2] += 13
        after[67:77, 57:64, 1] -= 4
        after[72:77, 64:66, 2] += 84  # The gap belongs to neither sample.
        after[72:77, 66:72, 0] += 65  # Blue does not enter R-G.
        for i, step in enumerate((1, -1)):
            points = _profile(i)
            points[0, 0] += 1
            engine = Mock()
            raw, rendered = before[:, ::step], after[:, ::step]
            engine._live_alignment.return_value = points, raw, np.eye(2, 3)
            side, errors = turns.cheeks(engine, raw, rendered, nose_wing=True)
            engine._live_alignment.assert_called_once_with(raw)
            self.assertEqual(side, step)
            np.testing.assert_array_equal(errors, [9.])
            engine._live_alignment.return_value = points, rendered, np.eye(2, 3)
            _, reverse = turns.cheeks(engine, rendered, raw, nose_wing=True)
            np.testing.assert_array_equal(reverse, [-9.])

    def test_strict_profile_limits_and_padding(self):
        image = np.zeros((128, 128, 3), np.uint8)
        engine = Mock(_registration=None)
        self.assertIsNone(turns.cheeks(engine, image, image, nose_wing=True))
        engine._live_alignment.assert_not_called()
        engine._registration = object()
        for span, shift, valid in ((22.9, 9.1, True), (22, -9.1, True), (23, 10, False),
                                   (0, 10, False), (22, 9, False), (22, -9, False), (22, np.nan, False)):
            points = _profile()
            points[:3, 0] = 64 - span / 2, 64 + span / 2, 64 + shift
            engine._live_alignment.return_value = points, image, np.eye(2, 3)
            self.assertEqual(turns.cheeks(engine, image, image, nose_wing=True) is not None, valid)
        points = _profile()
        points[0, 0] += 1
        # Sample starts at x=-1 in the input, even when aligned entirely within the crop.
        for offset in (0, 58):
            matrix = np.eye(2, 3)
            matrix[0, 2] = offset
            engine._live_alignment.return_value = points - [58, 0], image, matrix
            self.assertIsNone(turns.cheeks(engine, image, image, nose_wing=True))

    def test_cli_reports_only_same_side_adjacent_frames_without_mesh(self):
        def replay(*args, observe, **kwargs):
            for _ in range(6):
                observe("input", "output")
            return ["new", "hold", "new", "new", "new", "new", "new"], {}, [0, 0]

        args = [__file__, "--measure-nose-wing", "--start", "30", "--count", "7"]
        values = [(1, [9]), (1, [-5]), (-1, [10]), None, (-1, [4]), (-1, [-3])]
        with (patch.object(turns, "SwapEngine", return_value=Mock(_mesh=None)),
              patch.object(turns, "verify", return_value=True), patch.object(turns, "_portrait"),
              patch.object(turns, "replay", side_effect=replay),
              patch.object(turns, "cheeks", side_effect=values) as sample,
              redirect_stdout(StringIO()) as stdout, redirect_stderr(StringIO())):
            with self.assertRaises(SystemExit):
                turns.main(args + ["--measure-cheeks"])
            self.assertEqual(turns.main(args), 0)
            self.assertTrue(sample.call_args.kwargs["nose_wing"])
        report = stdout.getvalue()
        self.assertIn("侧脸鼻翼可测 5/7", report)
        self.assertIn("鼻翼偏红平均偏差 3.00，平均绝对误差 6.20，最大偏差 10.00，原片第 33 帧", report)
        self.assertIn("鼻翼偏红同侧相邻 1 对，平均跳变 7.00，P95 7.00", report)
        self.assertIn("原片第 35 → 36 帧", report)
        with redirect_stdout(StringIO()) as stdout:
            self.assertEqual(turns._report_cheeks(["new"], [None], 0, nose_wing=True), 1)
        self.assertIn("没有可测的侧脸鼻翼", stdout.getvalue())


class CheekTests(TestCase):
    def test_band_centres_use_sloped_baseline_and_signed_colour(self):
        y, x = np.mgrid[6:54, 4:18]
        grid = np.stack((x, y), axis=-1).astype(np.float32)
        image = np.empty((64, 24, 3), np.uint8)
        t = np.arange(64)[:, None]
        image[:, :, 0], image[:, :, 1], image[:, :, 2] = 80 + t, 100 + t, 90 + 2 * t
        np.testing.assert_allclose(turns._cheek_bands(image, grid), 0., atol=.001)
        image[22:29] -= 20
        image[28:36, :, 2] -= 4
        image[28:36, :, 1] += 2
        # Row 28 belongs to both bands.
        np.testing.assert_allclose(turns._cheek_bands(image, grid), [6, 4, 20 + .022 / 7], atol=.001)

    def test_mirror_uses_the_same_input_alignment_and_subtracts_existing_shadow(self):
        before = np.full((128, 128, 3), 160, np.uint8)
        before[72:80, 28:51] -= 15
        after = before.copy()
        after[72:80, 28:51] -= 12
        after[79:86, 28:51, 1] += 10
        for i in (0, 1):
            engine = Mock()
            step = 1 - 2 * i
            raw = before[:, ::step]
            engine._live_alignment.return_value = _profile(i), raw, np.eye(2, 3)
            side, errors = turns.cheeks(engine, raw, after[:, ::step])
            self.assertEqual(side, step)
            engine._live_alignment.assert_called_once_with(raw)
            self.assertTrue(np.all(errors > 5))
            if i == 0:
                baseline = errors
            else:
                np.testing.assert_allclose(errors, baseline, atol=.001)
            _, zero = turns.cheeks(engine, raw, raw)
            np.testing.assert_array_equal(zero, np.zeros(3))

    def test_eligibility_handles_limits_obstruction_and_clipped_cheek(self):
        image = np.zeros((128, 128, 3), np.uint8)
        engine = Mock(_registration=None)
        self.assertIsNone(turns.cheeks(engine, image, image))
        engine._live_alignment.assert_not_called()
        engine._registration = object()
        for span, shift, eligible in ((29, 8, True), (29, -8, True), (30, 9, False),
                                      (0, 10, False), (20, 7.9, False), (20, np.nan, False)):
            points = _profile()
            points[:3, 0] = 64 - span / 2, 64 + span / 2, 64 + shift
            engine._live_alignment.return_value = points, image, np.eye(2, 3)
            self.assertEqual(turns.cheeks(engine, image, image) is not None, eligible)
        # The grid is inside the aligned crop but crosses the original image boundary.
        matrix = np.eye(2, 3)
        matrix[0, 2] = 40
        engine._live_alignment.return_value = _profile() - [40, 0], image, matrix
        self.assertIsNone(turns.cheeks(engine, image, image))
        points = _profile() - [40, 0]
        engine._live_alignment.return_value = points, image, np.eye(2, 3)
        self.assertIsNone(turns.cheeks(engine, image, image))

    def test_cli_keeps_absolute_frames_and_never_joins_sides_or_gaps(self):
        def replay(*args, observe, **kwargs):
            for _ in range(6):
                observe("input", "output")
            return ["new", "hold", "new", "new", "new", "new", "new"], {}, [0, 0]

        values = [(1, [80, 0, 0]), (1, [0, 0, 0]), (-1, [50, 0, 0]), None,
                  (-1, [2, 1, -2]), (-1, [0, -2, 2])]
        args = [__file__, "--measure-cheeks", "--start", "30", "--count", "7"]
        with (patch.object(turns, "SwapEngine", return_value=Mock(_mesh=None)),
              patch.object(turns, "verify", return_value=True), patch.object(turns, "_portrait"),
              patch.object(turns, "replay", side_effect=replay), patch.object(turns, "cheeks", side_effect=values),
              redirect_stdout(StringIO()) as stdout, redirect_stderr(StringIO())):
            with self.assertRaises(SystemExit):
                turns.main(args + ["--measure-profile-colour"])
            self.assertEqual(turns.main(args), 0)
        report = stdout.getvalue()
        self.assertIn("侧脸面颊可测 5/7", report)
        self.assertIn("缺红同侧相邻 1 对，平均跳变 2.00", report)
        self.assertIn("偏绿同侧相邻 1 对，平均跳变 3.00", report)
        self.assertIn("暗带同侧相邻 1 对，平均跳变 4.00", report)
        self.assertIn("原片第 35 → 36 帧", report)

    def test_missing_measurements_and_isolated_valid_frame_are_not_zero_jitter(self):
        with redirect_stdout(StringIO()) as stdout:
            self.assertEqual(turns._report_cheeks(["new"], [(1, [0, np.nan, 0])], 0), 1)
            self.assertEqual(turns._report_cheeks(["new"], [(-1, [0, 0, 0])], 0), 0)
        report = stdout.getvalue()
        self.assertIn("没有可测的侧脸面颊", report)
        self.assertIn("没有同侧连续可测帧", report)
        self.assertNotIn("平均跳变", report)
        with self.assertRaises(ValueError):
            turns._report_cheeks(["new"], [], 0)


class ProfileEyeTests(TestCase):
    def test_both_directions_use_same_visible_eye_on_original_and_composite(self):
        original = np.full((128, 128, 3), 45, np.uint8)
        output = np.full_like(original, 185)
        for index in (0, 1):
            with self.subTest(index=index):
                engine = Mock()
                engine._live_alignment.return_value = _profile(index), original, np.eye(2, 3)
                mesh = Mock()
                mesh.run.side_effect = [_mesh_output(index, 0.25), _mesh_output(index, 0.08)]
                values = turns.profile_eye(engine, mesh, original, output)
                np.testing.assert_allclose(values, [0.25, 0.08], atol=1e-6)
                engine._live_alignment.assert_called_once_with(original)
                samples = [call.args[1]["input_12"][0, 128, 128, 0] for call in mesh.run.call_args_list]
                np.testing.assert_allclose(samples, np.array([45, 185]) / 255)

    def test_ineligible_profiles_and_unknown_measurements_are_distinct(self):
        engine, mesh = Mock(), Mock()
        frame = np.zeros((128, 128, 3), np.uint8)
        for left, right, nose in ((46, 81, 73), (50, 73, 69), (51, 59, 82), (40, 78, 82)):
            points = _profile()
            points[:3, 0] = left, right, nose
            engine._live_alignment.return_value = points, frame, np.eye(2, 3)
            self.assertIsNone(turns.profile_eye(engine, mesh, frame, frame))
        engine._live_alignment.return_value = _profile(), frame, np.eye(2, 3)
        engine._registration = None
        self.assertIsNone(turns.profile_eye(engine, mesh, frame, frame))
        mesh.run.assert_not_called()
        engine._registration = object()
        mesh.run.side_effect = [_mesh_output(0, 0.1), (None, np.array([0.0]))]
        live, output = turns.profile_eye(engine, mesh, frame, frame)
        self.assertAlmostEqual(live, 0.1, places=5)
        self.assertIsNone(output)

    def test_absolute_frame_numbers_thresholds_and_missing_data(self):
        states = ["hold", "new", "cover", "new", "confirm"] + ["new"] * 6
        rows = [None, (0.12, 0.12), (0.22, 0.12), (0.10, 0.15), (0.10, None),
                (0.21, 0.10), (None, 0.11), (0.25, 0.29)]
        self.assertEqual(turns.profile_eye_errors(states, rows, 1470), dict(
            paired=5, eligible=7, mae=0.06, closed=3, matched=[1473], missed=[1476],
            open_paired=2, false_closed=[1475], missing=[1477, 1479]))
        with self.assertRaises(ValueError):
            turns.profile_eye_errors(states, rows[1:], 1470)

    def test_cli_exclusive_modes(self):
        with redirect_stderr(StringIO()) as stderr, self.assertRaises(SystemExit):
            turns.main([__file__, "--measure-expression", "--measure-profile-eye"])
        self.assertIn("--measure-expression", stderr.getvalue())
        self.assertIn("--measure-profile-eye", stderr.getvalue())

    def test_nonfinite_data_cannot_make_a_measured_pair(self):
        stats = turns.profile_eye_errors(["new", "new"], [(np.nan, 0.1), (0.1, np.inf)], 3)
        self.assertEqual(stats["missing"], [3, 4])
        self.assertEqual(stats["paired"], 0)
        self.assertIsNone(stats["mae"])
        self.assertEqual(stats["closed"], 1)
        self.assertEqual(stats["matched"], [])

    def test_cli_without_expression_preserves_measurement_mesh_and_rejects_no_pairs(self):
        engine, mesh = Mock(), Mock()
        engine._mesh = mesh

        def replay(*args, observe, returns, exposure_seed, cast):
            self.assertFalse(returns)
            self.assertIsNone(engine._mesh)
            observe("original", "output")
            return ["hold", "new"], {}, [0, 0]

        with (patch.object(turns, "SwapEngine", return_value=engine),
              patch.object(turns, "verify", return_value=True), patch.object(turns, "_portrait"),
              patch.object(turns, "replay", side_effect=replay), patch.object(turns, "profile_eye") as observe):
            args = [__file__, "--measure-profile-eye", "--without-expression", "--start", "1475", "--count", "2"]
            observe.return_value = (0.24, 0.10)
            with redirect_stdout(StringIO()) as stdout:
                self.assertEqual(turns.main(args), 0)
            observe.assert_called_once_with(engine, mesh, "original", "output")
            self.assertIn("open eyes falsely closed 1 of 1 paired open eyes [1476]", stdout.getvalue())
            engine._mesh = mesh
            observe.return_value = (0.1, None)
            with redirect_stdout(StringIO()) as stdout:
                self.assertEqual(turns.main(args), 1)
            self.assertIn("mean absolute error None", stdout.getvalue())
            self.assertIn("closed eyes matched 0 of 1", stdout.getvalue())
            self.assertIn("unmeasurable profiles 1 [1476]", stdout.getvalue())
