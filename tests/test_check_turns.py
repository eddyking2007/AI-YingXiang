"""Synthetic profile replay checks. No models, cameras or source clips required."""

from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from tools import check_turns as turns


class ReturnTests(TestCase):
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
        for flags in (["-1"], ["0", "--motion-cycle"], ["2", "--sweep-edges"]):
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
            engine.process.side_effect = lambda f: object() if (f == 52).any() else None
            states, clipped = turns.edge_path(engine, frames, points, direction)
            self.assertTrue(clipped)
            self.assertTrue(states.startswith("+++"))
            self.assertEqual(states[14:18], "----")
            self.assertTrue(states[18:].lstrip("-").startswith("?+"))
            self.assertEqual(len(states), 35)

    def test_sweep_requires_complete_reference_and_closes_video(self):
        camera = Mock()
        camera.read.return_value = False, None
        with patch.object(turns.cv2, "VideoCapture", return_value=camera):
            with self.assertRaisesRegex(ValueError, "35"):
                turns.sweep_edges(Mock(), "video", 0, False)
        camera.release.assert_called_once()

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
        def replay(*args, observe, returns, exposure_seed):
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
        def replay(*args, observe, returns, exposure_seed):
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
        def replay(*args, observe, returns, exposure_seed):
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
        def replay(*args, observe, returns, exposure_seed):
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

        def replay(*args, observe, returns, exposure_seed):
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
