# SPDX-License-Identifier: AGPL-3.0-only
"""Synthetic side views. Exercise recovery without a camera or inference session."""
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import cv2
import numpy as np

from studio import expression as expr, swap


def scene(index=0):
    anchors = np.float32([[57, 52], [71, 52], [48 if index else 80, 70], [55, 91], [73, 91]])
    x = int(anchors[index, 0])
    points = np.zeros((478, 2), np.float32)
    points[expr._ENDS[index]] = [(x - 7, 52), (x + 7, 52)]
    crop = np.full((128, 128, 3), 156, np.uint8)
    crop[52] = 88
    crop[53:57, x-1:x+2] = 42
    face = np.full_like(crop, (35, 105, 165))
    second = np.full_like(crop, 180)
    second[50:55, x-3:x+4] = (90, 65, 40)
    return anchors, points, crop, face, second


class RecoveryTests(TestCase):
    def test_equal_width_retry_needs_steep_pose_and_large_opening_deficit(self):
        anchors, points, crop, face, second = scene()
        points[468] = points[expr._ENDS[0]].mean(0)
        for span, opening, expanded in ((11, .32, True), (11, .23, False), (14, .32, False)):
            anchors[1, 0] = anchors[0, 0] + span
            render = Mock(return_value=second.copy())
            eye = (0, 1., .17, (opening, points))
            with patch.object(expr, "_profile_measure", side_effect=[(.02, points), (.31, points)]), \
                    patch.object(cv2, "remap", wraps=cv2.remap) as remap:
                expr.recover_profile_eye(None, crop, face, anchors, eye, render)
            render.assert_called_once()
            maps = [call.args[1] for call in remap.call_args_list if call.args[1].shape == (128, 128)]
            self.assertEqual(len(maps), 2 if expanded else 0)

    def test_narrow_retry_needs_new_pupil_contrast_and_matching_gaze(self):
        for index in (0, 1):
            anchors, points, crop, face, retry = scene(index)
            x = int(anchors[index, 0])
            iris = 468 + 5 * index
            points[iris] = [x, 52]
            points[expr._TOP[index]] = [(x-3, 51), (x, 51), (x+3, 51)]
            points[expr._BOTTOM[index]] = [(x-3, 53), (x, 53), (x+3, 53)]
            retry.fill(168)
            retry[50:55, x-1:x+2] = 57
            shifted = points.copy()
            shifted[iris, 0] += 2
            plain = np.full_like(face, 168)
            # A five-thousandth increase is below the usual geometric
            # threshold. Neither a flat white strip nor a displaced pupil
            # is evidence of a newly visible iris.
            for first, other, geometry, live, accepted in (
                (face, retry, points, .28, True),
                (retry, retry, points, .28, False),
                (face, plain, points, .28, False),
                (face, retry, shifted, .28, False),
                (face, retry, points, .18, False),
            ):
                render = Mock(return_value=other.copy())
                eye = (index, 1., .17, (live, points))
                with patch.object(expr, "_profile_measure", side_effect=[(.11, points), (.115, geometry)]), \
                        patch.object(expr, "_reshape") as reshape:
                    out = expr.recover_profile_eye(None, crop, first, anchors, eye, render)
                if accepted:
                    render.assert_called_once()
                    reshape.assert_called_once()
                    self.assertLessEqual(reshape.call_args.args[3], 1.60)
                    self.assertFalse(np.array_equal(out[52, x], first[52, x]))
                    np.testing.assert_array_equal(out[72:], first[72:])
                else:
                    reshape.assert_not_called()
                    self.assertIs(out, first)

    def test_long_closed_lash_expands_the_retry_only_and_rejects_a_drifting_iris(self):
        for index in (0, 1):
            anchors, points, crop, face, second = scene(index)
            ends = expr._ENDS[index]
            iris = 468 + 5 * index
            points[iris] = points[ends].mean(0)
            first = points.copy()
            first[ends, 0] += [-.75, .75]
            saved = crop.copy()
            eye = (index, 1, .17, (.31, points))
            for dx, dy, accept in ((0, 0, True), (2, 0, False), (0, 2, False)):
                other = points.copy()
                other[iris] += [dx, dy]
                render = Mock(return_value=second)
                with patch.object(expr, "_profile_measure", side_effect=[(.02, first), (.30, other)]), \
                        patch.object(cv2, "remap", wraps=cv2.remap) as remap:
                    out = expr.recover_profile_eye(None, crop, face, anchors, eye, render)
                render.assert_called_once()
                maps = [a.args[1] for a in remap.call_args_list if a.args[1].shape == (128, 128)]
                self.assertEqual(len(maps), 2)
                self.assertLess(maps[0][52, 60] - maps[0][52, 59], .8)
                self.assertGreater(maps[1][52, 60] - maps[1][52, 59], 1.2)
                if accept:
                    self.assertFalse(np.array_equal(out, face))
                    np.testing.assert_array_equal(out[:45], face[:45])
                    np.testing.assert_array_equal(out[60:], face[60:])
                else:
                    self.assertIs(out, face)
                np.testing.assert_array_equal(crop, saved)

    def test_existing_iris_and_less_oblique_pose_keep_normal_retry_grid(self):
        anchors, points, crop, face, second = scene()
        first = points.copy()
        first[expr._ENDS[0], 0] += [-1, 1]
        for span, iris in ((14, .35), (17, 0.)):
            anchors[1, 0] = anchors[0, 0] + span
            render = Mock(return_value=second)
            with patch.object(expr, "_profile_measure", side_effect=[(.02, first), (.31, points)]), \
                    patch.object(expr, "_profile_slit", side_effect=[.35, iris]), \
                    patch.object(cv2, "remap", wraps=cv2.remap) as remap:
                expr.recover_profile_eye(None, crop, face, anchors, (0, 1, .17, (.31, points)), render)
            render.assert_called_once()
            remap.assert_not_called()

    def test_only_generated_detail_near_the_visible_eye_changes_on_either_turn(self):
        for i in (0, 1):
            anchors, points, crop, face, second = scene(i)
            x = int(anchors[i, 0])
            saved = face.copy()
            # Make the second prediction differ everywhere, including the mouth.
            second[::2, :30] = 30
            second[90:93] = 5
            outputs = []
            for camera in (crop, crop + 25):
                before = camera.copy()
                render = Mock(return_value=second)
                with patch.object(expr, "_profile_measure", side_effect=[(.06, points), (.31, points)]):
                    out = expr.recover_profile_eye(
                        None, camera, face, anchors, (i, 1, .17, (.31, points)), render)
                render.assert_called_once()
                cue = render.call_args.args[0]
                self.assertEqual(cue.dtype, np.uint8)
                self.assertFalse(np.array_equal(cue[50:56, x-3:x+4], camera[50:56, x-3:x+4]))
                np.testing.assert_array_equal(cue[80:], camera[80:])
                np.testing.assert_array_equal(camera, before)
                np.testing.assert_array_equal(face, saved)
                self.assertFalse(np.array_equal(out[52, x], saved[52, x]))
                y, u = np.nonzero(np.any(out != saved, axis=2))
                self.assertLessEqual(abs(y - 52).max(), 15)
                self.assertLessEqual(abs(u - x).max(), 22)
                outputs.append(out)
            # With the same synthetic predictions, no camera texture should appear.
            np.testing.assert_array_equal(*outputs)

    def test_recovery_cannot_blur_or_overwrite_the_other_eye(self):
        for i in (0, 1):
            for span in (11, 14, 20):
                with self.subTest(visible=i, separation=span):
                    anchors, points, crop, face, second = scene(i)
                    x = int(anchors[i, 0])
                    far = x + (1 - 2 * i) * span
                    anchors[1 - i, 0] = far
                    other = np.s_[50:55, far-2:far+3]
                    face[52, far-2:far+3] = 10
                    second[other] = 5
                    saved = face.copy()
                    with patch.object(expr, "_profile_measure", side_effect=[(.06, points), (.31, points)]):
                        out = expr.recover_profile_eye(
                            None, crop, face, anchors, (i, 1, .17, (.31, points)), lambda _: second)
                    self.assertFalse(np.array_equal(out[52, x], saved[52, x]))
                    np.testing.assert_array_equal(out[other], saved[other])

    def test_no_second_prediction_for_blinks_missing_iris_or_unreliable_pose(self):
        for aperture, span, iris in ((.01, 14, True), (.17, 14, True), (.31, 14, False),
                                     (.31, 9, True), (.31, 23, True), (np.nan, 14, True)):
            anchors, points, crop, face, _ = scene()
            anchors[1, 0] = anchors[0, 0] + span
            if not iris:
                crop[53:] = 156
            render = Mock()
            with patch.object(expr, "_profile_measure") as measure:
                eye = (0, 1, .17, (aperture, points))
                out = expr.recover_profile_eye(None, crop, face, anchors, eye, render)
            self.assertIs(out, face)
            measure.assert_not_called()
            render.assert_not_called()

    def test_adequate_or_unmeasurable_first_eye_skips_retry(self):
        anchors, points, crop, face, _ = scene()
        for first in (None, (.29, points), (.21, points), (np.nan, points)):
            render = Mock()
            with patch.object(expr, "_profile_measure", return_value=first):
                out = expr.recover_profile_eye(
                    None, crop, face, anchors, (0, 1, .17, (.24, points)), render)
            self.assertIs(out, face)
            render.assert_not_called()

    def test_failed_measurement_worse_opening_or_one_displaced_corner_keeps_first(self):
        anchors, points, crop, face, second = scene()
        moved = points.copy()
        moved[expr._ENDS[0, 1], 1] += 5
        for other in (None, (.01, points), (.61, points), (.31, moved), (np.nan, points)):
            render = Mock(return_value=second)
            with patch.object(expr, "_profile_measure", side_effect=[(.06, points), other]):
                out = expr.recover_profile_eye(
                    None, crop, face, anchors, (0, 1, .17, (.31, points)), render)
            render.assert_called_once()
            self.assertIs(out, face)

    def test_only_a_shared_small_lateral_residual_can_rescue_a_rejected_eye(self):
        for i in (0, 1):
            anchors, points, crop, face, second = scene(i)
            direction = 1 - 2 * i
            for dx, dy, accepted in [((4.2, 2.0), 0, True), ((4.2, 0), 0, False),
                                     ((4.2, 4.2), 1.5, False), ((5, 5), 0, False)]:
                moved = points.copy()
                moved[expr._ENDS[i], 0] += direction * np.array(dx)
                moved[expr._ENDS[i], 1] += dy
                render = Mock(return_value=second)
                with patch.object(expr, "_profile_measure", side_effect=[(.09, points), (.29, moved)]), \
                        patch.object(cv2, "warpAffine", wraps=cv2.warpAffine) as warp:
                    out = expr.recover_profile_eye(
                        None, crop, face, anchors, (i, 1, .17, (.26, points)), render)
                render.assert_called_once()
                if accepted:
                    self.assertFalse(np.array_equal(out, face))
                    warp.assert_called_once()
                    np.testing.assert_allclose(warp.call_args.args[1][:, 2], [-.7 * direction, 0], atol=1e-5)
                    np.testing.assert_array_equal(out[75:], face[75:])
                else:
                    self.assertIs(out, face)
                    warp.assert_not_called()

    def test_partial_recovery_stretches_only_the_second_prediction_with_a_limit(self):
        anchors, points, crop, face, second = scene()
        saved = face.copy()
        with patch.object(expr, "_profile_measure", side_effect=[(.06, points), (.12, points)]), \
                patch.object(expr, "_reshape") as reshape:
            expr.recover_profile_eye(
                None, crop, face, anchors, (0, 1, .17, (.38, points)), lambda _: second)
        reshape.assert_called_once()
        target, _, index, factor = reshape.call_args.args[:4]
        self.assertIs(target, second)
        self.assertEqual(index, 0)
        self.assertGreater(factor, 1.)
        self.assertLessEqual(factor, 1.36)
        np.testing.assert_array_equal(face, saved)


def blob(image):
    return cv2.dnn.blobFromImage(image, 1 / 255, swapRB=True)


class PredictionTests(TestCase):
    def setUp(self):
        anchors, self.points, self.frame, self.first, self.second = scene()
        e = self.engine = swap.SwapEngine.__new__(swap.SwapEngine)
        e._image = SimpleNamespace(name="image", type="tensor(float)")
        e._identity = SimpleNamespace(name="person", type="tensor(float)")
        e._latent = np.eye(1, 512, dtype=np.float32)
        e._mesh = object()
        e._swapper = Mock()
        e._live_alignment = Mock(return_value=(anchors, self.frame, np.eye(2, 3)))
        self.enterContext(patch.object(swap, "foreground", return_value=None))
        self.eye = self.enterContext(patch.object(
            expr, "profile_eye", return_value=(0, 1, .17, (.31, self.points))))

    def test_prediction_keeps_channel_order_precision_and_rejects_near_echoes(self):
        e = self.engine
        cue = self.frame.copy()
        cue[52, 57] = (10, 50, 255)
        for dtype in (np.float16, np.float32):
            e._image.type = "tensor(float16)" if dtype is np.float16 else "tensor(float)"
            e._swapper.run.return_value = [blob(self.first).astype(dtype)]
            out = e._predict_face(cue, e._latent, self.frame)
            np.testing.assert_allclose(out, self.first, atol=1)
            inputs = e._swapper.run.call_args.args[1]
            self.assertEqual(inputs["image"].dtype, dtype)
            np.testing.assert_allclose(inputs["image"][0, :, 52, 57], np.array([255, 50, 10]) / 255,
                                       atol=.001)
            for source in (self.frame, cue):
                echo = source.copy()
                echo[0, 0] += 1
                e._swapper.run.return_value = [blob(echo).astype(dtype)]
                with self.assertRaisesRegex(ValueError, "未成功替换"):
                    e._predict_face(cue, e._latent, self.frame)

    def test_retry_uses_same_reference_and_single_live_measurement_with_or_without_workers(self):
        e = self.engine
        for workers in (None, self.enterContext(ThreadPoolExecutor(2))):
            e.reset_tracking()
            e._workers = workers
            e._swapper.run.reset_mock()
            self.eye.reset_mock()
            e._swapper.run.side_effect = [[blob(self.first)], [blob(self.second)]]
            with patch.object(expr, "_profile_measure", side_effect=[(.06, self.points), (.31, self.points)]), \
                    patch.object(swap, "_match_light", wraps=swap._match_light) as light:
                self.assertIsNotNone(e.process(self.frame), e.status)
            self.eye.assert_called_once()
            first, second = [c.args[1] for c in e._swapper.run.call_args_list]
            self.assertIs(first["person"], second["person"])
            zoom = swap._profile_zoom(e._live_alignment.return_value[0])
            expected = cv2.warpAffine(self.frame, zoom, (128, 128), flags=cv2.INTER_CUBIC,
                                      borderMode=cv2.BORDER_REFLECT101)
            np.testing.assert_allclose(first["image"], blob(expected))
            self.assertFalse(np.array_equal(first["image"], second["image"]))
            self.assertFalse(np.array_equal(light.call_args.args[0][52, 57], self.first[52, 57]))
            self.assertEqual(e._registration.lid_gaps, [.31])

    def test_auxiliary_failure_or_echo_preserves_the_complete_first_render(self):
        e = self.engine
        e._swapper.run.return_value = [blob(self.first)]
        with patch.object(expr, "_profile_measure", return_value=None):
            expected = e.process(self.frame)
        self.assertIsNotNone(expected, e.status)
        for failure in (RuntimeError("offline"), [blob(self.frame)], [np.full((1, 3, 128, 128), np.nan)],
                        [np.zeros((1, 3, 64, 64))], "echo"):
            e.reset_tracking()
            e._swapper.run.reset_mock()

            def predict(_, inputs):
                if e._swapper.run.call_count == 1:
                    return [blob(self.first)]
                if isinstance(failure, Exception):
                    raise failure
                return [inputs["image"]] if isinstance(failure, str) else failure

            e._swapper.run.side_effect = predict
            with patch.object(expr, "_profile_measure", return_value=(.06, self.points)), \
                    self.assertLogs(swap._LOG, "WARNING"):
                out = e.process(self.frame)
            self.assertEqual(e._swapper.run.call_count, 2)
            np.testing.assert_array_equal(out, expected)
            self.assertEqual(e._registration.lid_gaps, [.31])

    def test_measurement_error_does_not_disable_the_next_frames_eye_tracking(self):
        e = self.engine
        mesh = e._mesh
        e._swapper.run.return_value = [blob(self.first)]
        for workers in (None, self.enterContext(ThreadPoolExecutor(2))):
            e.reset_tracking()
            e._workers = workers
            self.eye.reset_mock()
            self.eye.side_effect = [RuntimeError("mesh error"), self.eye.return_value]
            with self.assertLogs(swap._LOG, "WARNING"):
                self.assertIsNotNone(e.process(self.frame), e.status)
            self.assertIs(e._mesh, mesh)
            self.assertEqual(e._registration.lid_gaps, [])
            with patch.object(expr, "_profile_measure", return_value=None):
                self.assertIsNotNone(e.process(self.frame), e.status)
            self.assertEqual(e._registration.lid_gaps, [.31])
            self.assertEqual(self.eye.call_count, 2)

    def test_occlusion_skips_the_eye_measurement_and_second_prediction(self):
        e = self.engine
        e._swapper.run.return_value = [blob(self.first)]
        with patch.object(swap, "foreground", return_value=object()), \
                patch.object(swap, "draw_foreground", side_effect=lambda face, _: face), \
                patch.object(expr, "recover_profile_eye") as recover:
            self.assertIsNotNone(e.process(self.frame), e.status)
        self.eye.assert_not_called()
        recover.assert_not_called()
        e._swapper.run.assert_called_once()
        self.assertIsNone(e._registration)

    def test_invalid_first_prediction_cannot_be_rescued_or_published(self):
        e = self.engine
        for failure in (RuntimeError("offline"), [blob(self.frame)], [np.full((1, 3, 128, 128), np.inf)],
                        [np.zeros((1, 3, 64, 64))]):
            e._swapper.run.reset_mock()
            e._swapper.run.side_effect = [failure, [blob(self.second)]]
            with patch.object(expr, "recover_profile_eye") as recover:
                self.assertIsNone(e.process(self.frame))
            recover.assert_not_called()
            e._swapper.run.assert_called_once()
            self.assertFalse(e.tracking_miss)
            self.assertIsNone(e._registration)
