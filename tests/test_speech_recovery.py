# SPDX-License-Identifier: AGPL-3.0-only
"""Synthetic camera and render buffers, with stubbed model inference."""
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import cv2
import numpy as np

from studio import expression as expr, swap
from tests.test_expression import ANCHORS, generated, mesh


def speaker(opening=3):
    points = mesh(mouth=opening)
    points[[61, 291], 0] = [51, 77]
    return points


class SpeechRecoveryTests(TestCase):
    def setUp(self):
        self.net = Mock()
        self.crop = generated(1, mouth=4)
        self.live = speaker()
        self.anchors = ANCHORS.copy()
        self.tone = (.30, .32)
        self.face = generated(1, mouth=0)
        self.face[92, 54:75] = (78, 83, 106)
        # A colour shift over the entire retry makes any leakage visible.
        self.candidate = cv2.add(generated(1, mouth=4), (17, 6, 3, 0))
        self.render = Mock(return_value=self.candidate)

    def recover(self, *estimates):
        with patch.object(expr, "measure", side_effect=estimates) as measure:
            result = expr.recover_speech(
                self.net, self.crop, self.face, self.live, self.anchors, self.tone, self.render)
        self.assertLessEqual(self.render.call_count, 1)
        self.assertLessEqual(measure.call_count, 2)
        return result

    def test_retry_is_local_and_does_not_write_into_inputs(self):
        arrays = (self.crop, self.face, self.live, self.anchors, self.candidate)
        saved = [array.copy() for array in arrays]
        out = self.recover(mesh(mouth=.1), mesh(mouth=2.5))
        self.render.assert_called_once()
        picture, = self.render.call_args.args
        self.assertEqual(picture.shape, (128, 128, 3))
        self.assertEqual(picture.dtype, np.uint8)
        self.assertFalse(np.array_equal(picture, self.crop))
        self.assertEqual(out.shape, self.face.shape)
        self.assertEqual(out.dtype, self.face.dtype)
        changed = np.any(out != self.face, axis=2)
        self.assertTrue(changed[89:96, 56:73].any())
        np.testing.assert_array_equal(out[92, 64], self.candidate[92, 64])
        changed[82:103, 42:87] = False
        self.assertFalse(changed.any())
        for array, before in zip(arrays, saved):
            np.testing.assert_array_equal(array, before)

    def test_camera_texture_only_conditions_the_new_prediction(self):
        def retry():
            self.render.reset_mock()
            result = self.recover(mesh(mouth=.1), mesh(mouth=2.5))
            self.render.assert_called_once()
            self.assertFalse(np.array_equal(result, self.face))
            return result

        first = retry()
        picture = self.render.call_args.args[0].copy()
        # Fix the landmark, tone and model responses while varying camera
        # texture. No part of this pattern may reach the synthetic mouth.
        self.crop[89:96:2, 54:75:2] = (172, 15, 22)
        second = retry()
        self.assertFalse(np.array_equal(picture, self.render.call_args.args[0]))
        np.testing.assert_array_equal(first, second)

    def test_dark_retry_restores_left_and_right_before_blending(self):
        self.crop[4, 8] = 241
        self.candidate[92, 58] = (12, 25, 41)
        for dim in (True, False):
            self.tone = (.24, .32) if dim else (.50, .54)
            result = self.recover(mesh(mouth=.1), mesh(mouth=2.5))
            sent, = self.render.call_args.args
            self.assertEqual(sent[4, 119 if dim else 8, 0], 241)
            np.testing.assert_array_equal(result[92, 69 if dim else 58], self.candidate[92, 58])
            self.render.reset_mock()

    def test_mirrored_camera_echo_does_not_reach_the_face(self):
        self.render.return_value = cv2.flip(self.crop, 1)
        self.assertIs(self.recover(mesh(mouth=.1)), self.face)
        self.render.assert_called_once()

    def test_highlight_filter_preserves_dark_tissue_and_broad_detail(self):
        for scale in (1, 4):
            base = np.full((128, 128, 3), 110, np.uint8)
            base[88:96, 52:77] = 47
            base[89:94, 57] = 118
            base[90:94, 61:70] = 130
            base[74:82, 55] = 184
            original = cv2.resize(base, (128*scale, 128*scale), interpolation=cv2.INTER_NEAREST)
            picture = original.copy()
            expr.soften_speech_glints(picture, self.live, (.53, .51))
            np.testing.assert_array_equal(picture, original)
            expr.soften_speech_glints(picture, self.live, self.tone)
            self.assertLess(picture[92*scale, 57*scale, 0], 110)
            self.assertGreater(picture[92*scale, 57*scale, 0], 47)
            picture[:, 57*scale:58*scale] = original[:, 57*scale:58*scale]
            np.testing.assert_array_equal(picture, original)

    def test_closed_lips_profile_and_weak_landmarks_do_not_retry(self):
        bad = speaker()
        bad[61] = bad[291]
        weak = speaker()
        weak[[33, 133], 0] = [42, 50]
        for live, shift in ((None, 0), (speaker(0), 0), (speaker(.1), 0),
                            (bad, 0), (weak, 0), (speaker(), -17), (speaker(), 17)):
            with self.subTest(shift=shift):
                self.live = live
                self.anchors = ANCHORS.copy()
                self.anchors[2, 0] += shift
                if shift:
                    live[1] = self.anchors[2]
                self.assertIs(self.recover(mesh(mouth=.1)), self.face)
                self.render.assert_not_called()

    def test_missing_or_already_open_first_measurement_does_not_retry(self):
        misplaced = mesh(mouth=.1)
        misplaced[[61, 291], 1] += 13
        for first in (None, misplaced, mesh(mouth=3.7)):
            self.assertIs(self.recover(first), self.face)
            self.render.assert_not_called()

    def test_bright_enamel_and_wide_smiles_do_not_trigger_recovery(self):
        for self.live, self.tone in ((speaker(), (.80, .76)), (mesh(mouth=3), (.30, .32))):
            self.assertIs(self.recover(mesh(mouth=.1)), self.face)
            self.render.assert_not_called()

    def test_unreliable_or_unimproved_second_mouth_keeps_original(self):
        misplaced = mesh(mouth=2.5)
        misplaced[[61, 291], 0] += 7
        for retry in (None, misplaced, mesh(mouth=0), mesh(mouth=.1), mesh(mouth=20)):
            self.render.reset_mock()
            out = self.recover(mesh(mouth=.1), retry)
            self.render.assert_called_once()
            self.assertIs(out, self.face)

    def test_consistent_growth_from_a_sealed_mouth_survives_small_measurement_changes(self):
        # At a mouth width of 32 px, both retries more than double the
        # aperture but only the second exceeds a fixed .008 gain.
        results = []
        for width in (.38, .44):
            self.render.reset_mock()
            out = self.recover(mesh(mouth=.16), mesh(mouth=width))
            self.render.assert_called_once()
            self.assertIsNot(out, self.face)
            results.append(out)
        np.testing.assert_array_equal(*results)

    def test_retry_rejects_noise_crossed_lips_and_single_point_growth(self):
        for openings in ((.02, .02, .02), (.2, .21, .2), (.17, 2., .17),
                         (.15, .45, .15), (.6, -.4, .6)):
            with self.subTest(openings=openings):
                trial = mesh(mouth=.16)
                trial[expr._BOTTOM[2], 1] = trial[expr._TOP[2], 1] + openings
                self.render.reset_mock()
                result = self.recover(mesh(mouth=.16), trial)
                self.assertIs(result, self.face)

    def test_multiplying_a_near_zero_seam_does_not_recover_speech(self):
        self.assertIs(self.recover(mesh(mouth=.01), mesh(mouth=.2)), self.face)

    def test_absolute_support_is_continuous_at_the_old_gain_threshold(self):
        initial = np.full(3, .017, dtype=np.float32)
        weights = [expr._opening_support(initial, initial + gain)
                   for gain in (.0079, .0081, .009, .010, .011, .013)]
        self.assertEqual(weights[0], 0.)
        self.assertLess(weights[1], .01)
        self.assertEqual(weights[-1], 1.)
        self.assertTrue(all(a < b for a, b in zip(weights, weights[1:])))

    def test_support_ramps_up_for_consistent_small_gains(self):
        initial = np.full(3, .006, dtype=np.float32)
        weights = [expr._opening_support(initial, initial * factor)
                   for factor in (1.4, 1.6, 1.75, 1.9, 2.1)]
        self.assertEqual(weights[0], 0.)
        self.assertEqual(weights[-1], 1.)
        self.assertTrue(all(a < b for a, b in zip(weights, weights[1:])))


class SpeechPipelineTests(TestCase):
    def setUp(self):
        self.crop = generated(1, mouth=4)
        self.first = cv2.dnn.blobFromImage(generated(1, mouth=0), 1 / 255, swapRB=True)
        engine = self.engine = swap.SwapEngine.__new__(swap.SwapEngine)
        engine._image = SimpleNamespace(name="image", type="tensor(float)")
        engine._identity = SimpleNamespace(name="person", type="tensor(float)")
        engine._latent = np.eye(1, 512, dtype=np.float32)
        engine._mesh = self.net = object()
        engine._swapper = Mock()
        engine._swapper.run.return_value = [self.first]
        engine._live_alignment = Mock(return_value=(ANCHORS.copy(), self.crop, np.eye(2, 3)))
        self.foreground = self.enterContext(patch.object(swap, "foreground", return_value=None))
        self.measure = self.enterContext(patch.object(
            expr, "measure", side_effect=lambda net, image: speaker() if image is self.crop else mesh(mouth=.1)))

    def test_retry_failure_or_echo_preserves_complete_first_render(self):
        e = self.engine
        with patch.object(expr, "recover_speech", side_effect=lambda net, crop, face, *args: face):
            expected = e.process(self.crop)
        self.assertIsNotNone(expected, e.status)
        e._swapper.run.assert_called_once()
        for cause in ("error", "echo", "nonfinite"):
            def run(_, inputs):
                if e._swapper.run.call_count == 1:
                    return [self.first]
                if cause == "error":
                    raise RuntimeError("retry unavailable")
                if cause == "echo":
                    return [inputs["image"]]
                return [np.full_like(self.first, np.nan)]

            e.reset_tracking()
            e._swapper.run.reset_mock()
            e._swapper.run.side_effect = run
            with self.subTest(cause=cause), self.assertLogs("studio.swap", level="WARNING"):
                result = e.process(self.crop)
                self.assertEqual(e._swapper.run.call_count, 2)
                first, second = [c.args[1] for c in e._swapper.run.call_args_list]
                self.assertIs(first["person"], second["person"])
                self.assertFalse(np.array_equal(first["image"], second["image"]))
                np.testing.assert_array_equal(result, expected)
                self.assertIs(e._mesh, self.net)
                self.assertIsNotNone(e._registration)

    def test_foreground_skips_speech_recovery_and_retains_the_obstruction(self):
        mask = np.zeros((128, 128), np.uint8)
        mask[88:97, 58:71] = 255
        colour = (210, 165, 30)
        self.foreground.return_value = mask, colour
        with patch.object(expr, "recover_speech") as recover:
            result = self.engine.process(self.crop)
        self.assertIsNotNone(result, self.engine.status)
        recover.assert_not_called()
        self.measure.assert_not_called()
        self.engine._swapper.run.assert_called_once()
        self.assertIsNone(self.engine._registration)
        np.testing.assert_array_equal(result[92, 64], colour)
