# SPDX-License-Identifier: AGPL-3.0-only
"""Profile lip contact without a visible tooth band."""

from unittest import TestCase
from types import SimpleNamespace

import cv2
import numpy as np

from studio import expression as ex
from studio.motion import ProfileSeam
from tests.test_profile_close import mesh, predict
from tests.test_profile_contrast import closed


def sample():
    a, camera, _ = closed()
    face = np.full_like(camera, (108, 127, 154))
    face[90:96, 60:74] = (68, 75, 102)
    face[96:101, 60:74] = (84, 115, 151)
    return a, camera, face


class LipShadowTests(TestCase):
    def test_dark_opening_above_a_coloured_lower_lip_both_directions(self):
        for flip in (False, True):
            a, camera, face = sample()
            if flip:
                a = a[[1, 0, 2, 4, 3]]
                a[:, 0] = 127 - a[:, 0]
                face, camera = cv2.flip(face, 1), cv2.flip(camera, 1)
            for scale in (1, 4):
                large = face.repeat(scale, 0).repeat(scale, 1)
                before = large.copy()
                result = predict(camera, large, a, mesh(1.35), mesh(5.7))
                np.testing.assert_array_equal(before, large)
                np.testing.assert_array_equal(before[:75*scale], result[:75*scale])
                np.testing.assert_array_equal(before[:, :28*scale], result[:, :28*scale])
                avg = cv2.resize(result, (128, 128), interpolation=cv2.INTER_AREA)
                if flip:
                    avg = cv2.flip(avg, 1)
                self.assertGreater(avg[94:97, 66:70, 1].mean(), 100)

    def test_no_new_closure_without_current_camera_evidence(self):
        a, camera, face = sample()
        for gap in (3.5, 5., 8.):
            self.assertIs(predict(camera, face, a, mesh(gap), mesh(5.7)), face)
        for color in ((66, 68, 69), (41, 42, 78), (164, 180, 183)):
            cam = camera.copy()
            cam[90:94, 59:73] = color
            self.assertIs(predict(cam, face, a, mesh(1.5), mesh(5.7)), face)

    def test_a_shadow_alone_or_a_single_red_pixel_is_insufficient(self):
        a, camera, face = sample()
        for colour in ((70, 75, 112), (112, 115, 119)):
            flat = face.copy()
            flat[96:101, 60:74] = colour
            flat[96, 69] = (80, 128, 190)
            self.assertIs(predict(camera, flat, a, mesh(1.), mesh(5.7)), flat)

    def test_displaced_or_similar_mesh_and_broader_poses_keep_the_original(self):
        _, _, face = sample()
        live = (-8., 93., 93., 2.2)
        for centre, gap, span in ((98., 6., 12), (93., 2.3, 12), (93., 9.5, 12),
                                  (93., 5., 18)):
            gen = (-9., centre, centre, gap)
            self.assertFalse(ex._lower_lip_shadow(face, 70., 92., 1, gen, live, span))

    def test_exposure_steps_do_not_toggle_a_high_confidence_shadow(self):
        a, camera, face = sample()
        values = []
        for level in range(-13, 14):
            img = np.uint8(np.int16(face) + level)
            out = predict(camera, img, a, mesh(1.1), mesh(5.5))
            values.append(out[93:97, 65:71, 1].mean())
        self.assertLess(np.max(abs(np.diff(values))), 2.5)

    def test_a_faint_pale_row_does_not_disable_the_crease(self):
        a, camera, face = sample()
        for gap in (5.7, 7.1):
            frames = []
            for v in range(147, 164):
                face[91, 63:72] = (v - 10, v, v + 3)
                out = predict(camera, face, a, mesh(1.1), mesh(gap))
                frames.append(out[80:110, 50:86].astype(np.int16))
            steps = abs(np.diff(frames, axis=0))
            self.assertLessEqual(steps[3].max(), 9)  # 150 to 151
            self.assertLessEqual(steps.max(), 20)

    def test_low_light_recovery_is_gradual(self):
        a, camera, face = sample()
        frames = []
        for v in range(38, 68):
            face[:] = (30, v, 73)
            face[90:96, 60:74] = (14, 20, 54)
            face[96:101, 60:74] = (23, 47, 78)
            out = predict(camera, face, a, mesh(1.1), mesh(5.7))
            frames.append(out[80:110, 50:86].astype(np.int16))
        steps = abs(np.diff(frames, axis=0))
        self.assertLessEqual(steps[6].max(), 1)  # 44 to 45
        self.assertLessEqual(steps.max(), 11)

    def test_still_crease_survives_uncertainty_but_not_new_speech(self):
        a, camera, face = sample()
        previous = None
        frames = []
        for opened in (2.0, 2.57, 2.4, 2.7, 1.66):
            seam = ProfileSeam(previous)
            out = predict(camera, face, a, mesh(opened), mesh(4.), history=seam)
            self.assertIsNotNone(seam.sample)
            frames.append(out[87:101, 61:74].copy())
            previous = SimpleNamespace(rigid=1., seam=seam.sample)
        jump = np.abs(np.diff(np.asarray(frames, np.float32), axis=0)).mean((1, 2, 3))
        self.assertLess(jump.max(), 2.)
        seam = ProfileSeam(previous)
        self.assertIs(predict(camera, face, a, mesh(4.), mesh(6.), history=seam), face)
        self.assertIsNone(seam.sample)
