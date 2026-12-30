# SPDX-License-Identifier: AGPL-3.0-only
"""Synthetic cheeks with a lighting gradient and independent colour faults."""

from unittest import TestCase

import cv2
import numpy as np

from studio.profile_render import _profile_cheek


POSE = np.float32([[53, 50], [74, 50], [78, 70], [53, 92], [74, 92]])


def scene(shade=10, cast=8, value=130):
    y, x = np.indices((128, 128), dtype=np.float32)
    green = value + .25*(y-74) + .35*(x-45)
    skin = np.stack((green-13, green, green+32), axis=-1)
    # The defect is slightly diagonal, with the cast lower than the shadow.
    t = y - 50 + .25*(43-x)
    dark = np.clip(1 - ((t-25)/10)**2, 0, 1) * shade
    colour = np.clip(1 - ((t-30)/10)**2, 0, 1) * cast
    face = skin - dark[..., None] + colour[..., None] * (.30, .30, -.70)
    return tuple(np.clip(im, 0, 255).astype('uint8') for im in (skin, face))


class CheekTests(TestCase):
    def test_only_visible_cheek_changes_at_both_resolutions(self):
        for scale in (1, 4):
            raw, generated = scene()
            face = cv2.resize(generated, (128*scale,)*2)
            inputs = raw.copy(), face.copy()
            out = _profile_cheek(face, raw, POSE)
            delta = out.astype(np.int16) - face
            b, g, r = delta[77*scale, 43*scale]
            self.assertGreater(g, 0)
            self.assertGreater(r-g, 3)
            self.assertTrue(g < b < r)
            light = delta @ [.114, .587, .299]
            self.assertLessEqual(light.max(), 4.5)
            self.assertLessEqual(delta.max(), 9)
            self.assertFalse(delta[:, 53*scale:].any())  # nose, lips and far side
            self.assertFalse(delta[:56*scale].any())    # eye
            self.assertFalse(delta[:, :25*scale].any())  # hair
            self.assertFalse(delta[96*scale:].any())
            np.testing.assert_array_equal(raw, inputs[0])
            np.testing.assert_array_equal(face, inputs[1])
            mirrored = POSE[[1, 0, 2, 4, 3]].copy()
            mirrored[:, 0] = 127 - mirrored[:, 0]
            other = _profile_cheek(cv2.flip(face, 1), cv2.flip(raw, 1), mirrored)
            np.testing.assert_allclose(cv2.flip(other, 1), out, atol=1)

    def test_keep_lighting_cast_and_true_shadow(self):
        for shade, cast in ((0, 0), (15, 0), (0, 12)):
            raw, face = scene(shade, cast)
            self.assertIs(_profile_cheek(face, raw, POSE), face)
        raw, face = scene()
        self.assertIs(_profile_cheek(face, face.copy(), POSE), face)
        raw[77, 43] = 0
        face[77, 43] = 0
        out = _profile_cheek(face, raw, POSE)
        self.assertFalse(out[77, 43].any())
        self.assertFalse(np.array_equal(out[76, 43], face[76, 43]))
        for value in (21, 250):
            raw, face = scene(value=value)
            self.assertIs(_profile_cheek(face, raw, POSE), face)

    def test_skip_frontal_degenerate_and_off_screen(self):
        raw, face = scene()
        for index, point in [(2, [64, 72]), (3, [54, 58]), (0, [4, 50]),
                             (0, [77, 50]), (3, [55, 130])]:
            anchors = POSE.copy()
            anchors[index] = point
            self.assertIs(_profile_cheek(face, raw, anchors), face)

    def test_smooth_entry_and_immediate_exit_without_history(self):
        raw, face = scene()
        samples = []
        for shift in np.linspace(0, 10, 61):
            anchors = POSE.copy()
            anchors[2, 0] = 63.5 + shift
            corrected = _profile_cheek(face, raw, anchors)
            samples.append(int(corrected[77, 43, 2]) - int(face[77, 43, 2]))
        self.assertEqual(samples[0], 0)
        self.assertGreaterEqual(samples[-1], 5)
        self.assertLessEqual(np.abs(np.diff(samples)).max(), 1)
        self.assertIs(_profile_cheek(raw, raw, POSE), raw)
