# SPDX-License-Identifier: AGPL-3.0-only
"""Side-nose colour correction in the aligned crop, independent of the tip."""

from unittest import TestCase

import cv2
import numpy as np

from studio.profile_render import _profile_tone


class AlarColourTests(TestCase):
    def setUp(self):
        self.pose = np.float32([[54, 51], [66, 51], [77, 72], [56, 92], [64, 92]])
        self.live = np.full((128, 128, 3), (136, 148, 179), np.uint8)
        self.generated = self.live.copy()
        self.generated[70:78, 60:69, 2] += 20

    def test_red_wing_with_neutral_tip_and_mirrored_pose(self):
        other = self.pose[[1, 0, 2, 4, 3]].copy()
        other[:, 0] = 127 - other[:, 0]
        for scale in (1, 4):
            face = cv2.resize(self.generated, (128 * scale,) * 2, interpolation=cv2.INTER_NEAREST)
            original = face.copy()
            output = _profile_tone(face, self.live, self.pose, 0.)
            np.testing.assert_array_equal(face, original)
            y, x = 74 * scale, 64 * scale
            self.assertGreater(int(face[y, x, 2]) - int(output[y, x, 2]), 5)
            self.assertGreater(int(output[y, x, 2]) - int(output[y, x, 1]), 31)
            same = output == original
            self.assertTrue(same[:70*scale].all() and same[78*scale:].all())
            self.assertTrue(same[:, :60*scale].all() and same[:, 69*scale:].all())
            gray = lambda a: cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)
            self.assertLessEqual(cv2.norm(gray(face), gray(output), cv2.NORM_INF), 1)
            mirror = _profile_tone(face[:, ::-1], self.live[:, ::-1], other, 0.)
            self.assertLessEqual(cv2.norm(mirror[:, ::-1], output, cv2.NORM_INF), 1)

    def test_side_light_reference_and_live_redness_are_preserved(self):
        for photo in (None, 20.):
            self.assertIs(_profile_tone(self.generated, self.live, self.pose, photo), self.generated)
        for level in (19, 249):
            live = self.live.copy()
            live[69:79, 59:70] = level
            self.assertIs(_profile_tone(self.generated, live, self.pose, 0.), self.generated)
        tint = self.live.copy()
        tint[70:78, 60:69, 2] += 5
        self.assertIs(_profile_tone(tint, self.live, self.pose, 0.), tint)

    def test_lamp_colour_does_not_hide_redness_or_override_real_makeup(self):
        for gains in ((.85, 1.03, 1.18), (1.15, .97, .82)):
            balance = 1 / np.float32(gains)
            live = np.rint(self.live * gains).astype(np.uint8)
            face = np.rint(self.generated * gains).astype(np.uint8)
            result = _profile_tone(face, live, self.pose, 0., balance=balance)
            self.assertGreater(int(face[74, 64, 2]) - int(result[74, 64, 2]), 4)
            np.testing.assert_array_equal(result[:, :60], face[:, :60])
            self.assertIs(_profile_tone(face, face, self.pose, 0., balance=balance), face)
            for color in ((84, 48, 186), (80, 130, 255)):
                face[70:78, 60:69] = color
                protected = _profile_tone(face, live, self.pose, 0., balance=balance)
                np.testing.assert_array_equal(protected, face)

    def test_nostril_highlight_and_makeup_in_the_corrected_region(self):
        for colour in ((18, 33, 85), (217, 217, 217), (144, 189, 255), (20, 112, 213)):
            face = self.generated.copy()
            face[74, 64] = colour
            result = _profile_tone(face, self.live, self.pose, 0.)
            np.testing.assert_array_equal(result[74, 64], colour)
            self.assertLess(result[73, 64, 2], face[73, 64, 2])

    def test_fades_with_turn_angle_without_carrying_over_a_previous_face(self):
        values = []
        for span in np.arange(12, 25, .2):
            pose = self.pose.copy()
            pose[:2, 0] = 60 + span * np.float32([-.5, .5])
            output = _profile_tone(self.generated, self.live, pose, 0.)
            values.append(int(output[74, 64, 2]))
        self.assertGreater(values[-1] - values[0], 6)
        self.assertLessEqual(np.abs(np.diff(values)).max(), 1)
        self.assertIs(_profile_tone(self.live, self.live, self.pose, 0.), self.live)
