"""Exercise generated face motion using synthetic meshes, no camera or model."""

from unittest import TestCase

import cv2
import numpy as np

from studio import expression as ex
from tests.test_expression import ANCHORS, NEUTRAL, generated, mesh


def wide_mesh(gap=6., brow=17.):
    p = mesh(gap, gap, 0)
    p[[63, 105, 66, 296, 334, 293], 1] = 52 - brow
    p[[469, 471, 474, 476]] = [(42.5, 52), (49.5, 52), (78.5, 52), (85.5, 52)]
    return p


def smile_mesh(width=27, lift=0, gap=0):
    points = mesh(mouth=gap)
    points[[61, 291]] = [(64 - width * .5, 93 - lift), (64 + width * .5, 93 - lift)]
    return points


class DynamicExpressionTests(TestCase):
    @staticmethod
    def expand(live, target, anchors=ANCHORS):
        return ex._wide_eyes(live, target, ex._geometry(live, anchors)[0],
                             ex._geometry(target, anchors)[0], anchors)

    def test_brow_raise_requires_two_real_lid_deficits_and_reliable_irises(self):
        target = wide_mesh(4.6)
        active = self.expand(wide_mesh(), target)
        self.assertTrue(all(1.1 < factor <= 1.22 for factor in active))
        yaw = ANCHORS.copy()
        yaw[2, 0] += 6
        bad = wide_mesh()
        bad[471] = bad[469]
        wink = wide_mesh()
        wink[ex._BOTTOM[0]] = wink[ex._TOP[0]]
        one = wide_mesh(4.6)
        one[ex._BOTTOM[1], 1] += 1.45
        for live, output, anchors in (
            (wide_mesh(), wide_mesh(), ANCHORS), (wide_mesh(), target, yaw),
            (wide_mesh(brow=12), target, ANCHORS), (wide_mesh(), one, ANCHORS),
            (bad, target, ANCHORS), (wink, target, ANCHORS),
            (wide_mesh(), wide_mesh(0), ANCHORS),
        ):
            np.testing.assert_equal(self.expand(live, output, anchors), (1., 1.))

    def test_wide_eyes_use_float32_maps_at_both_resolutions_and_leave_lips_alone(self):
        for scale in (1, 4):
            face = generated(scale)
            before = face.copy()
            output, _ = ex.retarget(face, wide_mesh(), wide_mesh(4.6), ANCHORS, NEUTRAL)
            control, _ = ex.retarget(face, wide_mesh(brow=12), wide_mesh(4.6), ANCHORS, NEUTRAL)
            np.testing.assert_array_equal(face, before)
            np.testing.assert_array_equal(output[69*scale:], control[69*scale:])
            for i in (46, 82):
                crop = np.s_[46*scale:58*scale, (i-7)*scale:(i+7)*scale]
                self.assertGreater(cv2.norm(output[crop], control[crop], cv2.NORM_INF), 0)

    def test_subtle_smile_needs_a_resting_shape_and_two_types_of_motion(self):
        rest, grin = smile_mesh(), smile_mesh(32, 2)
        for scale in (1, 4):
            image = generated(scale, 0)
            image[91*scale:94*scale, 47*scale:82*scale] = 25
            base = ex.smile_corners(image.copy(), rest, rest, ANCHORS, None)
            self.assertEqual(len(base), 3)
            self.assertTrue(all(isinstance(x, float) for x in base))
            yaw = ANCHORS.copy()
            yaw[2, 0] += 7
            for live, anchor, history in (
                (grin, ANCHORS, None), (grin, yaw, base), (rest, ANCHORS, base),
                (smile_mesh(32, 0), ANCHORS, base), (smile_mesh(27, 2), ANCHORS, base),
            ):
                copy = image.copy()
                ex.smile_corners(copy, live, grin, anchor, history)
                np.testing.assert_array_equal(image, copy)
            out = image.copy()
            ex.smile_corners(out, grin, grin, ANCHORS, base)
            np.testing.assert_array_equal(image[:, 62*scale:66*scale], out[:, 62*scale:66*scale])
            np.testing.assert_array_equal(image[:74*scale], out[:74*scale])
            for x in (48, 80):
                self.assertLess(out[90*scale, x*scale, 0], image[90*scale, x*scale, 0])
            self.assertIsNone(ex.smile_corners(out, grin, grin, yaw, base))

    def test_grin_at_reentry_and_a_folded_or_asymmetric_mouth(self):
        p = smile_mesh(39, 4, 9)
        img = generated(4)
        out = img.copy()
        self.assertIsNone(ex.smile_corners(out, p, p, ANCHORS, None))
        self.assertGreater(cv2.norm(img, out, cv2.NORM_INF), 1)
        np.testing.assert_array_equal(out[:72*4], img[:72*4])
        np.testing.assert_array_equal(out[112*4:], img[112*4:])
        for x, y in ((43, 69), (108, 92)):
            other = p.copy()
            other[61] = x, y
            out = img.copy()
            ex.smile_corners(out, other, p, ANCHORS, None)
            np.testing.assert_array_equal(out, img)

    def test_soft_lip_gap_requires_vertical_separation_and_supported_light(self):
        img = generated(1, 4)
        live = smile_mesh(gap=4)
        before = img.copy()
        tone = (.69, .73)
        result = ex.speech_input(img, live, ANCHORS, tone)
        self.assertGreater(cv2.norm(img, result, cv2.NORM_INF), 1)
        np.testing.assert_array_equal(before, img)
        np.testing.assert_array_equal(result[:74], img[:74])
        for pts in (smile_mesh(), smile_mesh(40, 4, 4), smile_mesh(28, 0, 10)):
            self.assertIs(ex.speech_input(img, pts, ANCHORS, (.72, .74)), img)
        self.assertIs(ex.speech_input(img, live, ANCHORS, NEUTRAL), img)
