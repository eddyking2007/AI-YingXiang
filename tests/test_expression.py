"""Synthetic expression landmarks and generated pixels only. No models or camera."""

from concurrent.futures import ThreadPoolExecutor
from unittest import TestCase
from unittest.mock import Mock, patch

import cv2
import numpy as np

from studio import expression as expr


ANCHORS = np.array([[46, 52], [82, 52], [64, 72], [48, 92], [80, 92]], np.float32)
NEUTRAL = (1.0, 1.0)


def mesh(left=6, right=6, mouth=8):
    """Flat central apertures taper to zero at the corners in aligned 128-space."""
    points = np.zeros((478, 2), np.float32)
    points[[1, 61, 291]] = ANCHORS[2:]
    for (top, bottom), (x, y, width, gap) in zip(
        expr._CURVES, ((46, 52, 16, left), (82, 52, 16, right), (64, 92, 28, mouth))
    ):
        t = np.linspace(-1, 1, len(top), dtype=np.float32)
        dy = 0.5 * gap * np.minimum(1, 2 * (1 - abs(t)))
        points[top] = np.column_stack((x + width * 0.5 * t, y - dy))
        points[bottom] = np.column_stack((x + width * 0.5 * t, y + dy))
    return points


def generated(scale, mouth=8):
    image = np.full((128, 128, 3), (102, 125, 149), np.uint8)
    for x in (46, 82):
        image[49:55, x - 6:x + 7] = 221
        image[49:55, x - 2:x + 3] = 24
    image[92 - mouth // 2:92 + mouth // 2, 54:75] = (36, 27, 53)
    return cv2.resize(image, (128 * scale,) * 2, interpolation=cv2.INTER_NEAREST)


class MeasurementTests(TestCase):
    def test_measure_rgb_input_and_128_space_coordinates(self):
        points = mesh()
        output = np.zeros((478, 3), np.float32)
        output[:, :2] = points * 2 + 1
        output[:, 2] = -8
        net = Mock()
        net.run.return_value = (output.reshape(1, 1, 1, -1), np.float32(9))
        crop = np.full((128, 128, 3), (17, 51, 238), np.uint8)
        result = expr.measure(net, crop)
        names, data = net.run.call_args.args
        self.assertEqual(names, ["Identity", "Identity_1"])
        blob = data["input_12"]
        self.assertEqual(blob.shape, (1, 256, 256, 3))
        self.assertEqual(blob.dtype, np.float32)
        np.testing.assert_allclose(blob[0, 0, 0], np.array([238, 51, 17]) / 255, atol=1e-6)
        self.assertEqual(result.dtype, np.float32)
        np.testing.assert_allclose(result, points)

    def test_low_confidence_nonfinite_and_wrong_shape_are_discarded(self):
        net = Mock()
        crop = generated(1)
        points = np.zeros((1, 1, 1, 1434), np.float32)
        bad = points.copy()
        bad[..., 13 * 3] = np.nan
        for output, score in ((points, 5.9), (points, np.nan), (points, np.inf),
                              (bad, 12), (points.reshape(478, 3), 12), (points[..., :-1], 12)):
            net.run.return_value = (output, np.float32(score))
            self.assertIsNone(expr.measure(net, crop))

    def test_oral_profile_uses_two_relative_light_bands_only(self):
        crop = np.full((128, 128, 3), 128, np.uint8)
        crop[87:92, 55:74] = 192
        crop[92:96, 55:74] = 32
        live = mesh(mouth=12)
        self.assertEqual(expr.oral_profile(crop, None), NEUTRAL)
        tone = expr.oral_profile(crop, live)
        self.assertEqual(tone, (1.5, 0.25))
        self.assertTrue(all(isinstance(x, float) for x in tone))
        self.assertEqual(expr.oral_profile(crop // 2, live), tone)
        crop.fill(0)
        self.assertTrue(np.isfinite(expr.oral_profile(crop, live)).all())

    def test_geometry_uses_perpendicular_distances_and_rejects_bad_spans(self):
        points = mesh(left=0, right=4, mouth=8)
        rotate = np.array([[0.96, -0.28], [0.28, 0.96]], np.float32)
        for matrix in (np.eye(2, dtype=np.float32), rotate):
            anchors = ANCHORS @ matrix
            gaps, centers = expr._geometry(points @ matrix, anchors)
            np.testing.assert_allclose(gaps, [0, 4 / 16, 8 / 32], atol=1e-6)
            np.testing.assert_allclose(centers, anchors, atol=1e-5)
        for ids, xy in (([1], (64, 83)), ([33, 133], (46, 52)), ([61], (67, 92)),
                        ([33, 133], [[54, 52], [38, 52]]), ([33, 133], [[46, 44], [46, 60]])):
            invalid = points.copy()
            invalid[ids] = xy
            self.assertIsNone(expr._geometry(invalid, ANCHORS))

    def test_visibility_fades_symmetrically_before_profile(self):
        for sign in (-1, 1):
            levels = []
            for shift in (0, 11, 13, 15, 16):
                anchors = ANCHORS.copy()
                anchors[2, 0] += sign * shift
                levels.append(expr.visibility(anchors))
            self.assertEqual((levels[0], levels[-1]), (1, 0))
            self.assertTrue(np.all(np.diff(levels) < 0))
        narrow = ANCHORS.copy()
        narrow[:2, 0] = [52, 76]
        self.assertEqual(expr.visibility(narrow), 0)


class LipLightTests(TestCase):
    @staticmethod
    def lips(gap=6):
        points = mesh(mouth=gap)
        for ids, sign in zip(expr._OUTER_LIPS, [-1, 1]):
            t = np.linspace(-1, 1, len(ids))
            points[ids, 0] = 64 + 16 * t
            points[ids, 1] = 92 + sign * (gap / 2 + 5) * np.minimum(1, 2 * (1 - abs(t)))
        return points

    def beard_fixture(self, gap=0):
        points = self.lips(gap)
        points[2] = 64, 77
        image = np.full((128, 128, 3), (94, 122, 155), np.uint8)
        image[80:112, 38:90] = (16, 21, 34)
        image[92+gap//2:97+gap//2, 57:72] = (56, 52, 103)
        return image, points

    def test_reference_with_beard_or_unreliable_geometry_preserves_the_input(self):
        img, pts = self.beard_fixture()
        for landmarks in (pts, None, np.full_like(pts, np.nan)):
            limit, _ = expr.photo_beard_limits(img, landmarks, ANCHORS)
            self.assertEqual(limit, 0.)
            self.assertIs(expr.beard_input(img, pts, ANCHORS, limit)[0], img)
        clear = np.full_like(img, 130)
        limit, level = expr.photo_beard_limits(clear, pts, ANCHORS)
        self.assertEqual(limit, 1.)
        self.assertGreater(level, 0)
        clear[97:101, 57:72] = 62
        self.assertLess(expr.photo_beard_limits(clear, pts, ANCHORS)[1], level)

    def test_beard_relief_requires_both_sides_jaw_and_a_visible_lip(self):
        img, pts = self.beard_fixture()
        for region, value in ((np.s_[78:89, :60], 122), (np.s_[78:89, 68:], 122),
                              (np.s_[100:112], 122), (np.s_[90:98], 122), (np.s_[65:75], 15)):
            copy = img.copy()
            copy[region] = value
            self.assertIs(expr.beard_input(copy, pts, ANCHORS, 1.)[0], copy)
        folded = pts.copy()
        folded[40] = folded[61]
        for invalid in (None, folded, np.full_like(pts, np.nan)):
            self.assertIs(expr.beard_input(img, invalid, ANCHORS, 1.)[0], img)
        yaw = ANCHORS.copy()
        yaw[2, 0] += 12
        self.assertIs(expr.beard_input(img, pts, yaw, 1.)[0], img)

    def test_beard_conditioning_does_not_enter_the_cavity_or_modify_capture(self):
        for gap in (0, 4, 8):
            img, pts = self.beard_fixture(gap)
            img[92-gap//2:93+gap//2, 56:73] = 14
            backup = img.copy()
            out, weight = expr.beard_input(img, pts, ANCHORS, 1.)
            self.assertGreater(weight, .9)
            self.assertGreater(int(out[85, 45, 1]), 32)
            np.testing.assert_array_equal(img, backup)
            np.testing.assert_array_equal(img[:77], out[:77])
            np.testing.assert_array_equal(out[92-gap//2:93+gap//2, 56:73], 14)
            np.testing.assert_array_equal(out[:, :26], img[:, :26])
            # Same mesh and lighting about x=64, ignoring the extra edge.
            mirrored = np.roll(img[:, ::-1], 1, axis=1)
            other, _ = expr.beard_input(mirrored, pts, ANCHORS, 1.)
            self.assertLessEqual(cv2.norm(np.roll(out[:, ::-1], 1, axis=1), other, cv2.NORM_INF), 1)

    def test_chin_line_is_limited_by_the_reference_and_requires_closed_lips(self):
        for scale in (1, 4):
            img = np.full((128 * scale, 128 * scale, 3), 125, np.uint8)
            img[98*scale:100*scale, 58*scale:71*scale] = 39
            for gap, level in ((0, .25), (5, .65)):
                copy = img.copy()
                expr.relieve_chin_line(copy, self.lips(gap), level, 1.)
                np.testing.assert_array_equal(copy, img)
            result = img.copy()
            expr.relieve_chin_line(result, self.lips(0), .6, 1.)
            self.assertGreater(int(result[98*scale, 64*scale, 0]), 39)
            self.assertLessEqual(cv2.norm(img, result, cv2.NORM_INF), 16)
            np.testing.assert_array_equal(result[:97*scale], img[:97*scale])

    def test_closed_corner_relief_is_local_and_keeps_the_seam_and_hue(self):
        for scale in (1, 4):
            img = np.full((128 * scale, 128 * scale, 3), 132, np.uint8)
            img[91*scale:94*scale, 48*scale:81*scale] = (36, 39, 56)
            for x in (48, 80):
                img[91*scale:94*scale, (x-2)*scale:(x+3)*scale] = (10, 13, 30)
            out = img.copy()
            expr._closed_ends(out, self.lips(0), ANCHORS, (.8, .8), 1.)
            delta = np.int16(out) - img
            self.assertGreaterEqual(delta.min(), 0)
            self.assertLessEqual(delta.max(), 9)
            for x in (48, 80):
                self.assertGreater(delta[92*scale, x*scale, 0], 0)
            np.testing.assert_array_equal(delta[:, :, 0], delta[:, :, 1])
            np.testing.assert_array_equal(delta[:, :, 0], delta[:, :, 2])
            self.assertFalse(delta[:, 55*scale:73*scale].any())
            self.assertFalse(delta[:88*scale].any())
            self.assertFalse(delta[97*scale:].any())

    def test_no_bilateral_relief_for_shadow_on_one_side_or_uncertain_mouth(self):
        img = np.full((128, 128, 3), 140, np.uint8)
        img[91:94, 56:72] = 45
        img[91:94, 46:51] = 17
        unilateral = img.copy()
        img[91:94, 78:83] = 22
        yaw = ANCHORS.copy()
        yaw[2, 0] += 7
        points = self.lips(0)
        skewed = points.copy()
        skewed[61, 1] -= 7
        for raw, pts, pose, tone, weight in (
            (unilateral, points, ANCHORS, NEUTRAL, 1.),
            (img, points, ANCHORS, None, 1.),
            (img, points, ANCHORS, (.45, .6), 1.),
            (img, self.lips(6), ANCHORS, NEUTRAL, 0.),
            (img, points, yaw, NEUTRAL, 1.),
            (img, skewed, ANCHORS, NEUTRAL, 1.),
        ):
            actual = raw.copy()
            expr._closed_ends(actual, pts, pose, tone, weight)
            np.testing.assert_array_equal(actual, raw)

    def test_reference_measures_relative_shade_without_sampling_teeth(self):
        photo = np.full((128, 128, 3), 200, np.uint8)
        photo[84:89, 52:77] = 120
        photo[95:101, 52:77] = 160
        for value in (0, 255):
            photo[89:95, 52:77] = value
            before = photo.copy()
            for img in (photo, photo // 2):
                np.testing.assert_allclose(expr.photo_tone(img, self.lips(), ANCHORS), (.6, .8))
            np.testing.assert_array_equal(photo, before)
        for value in (18, 250):
            self.assertIsNone(expr.photo_tone(np.full_like(photo, value), self.lips(), ANCHORS))
        photo[:, :48] = 32
        self.assertIsNone(expr.photo_tone(photo, self.lips(), ANCHORS))
        self.assertIsNone(expr.photo_tone(photo, None, ANCHORS))

    def test_relieves_broad_shade_but_preserves_the_opening_and_true_dark_lip(self):
        for gap in (0, 6):
            for scale in (1, 4):
                pts = self.lips(gap)
                face = np.full((128, 128, 3), 150, np.uint8)
                face[84:101, 47:82] = 80
                face[92-gap//2:93+gap//2, 55:74] = 42
                if gap:
                    face[90:92, 59:68] = 218
                orig = cv2.resize(face, (128 * scale,) * 2, interpolation=cv2.INTER_NEAREST)
                for ref in (None, (.4, .42)):
                    actual = orig.copy()
                    expr._light_lips(actual, pts, ref, 1.)
                    np.testing.assert_array_equal(actual, orig)
                out = orig.copy()
                expr._light_lips(out, pts, (.76, .8), 1.)
                self.assertGreater(out[(89-gap//2)*scale, 64*scale, 1], 90)
                self.assertLessEqual(cv2.norm(out, orig, cv2.NORM_INF), 23)
                roi = np.s_[(92-gap//2)*scale+scale//2:(92+gap//2)*scale+scale//2+1, 59*scale:69*scale]
                np.testing.assert_array_equal(out[roi], orig[roi])
                np.testing.assert_array_equal(out[:80*scale], orig[:80*scale])
                np.testing.assert_array_equal(out[:, :40*scale], orig[:, :40*scale])

    def test_invalid_contour_and_profile_do_not_apply_light(self):
        orig = np.full((128, 128, 3), 150, np.uint8)
        orig[85:101, 47:82] = 77
        for i in range(3):
            pts = self.lips()
            if i == 0:
                pts[37, 0] = pts[39, 0] - .1
            if i == 1:
                pts[37, 1] = 25
            out = orig.copy()
            expr._light_lips(out, pts, (.8, .8), 0. if i == 2 else 1.)
            np.testing.assert_array_equal(out, orig)

    def test_severe_dark_wedges_require_two_closed_mouth_measurements(self):
        points = self.lips(0)
        face = np.full((128, 128, 3), 125, np.uint8)
        face[87:99, 48:81] = (66, 62, 99)
        for x in (50, 78):
            cv2.ellipse(face, (x, 92), (4, 2), 0, 0, 360, (20, 18, 32), -1)
        face[92, 54:75] = 25
        for scale in (1, 4):
            original = cv2.resize(face, (128 * scale,) * 2, interpolation=cv2.INTER_NEAREST)
            before = original.copy()
            out, _ = expr.retarget(original, points, points, ANCHORS, NEUTRAL, photo=(.76, .82))
            baseline, _ = expr.retarget(original, points, points, ANCHORS, NEUTRAL)
            y = 92 * scale + scale // 2
            for x in (50, 78):
                j = x * scale + scale // 2
                self.assertGreater(int(out[y, j, 1]), int(baseline[y, j, 1]) + 8)
            np.testing.assert_array_equal(out[y, 64*scale], baseline[y, 64*scale])
            np.testing.assert_array_equal(original, before)
            for live, generated in ((points, self.lips()), (self.lips(), points)):
                out, _ = expr.retarget(original, live, generated, ANCHORS, NEUTRAL, photo=(.76, .82))
                baseline, _ = expr.retarget(original, live, generated, ANCHORS, NEUTRAL)
                # The very darkest endpoints are left alone in a transition.
                np.testing.assert_array_equal(out[y, 48*scale], baseline[y, 48*scale])


class ExpressionTests(TestCase):
    def test_speech_conditioning_only_widens_the_small_dull_opening(self):
        crop = generated(1, mouth=4)
        backup = crop.copy()
        points = mesh(mouth=4)
        tone = expr.oral_profile(crop, points)
        result = expr.speech_input(crop, points, ANCHORS, tone)
        self.assertGreater(np.count_nonzero(result[:, 64, 1] < 90),
                           np.count_nonzero(crop[:, 64, 1] < 90))
        np.testing.assert_array_equal(crop, backup)
        self.assertFalse(np.shares_memory(crop, result))
        np.testing.assert_array_equal(result[:75], crop[:75])
        np.testing.assert_array_equal(result[110:], crop[110:])
        np.testing.assert_array_equal(result[:, :44], crop[:, :44])
        np.testing.assert_array_equal(result[:, 84:], crop[:, 84:])

    def test_no_speech_conditioning_on_closure_enamel_or_unreliable_mesh(self):
        crop = generated(1, mouth=4)
        low = (0.42, 0.35)
        shifted = ANCHORS.copy()
        shifted[2, 0] += 17
        for points, anchors, tone in (
            (None, ANCHORS, low), (mesh(mouth=0), ANCHORS, low),
            (mesh(mouth=14), ANCHORS, low), (mesh(mouth=4), ANCHORS, NEUTRAL),
            (mesh(mouth=4), shifted, low), (mesh(mouth=4) + 15, ANCHORS, low),
        ):
            self.assertIs(expr.speech_input(crop, points, anchors, tone), crop)

    def test_small_opening_fades_out_with_pose_and_does_not_stretch_a_smile(self):
        low = (0.42, 0.35)
        changes = [expr._ratio(.135, .072, True, w, low) for w in (0, .25, .5, .75, 1)]
        self.assertTrue(np.all(np.diff(changes) > 0))
        self.assertLessEqual(expr._ratio(.15, .01, True, 1, low), 4.9)
        self.assertEqual(expr._ratio(.41, .41, True, 1, low), 1)
        self.assertEqual(expr._ratio(.15, .15, True, 1, NEUTRAL), 1)

    def test_ratio_distinguishes_a_shadow_from_slightly_parted_lips(self):
        dark = (0.4, 0.3)
        bright_ratio = expr._ratio(4 / 32, 2 / 32, True, 1, NEUTRAL)
        dark_ratio = expr._ratio(4 / 32, 2 / 32, True, 1, dark)
        self.assertTrue(1 < bright_ratio < 1.5)
        self.assertGreater(dark_ratio, bright_ratio)
        self.assertEqual(expr._ratio(0.4, 0, True, 1, dark), 1)
        self.assertEqual(expr._ratio(0.1, 0.11, True, 1, dark), 1)
        self.assertEqual(expr._ratio(0.8, 0.35, False, 1, NEUTRAL), 1)
        self.assertEqual(expr._ratio(0.36, 0.2, False, 1, NEUTRAL), 1)
        self.assertLess(expr._ratio(0, 0.36, False, 1, NEUTRAL), 0.05)
        self.assertEqual(expr._ratio(0, 0.36, False, 0, NEUTRAL), 1)

    def test_rejected_landmarks_leave_generated_face_untouched_and_clear_history(self):
        face = generated(1)
        original = face.copy()
        points = mesh()
        offscreen = points.copy()
        offscreen[1] = (-80, -90)
        hidden = ANCHORS.copy()
        hidden[2, 0] += 17
        old = np.ones((5, 2), np.float32), 1
        for live, target, anchors in ((None, points, ANCHORS), (points, None, ANCHORS),
                                      (points, offscreen, ANCHORS), (offscreen, points, ANCHORS),
                                      (points, points, hidden)):
            result, history = expr.retarget(face, live, target, anchors, NEUTRAL, old)
            self.assertIsNone(history)
            np.testing.assert_array_equal(result, original)

    def test_wink_only_compresses_the_requested_eye_at_both_resolutions(self):
        for scale in (1, 4):
            face = generated(scale)
            backup = face.copy()
            for live, x in ((mesh(left=0), 46), (mesh(right=0), 82)):
                with self.subTest(scale=scale, eye=x):
                    result, state = expr.retarget(face, live, mesh(), ANCHORS, NEUTRAL)
                    self.assertEqual(result.shape, face.shape)
                    self.assertEqual(result.dtype, np.uint8)
                    self.assertIsNotNone(state)
                    eye = np.s_[48*scale:56*scale, (x-6)*scale:(x+7)*scale, 0]
                    bright = np.count_nonzero(result[eye] > 190)
                    self.assertLess(bright, np.count_nonzero(face[eye] > 190) / 3)
                    other = 128 - x
                    area = np.s_[32*scale:68*scale, (other-16)*scale:(other+16)*scale]
                    np.testing.assert_array_equal(result[area], face[area])
                    np.testing.assert_array_equal(face, backup)

    def test_small_mouth_opens_locally_without_extending_past_the_corners(self):
        for scale in (1, 4):
            face = generated(scale, mouth=2)
            result, _ = expr.retarget(face, mesh(mouth=4), mesh(mouth=2), ANCHORS, (0.3, 0.3))
            center = np.s_[86*scale:98*scale, 61*scale:67*scale, 1]
            self.assertGreater(np.count_nonzero(result[center] < 80), np.count_nonzero(face[center] < 80))
            np.testing.assert_array_equal(result[:68*scale], face[:68*scale])
            np.testing.assert_array_equal(result[:, :40*scale], face[:, :40*scale])
            np.testing.assert_array_equal(result[:, 88*scale:], face[:, 88*scale:])

    def test_closure_narrows_the_opening_but_keeps_a_lip_seam(self):
        for scale in (1, 4):
            face = generated(scale, mouth=10)
            result, _ = expr.retarget(face, mesh(mouth=0), mesh(mouth=10), ANCHORS, NEUTRAL)
            inside = np.s_[83*scale:101*scale, 60*scale:68*scale, 1]
            before = np.count_nonzero(face[inside] < 80)
            after = np.count_nonzero(result[inside] < 80)
            self.assertTrue(0 < after < before * 0.8)

    def test_both_dark_corners_are_lifted_without_bleaching_the_seam(self):
        for scale in (1, 4):
            face = generated(scale, mouth=6)
            for x in (50, 78):
                face[91*scale:94*scale, (x-2)*scale:(x+2)*scale] = (5, 15, 31)
            result, _ = expr.retarget(face, mesh(mouth=6), mesh(mouth=6), ANCHORS, NEUTRAL)
            for x in (50, 78):
                blue, green, red = result[92*scale, x*scale]
                self.assertTrue(5 < blue < green < red < 85)
            np.testing.assert_array_equal(result[92*scale, 64*scale], face[92*scale, 64*scale])

    def test_tilted_float32_landmarks_and_strided_crops_use_valid_remap_coordinates(self):
        matrix = cv2.getRotationMatrix2D((64, 64), 12, 1).astype(np.float32)

        def tilt(points):
            return points @ matrix[:, :2].T + matrix[:, 2]

        live, target, anchors = tilt(mesh(left=0, mouth=9)), tilt(mesh(mouth=2)), tilt(ANCHORS)
        base = cv2.warpAffine(generated(1, mouth=2), matrix, (128, 128), borderMode=cv2.BORDER_REPLICATE)
        for scale in (1, 4):
            side = scale * 128
            padded = np.zeros((side, side + 5, 3), np.uint8)
            face = padded[:, :side]
            face[:] = cv2.resize(base, (side, side))
            tone = expr.oral_profile(face[::scale, ::scale], live)
            result, history = expr.retarget(face, live, target, anchors, tone)
            self.assertEqual(history[0].dtype, np.float32)
            self.assertGreater(cv2.norm(result, face, cv2.NORM_INF), 20)
            self.assertFalse(padded[:, side:].any())

    def test_teeth_lose_green_tint_without_filling_the_lower_shadow(self):
        for scale in (1, 4):
            face = generated(scale, mouth=12)
            face[86*scale:98*scale, 54*scale:75*scale] = [180, 202, 180]
            result, _ = expr.retarget(face, mesh(mouth=12), mesh(mouth=12), ANCHORS, (1.2, 0.2))
            upper = result[88*scale:89*scale, 61*scale:67*scale].mean(axis=(0, 1))
            lower = result[94*scale:95*scale, 61*scale:67*scale].mean(axis=(0, 1))
            self.assertLess(upper[1] - upper[2], 12)
            self.assertGreater(upper.min(), 155)
            self.assertLess(lower.max(), upper.min() - 40)
            self.assertGreater(lower[2], lower[1])
            np.testing.assert_array_equal(result[:80*scale], face[:80*scale])

    def test_offscreen_inner_lip_points_cannot_paint_a_black_shadow_on_teeth(self):
        # Both points move together. Lip opening, eye and outer lip anchors
        # are still plausible, but sampling the black remap border is unsafe.
        crop = np.full((128, 128, 3), 160, np.uint8)
        for offset in ((0, -155), (0, 61), (-84, 0), (84, 0)):
            live = mesh()
            live[[13, 14]] += np.array(offset, np.float32)
            tone = expr.oral_profile(crop, live)
            self.assertEqual(tone, NEUTRAL)
            self.assertIsNone(expr._geometry(live, ANCHORS))
            face = generated(1)
            face[88:96, 54:75] = (180, 190, 185)
            result, _ = expr.retarget(face, live, mesh(), ANCHORS, tone)
            self.assertGreater(result[94, 64].min(), 150)

    def test_reshape_skips_folded_excessive_narrow_and_out_of_bounds_curves(self):
        for scale in (1, 4):
            face = generated(scale)
            backup = face.copy()
            for index, ids, xy in ((0, [160], (53, 52)), (2, [13], (64, 30)),
                                   (2, [78, 308], [[59, 92], [69, 92]])):
                bad = mesh()
                bad[ids] = xy
                expr._reshape(face, bad, index, 0.3, 1, NEUTRAL)
                np.testing.assert_array_equal(face, backup)
            for offset in ((-38, 0), (38, 0), (0, -74), (0, 20)):
                bad = mesh() + np.array(offset, np.float32)
                expr._reshape(face, bad, 2, 0.3, 1, NEUTRAL)
                np.testing.assert_array_equal(face, backup)

    def test_stabilization_bounds_displacement_and_leaves_the_matte_pinned(self):
        for scale in (1, 4):
            face = generated(scale)
            original = face.copy()
            delta = np.zeros((5, 2), np.float32)
            old = np.full_like(delta, (12, -16))
            expr._stabilize(face, delta, 1, None)
            noise = np.full_like(delta, (0.08, -0.09))
            expr._stabilize(face, delta, 1, (noise, 1))
            expr._stabilize(face, delta, 1, (old, 0))
            np.testing.assert_array_equal(face, original)
            correction, weight = expr._stabilize(face, delta, 1, (old, 0.5))
            self.assertEqual(weight, 1)
            np.testing.assert_allclose(np.linalg.norm(correction, axis=1), 0.35, atol=1e-6)
            self.assertGreater(cv2.norm(original, face, cv2.NORM_INF), 0)
            np.testing.assert_array_equal(face[:32*scale], original[:32*scale])
            np.testing.assert_array_equal(face[112*scale:], original[112*scale:])
            np.testing.assert_array_equal(face[:, :24*scale], original[:, :24*scale])
            np.testing.assert_array_equal(face[:, 104*scale:], original[:, 104*scale:])

    def test_history_carries_geometry_only_and_cannot_replay_original_or_old_pixels(self):
        for scale in (1, 4):
            old = np.full_like(generated(scale), (255, 0, 255))
            shifted = mesh() + np.array([2, 0], np.float32)
            _, history = expr.retarget(old, mesh(), shifted, ANCHORS, NEUTRAL)
            self.assertEqual(history[0].shape, (5, 2))
            self.assertEqual(history[1], 1)
            current = np.full_like(old, 120)
            live_crop = np.full((128, 128, 3), (0, 255, 0), np.uint8)
            tone = expr.oral_profile(live_crop, mesh())
            result, state = expr.retarget(current, mesh(), mesh(), ANCHORS, tone, history)
            self.assertGreater(np.linalg.norm(state[0]), 0)
            np.testing.assert_array_equal(result, current)


class EyeWidthTransitionTests(TestCase):
    @staticmethod
    def turning(far, width, mouth, *, wink=False):
        sign = 2 * far - 1
        anchors = ANCHORS.copy()
        anchors[far, 0] -= sign * 5
        anchors[2, 0] += sign * 9.5
        gaps = [0 if wink else 6] * 2
        gaps[far] = 4
        points = mesh(*gaps, mouth=mouth)
        ids = np.unique(expr._CURVES[far])
        points[ids, 0] = anchors[far, 0] + (points[ids, 0] - ANCHORS[far, 0]) * width / 16
        points[1] = anchors[2]
        return points, anchors

    def test_narrow_far_eye_does_not_toggle_near_blink_or_mouth(self):
        history = np.ones((5, 2), np.float32), 1.
        for scale in (1, 4):
            face = generated(scale)
            for far in (0, 1):
                for narrow_live in (True, False):
                    with self.subTest(scale=scale, far=far, narrow_live=narrow_live):
                        outputs = []
                        for width in (7.99, 8.01, 9., 10.):
                            live, anchors = self.turning(far, width if narrow_live else 16, 0, wink=True)
                            target, _ = self.turning(far, 16 if narrow_live else width, 8)
                            out, state = expr.retarget(face, live, target, anchors, (.62, .38), history)
                            if width < 8:
                                self.assertIsNone(state)
                                self.assertIs(out, face)
                            outputs.append(out)
                        self.assertLessEqual(cv2.norm(outputs[0], outputs[1], cv2.NORM_INF), 1)
                        # Both corrections must recover as the eye widens.
                        x = int(ANCHORS[1 - far, 0])
                        near = np.s_[44*scale:60*scale, (x-8)*scale:(x+8)*scale]
                        for box in (near, np.s_[82*scale:102*scale, 45*scale:84*scale]):
                            changes = [cv2.norm(frame[box], face[box], cv2.NORM_L1) for frame in outputs]
                            self.assertTrue(changes[1] < changes[2] < changes[3])

    def test_speech_conditioning_fades_only_at_the_eye_width_limit(self):
        crop = generated(1, mouth=4)
        tone = (.42, .35)
        for far in (0, 1):
            outputs = []
            for width in (7.99, 8.01, 9., 10., 16.):
                live, anchors = self.turning(far, width, 4)
                outputs.append(expr.speech_input(crop, live, anchors, tone))
            self.assertIs(outputs[0], crop)
            self.assertLessEqual(cv2.norm(outputs[0], outputs[1], cv2.NORM_INF), 1)
            partial = cv2.norm(outputs[2], crop, cv2.NORM_L1)
            self.assertTrue(0 < partial < cv2.norm(outputs[3], crop, cv2.NORM_L1))
            np.testing.assert_array_equal(outputs[3], outputs[4])


class ObliqueBlinkTests(TestCase):
    @staticmethod
    def view(far, width=9.6, gap=2., near_gap=1.15):
        # A horizontal turn narrows only the far eye, not the vertical
        # distance between its lids. The nose moves toward that eye.
        anchors = ANCHORS.copy()
        anchors[2, 0] += 12.5 if far else -12.5
        points = mesh(near_gap if far else gap, gap if far else near_gap)
        points[1] = anchors[2]
        lids = np.unique(expr._CURVES[far])
        center = anchors[far, 0]
        points[lids, 0] = center + (points[lids, 0] - center) * width / 16
        anchors[:2, 0] += [3, -3]
        return points, anchors

    def test_oblique_blink_reduces_only_the_excess_far_opening(self):
        for far in (0, 1):
            live, anchors = self.view(far)
            target, _ = self.view(far, width=10.4, gap=4.6, near_gap=4.7)
            for scale in (1, 4):
                face = generated(scale)
                with patch.object(expr, "_far_lid", side_effect=lambda ratio, *args: ratio):
                    old, _ = expr.retarget(face, live, target, anchors, NEUTRAL)
                fixed, _ = expr.retarget(face, live, target, anchors, NEUTRAL)
                delta = cv2.absdiff(old, fixed)
                regions = np.split(delta, 2, axis=1)
                self.assertGreater(regions[far].max(), 10)
                self.assertFalse(regions[1 - far].any())
                self.assertFalse(delta[72 * scale:].any())

    def test_never_assume_a_blink_from_a_single_eye_or_narrow_width(self):
        for far in (0, 1):
            for width, gap, near_gap, generated_gap in (
                    (9.6, 3.6, .8, 5.),   # open far eye
                    (9.6, 2., 5., 5.),    # open near eye
                    (9.6, 2., .8, 2.),    # closure already reproduced
                    (8., 1., .8, 4.5),    # unreliable width
                    (15., 2., .8, 5.)):   # both widths similar
                live, anchors = self.view(far, width, gap, near_gap)
                target, _ = self.view(far, width, generated_gap)
                a, b = [expr._geometry(p, anchors)[0] for p in (live, target)]
                self.assertEqual(expr._far_lid(.87, far, live, target, a, b, anchors), .87)

    def test_only_a_redundant_outer_tip_can_be_skipped_on_a_confirmed_blink(self):
        for far in (0, 1):
            top, _ = expr._CURVES[far]
            corner, tip, inner = top[:3] if far == 0 else top[::-1][:3]
            target, _ = self.view(far, width=10.4, gap=4.6)
            for scale in (1, 4):
                for point, overshoot, supported, expected in (
                        (tip, .01, True, True), (tip, 0., True, True),
                        (tip, .01, False, False), (tip, .3, True, False),
                        (inner, .02, True, False)):
                    landmarks = target.copy()
                    landmarks[point, 0] = target[corner, 0] + (1 if far else -1) * overshoot
                    original = generated(scale)
                    result = original.copy()
                    expr._reshape(result, landmarks, far, .12, 1., NEUTRAL, far_blink=supported)
                    self.assertEqual(bool(cv2.norm(original, result, cv2.NORM_INF)), expected)


class ProfileBlinkTests(TestCase):
    @staticmethod
    def anchors(index, span=22):
        anchors = ANCHORS.copy()
        anchors[1 - index, 0] = anchors[index, 0] + (1 - 2 * index) * span
        anchors[2, 0] = anchors[:2, 0].mean() + (1 - 2 * index) * 15
        return anchors

    @staticmethod
    def reading(points, score=30):
        coords = np.zeros((478, 3), np.float32)
        coords[:, :2] = points * 2 + 1
        return coords.reshape(1, 1, 1, -1), np.float32(score)

    def test_only_visible_eye_closes_in_both_directions_and_resolutions(self):
        for scale in (1, 4):
            for index in (0, 1):
                with self.subTest(scale=scale, index=index):
                    anchors = self.anchors(index)
                    crop = np.full((128, 128, 3), (0, 255, 0), np.uint8)
                    source = generated(scale)
                    net = Mock()
                    live = mesh(left=0) if index == 0 else mesh(right=0)
                    net.run.side_effect = [self.reading(live), self.reading(mesh())]
                    result = expr.profile_blink(net, crop, source, anchors)
                    self.assertEqual(net.run.call_count, 2)
                    np.testing.assert_array_equal(source, generated(scale))
                    change = np.any(source != result, axis=2)
                    y, x = np.nonzero(change)
                    self.assertGreater(len(y), 20)
                    self.assertLess(np.max(abs(x / scale - anchors[index, 0])), 14)
                    self.assertLess(np.max(abs(y / scale - 52)), 15)
                    self.assertFalse(np.any(np.all(result == (0, 255, 0), axis=2)))
                    self.assertLess(np.count_nonzero(result[:, :, 1] < 30),
                                    np.count_nonzero(source[:, :, 1] < 30))

    def test_front_view_and_ambiguous_direction_do_not_invoke_mesh(self):
        face = generated(1)
        net = Mock()
        for shift, span in ((0, 36), (3, 20), (17, 6)):
            anchors = self.anchors(0, span)
            anchors[2, 0] = anchors[:2, 0].mean() + shift
            self.assertIs(expr.profile_blink(net, face, face, anchors), face)
        net.run.assert_not_called()

    def test_prepared_profile_eye_is_exact_and_a_failed_read_is_not_retried(self):
        anchors = self.anchors(0)
        face, crop = generated(4), generated(1)
        with ThreadPoolExecutor(1) as pool:
            for score, calls in ((30, 2), (0, 1)):
                values = [self.reading(mesh(left=0), score), self.reading(mesh())]
                net = Mock()
                net.run.side_effect = values
                expected = expr.profile_blink(net, crop, face, anchors)
                net.reset_mock()
                net.run.side_effect = values
                future = pool.submit(expr.profile_eye, net, crop, anchors)
                actual = expr.profile_blink(net, crop, face, anchors, measured=future)
                np.testing.assert_array_equal(actual, expected)
                self.assertEqual(net.run.call_count, calls)

    def test_rejects_failed_geometry_and_does_not_repeat_a_blink(self):
        face = generated(1)
        closed, opened = mesh(left=0), mesh()
        broken = {}
        for label in ('width', 'angle', 'curve', 'negative', 'inconsistent'):
            broken[label] = closed.copy()
        broken['width'][133] = closed[33]
        broken['angle'][133, 1] += 12
        broken['curve'][[159, 145], 1] += 12
        broken['negative'][145, 1] -= 2
        broken['inconsistent'][145, 1] += 7
        for invalid in (opened, mesh(right=0), closed + 14, *broken.values()):
            net = Mock()
            net.run.side_effect = [self.reading(invalid)]
            self.assertIs(expr.profile_blink(net, face, face, self.anchors(0)), face)
        for measurements in ((self.reading(closed, 2),),
                             (self.reading(closed), self.reading(opened, 1)),
                             (self.reading(closed), self.reading(closed))):
            net = Mock()
            net.run.side_effect = measurements
            self.assertIs(expr.profile_blink(net, face, face, self.anchors(0)), face)

    def test_foreshortening_alone_cannot_force_a_squint(self):
        face = generated(1)
        net = Mock()
        net.run.side_effect = [self.reading(mesh(right=3))]
        self.assertIs(expr.profile_blink(net, face, face, self.anchors(1, 11)), face)
