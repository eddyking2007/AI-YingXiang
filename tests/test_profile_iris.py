# SPDX-License-Identifier: AGPL-3.0-only
"""Exercise the 128 px model space and restored eye without a camera."""
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import cv2
import numpy as np

from studio import expression as ex, swap


def eye_scene(index=1):
    anchors = np.float32([[57, 52], [71, 52], [48 if index else 80, 70], [55, 91], [73, 91]])
    x = int(anchors[index, 0])
    points = np.zeros((478, 2), np.float32)
    points[ex._ENDS[index]] = [(x-8, 52), (x+8, 52)]
    points[ex._TOP[index]] = [(x-3, 49), (x, 49), (x+3, 49)]
    points[ex._BOTTOM[index]] = [(x-3, 55), (x, 55), (x+3, 55)]
    i = 468 + 5*index
    points[i:i+5] = [(x, 52), (x+3, 52), (x, 49), (x-3, 52), (x, 55)]
    white = np.full((128, 128, 3), 92, np.uint8)
    white[49:56, x-4:x+5] = 177
    camera = white.copy()
    camera[49:56, x-1:x+2] = 71
    photo = white.copy()
    photo[49:56, x-2:x+3] = (59, 79, 113)
    return anchors, x, points, white, camera, photo


class IrisTests(TestCase):
    def curved_lids(self, i):
        a, x, p, white, live, photo = eye_scene(i)
        u = np.arange(-8, 9, 2)
        for ids, sign in zip(ex._CURVES[i], (-1, 1)):
            p[ids, 0] = x + u
            p[ids, 1] = 52 + sign * 3 * (1 - (u / 8)**2)
        return a, x, p, white, live, photo

    def test_amber_eye_correction_preserves_brightness_lids_and_skin(self):
        for i in (0, 1):
            a, x, p, face, live, photo = self.curved_lids(i)
            ref = ex.photo_irises(photo, p)
            face[:] = (68, 89, 119)
            face[48:57, x-5:x+6] = (128, 146, 181)
            for scale in (1, 4):
                target = face.repeat(scale, 0).repeat(scale, 1)
                eye = (i, 1., .17, (.34, p))
                with patch.object(ex, "_profile_measure", return_value=(.27, p)):
                    out = ex.profile_iris(None, live, target, a, eye, ref)
                    with patch.object(ex, "_warm_eye_tint", return_value=0.):
                        before = ex.profile_iris(None, live, target, a, eye, ref)
                y, col = 52 * scale + scale // 2, (x-3) * scale + scale // 2
                b, g, r = map(int, out[y, col])
                self.assertLess((r + g) / 2 - b, 20)
                self.assertGreater(r, b)
                np.testing.assert_allclose(cv2.cvtColor(out, cv2.COLOR_BGR2GRAY),
                                           cv2.cvtColor(before, cv2.COLOR_BGR2GRAY), atol=1)
                ys, xs = np.where(np.any(out != before, axis=2))
                self.assertGreater(len(xs), 0)
                xx, yy = (xs + .5) / scale - .5, (ys + .5) / scale - .5
                top, bottom = (np.interp(xx, *p[ids].T) for ids in ex._CURVES[i])
                self.assertTrue(np.all((top < yy) & (yy < bottom)))

    def test_brown_iris_alone_and_reflections_do_not_trigger_desaturation(self):
        _, x, p, *_ = self.curved_lids(0)
        xx, yy = ex._grid(15, 15, 1)
        radius = np.hypot(xx - 7, yy - 7) / 3
        tone = np.full((15, 15, 3), 143, np.float32)
        tone[radius <= 1] = (111, 135, 168)

        def tint(live=p):
            light = cv2.cvtColor(tone, cv2.COLOR_BGR2GRAY)
            return ex._warm_eye_tint(tone, light, p, live, 0, xx + x - 7, yy + 45, radius, 143.)

        self.assertFalse(np.any(tint()))
        tone[:] = (126, 144, 177)
        tone[7, 7] = (226, 247, 255)
        self.assertGreater(tint()[7, 4], .2)
        self.assertEqual(tint()[7, 7], 0.)
        self.assertFalse(np.any(tint(p + np.float32([0, 5]))))
        p[ex._CURVES[0][0][3], 0] = x + 8
        self.assertFalse(np.any(tint()))

    def single_iris(self, i):
        a, x, p, white, live, _ = eye_scene(i)
        _, _, second, _, _, photo = eye_scene(1 - i)
        p += second
        ref = ex.photo_irises(photo, second)
        self.assertEqual(set(ref), {1 - i})
        white[49:56, x-4:x+5] = (155, 190, 153)
        return a, x, p, white, live, ref

    def test_dim_and_bright_paths_share_only_this_frames_eye_measurement(self):
        for i in (0, 1):
            a, x, p, white, live, ref = self.single_iris(i)
            # Low camera contrast passes the dim check. The bright synthetic
            # eye then needs the ordinary correction, on the same pixels.
            live[:] = 102
            live[49:56, x-1:x+2] = 89
            eye = (i, 1., .17, (.375, p))
            for scale in (1, 4):
                face = white.repeat(scale, 0).repeat(scale, 1)
                saved = face.copy()
                with patch.object(ex, "_profile_measure") as measure:
                    for frame, found in enumerate((True, False, True), 1):
                        with self.subTest(side=i, scale=scale, frame=frame):
                            measure.return_value = (.32, p) if found else None
                            out = ex.profile_iris(None, live, face, a, eye, ref)
                            self.assertEqual(measure.call_count, frame)
                            np.testing.assert_array_equal(measure.call_args.args[1], white)
                            if found:
                                self.assertLess(out[52 * scale, x * scale, 1], 150)
                            else:
                                self.assertIs(out, face)
                    # A closed eye requires neither probe.
                    blink = (i, 1., .17, (.08, p))
                    self.assertIs(ex.profile_iris(None, live, face, a, blink, ref), face)
                    self.assertEqual(measure.call_count, 3)
                np.testing.assert_array_equal(face, saved)

    def test_one_photo_iris_restores_a_blank_open_eye_and_keeps_a_glint(self):
        for i in (0, 1):
            a, x, p, white, live, ref = self.single_iris(i)
            shading = ref[1 - i].iris.copy()
            for scale in (1, 4):
                face = cv2.resize(white, (128 * scale,) * 2, interpolation=cv2.INTER_NEAREST)
                glint = (51 * scale, (x + 1) * scale)
                face[glint] = (250, 255, 246)
                original = face.copy()
                with patch.object(ex, "_profile_measure", return_value=(.32, p)):
                    out = ex.profile_iris(None, live, face, a, (i, 1., .17, (.375, p)), ref)
                blue, green, red = map(int, out[52 * scale, x * scale])
                self.assertLess(green, 150)
                self.assertLess(green - max(blue, red), 10)
                np.testing.assert_array_equal(out[glint], original[glint])
                np.testing.assert_array_equal(out[:48*scale], original[:48*scale])
                np.testing.assert_array_equal(out[57*scale:], original[57*scale:])
                np.testing.assert_array_equal(face, original)
                np.testing.assert_array_equal(ref[1 - i].iris, shading)

    def test_other_photo_eye_never_reverses_or_holds_the_live_gaze(self):
        for i in (0, 1):
            a, x, p, white, live, ref = self.single_iris(i)
            for shift in (-2, -1, 0, 1, 2, -2):
                points = p.copy()
                points[468 + 5*i, 0] += shift
                frame = live.copy()
                frame[49:56, x-6:x+7] = 177
                frame[49:56, x+shift-1:x+shift+2] = 71
                with patch.object(ex, "_profile_measure", return_value=(.32, p)):
                    out = ex.profile_iris(None, frame, white, a, (i, 1., .17, (.375, points)), ref)
                change = white[..., 1].astype(float) - out[..., 1]
                center = np.average(np.arange(128) - x, weights=change.sum(axis=0))
                self.assertAlmostEqual(center, shift, delta=.5)

    def test_paired_iris_requires_clear_gaze_and_two_open_lid_readings(self):
        for i in (0, 1):
            a, x, p, white, live, ref = self.single_iris(i)
            disagree = p.copy()
            disagree[ex._TOP[1 - i]] = disagree[ex._BOTTOM[1 - i]]
            glance = p.copy()
            glance[468 + 5 * i, 0] += 4
            glare = live.copy()
            glare[49:56, x-4:x-1] = 255
            for src, points, face, opened, gap in (
                (live, p, white, .08, .32),
                (live, disagree, white, .375, .32),
                (live, glance, white, .375, .32),
                (glare, p, white, .375, .32),
                (white, p, white, .375, .32),
                (live, p, live, .375, .32),
                (live, p, white, .375, .12),
                (live, p, white // 2, .375, .32),
            ):
                with patch.object(ex, "_profile_measure", return_value=(gap, p)):
                    out = ex.profile_iris(None, src, face, a, (i, 1., .17, (opened, points)), ref)
                self.assertIs(out, face)

    def test_corner_shadow_does_not_switch_paired_iris_on_and_off(self):
        for side in (-1, 1):
            scan = np.full(41, 160, np.float32)
            scan[20 + 8 * side] = 126
            for offset in np.linspace(-.05, .05, 11):
                self.assertEqual(ex._paired_deficit(scan, .5 + offset), 1.)
            scan[19:22] = 112
            self.assertEqual(ex._paired_deficit(scan, .5), 0.)

    def test_paired_iris_returns_gradually_after_a_blink_during_a_turn(self):
        for i in (0, 1):
            a, x, p, white, live, ref = self.single_iris(i)
            a[1 - i, 0] += (1 - 2*i) * 12
            # Both corners of the eye are visible again.
            white[49:56, x-6:x+7] = (155, 190, 153)
            eye = (i, 1., .25, (.375, p))
            levels = []
            for gap in (.07, .13, .23):
                with patch.object(ex, "_profile_measure", return_value=(gap, p)):
                    out = ex.profile_iris(None, live, white, a, eye, ref)
                    levels.append(int(out[52, x, 1]))
            self.assertEqual(levels[0], int(white[52, x, 1]))
            self.assertGreater(levels[0], levels[1])
            self.assertGreater(levels[1], levels[2])
            # At this angle an off-centre iris is no longer a corner shadow.
            white[49:56, x+3:x+5] = 142
            with patch.object(ex, "_profile_measure", return_value=(.23, p)):
                self.assertIs(ex.profile_iris(None, live, white, a, eye, ref), white)

    def dark_reference(self, i):
        anchors, x, pts, _, live, photo = eye_scene(i)
        # Both sides of the reflected observation support an open lid.
        _, _, other, *_ = eye_scene(1 - i)
        pts += other
        # Only the relative shading map survives the low exposure.
        ref = ex.photo_irises(np.rint(.39 * photo).astype(np.uint8), pts)
        self.assertIsNone(ref[i].iris)
        self.assertIsNotNone(ref[i].dim)
        narrow = pts.copy()
        narrow[ex._TOP[i], 1] = 50.7
        narrow[ex._BOTTOM[i], 1] = 53.3
        target = np.full_like(live, (100, 114, 136))
        return anchors, x, pts, live, ref, narrow, target

    def test_dark_photo_supplies_contrast_only_with_live_opening_and_gaze(self):
        for i in (0, 1):
            a, x, p, live, ref, narrow, target = self.dark_reference(i)
            original = ref[i].dim.copy()
            for scale in (1, 4):
                face = cv2.resize(target, (128 * scale,) * 2)
                before = face.copy()
                with patch.object(ex, "_profile_measure", return_value=(.16, narrow)):
                    out = ex.profile_iris(None, live, face, a, (i, 1., .17, (.375, p)), ref)
                # A visible pupil should not become a black spot.
                ratio = float(out[52 * scale, x * scale, 1]) / target[52, x, 1]
                self.assertGreater(ratio, .70)
                self.assertLess(ratio, .92)
                _, dip = ex._iris_position(ex._eye_strip(out, narrow, i))
                self.assertGreater(dip, 10)
                self.assertLess(dip, 30)
                safe = np.ones(face.shape[:2], bool)
                safe[46*scale:59*scale, (x-10)*scale:(x+11)*scale] = False
                np.testing.assert_array_equal(out[safe], face[safe])
                np.testing.assert_array_equal(face, before)
                np.testing.assert_array_equal(ref[i].dim, original)

    def test_dark_photo_uses_current_exposure_but_limits_bright_flashes(self):
        a, x, p, live, ref, narrow, target = self.dark_reference(1)

        def at(gain):
            frame = cv2.convertScaleAbs(live, alpha=gain)
            with patch.object(ex, "_profile_measure", return_value=(.16, narrow)):
                out = ex.profile_iris(None, frame, target, a, (1, 1., .17, (.375, p)), ref)
            return int(out[52, x, 1])

        self.assertLess(at(.75), at(1.))
        self.assertEqual(at(1.25), at(1.40))

    def test_dark_photo_accepts_subpixel_gaze_from_lower_scan(self):
        for i in (0, 1):
            a, x, p, live, ref, narrow, target = self.dark_reference(i)
            # A faint dip on the lash line is confirmed slightly below it.
            # The agreement weight promotes the subpixel gaze to float64.
            with patch.object(ex, "_profile_measure", return_value=(.16, narrow)), \
                    patch.object(ex, "_iris_position", side_effect=[(.5, 8.), (.55, 18.)]):
                out = ex.profile_iris(None, live, target, a, (i, 1., .17, (.375, p)), ref)
            self.assertLess(int(out[52, x, 1]), int(target[52, x, 1]))

    def test_dim_reference_bright_opening_keeps_reflections_and_surroundings(self):
        for i in (0, 1):
            a, x, p, live, ref, narrow, target = self.dark_reference(i)
            target[:] = (151, 165, 180)
            for scale in (1, 4):
                image = target.repeat(scale, 0).repeat(scale, 1)
                image[52*scale, x*scale] = 255
                before = image.copy()
                with patch.object(ex, "_profile_measure", return_value=(.19, narrow)):
                    out = ex.profile_iris(None, live, image, a, (i, 1., .17, (.375, p)), ref)
                np.testing.assert_array_equal(before, image)
                np.testing.assert_array_equal(out[:46*scale], before[:46*scale])
                np.testing.assert_array_equal(out[52*scale, x*scale], [255]*3)
                self.assertLess(int(out[52*scale, (x+1)*scale, 1]), 159)

    def test_bright_centre_ignores_corner_but_vetoes_existing_iris_glare_and_glance(self):
        line = np.full(41, 168, np.float32)
        camera = line.copy()
        camera[17:24] = 82
        line[8:12] -= 45
        self.assertGreater(ex._bright_opening(line, camera, .5), .95)
        self.assertEqual(ex._bright_opening(line, camera, .7), 0.)
        glint = line.copy()
        glint[12] = 242
        self.assertEqual(ex._bright_opening(glint, camera, .5), 0.)
        self.assertEqual(ex._bright_opening(line, glint, .5), 0.)
        line[18:23] = 72
        self.assertEqual(ex._bright_opening(line, camera, .5), 0.)

    def test_bright_opening_fades_at_both_exposure_limits(self):
        camera = np.full(41, 160, np.float32)
        weights = [ex._bright_opening(np.full(41, v, np.float32), camera, .5)
                   for v in range(118, 231)]
        self.assertGreater(max(weights), .95)
        self.assertEqual(weights[0], 0.)
        self.assertEqual(weights[-1], 0.)
        self.assertLess(np.max(abs(np.diff(weights))), .08)

    def test_dark_photo_does_not_open_blinks_or_cover_an_existing_pupil(self):
        for i in (0, 1):
            a, x, p, live, ref, narrow, target = self.dark_reference(i)
            disagree = p.copy()
            disagree[ex._TOP[1-i]] = disagree[ex._BOTTOM[1-i]]
            glance = p.copy()
            glance[468+5*i, 0] = x + 5
            for src, points, face, opened, gap in (
                (live, p, target, .08, .16),
                (live, disagree, target, .375, .16),
                (live, glance, target, .375, .16),
                (target, p, target, .375, .16),
                (live, p, live, .375, .16),
                (live, p, target, .375, .06),
                (live, p, target, .375, .36),
            ):
                with patch.object(ex, "_profile_measure", return_value=(gap, narrow)):
                    out = ex.profile_iris(None, src, face, a, (i, 1., .17, (opened, points)), ref)
                self.assertIs(out, face)

    def test_gaze_rejects_scan_jitter_without_delaying_a_glance(self):
        a, x, p, face, live, photo = eye_scene()
        ref = ex.photo_irises(photo, p)

        def center(dip, landmark):
            points = p.copy()
            points[473, 0] = x + landmark * 16
            with patch.object(ex, "_profile_measure", return_value=(.27, p)), \
                    patch.object(ex, "_profile_gaze", return_value=(.5 + dip, 25, 1.)):
                output = ex.profile_iris(None, live, face, a, (1, 1., .17, (.375, points)), ref)
            diff = (face - output).sum(axis=(0, 2))
            self.assertGreater(diff.sum(), 0)
            return np.average(np.arange(128) - x, weights=diff)

        self.assertLess(abs(center(.05, 0) - center(-.05, 0)), .6)
        self.assertGreater(center(.12, .12) - center(-.12, -.12), 2.8)

    def test_lower_scan_confirms_faint_gaze_only_at_the_same_position(self):
        for i in (0, 1):
            _, _, points, _, frame, _ = eye_scene(i)
            initial = points.copy()
            for position, dip, opened, span, confirmed in (
                (.475, 18, .31, 11, True), (.725, 20, .31, 11, False),
                (.5, 9, .31, 11, False), (.5, 24, .23, 11, False),
                (.5, 24, .31, 24, False),
            ):
                with self.subTest(i=i, position=position, dip=dip, opened=opened, span=span):
                    with patch.object(ex, "_iris_position", side_effect=[(.5, 8), (position, dip)]):
                        gaze, contrast, confidence = ex._profile_gaze(frame, points, i, opened, span)
                    self.assertEqual(contrast, 8)
                    self.assertEqual(confidence, float(confirmed))
                    self.assertTrue(.475 <= gaze <= .5)
                    np.testing.assert_array_equal(points, initial)

    def test_corner_shadow_is_not_a_second_pupil(self):
        # Dark outer corner against a washed-out, featureless sclera.
        scan = np.full(41, 180, dtype=np.float32)
        scan[11] -= 24
        for band in (scan.copy(), scan[::-1].copy()):
            for span, gap, gaze, correct in (
                (11, .3, .5, True), (18, .3, .5, False),
                (11, .12, .5, False), (11, .3, .725, False),
            ):
                _, dip = ex._iris_position(band)
                value = ex._iris_deficit(band, band[12:29].mean(), dip, span, gap, gaze)
                self.assertEqual(value, float(correct))
            band[19:22] = 72
            _, dip = ex._iris_position(band)
            self.assertEqual(ex._iris_deficit(band, band[12:29].mean(), dip, 11, .3, .5), 0)

    def test_dark_reference_keeps_detail_and_limits_cyan_inside_lids(self):
        for i in (0, 1):
            a, x, p, white, live, photo = eye_scene(i)
            ref = ex.photo_irises(photo, p)
            ref[i].iris.fill(.32)
            for scale in (1, 4):
                target = white.copy()
                target[49:56, x-4:x+5] = (202, 200, 156)
                face = cv2.resize(target, (scale*128,)*2, interpolation=cv2.INTER_NEAREST)
                with patch.object(ex, "_profile_measure", return_value=(.31, p)):
                    out = ex.profile_iris(None, live, face, a, (i, 1., .17, (.34, p)), ref)
                blue, green, red = map(int, out[52*scale, x*scale])
                self.assertGreater(red, 85)
                self.assertLess(green, 158)
                # Both scales should remove at least half the original
                # blue-red cast even when the small image is undersampled.
                before = face[52*scale, x*scale].astype(int)
                self.assertLess(2 * abs(blue - red), abs(before[0] - before[2]))
                np.testing.assert_array_equal(out[:48*scale], face[:48*scale])
                np.testing.assert_array_equal(out[57*scale:], face[57*scale:])

    def test_fast_closure_needs_two_drops_and_no_visible_iris(self):
        anchors, _, pts, face, live, _ = eye_scene()
        measurement = Mock()
        measurement.result.return_value = (1, 1., .23, (.103, pts))

        def compression(history, signal=0., generated=.138):
            with patch.object(ex, "_profile_measure", return_value=(generated, pts)), \
                    patch.object(ex, "_check_closure", return_value=.103), \
                    patch.object(ex, "_profile_slit", return_value=signal), \
                    patch.object(ex, "_reshape") as reshape:
                ex.profile_blink(None, live, face, anchors, measured=measurement, history=history)
                self.assertEqual(history[-1], .103)
                return reshape.call_args.args[3] if reshape.called else 1.

        baseline = compression([])
        self.assertLess(compression([.32, .22]), baseline - .1)
        self.assertEqual(compression([.32, .22], signal=.5), baseline)
        self.assertEqual(compression([.12, .11]), baseline)
        self.assertEqual(compression([.32, .08]), baseline)
        self.assertEqual(compression([.32, .22], generated=.095), 1.)

    def test_only_washed_out_eye_in_both_directions_and_resolutions(self):
        for i in (0, 1):
            anchors, x, pts, white, live, photo = eye_scene(i)
            shading = ex.photo_irises(photo, pts)
            self.assertEqual(set(shading), {i})
            self.assertFalse(np.shares_memory(shading[i].iris, photo))
            for scale in (1, 4):
                face = cv2.resize(white, (128*scale,)*2, interpolation=cv2.INTER_NEAREST)
                before = face.copy()
                with patch.object(ex, "_profile_measure", return_value=(.32, pts)):
                    out = ex.profile_iris(None, live, face, anchors, (i, 1., .17, (.34, pts)), shading)
                np.testing.assert_array_equal(face, before)
                self.assertLess(int(out[52*scale, x*scale, 0]), 150)
                self.assertTrue(np.all(out <= face))
                mask = np.ones(out.shape[:2], bool)
                mask[48*scale:57*scale, (x-6)*scale:(x+6)*scale] = False
                np.testing.assert_array_equal(out[mask], face[mask])

    def test_iris_on_return_in_shadow_needs_relative_light_and_clear_gaze(self):
        for i in (0, 1):
            anchors, x, pts, white, live, photo = eye_scene(i)
            iris = ex.photo_irises(photo, pts)
            eye = (i, 1., .22, (.34, pts))
            # The near eye is stationary as the far eye comes back into view.
            anchors[1 - i, 0] += (1 - 2 * i) * 13
            dim = np.rint(white * .64).astype(np.uint8)
            dim[57:65] = 133
            with patch.object(ex, "_profile_measure", return_value=(.21, pts)):
                correct = ex.profile_iris(None, live, dim, anchors, eye, iris)
                self.assertLess(int(correct[52, x, 0]), int(dim[52, x, 0]) - 10)
                bright_cheek = dim.copy()
                bright_cheek[57:65] = 205
                pupil = dim.copy()
                pupil[49:56, x-1:x+2] = 34
                for src, result in ((white, dim), (live, bright_cheek), (live, pupil)):
                    self.assertIs(ex.profile_iris(None, src, result, anchors, eye, iris), result)
                anchors[1 - i, 0] += (1 - 2 * i) * 5
                self.assertIs(ex.profile_iris(None, live, dim, anchors, eye, iris), dim)

    def test_blink_unreliable_gaze_existing_pupil_or_weak_photo_skips(self):
        a, x, p, white, live, photo = eye_scene()
        iris = ex.photo_irises(photo, p)
        self.assertIsNone(ex.photo_irises(white, p))
        self.assertIsNone(ex.photo_irises(photo, None))
        self.assertIsNone(ex.photo_irises(photo, p * np.nan))
        shut = p.copy()
        shut[ex._TOP[1]] = shut[ex._BOTTOM[1]]
        self.assertIsNone(ex.photo_irises(photo, shut))
        for src, face, ref, gap, generated in (
            (white, white, iris, .4, .3), (live, white, iris, .08, .4),
            (live, white, iris, .4, .09), (live, live, iris, .4, .4),
            (live, white, None, .4, .4), (live, white, iris, .4, None),
        ):
            measure = (generated, p) if generated else None
            with patch.object(ex, "_profile_measure", return_value=measure):
                out = ex.profile_iris(None, src, face, a, (1, 1., .17, (gap, p)), ref)
            self.assertIs(out, face)

    def test_zoom_reversible_and_bounded_for_both_directions(self):
        anchors, *_ = eye_scene()
        self.assertIsNone(swap._profile_zoom(swap._ARC))
        zoom = swap._profile_zoom(anchors)
        self.assertAlmostEqual(zoom[0, 0], 1.08, places=6)
        center = np.float32([64, 68, 1])
        np.testing.assert_allclose(zoom @ center, center[:2])
        anchors[2, 0] = 80
        np.testing.assert_array_equal(swap._profile_zoom(anchors), zoom)
        anchors[2, 0] = 64
        self.assertIsNone(swap._profile_zoom(anchors))

    def test_rejects_echo_of_zoomed_or_rebalanced_frame_before_inverse(self):
        a, _, _, _, camera, _ = eye_scene()
        zoom = swap._profile_zoom(a)
        gain = np.float32([1.15, 1., .86])
        enlarged = cv2.warpAffine(camera, zoom, (128, 128), flags=cv2.INTER_CUBIC)
        e = swap.SwapEngine.__new__(swap.SwapEngine)
        e._image = SimpleNamespace(name="image", type="tensor(float)")
        e._identity = SimpleNamespace(name="person")
        e._swapper = Mock()
        for echo in (camera, enlarged, swap._apply_gain(enlarged, gain)):
            e._swapper.run.return_value = [cv2.dnn.blobFromImage(echo, 1 / 255, swapRB=True)]
            with self.assertRaisesRegex(ValueError, "未成功替换"):
                e._predict_face(camera, None, camera, gain, zoom)
