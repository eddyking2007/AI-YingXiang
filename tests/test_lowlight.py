# SPDX-License-Identifier: AGPL-3.0-only
"""Low-contrast profile eyes without a camera, models or personal images."""
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from studio import expression as ex
from studio.motion import DimEye


def dim_scene(index):
    anchors = np.float32([[57, 52], [71, 52], [48 if index else 80, 70], [55, 91], [73, 91]])
    points = np.zeros((478, 2), np.float32)
    x = int(anchors[index, 0])
    # The mirrored probe places the two estimates 34 px apart.
    for i, cx in ((index, x), (1-index, x + (1-2*index)*34)):
        points[ex._ENDS[i]] = [(cx-7, 52), (cx+7, 52)]
        points[ex._TOP[i]] = [(cx-3, 50), (cx, 50), (cx+3, 50)]
        points[ex._BOTTOM[i]] = [(cx-3, 54), (cx, 54), (cx+3, 54)]
        points[468+5*i] = (cx, 52)
    crop = np.full((128, 128, 3), 95, np.uint8)
    crop[50:56, x-1:x+2] = 89
    face = np.full_like(crop, (78, 100, 123))
    retry = np.full_like(crop, (220, 137, 196))
    retry[51:55, x-2:x+3] = (22, 33, 64)
    return anchors, points, crop, face, retry


def shaded_reference(points, x, index):
    start = 468 + 5 * index
    points[start+1:start+5] = [(x+3, 52), (x, 49), (x-3, 52), (x, 55)]
    photo = np.full((128, 128, 3), 68, np.uint8)
    photo[49:56, x-2:x+3] = 19
    return photo


class LowLightTests(TestCase):
    def test_single_photo_iris_follows_a_faint_gaze_only_inside_the_opening(self):
        for i in (0, 1):
            a, p, image, face, _ = dim_scene(i)
            x = int(a[i, 0])
            other = int(p[468 + 5*(1-i), 0])
            refs = ex.photo_irises(2 * shaded_reference(p, other, 1-i), p)
            self.assertEqual(set(refs), {1 - i})
            original = refs[1 - i].iris.copy()
            for scale in (1, 4):
                target = face.repeat(scale, 0).repeat(scale, 1)
                saved = target.copy()
                for dx in (-2, 0, 2):
                    points = p.copy()
                    points[468 + 5*i, 0] += dx
                    live = (i, 1., .2, (.27, points))
                    with patch.object(ex, "_profile_measure", return_value=(.14, p)):
                        out = ex.profile_iris(None, np.roll(image, dx, axis=1), target, a, live, refs)
                    position, dip = ex._iris_position(ex._eye_strip(out, p, i))
                    self.assertAlmostEqual(position, .5 + dx / 14, delta=.06)
                    self.assertGreater(dip, 10)
                    self.assertLess(dip, 24)
                    outside = np.ones(out.shape[:2], bool)
                    outside[48*scale:57*scale, (x-8)*scale:(x+9)*scale] = False
                    np.testing.assert_array_equal(out[outside], saved[outside])
                    np.testing.assert_array_equal(target, saved)
                    np.testing.assert_array_equal(refs[1 - i].iris, original)

    def test_dim_disc_requires_current_evidence_despite_previous_good_frame(self):
        a, p, image, face, _ = dim_scene(0)
        x = int(a[0, 0])
        refs = ex.photo_irises(2 * shaded_reference(p, int(p[473, 0]), 1), p)
        visible = face.copy()
        visible[49:56, x-2:x+3] = 50
        disagree = p.copy()
        disagree[ex._TOP[1]] = disagree[ex._BOTTOM[1]]
        for frame, points, target, opened, gap in (
            (image, p, visible, .27, .14),
            (image, p, face, .10, .14),
            (image, p, face, .27, .245),
            (image, disagree, face, .27, .14),
            (image - 45, p, face, .27, .14),
            (np.full_like(image, 92), p, face, .27, .14),
        ):
            history = DimEye(SimpleNamespace(rigid=1., dim_eye=(0, .27, 1.), dim_position=.5))
            history.observe(0, opened, 1.)
            with patch.object(ex, "_profile_measure", return_value=(gap, p)):
                out = ex.profile_iris(None, frame, target, a, (0, 1., .2, (opened, points)),
                                      refs, dim=history)
            self.assertIs(out, target)
            self.assertIsNone(history.position)

    def test_one_dim_prediction_needs_same_open_eye_and_steady_gaze(self):
        for i in (0, 1):
            a, p, image, face, _ = dim_scene(i)
            x = int(a[i, 0])
            refs = ex.photo_irises(shaded_reference(p, x, i), p)

            def render(generated, opened=.27, side=i, previous=.27, position=.5,
                       rigid=1., confidence=1., camera=image):
                prior = SimpleNamespace(rigid=rigid, dim_eye=(side, previous, confidence),
                                        dim_position=position)
                history = DimEye(prior)
                history.observe(i, opened, 1.)
                with patch.object(ex, "_profile_measure", return_value=(generated, p)):
                    eye = (i, 1., .2, (opened, p))
                    return ex.profile_iris(None, camera, face, a, eye, refs, dim=history)

            # The camera remains open across an exposure change, but the
            # synthetic lid goes from .15 to .099 for a single frame.
            stable = render(.15)
            weak = render(.099)
            self.assertGreater(int(face[52, x, 1]) - int(weak[52, x, 1]), 15)
            np.testing.assert_allclose(weak[52, x], stable[52, x], atol=2)
            for args in (dict(side=1-i), dict(previous=.14), dict(position=.75),
                         dict(position=None), dict(rigid=.4), dict(confidence=.4)):
                changed = render(.099, **args)
                self.assertLessEqual(np.abs(changed.astype(int) - face).max(), 4)
            self.assertIs(render(.07), face)
            self.assertIs(render(.099, opened=.10), face)
            self.assertIs(render(.099, camera=np.full_like(image, 95)), face)

    def test_clipped_photo_keeps_more_of_generated_contour(self):
        a, p, image, face, _ = dim_scene(0)
        x = int(a[0, 0])
        results = []
        for value in (.24, .241):
            shading = np.ones((33, 65), np.float32)
            shading[:, 18:47] = value
            with patch.object(ex, "_profile_measure", return_value=(.24, p)):
                refs = {0: ex._EyeShading(None, shading)}
                result = ex.profile_iris(None, image, face, a, (0, 1., .2, (.27, p)), refs)
            results.append(result)
        clipped, detailed = results
        self.assertGreater(clipped[52, x, 1], detailed[52, x, 1])
        self.assertLess(clipped[52, x, 1], face[52, x, 1])
        self.assertLess(np.abs(clipped.astype(int) - face).sum(),
                        np.abs(detailed.astype(int) - face).sum())

    def test_dark_photo_follows_live_gaze_and_reduces_pink_cast(self):
        for i in (0, 1):
            a, p, image, face, _ = dim_scene(i)
            x = int(a[i, 0])
            photo = shaded_reference(p, x, i)
            refs = ex.photo_irises(photo, p)
            self.assertIsNone(refs[i].iris)
            self.assertEqual(refs[i].dim.shape, (33, 65))
            self.assertFalse(np.shares_memory(refs[i].dim, photo))
            for scale in (1, 4):
                generated = face.repeat(scale, 0).repeat(scale, 1)
                saved = generated.copy()
                positions = []
                for dx in (-2, 0, 2):
                    camera = np.roll(image, dx, axis=1)
                    live = (i, 1., .2, (.27, p))
                    with patch.object(ex, "_profile_measure", return_value=(.24, p)):
                        out = ex.profile_iris(None, camera, generated, a, live, refs)
                    position, contrast = ex._iris_position(ex._eye_strip(out, p, i))
                    self.assertGreater(contrast, 20)
                    positions.append(position)
                    _, green, red = out[52*scale, x*scale].astype(int)
                    self.assertLess(red - green, 18)
                    outside = np.ones(out.shape[:2], bool)
                    outside[48*scale:57*scale, (x-8)*scale:(x+9)*scale] = False
                    np.testing.assert_array_equal(generated, saved)
                    np.testing.assert_array_equal(out[outside], saved[outside])
                self.assertTrue(positions[0] < positions[1] < positions[2])

    def test_no_photo_shading_on_blink_flat_light_or_existing_iris(self):
        a, p, image, face, _ = dim_scene(0)
        x = int(a[0, 0])
        photo = shaded_reference(p, x, 0)
        refs = ex.photo_irises(photo, p)
        pupil = face.copy()
        pupil[49:56, x-2:x+3] = 30
        self.assertIsNone(ex.photo_irises(np.full_like(photo, 68), p))
        for camera, target, opened, gap in (
            (image, face, .12, .24), (image, face, .21, .24),
            (image, face, .27, .07), (image, pupil, .27, .26),
            (np.full_like(image, 95), face, .27, .24),
            (image + 65, face, .27, .24),
        ):
            live = (0, 1., .2, (opened, p))
            with patch.object(ex, "_profile_measure", return_value=(gap, p)):
                out = ex.profile_iris(None, camera, target, a, live, refs)
            self.assertIs(out, target)

    def test_only_generated_luminance_changes_and_both_directions_work(self):
        for i in (0, 1):
            anchors, points, crop, face, retry = dim_scene(i)
            self.assertEqual(ex._profile_slit(crop, points, i), 0.)
            outputs = []
            for camera in (crop, crop + 14):
                saved = camera.copy()
                render = Mock(return_value=retry.copy())
                with patch.object(ex, "_profile_measure", side_effect=[(.08, points), (.27, points)]):
                    out = ex.recover_profile_eye(None, camera, face, anchors, (i, 1., .2, (.27, points)), render)
                render.assert_called_once()
                np.testing.assert_array_equal(camera, saved)
                np.testing.assert_array_equal(out[75:], face[75:])
                difference = out.astype(np.int16) - face
                self.assertGreater(np.abs(difference).max(), 5)
                self.assertLessEqual(np.ptp(difference, axis=2).max(), 1)
                outputs.append(out)
            np.testing.assert_array_equal(*outputs)

    def test_blinks_flat_shadows_and_conflicting_measurements_never_retry(self):
        a, p, image, face, _ = dim_scene(0)
        shut = p.copy()
        shut[ex._TOP[1]] = shut[ex._BOTTOM[1]]
        flat = np.full_like(image, 93)
        for crop, gap, mesh in ((image, .07, p), (image, .21, p), (image, .27, shut),
                                (flat, .27, p), (image + 65, .27, p)):
            render = Mock()
            with patch.object(ex, "_profile_measure") as measure:
                out = ex.recover_profile_eye(None, crop, face, a, (0, 1., .2, (gap, mesh)), render)
            self.assertIs(out, face)
            measure.assert_not_called()
            render.assert_not_called()

    def test_preserve_an_open_prediction_and_reject_a_displaced_pupil(self):
        a, p, image, face, retry = dim_scene(1)
        moved = p.copy()
        moved[473, 0] += 4
        for first, attempts in ((.22, 0), (.09, 1)):
            render = Mock(return_value=retry.copy())
            with patch.object(ex, "_profile_measure", side_effect=[(first, p), (.27, moved)]):
                out = ex.recover_profile_eye(None, image, face, a, (1, 1., .2, (.27, p)), render)
            self.assertIs(out, face)
            self.assertEqual(render.call_count, attempts)
