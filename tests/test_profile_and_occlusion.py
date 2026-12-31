"""Synthetic sensor and geometry cases. No external images, camera or network."""
from concurrent.futures import ThreadPoolExecutor
from unittest import TestCase
from unittest.mock import Mock, patch

import cv2
import numpy as np

from studio.occlusion import draw_foreground, foreground
from studio.profile import ProfileCheck, agree
from studio.swap import DetectionMiss, SwapEngine, _ARC, _NarrowEyes, _align, _reduce, _soft_alpha


class ProfileTests(TestCase):
    def setUp(self):
        self.fr = np.zeros((240, 240, 3), np.uint8)
        self.side = np.float32([[61, 51], [72, 52], [52, 72], [64, 92], [71, 93]]) * 2
        self.uncertain = self.side.copy()
        self.uncertain[[0, 3], 0] += 2
        self.engine = SwapEngine.__new__(SwapEngine)
        self.engine._live_side = 416
        self.engine._profile = Mock()
        self.engine._locate = Mock(return_value=self.uncertain)

    def test_accept_only_current_matching_profiles(self):
        mirror = self.side[[1, 0, 2, 4, 3]] * [-1, 1] + [240, 0]
        for p in (self.side, mirror):
            np.testing.assert_allclose(agree(p, p + [1, 1]), p + [0.5, 0.5])
            for wrong in (p + [14, 0], p[[1, 0, 2, 4, 3]], p[[0, 1, 2, 4, 3]],
                          p * np.nan, p * 0, _ARC, p[:3]):
                self.assertIsNone(agree(p, wrong))
        self.assertIsNone(agree(self.side, mirror))

    def test_rejected_pose_requires_agreement_and_new_alignment(self):
        with self.assertRaises(DetectionMiss):
            _align(self.fr, self.uncertain, 128)
        confirm = self.engine._profile.confirm
        for failure in (None, self.uncertain):
            confirm.return_value = failure
            with self.assertRaises(DetectionMiss):
                self.engine._live_alignment(self.fr)
        confirm.return_value = self.side
        points, crop, matrix = self.engine._live_alignment(self.fr)
        self.assertIs(points, self.side)
        self.assertEqual(crop.shape, (128, 128, 3))
        self.assertTrue(np.isfinite(matrix).all())
        self.engine._profile = None
        with self.assertRaises(DetectionMiss):
            self.engine._live_alignment(self.fr)

    def test_frontal_miss_multi_and_reference_do_not_consult_secondary(self):
        self.engine._locate.return_value = _ARC
        self.engine._live_alignment(self.fr)
        for err in (DetectionMiss("失检"), ValueError("多人")):
            self.engine._locate.side_effect = err
            with self.assertRaises(type(err)):
                self.engine._live_alignment(self.fr)
        self.engine._locate.side_effect = None
        self.engine._locate.return_value = self.uncertain
        with self.assertRaises(DetectionMiss):
            self.engine.set_source(self.fr)
        self.engine._profile.confirm.assert_not_called()

    def test_auxiliary_multi_is_immediate_cover_even_during_hold(self):
        model = ProfileCheck.__new__(ProfileCheck)
        model.detector = Mock()
        model.detector.detect.return_value = (None, np.ones((2, 15), np.float32))
        self.engine._profile = model
        self.engine._latent = object()
        self.assertIsNone(self.engine.process(self.fr))
        self.assertIn('多张', self.engine.status)
        self.assertFalse(self.engine.tracking_miss)
        for rejected in [None, np.zeros((1, 15)), np.full((1, 15), np.nan), np.ones((1, 15))]:
            model.detector.detect.return_value = (None, rejected)
            self.assertIsNone(model.confirm(self.fr, self.uncertain))

    def test_narrow_projection_is_only_a_hint_never_used_to_draw(self):
        hint = self.side.copy()
        hint[[0, 1], 0] = [129, 137]
        secondary = self.side.copy()
        secondary[[0, 1], 0] = [125, 141]
        for alternate in (None, self.side):
            self.engine._locate.side_effect = [_NarrowEyes(hint), secondary]
            self.engine._profile.confirm.return_value = alternate
            if alternate is None:
                with self.assertRaises(DetectionMiss):
                    self.engine._live_alignment(self.fr)
            else:
                pts, _, _ = self.engine._live_alignment(self.fr)
                self.assertIs(pts, self.side)
                self.assertIs(self.engine._profile.confirm.call_args.args[1], secondary)
        for secondary_error in (DetectionMiss("失检"), ValueError("多人"), _NarrowEyes(hint)):
            self.engine._locate.side_effect = [_NarrowEyes(hint), secondary_error]
            with self.assertRaises(type(secondary_error)):
                self.engine._live_alignment(self.fr)
        self.engine._locate.side_effect = [_NarrowEyes(hint), secondary + [18, 0]]
        with self.assertRaises(DetectionMiss):
            self.engine._live_alignment(self.fr)

    def test_collapsed_eye_pair_needs_a_tighter_independent_fit(self):
        # A steep turn at the lower edge. The live eye pair has collapsed
        # around its centre, the full-field inset can separate it again.
        fr = np.full((720, 1280, 3), 105, np.uint8)
        hint = np.float32([[496, 537], [502, 537], [463, 586], [499, 635], [503, 635]])
        inset = np.float32([[492, 534], [514, 536], [466, 584], [490, 638], [505, 638]])
        final = np.float32([[487, 537], [511, 539], [466, 583], [488, 634], [504, 635]])
        for flipped in (False, True):
            def orient(p):
                if not flipped:
                    return p
                return p[[1, 0, 2, 4, 3]] * [-1, 1] + [1279, 0]

            def attempt(proposal, confirmed):
                self.engine._locate.side_effect = [_NarrowEyes(orient(hint)), proposal.copy()]
                self.engine._profile.confirm.return_value = confirmed
                return self.engine._locate_live(fr)

            result = orient(final)
            self.assertIs(attempt(inset, result)[0], result)
            for bad in (None, final + [4, 0], final - [3, 0], final[[1, 0, 2, 3, 4]]):
                with self.assertRaises(DetectionMiss):
                    attempt(inset, None if bad is None else orient(bad))
            for index in (0, 1, 2, 3, 4):
                shifted = inset.copy()
                shifted[index, 0] += 18
                with self.assertRaises(DetectionMiss):
                    attempt(shifted, result)

    def test_accelerated_miss_checks_raw_obstruction_and_second_person_before_hold(self):
        view = np.full((720, 1280, 3), 155, np.uint8)
        frame = view.copy()
        frame[227:273, 387:433] = 20
        profile = np.float32([[390, 250], [410, 250], [370, 295], [392, 350], [408, 350]])
        narrow = profile.copy()
        narrow[:2, 0] = (399, 407)
        self.engine._inset_alignment = Mock(side_effect=DetectionMiss("不稳定"))
        self.engine._profile.confirm.return_value = None
        veto = self.engine._profile.reject_multiple
        for hint in (profile, _NarrowEyes(narrow)):
            self.engine._locate.side_effect = [hint] * 3
            veto.reset_mock()
            with self.assertRaisesRegex(ValueError, "遮挡"):
                self.engine._live_alignment(frame, view=view)
            veto.assert_not_called()
            veto.side_effect = ValueError("多人")
            with self.assertRaisesRegex(ValueError, "多人"):
                self.engine._live_alignment(view, view=view)
            veto.assert_called_once_with(view, small_background=True)
            veto.side_effect = None
            with self.assertRaises(DetectionMiss):
                self.engine._live_alignment(view, view=view)

    def test_shifted_grid_needs_a_fresh_confirmation_and_valid_alignment(self):
        self.engine._locate.side_effect = [self.uncertain, self.side]
        check = self.engine._profile.confirm
        check.side_effect = [self.uncertain, self.side]
        points, _, _ = self.engine._inset_alignment(self.fr, self.side)
        self.assertIs(points, self.side)
        self.assertEqual([c.kwargs["phase"] for c in self.engine._locate.call_args_list], [0, 8])
        self.assertEqual(check.call_count, 2)
        self.assertIs(check.call_args.args[1], self.side)

    def test_shifted_grid_never_uses_narrow_landmarks_to_render(self):
        narrow = self.side.copy()
        narrow[[0, 1], 0] = [129, 137]
        self.engine._locate.side_effect = [_NarrowEyes(narrow), self.side]
        check = self.engine._profile.confirm
        check.return_value = self.side
        points, _, _ = self.engine._inset_alignment(self.fr, self.side)
        self.assertIs(points, self.side)
        check.assert_called_once()
        self.assertIs(check.call_args.args[1], self.side)
        for rejected in (narrow + [14, 0], narrow[[1, 0, 2, 3, 4]]):
            self.engine._locate.reset_mock()
            self.engine._locate.side_effect = [_NarrowEyes(rejected)]
            with self.assertRaises(_NarrowEyes):
                self.engine._inset_alignment(self.fr, self.side)
            self.engine._locate.assert_called_once()

    def test_shift_cannot_retry_a_miss_disagreement_or_multi_face_frame(self):
        for err in (DetectionMiss("失检"), ValueError("多人")):
            for stage in (0, 1):
                self.engine._locate.reset_mock()
                self.engine._locate.side_effect = [self.uncertain] * stage + [err]
                self.engine._profile.confirm.return_value = self.uncertain
                with self.assertRaisesRegex(type(err), str(err)):
                    self.engine._inset_alignment(self.fr, self.side)
                self.assertEqual(self.engine._locate.call_count, 1 + stage)
        self.engine._locate.reset_mock()
        self.engine._locate.side_effect = [self.side]
        self.engine._profile.confirm.return_value = None
        with self.assertRaises(DetectionMiss):
            self.engine._inset_alignment(self.fr, self.side)
        self.engine._locate.assert_called_once()

    def test_tiny_or_crossed_hints_and_disagreeing_results_are_rejected(self):
        self.engine._profile.confirm.return_value = self.side + [16, 0]
        self.engine._locate.return_value = self.side
        with self.assertRaises(DetectionMiss):
            self.engine._inset_alignment(self.fr, self.side)
        self.engine._locate.reset_mock()
        for hint in (self.side * 0.4, self.side[[1, 0, 2, 3, 4]], self.side[[0, 1, 2, 4, 3]]):
            with self.assertRaises(DetectionMiss):
                self.engine._inset_alignment(self.fr, hint)
        self.engine._locate.assert_not_called()

    def test_parallel_profile_confirmation_preserves_input_and_multi_face_veto(self):
        frame = np.random.default_rng(53).integers(0, 256, (720, 1280, 3), np.uint8)
        before = frame.copy()
        model = ProfileCheck.__new__(ProfileCheck)
        model.detector = Mock()
        model.detector.detect.return_value = (None, np.ones((2, 15), np.float32))
        with ThreadPoolExecutor(2) as pool:
            for workers in (None, pool):
                with self.assertRaisesRegex(ValueError, '多张'):
                    model.confirm(frame, self.uncertain, workers=workers)
        first, second = model.detector.detect.call_args_list
        np.testing.assert_array_equal(first.args[0], second.args[0])
        np.testing.assert_array_equal(frame, before)

    def test_six_way_resize_is_exact_across_high_contrast_seams(self):
        # Exercise the larger pool even on a two-core CI runner.
        y, x = np.indices((720, 1280), dtype=np.uint16)
        frame = np.stack((y % 2, x % 2, (x + y) % 2), axis=2).astype(np.uint8) * 255
        with patch("studio.profile._RESIZE_STRIPS", 6), ThreadPoolExecutor(5) as workers:
            for size in ((416, 234), (356, 200), (359, 202), (354, 199)):
                expected = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
                np.testing.assert_array_equal(_reduce(frame, *size, workers), expected)

    def test_fractional_area_resize_matches_full_frame_even_at_joins(self):
        rng = np.random.default_rng(2)
        with ThreadPoolExecutor(2) as workers:
            for w, h, rw, rh in [(1280, 720, 416, 234), (1920, 1080, 416, 234),
                                 (1280, 720, 320, 180), (720, 1280, 234, 416), (1280, 719, 416, 234),
                                 (1280, 720, 344, 193), (1280, 720, 346, 194),
                                 (1280, 720, 349, 196), (1280, 720, 351, 197)]:
                frame = rng.integers(0, 256, (h, w, 3), np.uint8)
                expected = cv2.resize(frame, (rw, rh), interpolation=cv2.INTER_AREA)
                for pool in (workers, None):
                    np.testing.assert_array_equal(_reduce(frame, rw, rh, pool), expected)


class ForegroundTests(TestCase):
    def setUp(self):
        self.photo = np.random.default_rng(21).integers(50, 240, (128, 128, 3), np.uint8)

    def test_flat_card_restores_only_average_colour_at_both_resolutions(self):
        self.photo[83:99, :80] = [167, 105, 35]
        self.photo[90, 55] = [170, 104, 34]
        obj = foreground(self.photo, _soft_alpha())
        self.assertIsNotNone(obj)
        for scale in (1, 4):
            fake = np.full((128 * scale, 128 * scale, 3), 77, np.uint8)
            result = draw_foreground(fake, obj)
            np.testing.assert_array_equal(result[90 * scale, 55 * scale], [167, 105, 35])
            np.testing.assert_array_equal(result[:70 * scale], fake[:70 * scale])
            self.assertTrue((fake == 77).all())

    def test_ordinary_skin_and_stray_patches_are_not_cards(self):
        self.assertIsNone(foreground(self.photo, _soft_alpha()))
        self.photo[83:99, :80] = [116, 151, 172]
        self.assertIsNone(foreground(self.photo, _soft_alpha()))
        self.photo[83:99, 44:74] = [167, 105, 35]
        self.assertIsNone(foreground(self.photo, _soft_alpha()))
        self.assertIsNone(foreground(np.full_like(self.photo, 100), _soft_alpha()))

    def test_heavy_block_is_not_treated_as_a_brief_focus_loss(self):
        engine = SwapEngine.__new__(SwapEngine)
        engine._live_side, engine._latent, engine._swapper = 416, object(), Mock()
        engine._locate = Mock(return_value=_ARC + [8, 0])
        for region, colour in [(np.s_[78:, 40:92], [209, 223, 233]),
                               (np.s_[:, 20:48], [40, 43, 52]),
                               (np.s_[60:110, 20:105], [196, 178, 108])]:
            image = self.photo.copy()
            image[region] = colour
            self.assertIsNone(engine.process(image))
            self.assertIn('遮挡', engine.status)
            self.assertFalse(engine.tracking_miss)
            self.assertIsNone(engine._registration)
        engine._swapper.run.assert_not_called()


class LipTests(TestCase):
    def setUp(self):
        self.anchors = np.float32([[61, 51], [72, 52], [52, 72], [62, 93], [72, 93]])
        self.crop = np.full((128, 128, 3), (151, 165, 187), np.uint8)
        self.crop[90:97, 54:72] = (113, 121, 164)
        self.face = np.full_like(self.crop, (118, 124, 161))
        self.face[92:96, 56:62] = (207, 205, 210)

    def test_bright_gap_is_softened_on_both_sides_only_on_generated_lip(self):
        from studio.swap import _profile_lip
        for scale in (1, 4):
            for reverse in (False, True):
                f, c, p = self.face, self.crop, self.anchors
                if reverse:
                    f, c = cv2.flip(f, 1), cv2.flip(c, 1)
                    p = p[[1, 0, 2, 4, 3]] * [-1, 1] + [127, 0]
                generated = cv2.resize(f, (128 * scale, 128 * scale))
                actual = _profile_lip(generated, c, p)
                x = 127 - 59 if reverse else 59
                self.assertLess(int(actual[94 * scale, x * scale, 0]), 185)
                np.testing.assert_array_equal(generated[:84 * scale], actual[:84 * scale])
                np.testing.assert_array_equal(generated[104 * scale:], actual[104 * scale:])

    def test_teeth_dark_opening_and_frontal_views_are_unchanged(self):
        from studio.swap import _profile_lip
        for colour in [(242, 242, 242), (11, 12, 40), (89, 89, 89)]:
            image = self.crop.copy()
            image[91:96, 60:64] = colour
            self.assertIs(_profile_lip(self.face, image, self.anchors), self.face)
        self.assertIs(_profile_lip(self.face, self.crop, _ARC + [8, 0]), self.face)

    def test_fractional_motion_past_a_single_highlight_never_flashes_the_whole_lip(self):
        from studio.profile_render import _profile_lip
        for scale in (1, 4):
            for mirror in (False, True):
                for dot in (12, 230):
                    source = self.crop.copy()
                    source[93, 66] = dot
                    points = self.anchors.astype(np.float64)
                    generated = cv2.resize(self.face, (128 * scale, 128 * scale))
                    if mirror:
                        points = points[[1, 0, 2, 4, 3]]
                        points[:, 0] = 127 - points[:, 0]
                        source, generated = cv2.flip(source, 1), cv2.flip(generated, 1)
                    prior = None
                    for x in np.arange(61.15, 62.32, .02):
                        points[4 if mirror else 3, 0] = 127 - x if mirror else x
                        result = _profile_lip(generated, source, points, (.76, .83))
                        if prior is not None:
                            self.assertLessEqual(cv2.norm(result, prior, cv2.NORM_INF), 5)
                        prior = result

    def test_photo_limits_dark_extension_into_a_closed_lip_not_open_mouth(self):
        from studio.profile_render import _profile_lip
        face = self.face.copy()
        face[:, 63:67] = (80, 84, 119)
        legacy = _profile_lip(face, self.crop, self.anchors)
        protected = _profile_lip(face, self.crop, self.anchors, (.84, .87))
        self.assertGreater(int(protected[94, 59, 0]), int(legacy[94, 59, 0]))
        for tone in (12, 240):
            source = self.crop.copy()
            source[91:95, 62:65] = tone
            self.assertIs(_profile_lip(face, source, self.anchors, (.84, .87)), face)

    def test_returning_from_profile_only_softens_an_isolated_closed_lip_glint(self):
        from studio.profile_render import _profile_lip
        pts = self.anchors.copy()
        pts[:2, 0] = [54, 79]
        frame = np.full_like(self.face, (118, 124, 161))
        frame[91:94, 65:68] = (150, 155, 180)
        for scale in (1, 4):
            for flip in (False, True):
                src = self.crop.copy()
                f = cv2.resize(frame, (128*scale, 128*scale), interpolation=cv2.INTER_NEAREST)
                p = pts
                if flip:
                    src, f = cv2.flip(src, 1), cv2.flip(f, 1)
                    p = pts[[1, 0, 2, 4, 3]] * [-1, 1] + [127, 0]
                x = (127-66 if flip else 66)*scale
                fixed = _profile_lip(f, src, p)
                self.assertLess(fixed[92*scale, x, 1], 145)
                np.testing.assert_array_equal(fixed[:89*scale], f[:89*scale])
                # A real tooth or mouth opening must disable the repair.
                for value in (230, 12):
                    src[91:94, 60:67] = value
                    self.assertIs(_profile_lip(f, src, p), f)


class ProfileDetailTests(TestCase):
    def test_closed_crease_only_fades_where_it_overruns_a_lighter_cheek(self):
        from studio.profile_render import _profile_corner
        points = np.float32([[58, 53], [71, 53], [48, 72], [61, 93], [70, 93]])
        face = np.full((128, 128, 3), 110, np.uint8)
        face[91:95, 67:75] = (54, 58, 85)
        crop = np.full_like(face, (86, 96, 123))
        crop[91:95, 60:71] = (63, 70, 99)
        tone = (.75, .82)
        for scale in (1, 4):
            for mirror in (False, True):
                def orient(a):
                    return cv2.flip(a, 1) if mirror else a

                p = points if not mirror else points[[1, 0, 2, 4, 3]] * [-1, 1] + [127, 0]
                f = cv2.resize(orient(face), (128 * scale,) * 2, interpolation=cv2.INTER_NEAREST)

                def render(live, color=tone):
                    return orient(_profile_corner(f, p, color, crop=orient(live)))

                dim = crop.copy()
                dim[92:95, 72:75] = (49, 52, 75)
                fixed, shaded = render(crop), render(dim)
                y, x = 93 * scale, 73 * scale
                self.assertGreater(int(fixed[y, x, 1]), int(shaded[y, x, 1]) + 3)
                self.assertLessEqual(int(fixed[y, x, 1]), int(shaded[y, x, 1]) + 8)
                np.testing.assert_array_equal(fixed[:, :67*scale], shaded[:, :67*scale])
                np.testing.assert_array_equal(fixed[:, 77*scale:], shaded[:, 77*scale:])
                dark = (.41, .46)
                np.testing.assert_array_equal(render(crop, dark), render(dim, dark))
                for value in (12, 224):
                    opened = crop.copy()
                    opened[92:95, 63:69] = value
                    np.testing.assert_array_equal(render(opened), orient(_profile_corner(f, p, tone)))

    def test_foreshortened_corner_relief_requires_closed_lips_and_photo(self):
        from studio.profile_render import _profile_corner
        anchors = np.float32([[60, 53], [70, 53], [50, 72], [62, 93], [70, 93]])
        crop = np.full((128, 128, 3), (134, 145, 177), np.uint8)
        crop[88:99, 60:73] = (108, 115, 151)
        face = np.full_like(crop, 150)
        face[91:94, 63:73] = (72, 76, 100)
        face[94:96, 63:71] = 16
        tone = (.79, .82)
        for scale in (1, 4):
            for mirrored in (True, False):
                p, f, c = anchors, face, crop
                if mirrored:
                    p = anchors[[1, 0, 2, 4, 3]] * [-1, 1] + [127, 0]
                    f, c = cv2.flip(face, 1), cv2.flip(crop, 1)
                f = cv2.resize(f, (128 * scale,) * 2, interpolation=cv2.INTER_NEAREST)
                base = _profile_corner(f, p, tone)
                fixed = _profile_corner(f, p, tone, crop=c)
                self.assertGreater(cv2.norm(base, fixed, cv2.NORM_INF), 4)
                np.testing.assert_array_equal(fixed[94*scale:96*scale], base[94*scale:96*scale])
                for value in (8, 224):
                    opened = c.copy()
                    opened[92:95, 60:69] = value
                    np.testing.assert_array_equal(_profile_corner(f, p, tone, crop=opened), base)
                np.testing.assert_array_equal(_profile_corner(f, p, crop=c), base)

    def test_reference_guides_visible_profile_shade_but_not_the_cavity(self):
        from studio.profile_render import _profile_corner
        points = np.float32([[52, 51], [69, 50], [77, 72], [54, 93], [68, 93]])
        face = np.full((128, 128, 3), 128, np.uint8)
        face[90:95, 56:70] = 72
        face[94:97, 57:69] = 18
        face[90:93, 62:64] = 167
        baseline = _profile_corner(face, points)
        out = _profile_corner(face, points, (.78, .86))
        self.assertGreater(out[92, 60, 1], baseline[92, 60, 1])
        np.testing.assert_array_equal(out[90:93, 62:64], baseline[90:93, 62:64])
        np.testing.assert_array_equal(out[:, 64:], baseline[:, 64:])
        np.testing.assert_array_equal(out[94:97, 57:69], baseline[94:97, 57:69])
        np.testing.assert_array_equal(_profile_corner(face, points, (.45, .5)), baseline)
        points[4, 0] = 62
        np.testing.assert_array_equal(_profile_corner(face, points, (.78, .86)),
                                      _profile_corner(face, points))

    def test_only_the_visible_corner_lifts_without_exposing_the_cavity(self):
        from studio.profile_render import _profile_corner
        points = np.float32([[52, 51], [69, 50], [77, 72], [54, 93], [68, 93]])
        face = np.full((128, 128, 3), 135, np.uint8)
        face[91:95, 55:59] = 75
        face[93:95, 58:67] = 15
        face[91:93, 59:66] = 207
        face[91:95, 67:70] = 75
        for scale in (1, 4):
            for mirror in (False, True):
                p = points if not mirror else points[[1, 0, 2, 4, 3]] * [-1, 1] + [127, 0]
                f = cv2.resize(face, (128*scale, 128*scale), interpolation=cv2.INTER_NEAREST)
                if mirror:
                    f = cv2.flip(f, 1)
                saved = f.copy()
                out = _profile_corner(f, p)
                np.testing.assert_array_equal(saved, f)
                if mirror:
                    out = cv2.flip(out, 1)
                reduced = cv2.resize(out, (128, 128), interpolation=cv2.INTER_AREA)
                self.assertTrue(85 <= reduced[92, 57, 0] <= 94)
                np.testing.assert_array_equal(reduced[:, 59:], face[:, 59:])
                np.testing.assert_array_equal(reduced[:90], face[:90])
                self.assertIs(_profile_corner(f, _ARC + [8, 0]), f)

    def test_far_brow_and_lash_only_on_a_verified_silhouette(self):
        from studio.profile_render import _far_eye
        for span, line, x in ((12, 39, 70), (25, 53, 70)):
            pts = np.float32([[67-span, 52], [67, 52], [79, 72], [53, 92], [68, 93]])
            crop = np.full((128, 128, 3), 126, np.uint8)
            crop[:, 72:] = 195
            image = crop.copy()
            image[line:line+2, x-1:x+2] = 54
            image[41:45, 37:59] = 50
            image[49:56, 37:59] = 41
            for scale in (1, 4):
                face = cv2.resize(image, (128*scale,)*2, interpolation=cv2.INTER_NEAREST)
                original = face.copy()
                out = _far_eye(face, crop, pts)
                self.assertGreater(out[line*scale, x*scale, 0], 60)
                np.testing.assert_array_equal(face, original)
                np.testing.assert_array_equal(out[:, :60*scale], face[:, :60*scale])
                np.testing.assert_array_equal(out[64*scale:], face[64*scale:])
                mirrored = pts[[1, 0, 2, 4, 3]] * [-1, 1] + [127, 0]
                other = _far_eye(cv2.flip(face, 1), cv2.flip(crop, 1), mirrored)
                np.testing.assert_allclose(cv2.flip(other, 1), out, atol=1)
                for live in (np.full_like(crop, 161), np.random.default_rng(12).integers(
                        0, 256, crop.shape, dtype=np.uint8)):
                    np.testing.assert_array_equal(_far_eye(face, live, pts), face)
                self.assertIs(_far_eye(face, crop, _ARC + [8, 0]), face)


class ReplayTests(TestCase):
    def test_motion_errors_exclude_gaps_unmeasured_frames_and_held_output(self):
        from tools.check_turns import motion_errors
        a = [0.35, 0.05, 0.31, 0.06]
        b = [0.32, 0.20, 0.30, 0.18]
        c = [0.32, 0.20, 0.28, 0.21]
        self.assertEqual(motion_errors(["new", "new"], [a, b]), dict(pairs=1, eye=0.02, mouth=0.03))
        self.assertEqual(motion_errors(["new", "new"], [a, c]), dict(pairs=1, eye=0, mouth=0))
        for state in ("hold", "cover", "confirm", "new"):
            rows = [a, None, b] if state == "new" else [a, b]
            self.assertEqual(motion_errors(["new", state, "new"], rows),
                             dict(pairs=0, eye=None, mouth=None))
        with self.assertRaises(ValueError):
            motion_errors(["new"], [])

    def test_new_model_frames_and_visible_card_transitions_are_distinct(self):
        from tools.check_turns import summarize
        self.assertEqual(
            summarize(["new", "hold", "cover", "cover", "confirm", "new", "new"]),
            dict(frames=7, new=3, held=1, covered=2, confirming=1, longest_gap=4, switches=2),
        )


class OutlineTests(TestCase):
    def test_full_width_eye_cover_and_tall_solid_shape_pause(self):
        for rect, shade in [(np.s_[39:65, :], (52, 52, 52)),
                            (np.s_[20:116, 54:74], (126, 155, 198)),
                            (np.s_[:76, :], (80, 80, 80))]:
            live = np.random.default_rng(22).integers(110, 220, (128, 128, 3), np.uint8)
            live[rect] = shade
            with self.assertRaisesRegex(ValueError, "遮挡"):
                foreground(live, _soft_alpha())

    def test_only_the_exterior_of_a_profile_is_treated_as_background(self):
        from studio.profile_render import _profile_edge
        anchors = np.float32([[61, 51], [72, 52], [52, 72], [62, 93], [72, 93]])
        crop = np.full((128, 128, 3), 225, np.uint8)
        crop[:, 62:] = [120, 155, 180]
        face = crop.copy()
        face[46:56, 54:61] = [177, 182, 190]
        for mirrored in (False, True):
            if mirrored:
                crop, face = cv2.flip(crop, 1), cv2.flip(face, 1)
                anchors = anchors[[1, 0, 2, 4, 3]] * [-1, 1] + [127, 0]
            result = _profile_edge(face, crop, anchors)
            self.assertGreater(result[49, 69 if mirrored else 58, 0], 210)
            visible = np.s_[:, :64] if mirrored else np.s_[:, 64:]
            np.testing.assert_array_equal(result[visible], face[visible])
            self.assertIs(_profile_edge(face, crop, _ARC + [8, 0]), face)


class ProfileShadowTests(TestCase):
    def setUp(self):
        self.anchors = np.float32([[61, 51], [72, 52], [52, 70], [62, 93], [72, 93]])
        self.crop = np.full((128, 128, 3), 210, np.uint8)
        self.crop[:, 56:] = (151, 165, 187)
        self.face = np.full_like(self.crop, 198)
        self.face[75:94, 56] = 153

    def test_only_vertical_streak_below_nostril_changes(self):
        from studio.profile_render import _profile_shadow
        for scale in (1, 4):
            for reverse in (False, True):
                face, crop, p = self.face, self.crop, self.anchors
                if reverse:
                    face, crop = cv2.flip(face, 1), cv2.flip(crop, 1)
                    p = p[[1, 0, 2, 4, 3]] * [-1, 1] + [127, 0]
                source = cv2.resize(face, (128 * scale,) * 2, interpolation=cv2.INTER_NEAREST)
                before = source.copy()
                result = _profile_shadow(source, crop, p)
                np.testing.assert_array_equal(source, before)
                y, x = np.nonzero(np.any(result != source, axis=2))
                self.assertTrue(len(x))
                self.assertTrue(np.all(x // scale == (71 if reverse else 56)))
                # Linear upsampling spreads the edge by up to half a pixel.
                self.assertGreater(y.min() / scale, 78)
                self.assertLess(y.max() / scale, 88.5)
                self.assertLessEqual(cv2.norm(source, result, cv2.NORM_INF), 22)

    def test_keep_broad_shadows_isolated_dots_and_textured_background(self):
        from studio.profile_render import _profile_shadow
        varied = self.crop.copy()
        varied[:, :50:2] = 80
        self.assertIs(_profile_shadow(self.face, varied, self.anchors), self.face)
        self.assertIs(_profile_shadow(self.face, self.crop, _ARC + [8, 0]), self.face)
        for region in (np.s_[80:87, 53:59], np.s_[82, 56]):
            face = np.full_like(self.face, 198)
            face[region] = 124
            self.assertIs(_profile_shadow(face, self.crop, self.anchors), face)
