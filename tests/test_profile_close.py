# SPDX-License-Identifier: AGPL-3.0-only
"""Synthetic profile lips. Only the mesh network outputs are stubbed."""
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import cv2
import numpy as np

from studio.expression import profile_close
from studio.motion import ProfileSeam


def scene(scale=1, mirror=False):
    anchors = np.float32([[56, 52], [72, 52], [82, 71], [57, 92], [70, 92]])
    live = np.full((128, 128, 3), (104, 126, 158), np.uint8)
    live[87:98, 56:72] = (92, 103, 145)
    live[92, 57:71] = (78, 84, 125)
    face = live.copy()
    face[85:100, 57:74] = (81, 87, 146)
    face[89:95, 59:74] = (21, 24, 39)
    face[:, 74:] = (215, 219, 224)
    face[::2, 87:] = (102, 142, 158)
    if mirror:
        anchors = anchors[[1, 0, 2, 4, 3]]
        anchors[:, 0] = 127 - anchors[:, 0]
        live, face = cv2.flip(live, 1), cv2.flip(face, 1)
    if scale != 1:
        face = cv2.resize(face, (128*scale,)*2, interpolation=cv2.INTER_NEAREST)
    return anchors, live, face


def mesh(gap=0., y=92., score=10., change=None):
    points = np.zeros((478, 3), np.float32)
    points[[0, 17], :2] = [(63.5, y-7), (63.5, y+7)]
    points[[61, 291], :2] = [(47, y), (80, y)]
    points[[13, 14], :2] = [(63.5, y - gap / 2), (63.5, y + gap / 2)]
    if change:
        landmark, coordinate, value = change
        points[landmark, coordinate] = value
    points[:, :2] = (points[:, :2] + .5) * 2
    return points.reshape(1, 1, 1, -1), np.float32([score])


def predict(live, face, anchors, *estimates, history=None):
    net = Mock()
    net.run.side_effect = estimates
    return profile_close(net, live, face, anchors, history=history)


class ProfileCloseTests(TestCase):
    def test_false_teeth_on_a_closed_profile_even_if_the_mesh_spans_both_lips(self):
        for scale in (1, 4):
            for mirror in (False, True):
                for row in (91, 93):
                    with self.subTest(scale=scale, mirror=mirror, row=row):
                        anchors, live, face = scene(mirror=mirror)
                        start = 55 if mirror else 62
                        face[face[..., 1] == 24] = (81, 87, 146)
                        face[row:row+3, start:start+10] = (174, 181, 196)
                        big = cv2.resize(face, (128*scale,)*2, interpolation=cv2.INTER_NEAREST)
                        saved = big.copy()
                        state = ProfileSeam(None)
                        out = predict(live, big, anchors, mesh(.3), mesh(13, y=94.), history=state)
                        self.assertIsNotNone(state.sample)
                        self.assertGreater(state.sample[-1], .9)
                        small = cv2.resize(out, (128, 128), interpolation=cv2.INTER_AREA)
                        strip = small[89:96, start+2:start+8, 1]
                        self.assertLess(np.percentile(strip, 95), 135)
                        np.testing.assert_array_equal(out[:70*scale], saved[:70*scale])
                        np.testing.assert_array_equal(big, saved)

    def test_big_gap_needs_both_a_closed_camera_and_pale_band_between_warm_lips(self):
        anchors, live, face = scene()
        for camera, width, colour, opening, gap in (
            (None, 2, (164, 181, 194), .4, 13.),
            (None, 9, (149, 168, 229), .4, 13.),
            (None, 9, (164, 181, 194), 5., 13.),
            (None, 9, (164, 181, 194), .4, 17.),
            ((174, 190, 199), 9, (164, 181, 194), .4, 13.),
            ((17, 23, 52), 9, (164, 181, 194), .4, 13.),
        ):
            with self.subTest(camera=camera, width=width, colour=colour, opening=opening, gap=gap):
                current, rendered = live.copy(), face.copy()
                if camera is not None:
                    current[91:94, 61:69] = camera
                rendered[89:95, 59:74] = (81, 87, 146)
                rendered[91:94, 63:63+width] = colour
                state = ProfileSeam(None)
                out = predict(current, rendered, anchors, mesh(opening), mesh(gap), history=state)
                self.assertIsNone(state.sample)
                np.testing.assert_array_equal(rendered, out)

    def test_bright_profile_requires_a_narrow_crease_and_outer_lip_confirmation(self):
        anchors, live, face = scene()
        anchors[1, 0] = 69
        live[88:97, 60:70] = (101, 125, 157)
        live[91:93, 60:70] = (66, 77, 112)
        teeth = face.copy()
        teeth[89:95, 59:74] = (81, 87, 146)
        teeth[91:94, 63:72] = (164, 181, 194)
        still = ProfileSeam(None)
        out = predict(live, teeth, anchors, mesh(1.), mesh(9.), history=still)
        self.assertIsNotNone(still.sample)
        self.assertLess(out[92, 66, 1], 130)
        # A new opening overrides any history, even with a stationary head.
        for width, colour, gap, rendered in (
            (2, (66, 77, 112), 3., teeth),
            (2, (66, 77, 112), 1., face),
            (5, (66, 77, 112), 1., teeth),
            (5, (78, 89, 124), 1., teeth),
            (2, (92, 92, 94), 1., teeth),
            (2, (190, 196, 209), 1., teeth),
            (2, (13, 16, 46), 1., teeth),
        ):
            with self.subTest(width=width, colour=colour, gap=gap):
                camera = live.copy()
                camera[91:91+width, 60:70] = colour
                state = ProfileSeam(SimpleNamespace(rigid=1., seam=still.sample))
                current = predict(camera, rendered, anchors, mesh(gap), mesh(9.), history=state)
                self.assertIsNone(state.sample)
                np.testing.assert_array_equal(current, rendered)

    def test_bright_crease_survives_a_turn_without_a_cut_at_the_profile_boundary(self):
        anchors, live, face = scene()
        live[88:97, 60:70] = (101, 125, 157)
        live[91:93, 60:70] = (66, 77, 112)
        face[89:95, 59:74] = (81, 87, 146)
        face[91:94, 63:72] = (164, 181, 194)
        levels = []
        for span in range(13, 31):
            anchors[:2, 0] = [64 - span / 2, 64 + span / 2]
            result = predict(live, face, anchors, mesh(1.), mesh(9.))
            levels.append(float(result[91:94, 65:70, 1].mean()))
        self.assertLess(max(levels[:11]), 100)
        self.assertLess(max(abs(np.diff(levels))), 40)
        self.assertEqual(levels[-1], 181)

    def test_stationary_seam_needs_independent_evidence_in_this_frame(self):
        for mirror in (False, True):
            anchors, live, face = scene(mirror=mirror)
            first = ProfileSeam(None)
            predict(live, face, anchors, mesh(.6), mesh(6), history=first)
            self.assertIsNotNone(first.sample)
            previous = SimpleNamespace(rigid=1., seam=first.sample,
                                       gray=cv2.cvtColor(live, cv2.COLOR_BGR2GRAY))
            state = ProfileSeam(previous)
            # Identical pixels, but the first reflected view drifted from
            # 0.6 to 2.9 px. A neighboring sample still sees closure.
            fixed = predict(live, face, anchors, mesh(2.9), mesh(1.1), mesh(6), history=state)
            self.assertGreater(state.sample[-1], .9)
            uncertain = ProfileSeam(previous)
            plain = predict(live, face, anchors, mesh(2.9), mesh(2.8), mesh(6), history=uncertain)
            self.assertLess(uncertain.sample[-1], .2)
            self.assertFalse(np.array_equal(fixed, plain))
            for invalid in (mesh(1., score=0.), mesh(1., y=96.)):
                no_match = ProfileSeam(previous)
                same = predict(live, face, anchors, mesh(2.9), invalid, mesh(6), history=no_match)
                np.testing.assert_array_equal(same, plain)

    def test_motion_or_speech_cannot_reuse_a_prior_closure(self):
        anchors, live, face = scene()
        first = ProfileSeam(None)
        predict(live, face, anchors, mesh(.6), mesh(6), history=first)
        gray = cv2.cvtColor(live, cv2.COLOR_BGR2GRAY)
        moved = gray.copy()
        moved[92, 66] -= 18
        for previous, rigid, opened in ((moved, 1., 2.9), (gray + 4, 1., 2.9),
                                        (gray, .1, 2.9), (gray, 1., 3.)):
            history = ProfileSeam(SimpleNamespace(rigid=rigid, seam=first.sample, gray=previous))
            expected = predict(live, face, anchors, mesh(opened), mesh(6))
            result = predict(live, face, anchors, mesh(opened), mesh(6), history=history)
            np.testing.assert_array_equal(result, expected)

    def test_new_speech_is_not_overridden_by_the_last_closed_frame(self):
        for mirror in (False, True):
            anchors, live, face = scene(mirror=mirror)
            for sequence in ((1.7, 3.), (1.7, 2.1, 2.4, 2.7, 2.95, 3., 3., 3.1)):
                previous = None
                for gap in sequence:
                    with self.subTest(mirror=mirror, gap=gap):
                        current = ProfileSeam(previous)
                        raw = ProfileSeam(None)
                        out = predict(live, face, anchors, mesh(gap), mesh(6.), history=current)
                        fresh = predict(live, face, anchors, mesh(gap), mesh(6.), history=raw)
                        if raw.sample is None:
                            self.assertIsNone(current.sample)
                        else:
                            self.assertLessEqual(current.sample[-1], raw.sample[-1] + 1e-6)
                        if gap >= 3.:
                            np.testing.assert_array_equal(out, fresh)
                        previous = SimpleNamespace(rigid=1., seam=current.sample)

    def test_failed_warp_never_becomes_a_reference(self):
        anchors, live, face = scene()
        current = ProfileSeam(None)
        with patch("studio.expression._meet_lips", side_effect=ValueError("warp")):
            with self.assertRaisesRegex(ValueError, "warp"):
                predict(live, face, anchors, mesh(.2), mesh(6.), history=current)
        self.assertIsNone(current.sample)

    def test_opposite_subpixel_errors_do_not_switch_a_still_seam_off(self):
        anchors, live, face = scene()
        first = ProfileSeam(None)
        predict(live, face, anchors, mesh(1.79), mesh(4.54), history=first)
        history = ProfileSeam(SimpleNamespace(rigid=1., seam=first.sample))
        predict(live, face, anchors, mesh(2.39), mesh(4.28), history=history)
        # The reflected meshes moved towards one another while the live
        # pixels stayed still. Avoid both a hard cut and a frozen mouth.
        self.assertGreater(history.sample[-1], .40)
        self.assertLess(history.sample[-1], first.sample[-1])

    def test_marginal_gap_does_not_flash_off_during_continuous_closure(self):
        anchors, live, face = scene()
        first = ProfileSeam(None)
        predict(live, face, anchors, mesh(.2), mesh(5.), history=first)
        self.assertIsNotNone(first.sample)
        for rigid, gap, expected in ((1., 2.69, True), (.1, 2.69, False), (1., 2.4, False)):
            history = ProfileSeam(SimpleNamespace(rigid=rigid, seam=first.sample))
            result = predict(live, face, anchors, mesh(.2), mesh(gap), history=history)
            self.assertEqual(history.sample is not None, expected)
            self.assertEqual(not np.array_equal(face, result), expected)

    def test_history_only_smooths_small_changes_on_the_same_stable_side(self):
        live, rendered = (-14., 92., 92., .6), (-12., 92., 92., 6.)
        prior = SimpleNamespace(rigid=.99, seam=(1, live, rendered, .8))
        current = ((-14., 92., 93., .7), (-12., 92., 93., 6.5), .5)
        history = ProfileSeam(prior)
        updated = history.smooth(1, *current)
        self.assertTrue(92 < updated[0][2] < 93)
        self.assertTrue(6 < updated[1][3] < 6.5)
        self.assertTrue(.5 < updated[2] < .8)
        self.assertIsNone(history.sample)
        for rigid, side, observed, predicted in (
            (.4, 1, current[0], current[1]), (.99, -1, current[0], current[1]),
            (.99, 1, (-14., 95., 96., .7), current[1]),
            (.99, 1, current[0], (-12., 95., 96., 6.5)),
            (.99, 1, (-14., 92., 92., 2.5), current[1]),
        ):
            with self.subTest(rigid=rigid, side=side, observed=observed, predicted=predicted):
                state = ProfileSeam(SimpleNamespace(rigid=rigid, seam=prior.seam))
                actual = state.smooth(side, observed, predicted, .5)
                self.assertEqual(actual, (observed, predicted, .5))
                self.assertIsNone(state.sample)

    def test_unsupported_frame_breaks_history_before_the_next_correction(self):
        anchors, live, face = scene()
        prior = ProfileSeam(None)
        predict(live, face, anchors, mesh(.6), mesh(6), history=prior)
        self.assertIsNotNone(prior.sample)
        teeth = live.copy()
        teeth[91:94, 61:69] = (233, 236, 238)
        for camera, first, second in (
            (teeth, mesh(.6), mesh(6)), (live, mesh(5), mesh(6)),
            (live, mesh(.6, score=0.), mesh(6)), (live, mesh(.6), mesh(6, score=0.)),
            (live, mesh(.6), mesh(.8)),
        ):
            middle = ProfileSeam(SimpleNamespace(rigid=.99, seam=prior.sample))
            result = predict(camera, face, anchors, first, second, history=middle)
            np.testing.assert_array_equal(result, face)
            self.assertIsNone(middle.sample)
            resumed = ProfileSeam(SimpleNamespace(rigid=.99, seam=middle.sample))
            estimates = mesh(.7, y=93.), mesh(5.5, y=93.)
            after = predict(live, face, anchors, *estimates, history=resumed)
            fresh = predict(live, face, anchors, *estimates)
            self.assertIsNotNone(resumed.sample)
            np.testing.assert_array_equal(after, fresh)

    def test_closed_profile_reduces_false_gap_without_touching_surroundings(self):
        for scale in (1, 4):
            results = []
            for mirror in (False, True):
                with self.subTest(scale=scale, mirror=mirror):
                    anchors, live, face = scene(scale, mirror)
                    ref_live, ref_face = live.copy(), face.copy()
                    result = predict(live, face, anchors, mesh(.6), mesh(6))
                    np.testing.assert_array_equal(live, ref_live)
                    np.testing.assert_array_equal(face, ref_face)
                    self.assertEqual(result.dtype, face.dtype)
                    self.assertEqual(result.shape, face.shape)
                    if mirror:
                        face, result = cv2.flip(face, 1), cv2.flip(result, 1)
                    # A six-pixel dark cavity should narrow to a contact
                    # line, not disappear under a flat paint colour.
                    patch = np.s_[86*scale:99*scale, 65*scale:71*scale]
                    before, after = [cv2.cvtColor(f[patch], cv2.COLOR_BGR2GRAY) for f in (face, result)]
                    self.assertLess(np.sum(after < 68), .65 * np.sum(before < 68))
                    self.assertGreater(np.ptp(after), 20)
                    self.assertGreaterEqual(after.min(), before.min())
                    # The cheek, eyes, chin and background beyond the lip
                    # silhouette must stay identical in both orientations.
                    mask = np.ones(result.shape[:2], bool)
                    mask[71*scale:114*scale, 48*scale:74*scale] = False
                    np.testing.assert_array_equal(result[mask], face[mask])
                    results.append(result)
            np.testing.assert_allclose(*results, atol=2)

    def test_genuine_opening_or_no_clear_generated_deficit_passes_through(self):
        for observed, generated in ((5., 7.), (8., 6.), (.5, .8), (1., 1.5), (.5, 13.)):
            for mirror in (False, True):
                with self.subTest(observed=observed, generated=generated, mirror=mirror):
                    anchors, live, face = scene(mirror=mirror)
                    # Even a warm, nearly continuous strip must not override
                    # a clearly open live mesh during speech.
                    result = predict(live, face, anchors, mesh(observed), mesh(generated))
                    np.testing.assert_array_equal(result, face)

    def test_textured_background_starts_four_pixels_beyond_the_lip_anchor(self):
        for scale in (1, 4):
            for mirror in (False, True):
                for width in (13, 21):
                    with self.subTest(scale=scale, mirror=mirror, width=width):
                        anchors, live, face = scene(scale, mirror)
                        anchors[4 if mirror else 3, 0] = 57 + width if mirror else 70 - width
                        # The right-facing anchor is x=70. A plain wall
                        # wouldn't expose a vertical warp, so alternate rows.
                        background = np.s_[:, :54*scale] if mirror else np.s_[:, 74*scale:]
                        face[background][::2*scale] = (90, 91, 92)
                        saved = face.copy()
                        result = predict(live, face, anchors, mesh(.6), mesh(6))
                        np.testing.assert_array_equal(result[background], saved[background])
                        self.assertGreater(cv2.norm(result, saved, cv2.NORM_INF), 10)

    def test_vertical_stripes_and_moving_lines_outside_a_still_profile(self):
        for scale in (1, 4):
            for mirror in (False, True):
                anchors, live, face = scene(scale, mirror)
                for phase in (None, 0, 1, 2):
                    with self.subTest(scale=scale, mirror=mirror, phase=phase):
                        # Work in the right-facing grid, then reflect the
                        # backdrop as well as the mouth for the other side.
                        textured = cv2.flip(face, 1) if mirror else face.copy()
                        if phase is None:
                            # Vertical lines have no vertical gradient.
                            for col in range(74, 86, 3):
                                textured[:, col*scale:(col+1)*scale] = (70, 72, 74)
                        else:
                            # Only the exterior pattern moves down. Leave
                            # two columns of flat wall after the silhouette.
                            for row in range(phase, 128, 6):
                                textured[row*scale:(row+1)*scale, 76*scale:] = (70, 72, 74)
                        if mirror:
                            textured = cv2.flip(textured, 1)
                        saved = textured.copy()
                        result = predict(live, textured, anchors, mesh(.6), mesh(6))
                        outside = np.s_[:, :54*scale] if mirror else np.s_[:, 74*scale:]
                        np.testing.assert_array_equal(result[outside], saved[outside])
                        self.assertGreater(cv2.norm(result, saved, cv2.NORM_INF), 10)

    def test_live_teeth_gray_shadow_or_dark_cavity_veto_correction(self):
        for colour in ((231, 236, 241), (90, 90, 90), (21, 27, 48)):
            for mirror in (False, True):
                with self.subTest(colour=colour, mirror=mirror):
                    anchors, live, face = scene(mirror=mirror)
                    start = 59 if mirror else 61
                    live[91:94, start:start+8] = colour
                    result = predict(live, face, anchors, mesh(.5), mesh(6.))
                    np.testing.assert_array_equal(result, face)

    def test_invalid_or_displaced_mesh_at_either_stage_skips_warp(self):
        anchors, live, face = scene()
        invalid = [dict(score=0.), dict(change=(14, 1, np.nan)), dict(change=(13, 0, 52.)),
                   dict(change=(61, 0, 28.)), dict(change=(291, 1, 101.)), dict(y=101.), None]
        for failure in invalid:
            for stage, gap in enumerate((.5, 6.)):
                with self.subTest(failure=failure, stage=stage):
                    estimates = [mesh(.5), mesh(6.)]
                    if failure is None:
                        estimates[stage] = (np.zeros((1, 1, 1, 100), np.float32), np.float32([10.]))
                    else:
                        estimates[stage] = mesh(gap, **failure)
                    result = predict(live, face, anchors, *estimates)
                    np.testing.assert_array_equal(result, face)

    def test_frontal_or_unreliable_pose_never_queries_the_mesh(self):
        for nose, eye_span, lip_y in ((64, 16, 92), (82, 35, 92), (82, 6, 92), (82, 16, 117)):
            anchors, live, face = scene()
            anchors[2, 0] = nose
            anchors[1, 0] = anchors[0, 0] + eye_span
            anchors[4, 1] = lip_y
            net = Mock()
            self.assertIs(profile_close(net, live, face, anchors), face)
            net.run.assert_not_called()
