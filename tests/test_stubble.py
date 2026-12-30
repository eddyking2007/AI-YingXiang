"""Reference contrasts, motion continuity and guard rails on synthetic faces."""

from unittest import TestCase

import cv2
import numpy as np

from studio import stubble
from tests import test_expression as fixtures


class StubbleTests(TestCase):
    def setUp(self):
        self.points = fixtures.LipLightTests.lips(0)
        self.points[2] = 64, 77
        self.matrix = np.eye(2, 3, dtype=np.float64)
        self.sample = np.full((128, 128, 3), (91, 126, 165), np.uint8)
        self.sample[80:90, 40:88] = (77, 92, 118)
        self.photo = self.sample.copy()
        self.photo[81:86:2, 41:89:2] = (59, 75, 97)
        self.guide = self.reference()
        self.assertIsNotNone(self.guide)

    def reference(self):
        return stubble.reference(self.sample, self.points, self.photo, self.matrix)

    def face(self, scale=4):
        face = fixtures.generated(1, 0)
        face[81:100, 43:86] = (65, 63, 80)
        return cv2.resize(face, (128 * scale,) * 2, interpolation=cv2.INTER_CUBIC)

    def test_reference_ignores_clean_or_one_sided_shadows_and_folded_contours(self):
        save = self.sample.copy()
        self.sample[:, :64] = (91, 126, 165)
        self.assertIsNone(self.reference())
        self.sample[:, :] = (91, 126, 165)
        self.assertIsNone(self.reference())
        self.sample = save
        self.points[40, 0] = self.points[61, 0]
        self.assertIsNone(self.reference())

    def test_reference_cannot_carry_over_teeth_or_the_interior(self):
        self.sample[90:95, 57:72] = 255
        self.photo[90:95, 57:72] = 255
        other = self.reference()
        for a, b in zip(self.guide, other):
            np.testing.assert_array_equal(a, b)
        self.assertLessEqual(np.max(np.abs(other.detail)), 21)
        self.assertGreater(np.std(other.detail), .1)
        for value in (other.edges, other.detail, other.contrast):
            self.assertFalse(np.shares_memory(value, self.photo))
            self.assertFalse(np.shares_memory(value, self.points))

    def test_live_or_generated_opening_stops_correction_and_discards_history(self):
        opened = fixtures.LipLightTests.lips(6)
        folded = self.points.copy()
        folded[40, 0] = folded[61, 0]
        for gen, live, weight in ((opened, self.points, 1.), (self.points, opened, 1.),
                                  (self.points, self.points, 0.), (folded, self.points, 1.)):
            face = self.face()
            result = stubble.restore(face, gen, live, self.guide, weight, self.guide.edges)
            self.assertIsNone(result)
            np.testing.assert_array_equal(face, self.face())

    def test_only_the_lower_face_changes_in_both_modes(self):
        for scale in (1, 4):
            face = self.face(scale)
            old = face.copy()
            edges = stubble.restore(face, self.points, self.points, self.guide, 1.)
            self.assertIsNotNone(edges)
            self.assertFalse(np.shares_memory(edges, self.points))
            mask = np.zeros(face.shape[:2], bool)
            mask[74*scale:114*scale, 30*scale:98*scale] = True
            np.testing.assert_array_equal(face[~mask], old[~mask])
            self.assertGreater(face[85*scale, 48*scale, 2], old[85*scale, 48*scale, 2])
            self.assertGreater(face[92*scale, 64*scale, 2], old[92*scale, 64*scale, 2])
            fresh = self.face(scale)
            stubble.restore(fresh, self.points, self.points, self.guide, 1., edges)
            np.testing.assert_array_equal(fresh, face)

    def test_subpixel_oscillation_and_abrupt_change(self):
        for scale in (1, 4):
            last = edges = None
            for amount in [0, .15, -.15] * 5:
                current = self.points.copy()
                current[:, 1] += amount
                frame = self.face(scale)
                edges = stubble.restore(frame, current, current, self.guide, 1., edges)
                if last is not None:
                    self.assertLessEqual(cv2.norm(last, frame, cv2.NORM_INF), 4)
                last = frame
            current[:, 1] += 3
            moved, fresh = self.face(scale), self.face(scale)
            stubble.restore(moved, current, current, self.guide, 1., edges)
            stubble.restore(fresh, current, current, self.guide, 1.)
            np.testing.assert_array_equal(moved, fresh)
