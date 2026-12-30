"""Synthetic boundary checks. No video, face models or camera required."""

from unittest import TestCase
from unittest.mock import Mock, patch

import cv2
import numpy as np

from studio import swap


def _project(anchors, *, bottom=None, top=None, side=None, zoom=1, roll=0, mirror=False):
    """Place the synthetic pose at known distances in aligned pixels."""
    h, w = 720, 1280
    transform = cv2.getRotationMatrix2D((64, 64), roll, zoom)
    points = np.asarray(anchors, dtype=float).copy()
    if mirror:
        points = points[[1, 0, 2, 4, 3]]
        points[:, 0] = 127 - points[:, 0]
    raw = points @ transform[:, :2].T
    shift = np.array([w, h]) / 2 - raw.mean(axis=0)
    if bottom is not None:
        shift[1] = h - 1 - raw[:, 1].max() - bottom * zoom
    if top is not None:
        shift[1] = top * zoom - raw[:, 1].min()
    if side is not None:
        shift[0] = w - 1 - raw[:, 0].max() - side * zoom if mirror else side * zoom - raw[:, 0].min()
    transform[:, 2] = shift
    return (h, w, 3), raw + shift, cv2.invertAffineTransform(transform)


class ExitCornerTests(TestCase):
    def test_shortened_face_loses_tracking_allowance_only_at_lower_edge(self):
        short = [[44, 55], [84, 51], [68, 73], [48, 90], [77, 90]]
        for mirror in (False, True):
            for zoom in (.9, 1.5, 3):
                opts = dict(mirror=mirror, roll=35 if mirror else -35, zoom=zoom)
                with self.assertRaisesRegex(ValueError, "边缘"):
                    swap._check_frame_margin(*_project(short, bottom=8, **opts), True)
                swap._check_frame_margin(*_project(short, bottom=12, **opts), False)
                swap._check_frame_margin(*_project(short, side=8, **opts), True)

    def test_diagonal_exit_with_one_lip_point_close_to_each_edge(self):
        short = [[44, 55], [84, 51], [68, 73], [48, 90], [77, 90]]
        for mirror in (False, True):
            opts = dict(mirror=mirror, roll=28 if mirror else -28, zoom=2)
            with self.assertRaisesRegex(ValueError, "边缘"):
                swap._check_frame_margin(*_project(short, bottom=12, side=8, **opts), True)
            swap._check_frame_margin(*_project(short, bottom=12, side=12, **opts), False)

    def test_profile_checks_the_lip_even_when_all_five_estimates_are_inside(self):
        profile = [[58, 50], [76, 52], [50, 76], [63, 90], [74, 91]]
        for tracked in (False, True):
            for mirror in (False, True):
                opts = dict(mirror=mirror, roll=12 if mirror else -12)
                with self.assertRaisesRegex(ValueError, "边缘"):
                    swap._check_frame_margin(*_project(profile, bottom=14, **opts), tracked)
                swap._check_frame_margin(*_project(profile, bottom=19, **opts), tracked)
                swap._check_frame_margin(*_project(profile, side=12, **opts), tracked)

    def test_compressed_jaw_can_hide_yaw_but_a_normal_mouth_keeps_its_margin(self):
        cropped = [[48, 48], [79, 52], [60, 77], [56, 89], [78, 94]]
        with self.assertRaisesRegex(ValueError, "边缘"):
            swap._check_frame_margin(*_project(cropped, bottom=18, roll=-30), False)
        normal = swap._ARC + [8, 0]
        swap._check_frame_margin(*_project(normal, bottom=8, roll=-30), True)
        swap._check_frame_margin(*_project(normal, bottom=11, roll=30), False)

    def test_cut_off_profile_eye_but_not_naturally_narrow_pair(self):
        distorted = [[53, 52], [77, 52], [50, 69], [62, 92], [74, 92]]
        narrow = [[57, 52], [73, 52], *distorted[2:]]
        for mirror in (False, True):
            with self.assertRaisesRegex(ValueError, "边缘"):
                swap._check_frame_margin(*_project(distorted, top=9, mirror=mirror), True)
            swap._check_frame_margin(*_project(narrow, top=9, mirror=mirror), True)
            swap._check_frame_margin(*_project(distorted, top=13, mirror=mirror), False)
        short = [[57, 52], [73, 52], [50, 70], [62, 89], [74, 89]]
        with self.assertRaisesRegex(ValueError, "边缘"):
            swap._check_frame_margin(*_project(short, top=11), False)

    def test_false_frontal_detection_clears_tracking_instead_of_holding(self):
        # Successive estimates can look more frontal as the mouth disappears.
        poses = [
            [[55, 49], [76, 52], [52, 73], [61, 92], [75, 93]],
            [[48, 48], [79, 52], [60, 77], [56, 89], [78, 94]],
            [[47, 52], [83, 50], [61, 74], [52, 91], [77, 93]],
        ]
        engine = swap.SwapEngine.__new__(swap.SwapEngine)
        engine._latent = np.ones((1, 512), np.float32)
        engine._swapper = Mock()
        engine._registration = Mock()
        for anchors, gap in zip(poses, (14, 19, 15), strict=True):
            shape, points, matrix = _project(anchors, bottom=gap, roll=-30)
            engine._live_alignment = Mock(return_value=(points, None, matrix))
            self.assertIsNone(engine.process(np.zeros(shape, np.uint8)))
            self.assertIsNone(engine._registration)
            self.assertIn("边缘", engine.status)
            self.assertFalse(engine.tracking_miss)
        engine._swapper.run.assert_not_called()
        swap._check_frame_margin(*_project(poses[-1], bottom=23, roll=-30), False)

    def test_centred_faces_skip_extra_checks(self):
        with patch.object(swap, "_clipped_features") as check:
            for zoom in (1, 3, 6):
                swap._check_frame_margin(*_project(swap._ARC, zoom=zoom), True)
            check.assert_not_called()
