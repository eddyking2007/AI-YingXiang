"""Pixel-exact paste-back checks using generated images only."""

from concurrent.futures import Future
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from studio.swap import _background, _composite, _profile_alpha


class SamplingTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(74)
        self.frame = rng.integers(256, size=(246, 350, 3), dtype=np.uint8)
        self.faces = {n: rng.integers(256, size=(n, n, 3), dtype=np.uint8) for n in (128, 512)}

    def check_sampling(self, matrix, alpha, face, *, interior):
        ready = Future()
        ready.set_result(_background(self.frame, matrix, alpha))
        # Only the prepared mask determines which border taps are visible.
        warp = cv2.warpAffine
        with patch.object(cv2, "warpAffine", wraps=warp) as calls:
            actual = _composite(self.frame, face, matrix, prepared=ready)
        fast = interior and not cv2.ipp.useIPP()
        self.assertEqual(calls.call_args.kwargs["borderMode"],
                         cv2.BORDER_CONSTANT if fast else cv2.BORDER_REPLICATE)

        def replicated(image, transform, size, **kwargs):
            if kwargs.get("flags") == cv2.INTER_CUBIC:
                kwargs["borderMode"] = cv2.BORDER_REPLICATE
            return warp(image, transform, size, **kwargs)

        with patch.object(cv2, "warpAffine", side_effect=replicated):
            expected = _composite(self.frame, face, matrix, alpha)
        np.testing.assert_array_equal(actual, expected)

    def test_rotation_shear_clipping_and_both_profile_masks(self):
        guard = np.zeros((128, 128), np.uint8)
        guard[3:-3, 3:-3] = 255
        anchors = np.float32([[56, 51], [72, 52], [48, 72], [64, 92], [71, 93]])
        left = _profile_alpha(anchors, np.zeros_like(guard))
        anchors[2, 0] = 80
        right = _profile_alpha(anchors, np.zeros_like(guard))
        for matrix in (np.float32([[.82, .35, -130.2], [-.35, .82, 24.7]]),
                       np.array([[-.43, .21, 35.5], [.23, .47, -44.3]])):
            for alpha in (None, left, right, guard):
                for face in self.faces.values():
                    self.check_sampling(matrix, alpha, face, interior=True)

    def test_unprotected_edges_and_nonstandard_crops_retain_replication(self):
        matrix = np.array([[.58, -.28, -2.5], [.28, .58, -50.2]])
        for gap in (0, 2):
            alpha = np.zeros((128, 128), np.uint8)
            alpha[gap:-4, 4:-4] = 255
            for turns in range(4):
                self.check_sampling(matrix, np.rot90(alpha, turns), self.faces[128], interior=False)
        self.check_sampling(matrix, None, self.faces[128][:, :98], interior=False)
        with patch.object(cv2.ipp, "useIPP", return_value=True):
            self.check_sampling(matrix, None, self.faces[512], interior=False)

    def test_empty_and_unchanged_output_still_blocked(self):
        matrix = np.eye(2, 3)
        with self.assertRaisesRegex(ValueError, "未成功替换"):
            _composite(self.frame, self.faces[128], matrix, np.zeros((128, 128), np.uint8))
        with self.assertRaisesRegex(ValueError, "未成功替换"):
            _composite(self.frame, self.frame[:128, :128], matrix)
