# SPDX-License-Identifier: AGPL-3.0-only
"""A partial blink during a turn may have a visible sliver of iris."""

from unittest import TestCase
from unittest.mock import patch

import cv2
import numpy as np

from studio import expression as expr


def scene(index, iris=True):
    anchors = np.float32([[54, 52], [74, 52], [78, 70], [53, 91], [75, 91]])
    if index:
        anchors[2, 0] = 50
    x = int(anchors[index, 0])
    axis = x + (1 - 2*index)*17
    points = np.zeros((478, 2), np.float32)
    for i, center in ((index, x), (1-index, 2*axis-x)):
        for ids in expr._CURVES[i]:
            points[ids, 0] = center + np.arange(-8, 9, 2)
            points[ids, 1] = 52
        for ids, y in ((expr._TOP[i], 51.12), (expr._BOTTOM[i], 52.88)):
            points[ids] = [(center-2, y), (center, y), (center+2, y)]
    crop = np.full((128, 128, 3), 145, np.uint8)
    crop[52] = 85
    if iris:
        crop[53:57, x-1:x+2] = 73
    face = np.full_like(crop, (30, 110, 175))
    face[49:56, x-2:x+3] = (10, 20, 30)
    return crop, face, anchors, points


class TurnEyeTests(TestCase):
    def test_visible_iris_relaxes_only_excessive_compression(self):
        for i in (0, 1):
            for scale in (1, 4):
                crop, face, anchors, points = scene(i)
                generated = points.copy()
                generated[expr._TOP[i], 1] = 49.68
                generated[expr._BOTTOM[i], 1] = 54.32
                face = cv2.resize(face, (128*scale,)*2)
                saved = face.copy()
                for post, expected in ((.02, .46), (.11, .35), (None, .35)):
                    readings = [(.10, points), (.29, generated),
                                (post, points) if post is not None else None]
                    with patch.object(expr, "_profile_measure", side_effect=readings), \
                            patch.object(expr, "_reshape", wraps=expr._reshape) as warp:
                        out = expr.profile_blink(None, crop, face, anchors)
                    self.assertAlmostEqual(warp.call_args.args[3], expected)
                    direct = saved.copy()
                    expr._reshape(direct, generated, i, expected, 1, (1, 1))
                    np.testing.assert_array_equal(out, direct)
                    np.testing.assert_array_equal(face, saved)
                    self.assertFalse(np.array_equal(out, saved))

    def test_missing_iris_or_inconsistent_reflected_lid_does_not_retry(self):
        for fault in ("lash", "blink", "fold", "displaced", "shut"):
            crop, face, anchors, points = scene(0, iris=fault != "lash")
            if fault == "fold":
                points[expr._ENDS[1]] = 0
            elif fault == "displaced":
                points[expr._ENDS[1], 0] += 5
            elif fault == "shut":
                points[expr._TOP[1]] = points[expr._BOTTOM[1]]
            live = .01 if fault == "blink" else .10
            with patch.object(expr, "_profile_measure", side_effect=[(live, points), (.29, points)]), \
                    patch.object(expr, "_reshape", wraps=expr._reshape) as warp:
                expr.profile_blink(None, crop, face, anchors)
            self.assertEqual(warp.call_count, 1)
            self.assertLessEqual(warp.call_args.args[3], .35)
