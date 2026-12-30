# SPDX-License-Identifier: AGPL-3.0-only
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from studio import expression, swap


def portrait(gap=.3, *, yaw=0., mouth=1., width=36.):
    anchors = np.float32([[64 - width/2, 52], [64 + width/2, 52],
                          [64 + yaw, 72], [48, 92], [80, 92]])
    pts = np.zeros((478, 2), np.float32)
    for i, (x, y) in enumerate(anchors[:2]):
        pts[expression._ENDS[i]] = [(x-7, y), (x+7, y)]
        pts[expression._TOP[i]] = [x, y - 7*gap]
        pts[expression._BOTTOM[i]] = [x, y + 7*gap]
    pts[[61, 291]] = anchors[3:]
    pts[13], pts[14] = (64, 90), (64, 90+mouth)
    return pts, anchors


class PhotoAdviceTests(TestCase):
    def test_single_specific_hint_for_each_extreme(self):
        advice = expression.photo_advice
        self.assertIn("睁眼", advice(*portrait(.06, mouth=15)))
        self.assertIn("闭嘴", advice(*portrait(mouth=15)))
        for yaw in (-14, 14):
            self.assertIn("偏侧", advice(*portrait(yaw=yaw, width=28)))
            pts, anchors = portrait(.05, yaw=yaw, width=28)
            pts[expression._ENDS[0]] = 0
            self.assertIn("睁眼", advice(pts, anchors))

    def test_normal_smiles_and_unreliable_measurements_are_quiet(self):
        for params in ({}, {"mouth": 7}, {"gap": .18}, {"yaw": -8}):
            self.assertFalse(expression.photo_advice(*portrait(**params)))
        pts, anchors = portrait(.05)
        pts[expression._ENDS[0]] = 0
        self.assertFalse(expression.photo_advice(pts, anchors))
        for invalid in (None, np.empty((10, 2)), pts * np.nan):
            self.assertFalse(expression.photo_advice(invalid, anchors))

    def test_hint_reuses_current_photo_mesh_and_clears_on_failure(self):
        e = swap.SwapEngine.__new__(swap.SwapEngine)
        e._locate = Mock(return_value=swap._ARC + [8, 0])
        e._encode_photo = Mock(return_value=np.eye(1, 512, dtype=np.float32))
        e._identity = SimpleNamespace(type="tensor(float)")
        e._mesh = object()
        src = np.full((128, 128, 3), 123, np.uint8)
        with patch.object(expression, "measure", return_value=portrait(.04)[0]) as measure:
            e.set_source(src)
        measure.assert_called_once()
        self.assertIn("睁眼", e.photo_advice)
        self.assertIsNotNone(e._latent)
        e._locate.side_effect = ValueError("无法读取")
        with self.assertRaises(ValueError):
            e.set_source(src)
        self.assertEqual(e.photo_advice, "")
