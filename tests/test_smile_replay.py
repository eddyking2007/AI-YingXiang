"""Smile replay on synthetic landmarks and numeric traces only."""

from contextlib import redirect_stdout
from io import StringIO
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from tools import check_turns as turns


class SmileReplayTests(TestCase):
    anchors = np.float32([[46, 52], [82, 52], [64, 72], [48, 92], [80, 92]])

    def mesh(self, lift, scale=1., angle=0.):
        points = np.zeros((478, 2), np.float32)
        points[1] = self.anchors[2]
        for i, span in enumerate((16, 16, 32)):
            center = self.anchors[i] if i < 2 else self.anchors[3:].mean(axis=0)
            points[turns.expression._ENDS[i]] = center + np.float32([[-span/2, 0], [span/2, 0]])
            points[turns.expression._TOP[i]] = center + [0, (lift if i == 2 else 0) - 1]
            points[turns.expression._BOTTOM[i]] = center + [0, (lift if i == 2 else 0) + 1]
        c, s = np.cos(angle), np.sin(angle)
        return (points - 64) @ np.float32([[c, s], [-s, c]]) * scale + 64

    def test_mouth_uses_own_eye_distance_and_normal_even_on_a_tilt(self):
        cam, out = Mock(), Mock()
        a, b = self.mesh(2), self.mesh(-3, .93, .08)
        # The two central landmarks by themselves would give a different answer.
        b[[13, 14]] += [0, 2]
        b[[82, 87, 312, 317]] -= [0, 1]
        with (patch.object(turns, "_alignment", return_value=(self.anchors, cam, "matrix")),
              patch.object(turns, "_sample", return_value="final") as sample,
              patch.object(turns.expression, "measure", side_effect=[a, b]) as measure):
            values = turns.smile(Mock(), "mesh", Mock(), out)
            sample.assert_called_once_with(out, "matrix", 128)
            measure.assert_called_with("mesh", "final")
        np.testing.assert_allclose(values, [[32/36, 2/32], [32/36, -3/32]], atol=1e-6)

    def test_missing_registration_profile_and_bad_output_are_unmeasured(self):
        engine = Mock(_registration=None)
        self.assertIsNone(turns.smile(engine, Mock(), Mock(), Mock()))
        side = self.anchors.copy()
        side[2, 0] += 7
        with (patch.object(turns, "_alignment", return_value=(side, None, None)) as alignment,
              patch.object(turns, "_sample"), patch.object(turns.expression, "measure") as measure):
            self.assertIsNone(turns.smile(engine, Mock(), Mock(), Mock()))
            measure.assert_not_called()
            alignment.return_value = self.anchors, None, None
            bad = self.mesh(2)
            bad[61] = bad[291]
            for failed in (None, bad):
                measure.side_effect = [self.mesh(1), failed]
                self.assertIsNone(turns.smile(engine, Mock(), Mock(), Mock()))

    def test_baselines_are_medians_and_motion_is_signed_before_subtraction(self):
        # Two distinct resting faces. Width follows exactly, lift goes opposite.
        rows = [((.8 + w, -.1 + w), (.7 + w, .1 + w)) for w in (0, .01, -.06)]
        rows.append(((1., 0.), (.9, 0.)))
        stats = turns.smile_stats(["new"] * 4, rows)
        np.testing.assert_allclose(stats["high"], [[.2, .1], [.2, .01]])
        np.testing.assert_allclose(stats["low"], [[-.06, -.06], [-.06, -.1]])
        np.testing.assert_allclose(stats["mae"], [0., .05], atol=1e-8)
        np.testing.assert_allclose(stats["motion"], [0., .2/3], atol=1e-8)
        np.testing.assert_allclose(stats["p90"], [0., .16], atol=1e-8)

    def test_unmeasurable_or_held_frames_restart_the_baseline(self):
        a, b = ((.8, .1), (.7, 0)), ((.6, .2), (1., -.1))
        for state in ("new", "hold", "cover", "confirm"):
            gap = [None] if state == "new" else []
            stats = turns.smile_stats(["new"]*3 + [state] + ["new"]*4, [a]*3 + gap + [b]*4)
            self.assertEqual((stats["segments"], stats["used"], stats["pairs"]), (2, 7, 5))
            np.testing.assert_array_equal(stats["mae"], [0., 0.])
            np.testing.assert_array_equal(stats["motion"], [0., 0.])
        stats = turns.smile_stats(["new"]*5, [a, a, ((np.nan, 0.), b[1]), b, b])
        self.assertEqual((stats["measured"], stats["used"]), (4, 0))
        with self.assertRaises(ValueError):
            turns.smile_stats(["hold"], [a])

    def test_cli_reports_ratios_and_fails_without_a_baseline(self):
        engine = Mock()
        mesh = engine._mesh
        args = [__file__, "--count", "3", "--measure-smile", "--without-expression"]

        def replay(*args, observe, **kwargs):
            for _ in range(3):
                observe(None, None)
            return ["new"]*3, {}, []

        with (patch.object(turns, "SwapEngine", return_value=engine), patch.object(turns, "verify", return_value=True),
              patch.object(turns, "_portrait"), patch.object(turns, "replay", replay),
              patch.object(turns, "smile", return_value=((.7, 0.), (.8, .1))) as sample,
              redirect_stdout(StringIO()) as out):
            self.assertEqual(turns.main(args), 0)
            sample.assert_called_with(engine, mesh, None, None)
            self.assertIn("2 对相邻帧", out.getvalue())
            self.assertIn("嘴角上扬/嘴宽", out.getvalue())
            sample.return_value = None
            engine._mesh = mesh
            self.assertEqual(turns.main(args), 1)
