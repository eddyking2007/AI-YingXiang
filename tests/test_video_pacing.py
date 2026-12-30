"""Variable inference timings on the real virtual-camera output loop."""

from unittest import TestCase

import numpy as np

from tests.test_output_cadence import renders, replay


class VideoPacingTests(TestCase):
    def test_crossing_80_ms_keeps_the_next_three_completions_on_time(self):
        jobs = renders((77, 93), 15, 8)
        writes = replay(jobs)
        # A duplicate at 520 ms blocks the 525 ms result until 540 ms
        # and pushes the following two results back as well.
        first = [next(t for t, token in writes if token == key) for _, _, key in jobs]
        np.testing.assert_allclose(first[5:], [.525, .602, .695])

    def test_offset_ten_fps_keeps_100_ms_spacing_after_warmup(self):
        jobs = renders((100,), 15, 20)
        writes = replay(jobs)
        first = [next(t for t, token in writes if token == key) for _, _, key in jobs]
        # 415 ms falls inside the 400–420 ms slot. Sending a duplicate
        # at 400 ms would produce recurring 105 / 95 ms gaps.
        np.testing.assert_allclose(np.diff(first[2:]), .100)

    def test_variable_renders_limit_added_delay_across_output_phases(self):
        for costs in ((77, 93), (78, 84, 87, 85, 78, 91, 95, 86, 83, 79)):
            with self.subTest(costs=costs):
                waits, jitter = [], []
                for offset in range(1, 40, 4):
                    jobs = renders(costs, offset + .125)
                    writes = replay(jobs)
                    times = np.array([t for t, _ in writes])
                    self.assertGreaterEqual(np.diff(times).min(), .020 - 1e-9)
                    self.assertLessEqual(np.diff(times).max(), .060 + 1e-9)
                    self.assertLessEqual(abs(times - .04 * np.arange(len(times))).max(), .020 + 1e-9)
                    fresh = [(t, k) for i, (t, k) in enumerate(writes) if k and k != writes[i - 1][1]]
                    self.assertEqual([k for _, k in fresh], [k for _, _, k in jobs])
                    # Subtract completion times to isolate scheduling delays.
                    delay = [t - c - d for (t, _), (c, d, _) in zip(fresh, jobs)][4:]
                    waits.extend(delay)
                    jitter.extend(abs(np.diff(delay)))
                self.assertLess(np.mean(waits), .002)
                self.assertLess(np.mean(jitter), .0025)

    def test_rejection_preempts_delayed_duplicate_and_requires_fresh_confirmation(self):
        jobs = renders((77, 93), 15, 5)
        jobs.extend([(.46, .065, 0), (.54, .055, 15), (.62, .055, 16)])
        writes = replay(jobs)
        masked = next(t for t, key in writes if t > .48 and not key)
        self.assertAlmostEqual(masked, .525)
        self.assertEqual({key for t, key in writes if t >= masked}, {0, 16})
