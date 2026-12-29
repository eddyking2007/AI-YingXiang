"""Drive VideoSession's real output loop with synthetic capture and write times."""

from unittest import TestCase

import numpy as np

from studio import video
from tests import test_video_stalls as stalls


def renders(costs, phase, count=60):
    """30 Hz camera, latest capture only, sequential processing times in ms."""
    start = finished = phase / 1000
    previous = -1
    jobs = []
    for i in range(count):
        previous = max(previous + 1, int((finished - start) * 30 + 1e-7))
        capture = start + previous / 30
        finished = max(finished, capture) + costs[i % len(costs)] / 1000
        jobs.append((capture, finished - capture, i + 10))
    return jobs


def replay(jobs, *, stop=None, latency=lambda _: 0.):
    driver = stalls.SlowOutputTests()
    driver.run_session(jobs, stop or sum(jobs[-1][:2]) + .08, latency)
    # The driver also checks the safety card sent at device close.
    return driver.writes


class OutputCadenceTests(TestCase):
    def test_borrowed_tick_does_not_drop_every_fourth_render(self):
        jobs = renders((42, 38), 39, 124)
        # Completion times 81, 119, 161, 199 ms. Sending at 100, 160, 200
        # loses the 161 ms frame even though a 25 Hz stream fits exactly.
        writes = replay(jobs)
        live = [(t, key) for t, key in writes if key][:len(jobs)]
        self.assertEqual([key for _, key in live], [key for _, _, key in jobs])
        np.testing.assert_allclose(np.diff([t for t, _ in live]), .04)
        self.assertLess(max(t - sum(job[:2]) for (t, _), job in zip(live, jobs)), .022)

    def test_aligned_and_offset_renders_fit_the_nominal_rate(self):
        for costs in ((40,), (33, 47), (45, 35), (49, 32)):
            for phase in (0, 6, 17, 31, 39):
                with self.subTest(costs=costs, phase=phase):
                    jobs = renders(costs, phase)
                    writes = replay(jobs)
                    self.assertEqual(sorted({key for _, key in writes if key}), [j[2] for j in jobs])
                    # No burst to make up for missed time. A borrowed tick
                    # stays within half a period of the anchored 25 Hz clock.
                    times = np.array([t for t, _ in writes])
                    self.assertGreaterEqual(np.diff(times).min(), .02 - 1e-9)
                    self.assertLessEqual(np.abs(times - .04 * np.arange(len(times))).max(), .02 + 1e-9)

    def test_rejection_preempts_early_slot_and_reentry_requires_two_new_frames(self):
        jobs = renders((42, 38), 39, 3)
        jobs.extend([(.17, .012, 0), (.20, .021, 13), (.24, .019, 14)])
        writes = replay(jobs)
        card = next(t for t, key in writes if t > .1 and not key)
        self.assertAlmostEqual(card, .182)
        self.assertEqual({key for t, key in writes if t >= card}, {0, 14})

    def test_slower_alternating_frames_return_to_regular_phase(self):
        # The second frame completes at 103 ms, after the 100 ms half-tick.
        # Sending it at 105 ms instead of 120 would leave a 75 ms gap.
        writes = replay(renders((58, 38), 7))
        live = [t for i, (t, key) in enumerate(writes) if key and key != writes[i - 1][1]]
        self.assertAlmostEqual(live[1], .120)
        self.assertLessEqual(max(np.diff(live)), .060 + 1e-9)

    def test_pause_during_write_discards_backlog_before_uncovering(self):
        jobs = renders((42, 38), 39, 24)
        writes = replay(jobs, latency=lambda n: .2 if n == 4 else 0.)
        resumed = writes[4][0] + .2
        self.assertEqual(writes[5][1], 0)
        fresh = [token for captured, _, token in jobs if captured >= resumed]
        first = next(key for _, key in writes[5:] if key)
        self.assertGreaterEqual(first, fresh[1])

    def test_renderer_timeout_masks_and_stop_disposes_pending_frame(self):
        jobs = renders((42, 38), 39, 4)
        end = sum(jobs[-1][:2])
        writes = replay(jobs, stop=end + video._RENDER_GAP + .12)
        masked = next(t for t, key in writes if t > end and not key)
        self.assertLessEqual(masked - end, video._RENDER_GAP + video._FRAME_PERIOD)
        self.assertTrue(all(key == 0 for t, key in writes if t >= masked))
        stopped = replay(jobs, stop=.16)
        self.assertEqual([key for _, key in stopped if key], [10, 11])
