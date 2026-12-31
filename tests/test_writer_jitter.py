# SPDX-License-Identifier: AGPL-3.0-only
"""Replay variable OBS send times on VideoSession's actual scheduling loop."""

from unittest import TestCase
from unittest.mock import patch

import numpy as np

from studio import video
from tests.test_output_cadence import renders, replay


class WriterJitterTests(TestCase):
    def test_duplicates_dont_turn_steady_motion_into_alternating_gaps(self):
        # Two consecutive 40 ms overruns never occur with 38/42 ms writes.
        # At 10 fps and phase 1 the old writer sent at 401, 523, 603, 723 ms.
        for costs in ((100,), (124,), (191,), (77, 123)):
            for delays in ((.038, .042), (.020,), (.012, .028)):
                for phase in range(1, 41, 4):
                    with self.subTest(costs=costs, delays=delays, phase=phase):
                        jobs = renders(costs, phase, 40)
                        writes = replay(jobs, latency=lambda n: delays[n % len(delays)])
                        first = {key: t for t, key in reversed(writes)}
                        self.assertEqual(set(first) - {0}, {key for _, _, key in jobs})
                        np.testing.assert_allclose([first[key] for _, _, key in jobs[6:]],
                                                   [c + d for c, d, _ in jobs[6:]])

    def test_periodic_spike_does_not_keep_landing_on_a_duplicate(self):
        delays = (.010, .020, .010, .020, .085)
        jobs = renders((149,), 1, 18)
        writes = replay(jobs, latency=lambda n: delays[n % len(delays)])
        first = {key: t for t, key in reversed(writes)}
        np.testing.assert_allclose([first[key] for _, _, key in jobs[6:]],
                                   [c + d for c, d, _ in jobs[6:]])

    def test_fast_slow_fast_restores_normal_repeats(self):
        def latency(n):
            return (.038, .042)[n % 2] if 12 <= n < 21 else .001

        jobs = renders((100,), 1, 25)
        writes = replay(jobs, latency=latency)
        self.assertEqual(sum(k == 11 for _, k in writes), 3)
        middle = [(t, k) for t, k in writes if 16 <= k <= 20]
        self.assertEqual([k for _, k in middle], list(range(16, 21)))
        np.testing.assert_allclose(np.diff([t for t, k in middle]), .100)
        # Five writes every two new 100 ms images once the device recovers.
        self.assertEqual(sum(25 <= k <= 32 for _, k in writes), 20)

    def test_normal_device_keeps_sending_during_long_render(self):
        jobs = renders((100,), 1, 4)
        writes = replay(jobs, latency=lambda _: .008, stop=1.48)
        tail = [(t, k) for t, k in writes if t >= .56]
        self.assertEqual(len(tail), 23)
        self.assertEqual({k for t, k in tail}, {13})
        np.testing.assert_allclose(np.diff([t for t, k in tail]), video._FRAME_PERIOD)

    def test_rejection_and_held_pose_expiry_still_interrupt_the_writer(self):
        for token, expected in ((0, .678), (1, .601 + video._HOLD_PERIOD)):
            jobs = renders((100,), 1, 6)
            jobs.extend([(.61, .068, token), (.81, .025, 17), (.91, .027, 18)])
            for latency in (lambda n: (.038, .042)[n % 2], lambda n: .020):
                writes = replay(jobs, latency=latency)
                after = [(t, k) for t, k in writes if t >= sum(jobs[6][:2])]
                self.assertEqual([k for t, k in after], [0, 18])
                self.assertAlmostEqual(after[0][0], expected)
                self.assertAlmostEqual(after[1][0], .937)

    def test_stall_discards_backlog_and_requires_two_new_captures(self):
        jobs = renders((100,), 1, 16)
        writes = replay(jobs, latency=lambda n: .20 if n == 8 else (.038, .042)[n % 2])
        resumed = writes[8][0] + .20
        self.assertEqual(writes[9][1], 0)
        fresh = [k for c, _, k in jobs if c >= resumed]
        self.assertEqual(next(k for t, k in writes[9:] if k), fresh[1])

    def test_voice_route_change_clears_history_and_inflight_frame(self):
        original = video.VideoSession._write

        def mute_while_writing(session, device, frame):
            if frame is session.waiting or int(frame[0, 0, 0]) != 13:
                return original(session, device, frame)
            session.hold.set()
            try:
                return original(session, device, frame)
            finally:
                session.hold.clear()

        def latency(n):
            return (.038, .042)[n % 2] if n <= 6 else .001

        with patch.object(video.VideoSession, "_write", mute_while_writing):
            writes = replay(renders((100,), 1, 12), latency=latency)
        after = [k for t, k in writes if t >= .42]
        self.assertEqual(after[0], 0)
        self.assertEqual(next(k for k in after if k), 15)
        self.assertGreater(after.count(15), 1)
