# SPDX-License-Identifier: AGPL-3.0-only
"""Re-entry while an already visible protection card is due for a retry."""

from itertools import cycle
from unittest import TestCase

from studio import video
from tests import test_video_stalls as stalls


def replay(start, returning, delays, *, absent=1, run_for=.65):
    driver = stalls.SlowOutputTests()
    costs = cycle(delays)

    def latency(index):
        now, key = driver.writes[index]
        return next(costs) if now > .30 and not key else .004

    jobs = [(.01, .05, 10), (.15, .05, 11), (.21, .05, 12), (.31, .045, 0)]
    jobs.extend((i / 100, .05, absent) for i in range(46, int(100 * (start - .08)), 10))
    jobs.extend((start + offset, elapsed, key) for offset, elapsed, key in returning)
    driver.run_session(jobs, start + run_for, latency)
    return [(when, key) for when, key in driver.writes if when >= .35]


class LongAbsenceTests(TestCase):
    def test_retry_due_during_first_good_render_does_not_swallow_both_faces(self):
        # At 180 ms/write the retry is due at 4.295. Both successful
        # captures would be invalidated when that write returned.
        for delay in (.18, .22, .3):
            for absent in (0, 1):
                with self.subTest(delay=delay, absent=absent):
                    start = 4.19 + delay - .18
                    writes = replay(start, [(0, .11, 100), (.12, .09, 101)], [delay], absent=absent)
                    self.assertAlmostEqual(writes[0][0], .355)
                    self.assertEqual([k for _, k in writes[:2]], [0, 101])
                    self.assertAlmostEqual(writes[1][0], start + .21)

    def test_a_single_flash_then_rejection_resumes_card_retries(self):
        for key in (0, 1):
            writes = replay(4.19, [(0, .11, 100), (.12, .09, key)], [.18])
            self.assertEqual([k for _, k in writes], [0, 0])
            self.assertGreaterEqual(writes[1][0], 4.4)
            self.assertLessEqual(writes[1][0], 4.4 + video._FRAME_PERIOD)

    def test_due_retry_uses_the_new_rejection_without_waiting_another_tick(self):
        # Retry due at 4.285. A miss completes at 4.307. Waiting for
        # the 4.335 tick would block the capture at 4.500 until 4.515.
        # A capture inside the actual write must still be discarded.
        for offset, expected in ((.243, 101), (.223, 102)):
            with self.subTest(offset=offset):
                returning = [(0, .05, 1)] + [(offset + i * .1, .07, 100 + i) for i in range(3)]
                writes = replay(4.257, returning, [.18])
                self.assertEqual([k for _, k in writes[:3]], [0, 0, expected])
                self.assertAlmostEqual(writes[1][0], 4.307)

    def test_hung_render_cannot_defer_retries_indefinitely(self):
        for delay in (.18, .33):
            with self.subTest(delay=delay):
                writes = replay(4.19, [], [delay], run_for=1.4)
                self.assertEqual([k for _, k in writes], [0, 0])
                # Last negative observation completed at 4.110.
                bound = 4.11 + video._RENDER_GAP
                self.assertGreaterEqual(writes[1][0], bound)
                self.assertLessEqual(writes[1][0], bound + video._FRAME_PERIOD)

    def test_expensive_or_repeated_cover_leaves_room_for_two_returning_frames(self):
        # A duplicate at 4.510, 4.310 or 8.310 used to invalidate
        # both captures even when the renderer never missed a frame.
        for start, delays, cards in ((4.61, [.33], 1), (4.5, [.19, .42], 1),
                                    (8.38, [.18, .18, .33], 2)):
            with self.subTest(delays=delays):
                writes = replay(start, [(0, .11, 100), (.12, .09, 101)], delays)
                self.assertAlmostEqual(writes[0][0], .355)
                self.assertEqual([key for _, key in writes[:cards + 1]], [0] * cards + [101])
                self.assertAlmostEqual(writes[cards][0], start + .21)

    def test_following_retry_runs_and_discards_both_captures_during_the_write(self):
        # The 8.610 retry blocks until 8.940. Only 102 and 103 are fresh.
        returning = [(0, .08, 100), (.15, .08, 101), (.35, .05, 102), (.43, .07, 103)]
        writes = replay(8.65, returning, [.33])
        self.assertEqual([key for _, key in writes[:3]], [0, 0, 103])
        self.assertAlmostEqual(writes[1][0], 8.61)
        self.assertAlmostEqual(writes[2][0], 9.15)

    def test_a_fast_card_after_a_slow_one_cannot_displace_the_confirmed_frame(self):
        # At 1.800 the first positive result starts confirmation. Sending
        # the next 145 ms duplicate at 1.830 previously skipped frame 101.
        returning = [(i * .07, .07, 100 + i) for i in range(4)]
        for delays, start in (((.005, .145), 1.73), ((.015, .165), 1.75)):
            writes = replay(start, returning, delays)
            self.assertEqual([k for _, k in writes[:4]], [0, 0, 0, 101])
            self.assertAlmostEqual(writes[3][0], start + .14)

    def test_fast_device_keeps_its_regular_cover_cadence_during_confirmation(self):
        writes = replay(1.73, [(0, .07, 100), (.18, .07, 101)], [.005])
        self.assertEqual({k for t, k in writes if t < 1.98}, {0})
        self.assertGreaterEqual(sum(1.80 < t < 1.98 for t, _ in writes), 4)
        self.assertIn(101, [k for _, k in writes])
