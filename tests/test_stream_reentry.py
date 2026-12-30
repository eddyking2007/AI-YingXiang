"""Replay temporary camera outages while writes of the OBS cover are slow."""

from unittest import TestCase

from studio import video
from tests import test_video_stalls as stalls


def replay(jobs, duration, delay):
    driver = stalls.SlowOutputTests()

    def timing(now):
        # No reads at all between captures, unlike a repeating camera buffer.
        changed = resumed = 0.
        for t, _, _ in jobs:
            if t > now:
                break
            if t - changed >= video._CAMERA_GAP:
                resumed = t
            changed = t
        return video._CaptureTiming(changed, changed, resumed)

    driver.run_session(jobs, duration, lambda i: driver.slow_protection(i, delay), timing=timing)
    return driver.writes


class StreamReentryTests(TestCase):
    def test_slow_cover_during_read_outage_cannot_block_both_returning_frames(self):
        # The first cover starts at 480 ms. A second 215 ms write at
        # 695 ms used to discard the only two new captures at 720 and 820 ms.
        for delay in (.18, .215, .4):
            for offset in (.025, .11, .68):
                with self.subTest(delay=delay, offset=offset):
                    t = .48 + delay + offset
                    jobs = [(.01, .04, 110), (t, .05, 111), (t + .1, .05, 112)]
                    writes = replay(jobs, t + .35, delay)
                    self.assertIn(110, {key for _, key in writes})
                    after = [(when, key) for when, key in writes if when > .45]
                    self.assertEqual([key for _, key in after[:2]], [0, 112])
                    self.assertGreaterEqual(after[1][0], t + .15 - 1e-9)
                    self.assertLessEqual(after[1][0], t + .15 + video._FRAME_PERIOD)

    def test_slow_cover_does_not_accept_a_flash_or_a_frame_from_inside_the_write(self):
        for interrupted in ([(.56, .05, 111)], [(.72, .05, 111), (.82, .05, 0)]):
            with self.subTest(interrupted=interrupted):
                jobs = [(.01, .04, 110), *interrupted, (.92, .05, 112), (1.02, .05, 113)]
                writes = replay(jobs, 1.24, .215)
                self.assertEqual({key for when, key in writes if when > .45}, {0, 113})

    def test_fast_device_keeps_receiving_the_cover_during_read_outage(self):
        writes = replay([(.01, .04, 110)], 1., .01)
        after = [key for when, key in writes if when > .45]
        self.assertGreaterEqual(len(after), 10)
        self.assertEqual(set(after), {0})

    def test_outage_after_a_slow_rejection_cover_still_triggers_one_retry(self):
        # The rejection card finishes at 365 ms, before the read outage at
        # 550 ms. OBS must still receive the outage card once.
        jobs = [(.01, .04, 110), (.1, .05, 0), (.85, .05, 111), (.95, .05, 112)]
        writes = replay(jobs, 1.22, .215)
        after = [(when, key) for when, key in writes if when > .13]
        self.assertEqual([key for _, key in after[:3]], [0, 0, 112])
        self.assertAlmostEqual(after[0][0], .15)
        self.assertGreaterEqual(after[1][0], .55)
        self.assertLessEqual(after[1][0], .55 + video._FRAME_PERIOD)
