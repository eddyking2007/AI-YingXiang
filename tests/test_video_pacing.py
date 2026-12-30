"""Variable inference timings on the real virtual-camera output loop."""

from unittest import TestCase

import numpy as np

from studio import video
from tests import test_video_stalls as stalls
from tests.test_output_cadence import renders, replay


class VideoPacingTests(TestCase):
    def test_profile_renders_over_four_ticks_keep_their_own_rhythm(self):
        for costs in ((181,), (220,), (175, 227)):
            waits = []
            for phase in (1, 7, 15, 24, 34):
                jobs = renders(costs, phase, 20)
                writes = replay(jobs)
                times = np.array([t for t, _ in writes])
                self.assertLessEqual(abs(times - .04 * np.arange(len(times))).max(), .020 + 1e-9)
                first = {key: t for t, key in reversed(writes)}
                waits.extend(first[key] - c - d for c, d, key in jobs[4:])
            self.assertLess(np.mean(waits), .002)
            self.assertGreaterEqual(min(waits), -1e-9)

    def test_polling_a_completion_late_does_not_move_the_next_prediction(self):
        waits = []
        for phase in (1, 7, 15, 24, 34):
            jobs = renders((149,), phase, 20)
            writes = replay(jobs, latency=lambda _: .035)
            first = {key: t for t, key in reversed(writes)}
            waits.extend(first[key] - c - d for c, d, key in jobs[4:])
        self.assertLess(np.mean(waits), .006)

    def test_writes_occupying_a_whole_tick_yield_to_the_next_new_frame(self):
        # At 55 ms per write, sending copies at 315, 480, 645 ms
        # makes an 81 ms render alternate between 55 and 110 ms.
        for latency in (.040, .045, .055, .059, .060):
            for costs in ((81,), (145,), (181,), (77, 123)):
                with self.subTest(latency=latency, costs=costs):
                    jobs = renders(costs, 1, 18)
                    writes = replay(jobs, latency=lambda _: latency)
                    first = {key: t for t, key in reversed(writes)}
                    np.testing.assert_allclose([first[k] for _, _, k in jobs[4:]],
                                               [c + d for c, d, _ in jobs[4:]])

    def test_suppressed_repeat_yields_to_rejection_and_requires_two_new_faces(self):
        jobs = renders((81,), 1, 4)
        jobs.extend([(.335, .055, 0), (.42, .062, 14), (.52, .065, 15)])
        writes = replay(jobs, stop=.8, latency=lambda _: .055)
        card = next(t for t, k in writes if t > .325 and not k)
        self.assertAlmostEqual(card, .390)
        self.assertEqual({k for t, k in writes if t >= card}, {0, 15})

    def test_slow_writer_never_repeats_a_held_pose_past_its_deadline(self):
        # Frame 13 completes at 325 ms. A miss arrives at 408 ms, while
        # the 115 ms writer is busy until 500 ms. Even the last 5 ms of
        # the hold must not be spent starting another copy of frame 13.
        jobs = renders((81,), 1, 4)
        expiry = sum(jobs[-1][:2]) + video._HOLD_PERIOD
        jobs.extend([(.333, .075, 1), (.550, .070, 14), (.630, .070, 15)])
        for latency in (.055, .115):
            with self.subTest(latency=latency):
                writes = replay(jobs, stop=.9, latency=lambda _: latency)
                card = next(t for t, key in writes if t > .325 and not key)
                self.assertAlmostEqual(card, expiry)
                self.assertEqual(sum(key == 13 for _, key in writes), 1)
                self.assertEqual({key for t, key in writes if t >= card}, {0, 15})

    def test_slow_writer_during_a_hold_wakes_for_rejection_or_recovery(self):
        for token in (0, 14):
            with self.subTest(token=token):
                jobs = renders((81,), 1, 4)
                jobs.extend([(.333, .075, 1), (.420, .060, token)])
                writes = replay(jobs, stop=.52, latency=lambda _: .055)
                self.assertEqual([key for t, key in writes if t > .325], [token])
                self.assertAlmostEqual(writes[-1][0], .480)

    def test_no_blocking_repeat_just_before_camera_outage(self):
        # 1.17 - .72 rounds below .45. Keep a finite poll budget so a
        # regression fails instead of spinning on the synthetic clock.
        for freeze in (.33, .72):
            driver = stalls.SlowOutputTests()
            polls = 0

            def timing(now):
                nonlocal polls
                polls += 1
                self.assertLess(polls, 100)
                return video._CaptureTiming(min(now, freeze), min(now, freeze), 0)

            driver.run_session(renders((81,), 1, 4), freeze + .6, lambda _: .055, timing=timing)
            card = next(t for t, k in driver.writes if t > .325 and not k)
            self.assertAlmostEqual(card, freeze + video._CAMERA_GAP)
            self.assertEqual([k for t, k in driver.writes if t > .325 and k], [])

    def test_slow_render_does_not_lose_its_slot_to_a_periodic_duplicate(self):
        # Capture advances while a single profile takes 455 ms. Repeating
        # the previous write after 450 ms would block the next for 120 ms.
        jobs = renders((455,), 1, 8)
        writes = replay(jobs, latency=lambda _: .125)
        np.testing.assert_allclose([t for t, k in writes if k > 10],
                                   [c + d for c, d, _ in jobs[1:]])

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
        for costs in ((77, 93), (78, 84, 87, 85, 78, 91, 95, 86, 83, 79),
                      (77, 125), (81, 123), (88, 112, 86, 113, 89, 111)):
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

    def test_three_matching_pairs_required_and_interruption_clears_prediction(self):
        jobs = renders((77, 125), 1.125, 7)
        ready = {key: c + d for c, d, key in jobs}
        writes = replay(jobs, stop=ready[16] + .09)
        for interruption in ("hold", "cover", "stall", "irregular"):
            with self.subTest(interruption=interruption):
                clock = video._OutputClock(0.)
                for t, key in writes:
                    clock.sent(key, t, ready_at=ready.get(key))
                    if key < 16:
                        self.assertEqual(clock._next_interval(), clock.interval)
                self.assertAlmostEqual(clock._next_interval(), .125)
                if interruption == "irregular":
                    clock.sent(17, clock.tick, ready_at=ready[16] + .105)
                    self.assertEqual(clock._next_interval(), clock.interval)
                else:
                    if interruption == "stall":
                        late = clock.tick + .2
                        clock.sent(17, late, ready_at=late)
                    else:
                        clock.sent(0, clock.tick, restart=interruption == "cover")
                    self.assertIsNone(clock._next_interval())

    def test_rejection_preempts_predicted_slow_render_and_requires_two_new_frames(self):
        jobs = renders((77, 125), 1.125, 7)
        # A duplicate due at 800 ms is deferred for the expected 809 ms
        # render. An actual rejection at 805 ms must preempt that wait.
        jobs.extend([(.705, .100, 0), (.820, .068, 17), (.890, .120, 18)])
        writes = replay(jobs)
        mask = next(t for t, key in writes if t > .75 and not key)
        self.assertAlmostEqual(mask, .805)
        self.assertEqual({key for t, key in writes if t >= mask}, {0, 18})

    def test_sudden_switch_to_steady_renders_cannot_accumulate_delay(self):
        # Instead of the predicted 123 ms, the next render takes only 90 ms
        # and finishes at 800.125 ms, just after a duplicate went out.
        jobs = renders((81, 123) * 3 + (81,) + (90,) * 11, 17.125, 18)
        writes = replay(jobs)
        first = [next(t for t, token in writes if token == key) for _, _, key in jobs]
        delay = [t - c - d for t, (c, d, _) in zip(first, jobs)]
        self.assertLessEqual(max(delay[7:]), video._FRAME_PERIOD / 2 + 1e-9)
        np.testing.assert_allclose(delay[9:], 0, atol=1e-9)

    def test_blocked_write_during_alternation_discards_backlog_before_reentry(self):
        jobs = renders((77, 125), 1.125, 16)
        writes = replay(jobs, latency=lambda n: .2 if n == 19 else 0.)
        resumed = writes[19][0] + .2
        self.assertEqual(writes[19][1], 16)
        self.assertEqual(writes[20][1], 0)
        fresh = [key for capture, _, key in jobs if capture >= resumed]
        self.assertEqual(next(key for _, key in writes[20:] if key), fresh[1])

    def test_rejection_preempts_delayed_duplicate_and_requires_fresh_confirmation(self):
        jobs = renders((77, 93), 15, 5)
        jobs.extend([(.46, .065, 0), (.54, .055, 15), (.62, .055, 16)])
        writes = replay(jobs)
        masked = next(t for t, key in writes if t > .48 and not key)
        self.assertAlmostEqual(masked, .525)
        self.assertEqual({key for t, key in writes if t >= masked}, {0, 16})
