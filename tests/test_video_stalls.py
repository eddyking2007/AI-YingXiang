"""Simulate OBS calls that return slowly while capture and rendering continue."""
from collections import deque
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np
from PySide6.QtCore import Qt

from studio import video


SIZE = (192, 108)


class SlowOutputTests(TestCase):
    def run_session(self, jobs, duration, latency, *, linked=False, pulse=False, timing=None,
                    sharing=True, muted=False):
        """Each job has capture time, elapsed time and a token (0 reject, 1 miss)."""
        self.now, self.writes, self.errors = 0.0, [], []
        camera, renderer, device = Mock(), Mock(), Mock()
        session = video.VideoSession(
            Path("."), "synthetic", (0, 0), SIZE, camera_factory=lambda _: camera,
            virtual_factory=lambda _: device, engine_factory=Mock,
        )
        jobs = deque(jobs)

        def get(timeout):
            wake = self.now + timeout
            if jobs:
                capture, elapsed, _ = jobs[0]
                wake = min(wake, capture + elapsed)
            self.now = max(self.now, wake)
            if self.now >= duration:
                session.cancel.set()
            camera.timing = timing(self.now) if timing else video._CaptureTiming(self.now, self.now, 0)
            batch = []
            while jobs and jobs[0][0] + jobs[0][1] <= self.now:
                capture, elapsed, token = jobs.popleft()
                image = np.full((2, 2, 3), token, np.uint8) if token > 1 else None
                batch.append(video._Result(capture, elapsed, SIZE, "fake", image, token == 1,
                                           "no face", completed=capture + elapsed))
            return batch

        def send(frame):
            token = 0 if frame is session.waiting else int(frame[0, 0, 0])
            index = len(self.writes)
            self.writes.append((self.now, token))
            if pulse and index == 1:
                self.now += 0.015
                session.hold.set()
                self.now += 0.088
                session.hold.clear()
                self.now += 0.009
            else:
                self.now += latency(index)

        device.send.side_effect = send
        renderer.get = get
        session.problem.connect(self.errors.append, Qt.DirectConnection)
        self.rates = []
        session.stats.connect(lambda *values: self.rates.append(values), Qt.DirectConnection)
        if sharing:
            session.sharing.set()
        if muted:
            session.hold.set()
        if linked:
            session.hold.set()
            # A running voice route can release the hold as soon as OBS opens.
            session.output.connect(lambda ok, _: session.hold.clear() if ok else None, Qt.DirectConnection)
        clock = SimpleNamespace(monotonic=lambda: self.now)
        with (patch.object(video, "time", clock), patch.object(video, "read_image", return_value=None),
              patch.object(video, "LatestCamera", return_value=camera),
              patch.object(video, "_Renderer", return_value=renderer)):
            session.run()
        self.assertFalse(self.errors)
        if sharing:
            self.assertEqual(self.writes.pop()[1], 0)  # final card on device close
        return [token for _, token in self.writes if token]

    def test_metrics_separate_attempts_preview_and_new_obs_writes(self):
        for period, elapsed, delay, expected in (
            (.1, .09, 0., (10, 10, 10)),  # OBS also sends repeats
            (1 / 30, .03, 0., (30, 30, 25)),
            (.045, .0405, .095, (22, 10.5, 10.5)),  # batched while OBS blocks
        ):
            with self.subTest(period=period):
                jobs = [(.001 + i * period, elapsed, 10 + i) for i in range(129)]
                self.run_session(jobs, 4.15, lambda _: delay)
                self.assertGreaterEqual(len(self.rates), 3)
                for attempts, ms, preview, obs in self.rates[1:]:
                    self.assertAlmostEqual(ms, elapsed * 1000)
                    for measured, target in zip((attempts, preview, obs), expected):
                        self.assertAlmostEqual(measured, target, delta=1.1)

    def test_worker_totals_include_attempts_removed_from_the_bounded_queue(self):
        camera, engine = Mock(), Mock()
        source = np.zeros((108, 192, 3), np.uint8)
        camera.read.side_effect = [(i * .04, source) for i in range(12)] + [None]
        engine.process.return_value = source + 5
        engine.provider = "fake"
        worker = video._Renderer(camera, engine, SIZE)
        worker.thread.join(1)
        self.assertFalse(worker.thread.is_alive())
        batch = worker.get(0)
        self.assertEqual(len(batch), 2)
        self.assertEqual([r.totals[0] for r in batch], [11, 12])
        self.assertAlmostEqual(batch[1].totals[1] - batch[0].totals[1], batch[1].elapsed)

    def test_metrics_skip_cards_held_images_and_mute_and_identify_preview_only(self):
        for key, options, preview_target, obs_target in (
            (lambda i: 0, {}, 0, 0),
            (lambda i: 1 if i % 2 else i + 10, {}, 0, 0),
            (lambda i: i + 10, {"muted": True}, 10, 0),
            (lambda i: i + 10, {"sharing": False}, 10, None),
        ):
            jobs = [(.001 + i * .1, .09, key(i)) for i in range(43)]
            self.run_session(jobs, 4.15, lambda _: 0., **options)
            self.assertGreaterEqual(len(self.rates), 3)
            for attempts, ms, preview, obs in self.rates[1:]:
                self.assertAlmostEqual(attempts, 10, delta=1)
                self.assertAlmostEqual(ms, 90)
                self.assertAlmostEqual(preview, preview_target, delta=.9)
                self.assertEqual(obs, obs_target)

    def test_delayed_delivery_does_not_extend_last_good_pose_after_a_miss(self):
        # At ~9 fps frame 101 finishes at 223 ms. An OBS write starting
        # at 200 ms can leave it queued until 320 ms before the first miss.
        jobs = [(.001, .111, 100), (.101, .122, 101), (.201, .132, 1),
                (.301, .142, 1), (.434, .120, 102), (.534, .131, 103)]
        for stall in (0., .120):
            with self.subTest(stall=stall):
                live = self.run_session(jobs, .8, lambda n: stall if n == 5 else 0.)
                self.assertEqual(set(live), {100, 101, 103})
                cover = next(t for t, key in self.writes if t > .223 and not key)
                self.assertAlmostEqual(cover, .223 + video._HOLD_PERIOD)
                self.assertNotIn(101, [key for t, key in self.writes if t >= cover])

    def test_short_miss_within_pose_lifetime_still_avoids_a_card(self):
        jobs = [(.001, .111, 100), (.101, .122, 101), (.201, .071, 1),
                (.267, .116, 102)]
        self.run_session(jobs, .5, lambda n: .060 if n == 5 else 0.)
        self.assertEqual({key for t, key in self.writes if t >= .112}, {100, 101, 102})

    def test_slow_card_cannot_starve_the_two_fresh_frames_needed_for_reentry(self):
        jobs = [(0.01 + n * 0.095, 0.095, 100 + n) for n in range(40)]
        live = self.run_session(jobs, 3.5, lambda _: 0.181)
        # Captures 100 and 101 predate the first return. 102 must confirm.
        self.assertEqual(live[0], 103)
        self.assertGreaterEqual(len(set(live)), 4)
        for (_, first), (_, second) in zip(self.writes, self.writes[1:]):
            if first:
                self.assertEqual(second, 0)  # a stalled live write still forces protection

    def slow_protection(self, index, delay=.215):
        now, key = self.writes[index]
        return delay if now > .1 and not key else 0.

    def test_duplicate_slow_card_cannot_swallow_first_two_frames_after_a_freeze(self):
        # Camera reads keep returning the same buffer until 720 ms. At
        # 480 ms a safety card takes 215 ms to send. A duplicate at 695 ms
        # would occupy the writer until after both new frames have arrived.
        jobs = [(.01, .04, 110), (.72, .05, 111), (.82, .05, 112)]

        def timing(now):
            changed = max((t for t, _, _ in jobs if t <= now), default=0.)
            return video._CaptureTiming(now, changed, .72 if now >= .72 else 0.)

        live = self.run_session(jobs, 1.2, self.slow_protection, timing=timing)
        self.assertEqual(set(live), {110, 112})
        after = [(t, key) for t, key in self.writes if t > .45]
        self.assertEqual([key for _, key in after[:2]], [0, 112])
        self.assertLessEqual(after[1][0], .91)

    def test_duplicate_slow_card_cannot_swallow_first_two_frames_after_a_stalled_render(self):
        # Distinct captures continue while one render takes too long.
        # Discard that job, then recover on exactly two new confirmations.
        jobs = [(.01, .04, 110), (.08, 1.47, 109), (1.56, .05, 111), (1.66, .05, 112)]
        live = self.run_session(jobs, 2., self.slow_protection)
        self.assertEqual(set(live), {110, 112})
        self.assertLessEqual(next(t for t, key in self.writes if key == 112), 1.75)

    def test_card_returning_exactly_on_the_stall_deadline_also_backs_off(self):
        # The subtraction 1.50 - 1.32 rounds below 180 ms. A fourth
        # consecutive write would interrupt confirmation of frame 112.
        jobs = [(.01, .04, 110), (.08, 1.425, 109), (1.80, .045, 111), (1.90, .045, 112)]
        live = self.run_session(jobs, 2.17, lambda i: self.slow_protection(i, video._HOLD_PERIOD))
        self.assertEqual(set(live), {110, 112})

    def test_recurring_stall_after_every_fourth_write_does_not_freeze_output(self):
        jobs = [(0.01 + n * 0.095, 0.095, 100 + n) for n in range(50)]
        live = self.run_session(jobs, 4, lambda n: 0.195 if n and n % 4 == 0 else 0)
        self.assertGreaterEqual(len(set(live)), 5)
        self.assertGreater(live[-1], 125)

    def test_slow_render_can_finish_inflight_work_and_two_new_jobs(self):
        jobs = [(0.01 + n * 0.9, 0.9, 100 + n) for n in range(4)]
        live = self.run_session(jobs, 3, lambda _: 0.2)
        self.assertEqual(live, [102])

    def test_persistent_detection_failure_retries_the_card_without_uncovering(self):
        jobs = [(0.01 + n * 0.095, 0.095, 0) for n in range(50)]
        self.assertFalse(self.run_session(jobs, 4.5, lambda _: 0.2))
        self.assertGreaterEqual(len(self.writes), 2)

    def test_card_retry_cannot_interrupt_reentry_at_the_deadline(self):
        jobs = [(0.01 + n * 0.8, 0.75, 0) for n in range(4)]
        jobs.extend([(3.4, 0.4, 101), (3.9, 0.3, 102)])
        live = self.run_session(jobs, 4.5, lambda _: 0.181)
        self.assertEqual(live, [102])

    def test_release_at_open_rejects_frames_captured_while_voice_was_held(self):
        jobs = [(0.005, 0.024, 100), (0.105, 0.024, 101), (0.25, 0.024, 102)]
        live = self.run_session(jobs, 0.4, lambda n: 0.112 if not n else 0, linked=True)
        self.assertEqual(set(live), {102})

    def test_hold_and_release_inside_one_write_invalidates_old_and_queued_frames(self):
        jobs = [(0.005, 0.024, 100), (0.105, 0.024, 101), (0.25, 0.024, 102)]
        live = self.run_session(jobs, 0.4, lambda _: 0, pulse=True)
        self.assertEqual(live.count(100), 1)
        self.assertNotIn(101, live)
        self.assertIn(102, live)
