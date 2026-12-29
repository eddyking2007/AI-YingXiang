"""Controlled output-loop timing. No device, model or wall-clock sleeps."""
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np
from PySide6.QtCore import Qt

from studio import video

SIZE = (192, 108)
CARD = 34


class OutputClockTests(TestCase):
    def test_only_a_new_live_frame_after_a_repeat_can_borrow_time(self):
        clock = video._OutputClock(0)
        a, b, c = object(), object(), object()
        clock.sent(a, 0, restart=True)
        self.assertAlmostEqual(clock.deadline(b, True), 0.04)
        clock.sent(a, 0.04)
        self.assertAlmostEqual(clock.deadline(a, True), 0.08)
        self.assertAlmostEqual(clock.deadline(b, False), 0.08)
        self.assertAlmostEqual(clock.deadline(b, True), 0.06)
        clock.sent(b, 0.06)
        self.assertAlmostEqual(clock.deadline(c, True), 0.12)
        clock.sent(c, 0.12)
        self.assertAlmostEqual(clock.tick, 0.16)

    def test_late_writes_and_protection_reset_the_clock_without_bursts(self):
        clock = video._OutputClock(0)
        image, card = object(), object()
        clock.sent(image, 0)
        clock.sent(image, 0.058)
        self.assertAlmostEqual(clock.deadline(object(), True), 0.078)
        clock.sent(card, 0.059, restart=True)
        self.assertAlmostEqual(clock.deadline(image, True), 0.099)
        clock.sent(image, 0.35)
        self.assertAlmostEqual(clock.tick, 0.39)

    def test_late_wake_cannot_bunch_fresh_or_duplicate_writes(self):
        clock, a, b = video._OutputClock(0), object(), object()
        self.assertEqual(clock.deadline(a, False), 0)
        clock.sent(a, 0)
        clock.sent(a, 0.04)
        # A 79 ms write leaves only 1 ms before the next scheduled tick.
        clock.sent(b, 0.119)
        self.assertAlmostEqual(clock.deadline(b, True), 0.139)
        self.assertAlmostEqual(clock.deadline(object(), True), 0.139)
        self.assertAlmostEqual(clock.deadline(b, False), 0.139)
        clock.sent(b, 0.139)
        self.assertAlmostEqual(clock.deadline(b, True), 0.16)
        self.assertAlmostEqual(clock.deadline(object(), True), 0.159)


class OutputTimingTests(TestCase):
    def replay(self, polls, *, write_pause=0, on_status=None):
        """Each poll supplies wall time, latest distinct capture and completed jobs."""
        self.now = 0.0
        self.sent, self.errors, self.statuses = [], [], []
        self.previews = []
        self.camera = camera = Mock()
        camera.timing = video._CaptureTiming(0, 0, 0)
        camera.read.return_value = None
        engine, device = Mock(), Mock()
        # Let the empty synthetic input end immediately. Drive the real
        # result queue with the exact completions between consecutive polls.
        renderer = video._Renderer(camera, engine, SIZE)
        renderer.thread.join(1)
        self.assertFalse(renderer.thread.is_alive())
        drain = renderer.get
        polls = iter(polls)
        session = video.VideoSession(
            Path("."), "synthetic", (0, 0), SIZE, camera_factory=lambda _: camera,
            virtual_factory=lambda _: device, engine_factory=lambda: engine,
        )

        def get(_timeout):
            self.previews.append(None if session.last is None else int(session.last[-1, -1, 0]))
            step = next(polls, None)
            if step is None:
                session.cancel.set()
                return []
            self.now, changed, jobs = step
            if changed is not None:
                timing = camera.timing
                resumed = changed if changed - timing.changed >= video._CAMERA_GAP else timing.resumed
                camera.timing = video._CaptureTiming(changed, changed, resumed)
            for capture, key in jobs:
                frame = np.full((108, 192, 3), key, np.uint8) if key >= 100 else None
                renderer._put(video._Result(capture, 0.005, SIZE, "fake", frame, key == 1, "miss"))
            return drain(0)

        def send(frame):
            key = int(frame[-1, -1, 0])
            self.sent.append(key)
            if key == 110 and write_pause:
                # The capture worker kept running throughout this write.
                self.now += write_pause
                camera.timing = video._CaptureTiming(self.now, self.now, 0)

        device.send.side_effect = send
        renderer.get = get
        session.sharing.set()
        session.problem.connect(self.errors.append, Qt.DirectConnection)
        session.status.connect(self.statuses.append, Qt.DirectConnection)
        if on_status:
            session.status.connect(lambda text: on_status(text, session), Qt.DirectConnection)
        clock = SimpleNamespace(monotonic=lambda: self.now)
        with (patch.object(video, "time", clock), patch.object(video, "read_image", return_value=None),
              patch.object(video, "LatestCamera", return_value=camera),
              patch.object(video, "_Renderer", return_value=renderer)):
            session.run()
        self.assertEqual(self.sent[-1], CARD)
        self.sent.pop()  # Device close always sends a final card.

    def test_pause_after_selection_cannot_publish_old_or_queued_frames(self):
        def pause(text, _session):
            if text == "正在换脸" and self.now == 0.09:
                self.now += 0.45

        prior = [(0.04, 0.03, [(0.03, 109)]), (0.06, 0.05, [(0.05, 1)])]
        for active in (False, True):
            with self.subTest(active=active):
                self.replay((prior if active else []) + [
                    (0.09, 0.08, [(0.08, 110)]),
                    (0.54, 0.50, [(0.10, 2), (0.40, 111), (0.50, 112)]),
                    (0.57, 0.56, [(0.56, 113)]),
                    (0.61, 0.60, [(0.60, 114)]),
                ], on_status=pause)
                self.assertFalse(self.errors)
                self.assertEqual(self.sent, [CARD] + ([109] if active else []) + [CARD, 114])
                self.assertEqual(self.previews[-4:], [CARD, CARD, CARD, 114])

    def test_reentry_cannot_flash_an_old_face_if_camera_stalls_during_publication(self):
        for resume in (None, 0.62, 0.60):
            with self.subTest(resume=resume):
                def pause(text, _session):
                    if text == "正在换脸" and self.now == 0.56:
                        self.now = 0.65
                        if resume is not None:
                            restart = resume if resume - 0.16 >= video._CAMERA_GAP else 0.
                            self.camera.timing = video._CaptureTiming(resume, resume, restart)

                # Last distinct capture at 160 ms. During the 90 ms signal
                # the camera either stops, resumes after 460 ms, or returns
                # just in time (440 ms). Only the last case has no gap.
                self.replay([
                    (0.04, 0.03, [(0.03, 109)]),
                    (0.08, 0.06, [(0.06, 2)]),
                    (0.14, 0.10, [(0.10, 110)]),
                    (0.24, 0.16, []), (0.34, None, []), (0.44, None, []),
                    (0.54, None, []), (0.56, None, [(0.16, 111)]),
                    (0.67, None, []),
                    (0.72, 0.70, [(0.70, 112)]),
                    (0.77, 0.75, [(0.75, 113)]),
                ], on_status=pause)
                self.assertFalse(self.errors)
                for frames in (self.sent, self.previews):
                    self.assertEqual(frames[-1], 113)
                    self.assertNotIn(110, frames)
                    if resume == 0.60:
                        self.assertIn(111, frames)
                    else:
                        self.assertNotIn(111, frames)
                        self.assertNotIn(112, frames)

    def test_miss_that_expires_before_publication_immediately_masks_preview(self):
        def pause(text, _session):
            if text.startswith("正在重新定位"):
                self.now += 0.04  # Short pause, but the earlier pose expires at 220 ms.

        self.replay([
            (0.04, 0.03, [(0.03, 110)]),
            (0.20, 0.19, [(0.19, 1)]),
            (0.24, 0.23, []),
            (0.29, 0.28, [(0.28, 111)]),
            (0.33, 0.32, [(0.32, 112)]),
        ], on_status=pause)
        self.assertFalse(self.errors)
        self.assertEqual(self.sent, [CARD, 110, CARD, CARD, 112])
        self.assertEqual(self.previews, [CARD, 110, CARD, CARD, CARD, 112])

    def test_short_write_during_miss_cannot_extend_preview_past_pose_expiry(self):
        self.replay([
            (0.04, 0.03, [(0.03, 110)]),
            (0.14, 0.13, [(0.13, 1)]),
            (0.24, 0.23, []),
            (0.29, 0.28, [(0.28, 111)]),
            (0.34, 0.33, [(0.33, 112)]),
        ], write_pause=0.10)
        self.assertFalse(self.errors)
        # The second write ends at 240 ms, past the 220 ms pose deadline
        # even though the write itself took less than the stall threshold.
        self.assertEqual(self.previews, [CARD, 110, CARD, CARD, CARD, 112])
        self.assertEqual(self.sent, [CARD, 110, 110, CARD, CARD, 112])

    def test_pause_across_poll_and_signal_cannot_revive_an_expired_preview(self):
        def pause(text, _session):
            if text == "正在换脸" and self.now == 0.21:
                self.now += 0.06  # 130 ms poll + 60 ms signal = 190 ms pause.

        self.replay([
            (0.04, 0.03, [(0.03, 109)]),
            (0.08, 0.07, [(0.07, 1)]),
            (0.21, 0.20, [(0.20, 110)]),
            (0.27, 0.26, []),
            (0.32, 0.31, [(0.31, 111)]),
            (0.38, 0.37, [(0.37, 112)]),
        ], on_status=pause)
        self.assertFalse(self.errors)
        self.assertEqual(self.sent, [CARD, 109, 109, CARD, CARD, 112])
        self.assertEqual(self.previews[-4:], [CARD, CARD, CARD, 112])

    def test_slow_inference_does_not_trigger_preview_stall_while_output_is_responsive(self):
        self.replay([(0.04, 0.03, [(0.03, 110)])] +
                    [(n * 0.04, n * 0.04, []) for n in range(2, 10)])
        self.assertFalse(self.errors)
        self.assertEqual(self.previews, [CARD] + [110] * 9)

    def test_sharing_change_during_pause_rechecks_route_before_reopening(self):
        def pause(text, session):
            if text.startswith("正在重新定位"):
                session.sharing.clear()
                self.now += 0.19
            elif text == "正在换脸" and self.now > 0.30:
                session.sharing.set()

        self.replay([
            (0.04, 0.03, [(0.03, 110)]),
            (0.06, 0.05, [(0.05, 1)]),
            (0.25, 0.24, []),
            (0.29, 0.28, [(0.28, 111)]),
            (0.33, 0.32, [(0.32, 112)]),
            (0.38, 0.37, [(0.325, 113)]),
            (0.43, 0.42, [(0.42, 114)]),
        ], on_status=pause)
        self.assertFalse(self.errors)
        self.assertEqual(self.sent, [CARD, 110, CARD, CARD, CARD, 114])
        self.assertEqual(self.previews[2], CARD)

    def test_calibration_can_pause_without_a_capture_clock(self):
        self.now = 0
        device, camera, engine = Mock(), Mock(), Mock()
        session = video.VideoSession(Path("."), "", None, SIZE, camera_factory=camera,
                                     virtual_factory=lambda _: device, engine_factory=engine)
        session.sharing.set()
        errors = []
        session.problem.connect(errors.append, Qt.DirectConnection)

        def wait(_timeout):
            self.now += 0.45
            if self.now >= 0.90:
                session.cancel.set()

        with (patch.object(video, "time", SimpleNamespace(monotonic=lambda: self.now)),
              patch.object(session.cancel, "wait", side_effect=wait)):
            session.run()
        self.assertFalse(errors)
        camera.assert_not_called()
        engine.assert_not_called()
        self.assertEqual(device.send.call_count, 3)  # open, regular send, close
        self.assertTrue(all(call.args[0] is session.waiting for call in device.send.call_args_list))

    def test_pause_inside_get_cannot_resend_the_previous_frame(self):
        self.replay([
            (0.04, 0.005, [(0.005, 110)]),
            (0.32, None, []),
            (0.37, 0.36, [(0.36, 111)]),
            (0.42, 0.41, [(0.41, 112)]),
        ])
        self.assertFalse(self.errors)
        self.assertEqual(self.sent, [CARD, 110, CARD, CARD, 112])

    def test_no_duplicate_opening_write_and_no_early_stale_frame(self):
        self.replay([
            (0.0, None, []),
            (0.04, 0.03, [(0.03, 110)]),
            (0.08, 0.07, []),
            (0.09, 0.08, [(0.08, 111)]),
            (0.101, 0.10, [(0.10, 112)]),
            (0.102, 0.101, [(0.101, 2)]),
        ])
        self.assertFalse(self.errors)
        self.assertEqual(self.sent, [CARD, 110, 110, 112, CARD])

    def test_late_write_coalesces_new_frames_but_cannot_delay_protection(self):
        self.replay([
            (0.04, 0.03, [(0.03, 110)]),
            (0.119, 0.10, [(0.10, 111)]),
            (0.120, 0.11, [(0.11, 112)]),
            (0.140, 0.13, [(0.13, 113)]),
            (0.141, 0.135, [(0.135, 2)]),
        ], write_pause=0.079)
        self.assertFalse(self.errors)
        self.assertEqual(self.sent, [CARD, 110, 111, 113, CARD])

    def test_resume_allows_capture_to_wake_before_or_after_output(self):
        for first_poll in (4.10, 4.12):
            with self.subTest(first_poll=first_poll):
                polls = [(0.04, 0.005, [(0.005, 110)])]
                if first_poll < 4.12:
                    polls.append((first_poll, None, []))
                polls.extend([(4.12, 4.11, [(4.11, 111)]), (4.20, 4.19, [(4.19, 112)])])
                self.replay(polls)
                self.assertFalse(self.errors)
                self.assertNotIn(111, self.sent)
                self.assertEqual(self.sent[-2:], [CARD, 112])

    def test_long_write_does_not_cause_a_render_timeout_or_replay(self):
        self.replay([
            (0.04, 0.005, [(0.005, 110)]),
            (8.21, None, [(8.10, 111), (8.18, 112)]),
            (8.27, 8.26, [(8.26, 113)]),
            (8.34, 8.33, [(8.33, 114)]),
        ], write_pause=8.2)
        self.assertFalse(self.errors)
        self.assertEqual(self.sent, [CARD, 110, CARD, CARD, 114])

    def test_write_at_exact_preview_deadline_discards_queued_motion(self):
        # The GUI already covered at the absolute deadline. Comparing an
        # elapsed float instead would show 112 immediately and skip recovery.
        self.replay([
            (0.16, 0.15, [(0.15, 110)]),
            (0.16 + video._HOLD_PERIOD, None, [(0.22, 111), (0.28, 112)]),
            (0.40, 0.39, [(0.39, 113)]),
            (0.45, 0.44, [(0.44, 114)]),
        ], write_pause=video._HOLD_PERIOD)
        self.assertFalse(self.errors)
        self.assertEqual(self.sent, [CARD, 110, CARD, CARD, 114])
        self.assertEqual(self.previews, [CARD, CARD, CARD, CARD, 114])

    def test_short_write_sends_only_latest_or_card_and_preserves_two_frame_reentry(self):
        self.replay([
            (0.04, 0.005, [(0.005, 110)]),
            (0.13, 0.12, [(0.04, 111), (0.07, 112), (0.10, 113)]),
            (0.24, 0.23, [(0.15, 114), (0.18, 115), (0.22, 2)]),
            (0.35, 0.34, [(0.26, 116), (0.28, 1), (0.33, 117)]),
            (0.48, 0.47, [(0.37, 2), (0.39, 1), (0.42, 118), (0.46, 119)]),
        ], write_pause=0.12)
        self.assertFalse(self.errors)
        self.assertEqual(self.sent, [CARD, 110, 113, CARD, CARD, 119])

    def test_repeated_pauses_cannot_prevent_device_timeout(self):
        self.replay([(0.04, 0.005, [(0.005, 110)]), (4.10, None, []),
                     (4.40, None, []), (4.70, None, [])])
        self.assertIn("摄像头已断开", self.errors[0])
        self.assertEqual(self.sent[2:], [CARD, CARD])

    def test_camera_gaps_do_not_extend_a_hung_render_indefinitely(self):
        polls = [(0.04, 0.005, [(0.005, 110)])]
        polls.extend((n * 0.04, n * 0.04 if n % 15 == 0 else None, []) for n in range(1, 226))
        self.replay(polls)
        self.assertIn("视频处理超时", self.errors[0])
        self.assertLess(self.now, 8.7)
