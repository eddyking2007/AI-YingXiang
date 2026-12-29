"""Drive the real capture, swap and output threads with numbered, synthetic frames."""
from contextlib import contextmanager
from pathlib import Path
from queue import Empty, Queue
from threading import Event, get_ident
import time
from unittest import TestCase
from unittest.mock import patch

import numpy as np
from PySide6.QtCore import Qt

from studio.video import FrameGuard, LatestCamera, VideoSession

SIZE = (192, 108)
CARD = 34  # B channel of the waiting card outside the watermark


def wait_for(ready, timeout=2):
    until = time.monotonic() + timeout
    while not ready():
        if time.monotonic() >= until:
            raise AssertionError("Timed out waiting for video thread")
        time.sleep(0.005)


class Capture:
    def __init__(self):
        self.feed = Queue()
        self.released = False
        self.auto = None
        self.frozen = False
        self.sequence = 0

    def read(self):
        fresh = False
        try:
            item = self.feed.get(timeout=0.015)
        except Empty:
            item = self.auto
            fresh = not self.frozen
        if isinstance(item, Exception):
            raise item
        if item is None:
            return False, None
        if isinstance(item, int):
            item = np.full((108, 192, 3), item, np.uint8)
            if fresh:
                self.sequence = self.sequence % 255 + 1
                item[1, 1, 1] = self.sequence
        return True, item

    def release(self):
        self.released = True


class Engine:
    provider = "CPU"
    status = ""

    def __init__(self):
        self.resets = 0
        self.blocked = Event()
        self.release = Event()
        self.inputs = []

    def reset_tracking(self):
        self.resets += 1

    def set_source(self, _):
        pass

    def process(self, frame):
        item = int(frame[0, 0, 0])
        self.inputs.append(item)
        self.tracking_miss = item == 1
        if item in (1, 2):
            self.status = "未识别人脸" if item == 1 else "检测到多张人脸"
            return None
        if item == 3:
            return frame
        if item == 4:
            return frame.copy()
        if item == 5:
            self.blocked.set()
            self.release.wait(4)
        if item == 6:
            time.sleep(0.24)
        # Successful composites occupy a separate range from every raw input.
        return np.full_like(frame, 100 + item)


class VideoRecoveryTests(TestCase):
    def setUp(self):
        self.enterContext(patch("studio.video.read_image", return_value=None))
        self.cam = Capture()
        self.engine = Engine()
        self.sent = []
        self.closed = False
        self.statuses, self.errors = [], []
        self.video = VideoSession(
            Path("."), "synthetic", (0, 0), SIZE,
            camera_factory=lambda _: self.cam,
            virtual_factory=lambda _: self,
            engine_factory=lambda: self.engine,
        )
        self.video.status.connect(self.statuses.append, Qt.DirectConnection)
        self.video.problem.connect(self.errors.append, Qt.DirectConnection)

    def send(self, frame):
        self.sent.append(int(frame[-1, -1, 0]))

    def close(self):
        self.closed = True

    def start(self, item, share=True):
        if share:
            self.video.sharing.set()
        self.cam.feed.put(item)
        self.video.start()

    def tearDown(self):
        self.video.stop()
        self.engine.release.set()
        self.assertTrue(self.video.wait(2000))
        if self.sent:
            self.assertTrue(self.closed)
            self.assertEqual(self.sent[-1], CARD)
            self.assertTrue(all(v == CARD or v >= 100 for v in self.sent))
        self.assertTrue(self.cam.released)

    def test_retry_dropped_empty_and_invalid_frames_without_restarting_call(self):
        self.start(10)
        wait_for(lambda: 110 in self.sent)
        for item in (None, OSError(), np.zeros((0, 0, 3), np.uint8), np.zeros((8, 8), np.uint8), 11):
            self.cam.feed.put(item)
        wait_for(lambda: 111 in self.sent)
        self.assertEqual(self.engine.inputs, [10, 11])
        self.assertNotIn(CARD, self.sent[self.sent.index(110):])
        self.assertFalse(self.errors)

    def test_no_new_frame_after_miss_cannot_prolong_last_good_image(self):
        self.start(10)
        wait_for(lambda: 110 in self.sent)
        self.cam.feed.put(1)
        wait_for(lambda: "正在重新定位…" in self.statuses)
        wait_for(lambda: self.sent[-1] == CARD)
        self.assertIn("已遮挡 · 正在重新定位", self.statuses)

    def test_capture_stall_covers_then_requires_two_distinct_new_frames(self):
        self.start(10)
        wait_for(lambda: 110 in self.sent)
        wait_for(lambda: self.sent[-1] == CARD)
        self.assertIn("已遮挡 · 正在等待摄像头恢复", self.statuses)
        self.cam.feed.put(11)
        wait_for(lambda: "正在重新确认人脸…" in self.statuses)
        self.cam.feed.put(12)
        wait_for(lambda: 112 in self.sent)
        self.assertNotIn(111, self.sent)
        self.assertEqual(self.engine.resets, 1)
        self.cam.feed.put(np.full((216, 384, 3), 13, np.uint8))
        wait_for(lambda: 113 in self.sent)
        self.assertEqual(self.video.capture_size, (384, 216))
        self.assertEqual(self.engine.resets, 2)
        self.assertFalse(self.errors)

    def test_static_pixels_do_not_confirm_reentry_or_cause_device_timeout(self):
        self.enterContext(patch("studio.video._CAMERA_GAP", 0.15))
        self.enterContext(patch("studio.video._CAMERA_TIMEOUT", 0.35))
        self.enterContext(patch("studio.video._RENDER_TIMEOUT", 0.32))
        self.cam.frozen = True
        self.cam.auto = 10
        self.start(10)
        wait_for(lambda: 110 in self.sent)
        wait_for(lambda: "未变化" in self.statuses[-1])
        time.sleep(0.30)
        self.assertTrue(self.video.isRunning())
        self.assertIs(self.video.last, self.video.waiting)
        self.assertEqual(self.engine.inputs, [10])
        self.cam.auto = 11
        wait_for(lambda: "重新确认" in self.statuses[-1])
        time.sleep(0.06)
        self.assertIs(self.video.last, self.video.waiting)
        self.cam.auto = 12
        wait_for(lambda: self.sent[-1] == 112)
        self.assertNotIn(111, self.sent)
        self.assertFalse(self.errors)

    def test_old_camera_buffer_after_read_stall_cannot_uncover_the_face(self):
        self.start(10)
        wait_for(lambda: 110 in self.sent)
        wait_for(lambda: self.sent[-1] == CARD)
        start = len(self.sent)
        self.cam.frozen = True
        self.cam.auto = 10
        wait_for(lambda: "未变化" in self.statuses[-1])
        time.sleep(0.12)
        self.assertEqual(self.engine.inputs, [10])
        self.assertTrue(all(v == CARD for v in self.sent[start:]))
        self.cam.auto = 11
        wait_for(lambda: "重新确认" in self.statuses[-1])
        self.cam.auto = 12
        wait_for(lambda: self.sent[-1] == 112)
        self.assertNotIn(110, self.sent[start:])
        self.assertNotIn(111, self.sent)

    def test_duplicate_preview_never_replayed_after_start_or_voice_unmute(self):
        self.cam.frozen = True
        self.cam.auto = 10
        self.start(10, share=False)
        wait_for(lambda: self.video.last is not None and self.video.last[-1, -1, 0] == 110)
        self.video.sharing.set()
        wait_for(lambda: len(self.sent) >= 3)
        self.assertIs(self.video.last, self.video.waiting)
        self.video.hold.set()
        wait_for(lambda: len(self.sent) >= 5)
        self.cam.auto = 11
        wait_for(lambda: self.video.last[-1, -1, 0] == 111)
        self.video.hold.clear()
        offset = len(self.sent)
        wait_for(lambda: len(self.sent) >= offset + 3)
        self.assertTrue(all(v == CARD for v in self.sent))
        self.assertIs(self.video.last, self.video.waiting)
        self.cam.auto = 12
        wait_for(lambda: self.sent[-1] == 112)
        self.assertTrue(all(v in (CARD, 112) for v in self.sent))

    def test_two_fresh_frames_suffice_even_after_long_empty_startup(self):
        self.enterContext(patch("studio.video._RENDER_GAP", 0.24))
        process = self.engine.process

        def delayed(frame):
            time.sleep(0.1)
            return process(frame)

        self.engine.process = delayed
        self.start(None)
        wait_for(lambda: any("等待摄像头恢复" in s for s in self.statuses))
        self.cam.feed.put(11)
        wait_for(lambda: "重新确认" in self.statuses[-1])
        self.cam.feed.put(12)
        wait_for(lambda: self.sent[-1] == 112)
        self.assertNotIn(111, self.sent)
        self.assertFalse(self.errors)

    def test_multiple_faces_and_passthrough_output_clear_history(self):
        self.start(10)
        wait_for(lambda: 110 in self.sent)
        for code in (2, 3, 4):
            self.cam.feed.put(code)
            wait_for(lambda: self.sent[-1] == CARD)
            before = len(self.statuses)
            self.cam.feed.put(11)
            wait_for(lambda: "正在重新确认人脸…" in self.statuses[before:])
            self.cam.feed.put(12 + code)
            wait_for(lambda: 112 + code in self.sent)
        self.assertNotIn(111, self.sent)

    def test_inflight_preview_never_replayed_on_start_or_unmute(self):
        self.start(5, share=False)
        self.assertTrue(self.engine.blocked.wait(1))
        self.video.hold.set()
        self.video.sharing.set()
        wait_for(lambda: len(self.sent) >= 2)
        self.engine.release.set()
        self.cam.feed.put(10)
        wait_for(lambda: self.video.last is not None and self.video.last[-1, -1, 0] == 110)
        self.video.hold.clear()
        remaining = len(self.sent)
        wait_for(lambda: len(self.sent) >= remaining + 2)
        self.cam.feed.put(11)
        wait_for(lambda: 111 in self.sent)
        self.assertTrue(all(v in (CARD, 111) for v in self.sent))

    def test_switching_output_during_a_miss_clears_both_displays(self):
        self.start(10, share=False)
        wait_for(lambda: self.video.last is not None)
        for unmuting in (False, True):
            if unmuting:
                self.video.hold.set()
                wait_for(lambda: self.video.last is self.video.waiting)
                self.cam.feed.put(10)
                wait_for(lambda: self.video.last[-1, -1, 0] == 110)
            self.cam.feed.put(1)
            wait_for(lambda: self.statuses[-1] == "正在重新定位…")
            if unmuting:
                self.video.hold.clear()
            else:
                self.video.sharing.set()
            offset = len(self.sent)
            wait_for(lambda: len(self.sent) >= offset + 3)
            self.assertIs(self.video.last, self.video.waiting)
            self.assertTrue(all(v == CARD for v in self.sent[offset:]))
            self.cam.feed.put(11)
            wait_for(lambda: self.statuses[-1] == "正在重新确认人脸…")
            self.cam.feed.put(12)
            wait_for(lambda: self.sent[-1] == 112)
        self.assertNotIn(111, self.sent)

    @contextmanager
    def blocked_writer(self, token=110):
        busy, resume = Event(), Event()
        send = self.send

        def pause(frame):
            send(frame)
            if self.sent[-1] == token and not busy.is_set():
                busy.set()
                resume.wait(2)

        self.send = pause
        self.start(10)
        try:
            self.assertTrue(busy.wait(1))
            yield
        finally:
            resume.set()

    def test_multiface_result_preempts_queued_single_while_writer_is_busy(self):
        with self.blocked_writer():
            self.cam.feed.put(11)
            wait_for(lambda: 11 in self.engine.inputs)
            self.cam.feed.put(2)
            wait_for(lambda: 2 in self.engine.inputs)
        wait_for(lambda: self.sent[-1] == CARD)
        self.assertNotIn(111, self.sent)
        self.assertIs(self.video.last, self.video.waiting)
        self.cam.feed.put(12)
        wait_for(lambda: self.statuses[-1] == "正在重新确认人脸…")
        self.cam.feed.put(13)
        wait_for(lambda: self.sent[-1] == 113)
        self.assertNotIn(112, self.sent)

    def test_blocked_writer_cannot_freeze_preview_during_multiface_or_replay_on_return(self):
        with self.blocked_writer():
            self.cam.feed.put(2)
            wait_for(lambda: 2 in self.engine.inputs)
            wait_for(lambda: self.video.last is self.video.waiting, timeout=0.8)
            self.assertTrue(self.video.preview_state()[1])
            self.assertEqual(self.sent[-1], 110)  # Still inside the same send.
            self.cam.feed.put(11)
            wait_for(lambda: 11 in self.engine.inputs)
        wait_for(lambda: self.sent[-1] == CARD)
        self.cam.feed.put(12)
        wait_for(lambda: self.statuses[-1] == "正在重新确认人脸…")
        self.assertIs(self.video.last, self.video.waiting)
        self.cam.feed.put(13)
        wait_for(lambda: self.sent[-1] == 113)
        self.assertEqual(int(self.video.last[-1, -1, 0]), 113)
        self.assertTrue(all(value in (CARD, 113) for value in self.sent[self.sent.index(110) + 1:]))

    def test_stop_during_stalled_send_finishes_with_one_card_and_one_close(self):
        with patch.object(self, "close", wraps=self.close) as close:
            with self.blocked_writer():
                self.cam.feed.put(11)
                wait_for(lambda: 11 in self.engine.inputs)
                self.video.stop()
                close.assert_not_called()
            self.assertTrue(self.video.wait(1500))
            close.assert_called_once()
        self.assertEqual(self.sent[self.sent.index(110):], [110, CARD])
        self.assertIsNone(self.video.last)

    def test_stop_releases_camera_on_reader_thread_before_blocked_send_returns(self):
        entered, resume = Event(), Event()
        reads, releases = [], []
        read, release = self.cam.read, self.cam.release

        def capture():
            reads.append(get_ident())
            if len(reads) > 1:
                entered.set()
                resume.wait(3)
            return read()

        def close():
            releases.append(get_ident())
            release()

        self.cam.read, self.cam.release = capture, close
        with self.blocked_writer():
            try:
                self.assertTrue(entered.wait(1))
                self.video.stop()
                self.assertFalse(self.cam.released)  # A driver read is in flight.
                self.cam.feed.put(11)
            finally:
                resume.set()
            wait_for(lambda: self.cam.released, timeout=0.8)
            self.assertTrue(self.video.isRunning())
            self.assertFalse(self.closed)
        self.assertTrue(self.video.wait(1500))
        self.assertEqual(releases, [reads[0]])
        self.assertEqual(self.engine.inputs, [10])
        self.assertTrue(self.video.preview_released)

    def test_slow_device_open_does_not_replay_a_startup_frame(self):
        with self.blocked_writer(CARD):
            wait_for(lambda: 10 in self.engine.inputs)
            time.sleep(0.20)
        wait_for(lambda: len(self.sent) >= 2)
        self.assertTrue(all(value == CARD for value in self.sent))
        self.cam.feed.put(11)
        wait_for(lambda: self.statuses[-1] == "正在重新确认人脸…")
        self.cam.feed.put(12)
        wait_for(lambda: self.sent[-1] == 112)
        self.assertNotIn(111, self.sent)

    def test_stalled_output_discards_all_results_captured_during_the_write(self):
        with self.blocked_writer():
            self.cam.feed.put(11)
            wait_for(lambda: 11 in self.engine.inputs)
            time.sleep(0.20)
            self.cam.feed.put(12)
            wait_for(lambda: 12 in self.engine.inputs)
        wait_for(lambda: self.sent[-1] == CARD)
        self.assertIs(self.video.last, self.video.waiting)
        self.cam.feed.put(13)
        wait_for(lambda: self.statuses[-1] == "正在重新确认人脸…")
        self.cam.feed.put(14)
        wait_for(lambda: self.sent[-1] == 114)
        self.assertTrue(all(value in (CARD, 110, 114) for value in self.sent))

    def test_repeated_late_results_explain_the_cover_then_recover(self):
        self.enterContext(patch("studio.video._RENDER_GAP", 0.12))
        self.cam.auto = 6
        self.start(6)
        wait_for(lambda: len(self.engine.inputs) >= 3)
        self.assertTrue(any("处理过慢" in msg for msg in self.statuses))
        self.assertTrue(all(v == CARD for v in self.sent))
        self.cam.auto = 12
        wait_for(lambda: 112 in self.sent)
        self.assertNotIn(106, self.sent)
        self.assertFalse(self.errors)

    def test_slow_inference_keeps_obs_fed_without_misreporting_camera_loss(self):
        self.cam.auto = 6
        self.start(6)
        wait_for(lambda: self.sent.count(106) >= 7)
        self.assertNotIn(CARD, self.sent[self.sent.index(106):])
        self.assertNotIn("已遮挡 · 正在等待摄像头恢复", self.statuses)
        self.assertLess(len(self.engine.inputs), self.sent.count(106))

    def test_stalled_engine_is_covered_and_its_late_result_is_discarded(self):
        self.enterContext(patch("studio.video._RENDER_GAP", 0.20))
        self.start(10)
        wait_for(lambda: 110 in self.sent)
        self.cam.feed.put(5)
        self.assertTrue(self.engine.blocked.wait(1))
        self.cam.auto = 12
        wait_for(lambda: self.sent[-1] == CARD)
        self.assertIn("已遮挡 · 正在等待视频处理恢复", self.statuses)
        self.engine.release.set()
        wait_for(lambda: 112 in self.sent)
        self.assertNotIn(105, self.sent)
        self.assertIn("正在重新确认人脸…", self.statuses)

    def test_permanent_camera_loss_closes_output_and_reports_fault(self):
        self.enterContext(patch("studio.video._CAMERA_TIMEOUT", 0.25))
        self.start(10)
        wait_for(lambda: 110 in self.sent)
        self.assertTrue(self.video.wait(1500))
        self.assertIn("摄像头已断开", self.errors[0])
        self.assertTrue(self.closed)

    def test_engine_timeout_closes_output_without_waiting_for_a_hung_provider(self):
        self.enterContext(patch("studio.video._RENDER_TIMEOUT", 0.25))
        self.cam.auto = 10
        self.start(5)
        self.assertTrue(self.engine.blocked.wait(1))
        self.assertTrue(self.video.wait(1500))
        self.assertIn("视频处理超时", self.errors[0])
        self.assertTrue(self.closed)

    def test_a_hung_provider_still_times_out_when_the_camera_repeats_the_same_frame(self):
        self.enterContext(patch("studio.video._CAMERA_GAP", 0.12))
        self.enterContext(patch("studio.video._RENDER_TIMEOUT", 0.30))
        self.cam.auto = 5
        self.cam.frozen = True
        self.start(5)
        self.assertTrue(self.engine.blocked.wait(1))
        self.assertTrue(self.video.wait(1500))
        self.assertIn("视频处理超时", self.errors[0])
        self.assertTrue(all(v == CARD for v in self.sent))


class ConfirmationTests(TestCase):
    def test_capture_tracks_short_gaps_and_reused_buffers_between_output_polls(self):
        camera = LatestCamera(Capture())
        t = camera.timing.seen
        frame = np.zeros((108, 192, 3), np.uint8)
        camera._publish(frame, t + 0.01)
        _, original = camera.read()
        camera._publish(frame, t + 0.21)
        self.assertFalse(camera.changed.is_set())
        self.assertEqual(camera.timing.seen, t + 0.21)
        self.assertEqual(camera.timing.changed, t + 0.01)
        # One pixel outside the comparison grid changes in a reused buffer.
        frame[1, 1, 1] = 1
        camera._publish(frame, t + 0.471)
        self.assertEqual(camera.timing.resumed, t + 0.471)
        self.assertTrue(camera.changed.is_set())
        self.assertEqual(original[1, 1, 1], 0)
        self.assertEqual(camera.read()[1][1, 1, 1], 1)

    def test_route_roundtrip_between_inference_results_clears_history(self):
        guard = FrameGuard(CARD)
        live = (True, False)
        self.assertEqual(guard.select(10, False, "", 0, live)[0], 10)
        guard.switch_route((False, False))
        guard.switch_route(live)
        self.assertEqual(guard.select(None, True, "", 0.06, live)[0], CARD)

    def test_confirmation_cannot_survive_a_long_interruption(self):
        guard = FrameGuard(CARD)
        route = (True, False)
        self.assertEqual(guard.select(None, False, "", 0, route)[0], CARD)
        self.assertEqual(guard.select(10, False, "", 0.1, route)[0], CARD)
        self.assertEqual(guard.select(11, False, "", 2.1, route)[0], CARD)
        self.assertEqual(guard.select(12, False, "", 2.4, route)[0], 12)
