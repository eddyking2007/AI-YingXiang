"""Drive the real capture, swap and output threads with numbered, synthetic frames."""
from pathlib import Path
from queue import Empty, Queue
from threading import Event
import time
from unittest import TestCase
from unittest.mock import patch

import numpy as np
from PySide6.QtCore import Qt

from studio.video import FrameGuard, VideoSession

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

    def read(self):
        try:
            item = self.feed.get(timeout=0.015)
        except Empty:
            item = self.auto
        if isinstance(item, Exception):
            raise item
        if item is None:
            return False, None
        if isinstance(item, int):
            item = np.full((108, 192, 3), item, np.uint8)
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


class ConfirmationTests(TestCase):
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
