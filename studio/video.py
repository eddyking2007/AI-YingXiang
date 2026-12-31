"""Device pipeline. Raw frames never cross the capture/swap boundary into an output."""

from __future__ import annotations
import hashlib
import sys
import threading
import time
from pathlib import Path
from typing import Callable, NamedTuple

import cv2
import numpy as np
from PySide6.QtCore import QThread, Signal
from . import models


def camera_devices():
    """Return (label, capture spec, local identity) without exposing device paths."""
    import cv2_enumerate_cameras as enum

    backend = cv2.CAP_AVFOUNDATION if sys.platform == "darwin" else cv2.CAP_DSHOW
    try:
        devices = []
        for camera in enum.enumerate_cameras(backend):
            name = str(camera.name)
            if "obs virtual" in name.lower() or "obs-camera" in name.lower():
                continue
            path = getattr(camera, "path", None)
            key = hashlib.sha256(str(path).encode("utf-8", "surrogatepass")).hexdigest() if path else ""
            devices.append((name, (int(camera.index), backend), key))
        return devices
    except (OSError, RuntimeError, NotImplementedError, AttributeError):
        return []


def cameras():
    return [(name, spec) for name, spec, _ in camera_devices()]


def open_camera(spec):
    index, backend = spec
    cap = cv2.VideoCapture(index, backend)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError("摄像头无法打开。请确认权限，并关闭占用该设备的程序。")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS, 30)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


def read_image(path):
    photo = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if photo is None:
        raise ValueError("照片读取失败，请选 JPG 或 PNG 文件。")
    return photo


def fit(frame, size):
    w, h = size
    fh, fw = frame.shape[:2]
    scale = min(w / fw, h / fh)
    width, height = min(w, round(fw * scale)), min(h, round(fh * scale))
    if (fw, fh) != (width, height):
        method = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
        frame = cv2.resize(frame, (width, height), interpolation=method)
    dx, dy = (w - width) // 2, (h - height) // 2
    if (width, height) != size:
        frame = cv2.copyMakeBorder(
            frame, dy, h - height - dy, dx, w - width - dx, cv2.BORDER_CONSTANT, value=(26, 22, 19)
        )
    return np.ascontiguousarray(frame)


def cover(size):
    w, h = size
    a = np.full((h, w, 3), (34, 26, 20), dtype=np.uint8)
    center = (w // 2, h // 2)
    cv2.circle(a, center, h // 9, (65, 57, 45), -1, cv2.LINE_AA)
    cv2.circle(a, center, h // 9, (105, 200, 147), 2, cv2.LINE_AA)
    for x, f in zip(range(-2, 3), (0.25, 0.55, 1, 0.55, 0.25)):
        row = int(h * 0.045 * f)
        col = center[0] + int(x * h * 0.022)
        cv2.line(a, (col, center[1] - row), (col, center[1] + row), (149, 241, 175), 5, cv2.LINE_AA)
    return a


def marked(frame, size):
    """An opaque AI disclosure is burned into the outgoing video itself."""
    a = fit(frame, size).copy()
    x, y = int(size[0] * 0.035), int(size[1] * 0.05)
    cv2.rectangle(a, (x, y), (x + 119, y + 30), (38, 29, 20), -1)
    cv2.circle(a, (x + 14, y + 15), 4, (166, 235, 128), -1, cv2.LINE_AA)
    cv2.putText(
        a, "AI AVATAR", (x + 26, y + 21), cv2.FONT_HERSHEY_DUPLEX, 0.51, (245, 246, 230), 1, cv2.LINE_AA
    )
    return a


def virtual_device(size):
    import pyvirtualcam

    return pyvirtualcam.Camera(
        width=size[0], height=size[1], fps=25, fmt=pyvirtualcam.PixelFormat.BGR, backend="obs"
    )


# These bounds have separate meanings. A slow but responsive swapper should
# not be treated as a detector miss. The virtual camera runs at its own rate.
_FRAME_PERIOD = 1 / 25
_HOLD_PERIOD = 0.18
_CAMERA_GAP = 0.45
_CAMERA_TIMEOUT = 3.0
_RENDER_GAP = 1.25
_RENDER_TIMEOUT = 8.0
_CARD_RETRY = 3 * _RENDER_GAP


def _writer_busy(costs):
    # A fresh frame may borrow half a tick. If writes occupy that much
    # time on average, a duplicate can force a 100 ms cadence into
    # alternating 120 / 80 ms gaps. Count both sides of a jittery write,
    # not just consecutive overruns. Round away clock subtraction noise.
    return len(costs) >= 2 and round(sum(costs), 6) >= len(costs) * (_FRAME_PERIOD / 2)


class _OutputClock:
    """Advance a fresh composite by up to half a tick after a duplicate.

    Keep the 25 Hz clock anchored. A ready stream may keep an early slot
    but cannot accumulate more credit. A safety card always preempts it.
    """

    def __init__(self, now):
        self.tick = self.last = now
        self.previous = None
        self.repeated = False
        self._forget_cadence()

    def _forget_cadence(self):
        self.last_ready = self.interval = None
        self.recent = ()

    def _next_interval(self):
        # Some engines alternate fast and slow renders. Require three
        # consistent pairs before predicting from the same phase instead
        # of the overall average. One irregular pair cancels the hint.
        gaps = self.recent
        if (len(gaps) == 6 and abs(gaps[-1] - gaps[-2]) >= .35 * _FRAME_PERIOD
                and all(abs(a - b) <= .125 * _FRAME_PERIOD for a, b in zip(gaps, gaps[2:]))):
            return (gaps[-4] + gaps[-2]) / 2
        return self.interval

    def deadline(self, frame, live, *, ready_at=None):
        if self.previous is None:
            return self.tick
        target = self.tick
        if live and frame is not self.previous:
            if self.repeated:
                target -= _FRAME_PERIOD / 2
            elif ready_at is not None and ready_at <= self.tick - _FRAME_PERIOD / 2:
                # After an early write the next tick can be 60 ms away.
                # Keep the 40 ms spacing if a new frame is ready by the
                # half-tick. Later arrivals go back to the regular phase.
                target = min(target, self.last + _FRAME_PERIOD)
        elif (live and self.repeated and ready_at is not None
              and ready_at == self.last_ready):
            # A second duplicate just before a slow render completes would
            # block it for up to 20 ms. Give that slot to the new result if
            # it arrives. The renderer condition wakes us on any completion,
            # including a rejection, and the nominal tick never moves.
            interval = self._next_interval()
            if interval is not None:
                expected = self.last_ready + interval
                # A slightly overdue render can still use this slot. For one
                # due later, leave 4 ms of slack before the 20 ms cutoff.
                if -.5 * _FRAME_PERIOD <= expected - self.tick <= .4 * _FRAME_PERIOD:
                    target += _FRAME_PERIOD / 2
        # A delayed write may finish just before the next scheduled tick.
        # Space catch-up writes too. Protection bypasses this deadline.
        return max(target, self.last + _FRAME_PERIOD / 2)

    def sent(self, frame, now, *, restart=False, ready_at=None):
        if restart or now - self.tick >= _FRAME_PERIOD:
            self.tick = now
            self._forget_cadence()
        # Learn only from distinct live completions.
        # Protection, holds and pauses clear the hint.
        if ready_at is None:
            self._forget_cadence()
        elif frame is not self.previous:
            if self.last_ready is not None:
                gap = ready_at - self.last_ready
                if 1.5 * _FRAME_PERIOD <= gap < _CAMERA_GAP:
                    self.recent = (*self.recent[-5:], gap)
                else:
                    self.recent = ()
                # Allow half a tick of jitter around an established 80 ms
                # cadence. A 77 ms render following a 93 ms one should not
                # erase the prediction for the next slow frame.
                near_two_ticks = self.interval is not None and self.interval <= 2.5 * _FRAME_PERIOD
                minimum = (1.5 if near_two_ticks else 2) * _FRAME_PERIOD
                if minimum <= gap < _CAMERA_GAP:
                    self.interval = gap if self.interval is None else .75 * self.interval + .25 * gap
                else:
                    self.interval = None
            self.last_ready = ready_at
        self.tick += _FRAME_PERIOD
        self.repeated = not restart and frame is self.previous
        self.last, self.previous = now, frame


class _CaptureTiming(NamedTuple):
    seen: float      # Most recent valid read, including a repeated buffer.
    changed: float   # Most recent distinct frame.
    resumed: float   # First distinct frame after the last interruption.


class _VoiceHold(threading.Event):
    """Remember a release even if the entire hold passed between two polls."""

    released_at = -1.0

    def clear(self):
        if self.is_set():
            # Publish the cutoff before the output thread can observe False.
            self.released_at = time.monotonic()
        super().clear()


def _same_pixels(frame, previous):
    if frame.shape != previous.shape:
        return False
    # Reject ordinary motion cheaply. Only compare the full buffer if the
    # sparse grid matches; even one changed pixel between samples counts.
    step = max(1, frame.shape[0] // 16)
    return (np.array_equal(frame[::step, ::step], previous[::step, ::step])
            and cv2.norm(frame, previous, cv2.NORM_INF) == 0)


class LatestCamera:
    """Capture constantly and replace the last unread image to prevent stale queues."""

    def __init__(self, cap, *, cancel=None):
        self.cap = cap
        self.released = False
        # The output thread can be inside a blocking driver call. Observe
        # cancellation directly, but release the camera on its reader thread.
        self.stop = cancel if cancel is not None else threading.Event()
        self.changed = threading.Event()
        self.latest = None
        now = time.monotonic()
        self.timing = _CaptureTiming(now, now, 0.0)
        self._lock = threading.Lock()
        self.thread = threading.Thread(target=self._read, daemon=True)

    def _read(self):
        try:
            while not self.stop.is_set():
                try:
                    ok, frame = self.cap.read()
                except (cv2.error, OSError, RuntimeError):
                    ok, frame = False, None
                if (
                    not ok or not isinstance(frame, np.ndarray) or frame.ndim != 3
                    or frame.dtype != np.uint8 or frame.shape[2] != 3 or not frame.size
                ):
                    # A single dropped frame during refocus or a format change
                    # must not end a call. The output loop owns the timeout.
                    self.stop.wait(0.02)
                    continue
                self._publish(frame, time.monotonic())
        finally:
            if self.stop.is_set():
                self.changed.set()
            self.cap.release()
            self.released = True

    def _publish(self, frame, now):
        timing = self.timing
        if self.latest is not None and _same_pixels(frame, self.latest[1]):
            # A responsive camera can repeat a frozen image. It cannot
            # confirm re-entry, refresh a held pose or unmute a prior route.
            self.timing = timing._replace(seen=now)
            return
        resumed = now if now - timing.changed >= _CAMERA_GAP else timing.resumed
        # Some capture adapters refill the same buffer during the next read.
        owned = frame.copy()
        with self._lock:
            self.timing = _CaptureTiming(now, now, resumed)
            self.latest = (now, owned)
            self.changed.set()

    def read(self):
        self.changed.wait()
        with self._lock:
            self.changed.clear()
            return None if self.stop.is_set() else self.latest

    def close(self):
        self.stop.set()
        self.changed.set()
        self.thread.join(0.15)


class _Result(NamedTuple):
    captured: float
    elapsed: float
    size: tuple
    backend: str
    rendered: np.ndarray | None
    miss: bool
    reason: str
    completed: float | None = None
    totals: tuple[int, float] | None = None


class _Renderer:
    """Only this worker touches the live engine. Never enqueue raw frames."""

    def __init__(self, camera, engine, size):
        self.ready = threading.Condition()
        self._pending = []
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._run, args=(camera, engine, size), daemon=True)
        self.thread.start()

    def _put(self, result):
        # A slow OBS write must not block detection of someone entering or
        # leaving the frame. Preserve a hard rejection, the latest miss and
        # at most two following successes for re-entry. Only the last result
        # of a batch can reach the preview or OBS.
        with self.ready:
            pending = self._pending
            if isinstance(result, Exception) or (result.rendered is None and not result.miss):
                pending.clear()
            elif result.rendered is None:
                pending[:] = [r for r in pending if r.rendered is None and not r.miss]
            elif len(pending) >= 2 and pending[-2].rendered is not None:
                del pending[-2]
            pending.append(result)
            self.ready.notify()

    def _run(self, camera, engine, size):
        last_time, last_size = 0.0, None
        attempts, processing = 0, 0.0
        try:
            while not self.stop.is_set():
                packet = camera.read()
                if self.stop.is_set() or packet is None:
                    return
                captured, frame = packet
                capture_size = (frame.shape[1], frame.shape[0])
                if last_size and (last_size != capture_size or captured - last_time >= _CAMERA_GAP):
                    reset = getattr(engine, "reset_tracking", None)
                    if reset:
                        reset()
                last_time, last_size = captured, capture_size
                # Locate on the original frame. Resize the completed composite once.
                start = time.monotonic()
                swapped = engine.process(frame)
                elapsed = time.monotonic() - start
                attempts += 1
                processing += elapsed
                backend = engine.provider
                if getattr(engine, "enhancing", False) is True:
                    backend += " · AI 细节增强"
                miss = getattr(engine, "tracking_miss", False) is True
                reason = getattr(engine, "status", "")
                if swapped is not None and (
                    np.shares_memory(swapped, frame) or swapped.shape != frame.shape
                    or swapped.dtype != np.uint8 or cv2.norm(swapped, frame, cv2.NORM_INF) <= 1
                ):
                    # Fail closed even if a backend accidentally returns its input.
                    swapped, miss, reason = None, False, "画面未成功替换"
                self._put(_Result(
                    captured, elapsed, capture_size, backend,
                    None if swapped is None else marked(swapped, size),
                    miss, reason, time.monotonic(), (attempts, processing),
                ))
        except Exception as error:
            self._put(error)

    def get(self, timeout):
        with self.ready:
            self.ready.wait_for(lambda: self._pending, timeout)
            batch, self._pending = self._pending, []
        if batch and isinstance(batch[-1], Exception):
            raise batch[-1]
        return batch


class FrameGuard:
    """Debounce brief detection gaps using only finished, labelled frames."""

    def __init__(self, waiting):
        self.waiting = waiting
        self.previous = None
        self.valid_until = 0.0
        self.recovering = False
        self.confirm_until = 0.0
        self.holding = False
        self.route = None

    def expired(self, now):
        return self.holding and now >= self.valid_until

    def switch_route(self, route):
        if route != self.route:
            # Never replay a preview frame after starting or unmuting output.
            self.previous = None
            self.confirm_until = 0.0
            self.recovering |= self.holding
            self.holding = False
            self.route = route

    def select(self, rendered, tracking_miss, reason, now, route, *, completed=None):
        self.switch_route(route)
        if self.expired(now):
            self.previous = None
            self.recovering = True
        self.holding = False
        if rendered is not None:
            if self.recovering and now >= self.confirm_until:
                self.confirm_until = now + _RENDER_GAP
                return self.waiting, "正在重新确认人脸…"
            self.recovering = False
            self.confirm_until = 0.0
            self.previous = rendered
            # Time spent queued behind an OBS write counts towards the
            # lifetime of this pose. Test expiry against the live clock.
            self.valid_until = (now if completed is None else min(now, completed)) + _HOLD_PERIOD
            return rendered, "正在换脸"
        self.confirm_until = 0.0
        if tracking_miss and self.previous is not None and now < self.valid_until:
            self.holding = True
            return self.previous, "正在重新定位…"
        self.previous = None
        self.recovering = True
        return self.waiting, "已遮挡 · " + (reason or "未识别到单人脸")


class VideoSession(QThread):
    status = Signal(str)
    preview_ready = Signal()
    photo_advice = Signal(str)
    problem = Signal(str)
    output = Signal(bool, str)
    backend = Signal(str)
    # Completed attempts/s, processing ms, new preview images/s, new OBS
    # images/s (None when disconnected). The remote receiver is unobservable.
    stats = Signal(float, float, float, object)

    def __init__(
        self,
        root: Path,
        source: str,
        spec,
        size=(1280, 720),
        provider="auto",
        camera_factory: Callable = open_camera,
        virtual_factory: Callable = virtual_device,
        engine_factory=None,
    ):
        super().__init__()
        self.root, self.source, self.spec = root, source, spec
        self.size, self.provider = size, provider
        self._camera, self._virtual, self._factory = camera_factory, virtual_factory, engine_factory
        self.sharing = threading.Event()
        # A linked session can open OBS on its waiting card while the voice
        # engine warms up. Local preview keeps running independently.
        self.hold = _VoiceHold()
        self.cancel = threading.Event()
        self.preview_released = False
        self._preview = (None, None)
        self._preview_posted = False
        self.capture_size = None
        self._last_backend = None
        self.waiting = marked(cover(size), size)

    def _publish_preview(self, frame, deadline=None):
        previous = self._preview[0]
        self._preview = (frame, deadline)
        # One writer, one queued wake-up. No pixels travel in the event:
        # a busy UI must read the latest frame, including a newer cover.
        if frame is not previous and not self._preview_posted:
            self._preview_posted = True
            self.preview_ready.emit()

    def acknowledge_preview(self):
        # Clear before sampling so a subsequent publication can wake us.
        self._preview_posted = False

    def preview_state(self) -> tuple[np.ndarray | None, bool]:
        """Return the local picture and whether it expired during a stall."""
        frame, deadline = self._preview
        if deadline is not None and time.monotonic() >= deadline:
            return self.waiting, True
        return frame, False

    @property
    def last(self):
        return self.preview_state()[0]

    def stop(self):
        self.sharing.clear()
        self.cancel.set()

    def _engine(self):
        if self._factory:
            return self._factory()
        from .swap import SwapEngine

        directory = self.root / "runtime" / "models"
        directory = models.prepare_video(directory, self.status.emit, self.cancel.is_set)
        if self.cancel.is_set():
            return None
        self.status.emit("正在加载人脸模型…")
        return SwapEngine(directory, provider=self.provider, enhance=self.size[0] >= 1280)

    def _close_device(self, dev):
        if dev is not None:
            self._publish_preview(self.waiting)
            try:
                dev.send(self.waiting)
            except Exception:
                pass
            try:
                dev.close()
            except Exception:
                pass

    def _write(self, device, frame):
        """Return the completion time of a slow but successful safety card."""
        started = time.monotonic()
        device.send(frame)
        if frame is self.waiting:
            done = time.monotonic()
            if done >= started + _HOLD_PERIOD:
                return done
        return 0.0

    def run(self):
        camera = device = renderer = None
        route = (self.sharing.is_set(), self.hold.is_set(), self.hold.released_at)
        try:
            calibration = self.spec is None
            if not calibration:
                self.status.emit("正在检查模型…")
                engine = self._engine()
                if self.cancel.is_set():
                    return
                self.status.emit("正在识别照片…")
                engine.set_source(read_image(self.source))
                if self.cancel.is_set():
                    return
                self.photo_advice.emit(getattr(engine, "photo_advice", ""))
                self.status.emit("正在连接摄像头…")
                camera = LatestCamera(self._camera(self.spec), cancel=self.cancel)
                camera.thread.start()
                renderer = _Renderer(camera, engine, self.size)
            guard = FrameGuard(self.waiting)
            samples, then, elapsed = 0, time.monotonic(), 0.0
            totals = (0, 0.0)
            previews = writes = 0
            last_written = None
            write_costs = card_costs = ()
            clock = _OutputClock(then)
            last_result = last_completed = last_poll = then
            last_resume = last_processed = 0.0
            pending_since = None
            retry_until = 0.0
            accept_after = slow_card_at = 0.0
            card_delay = _CARD_RETRY
            covered_until = 0.0
            route_ready = True
            slow = False
            out, text = self.waiting, ""
            prev = ""
            while not self.cancel.is_set():
                if self.sharing.is_set() and device is None:
                    try:
                        device = self._virtual(self.size)
                        self._publish_preview(self.waiting)
                        slow_card_at = self._write(device, self.waiting)
                        clock.sent(self.waiting, time.monotonic(), restart=True)
                        self.output.emit(True, "OBS Virtual Camera")
                    except Exception as e:
                        self._close_device(device)
                        device = None
                        self.sharing.clear()
                        self.output.emit(False, str(e))
                if not self.sharing.is_set() and device is not None:
                    self._close_device(device)
                    device = None
                    self.output.emit(False, "")
                held = self.hold.is_set()
                released = self.hold.released_at
                new_route = (device is not None, held, released)
                if new_route != route:
                    # Do not send completed or in-flight frames from e.g. local
                    # preview into a newly opened or newly unmuted destination.
                    if route[0] == new_route[0] and not held:
                        accept_after = max(accept_after, released)
                    else:
                        accept_after = time.monotonic()
                    route_ready = False
                    guard.switch_route(new_route)
                    # switch_route clears the hold deadline. Clear the displayed
                    # frame too, even when the next inference has not returned.
                    out, text = self.waiting, "正在等待新画面…"
                    self._publish_preview(out)
                    # Never mix preview, muted and live rates in one sample.
                    previews = writes = samples = 0
                    elapsed = 0.0
                    then = time.monotonic()
                    last_written = None
                    write_costs = card_costs = ()
                    covered_until = 0.0
                    card_delay = _CARD_RETRY
                route = new_route
                live = device is not None and not held and not calibration
                wake_at = clock.deadline(out, live and out is not self.waiting, ready_at=last_completed)
                before_wait = time.monotonic()
                defer_copy = (live and out is last_written and out is not self.waiting
                              and _writer_busy(write_costs))
                if covered_until and out is self.waiting:
                    # A successful but blocking cover is already visible.
                    # Let either returning frame wake us instead of blocking
                    # the first confirmed frame behind a duplicate card.
                    wake_at = min(before_wait + 2 * _FRAME_PERIOD,
                                  last_poll + _HOLD_PERIOD - _FRAME_PERIOD / 2,
                                  max(covered_until, guard.confirm_until))
                elif defer_copy:
                    # Poll for safety every two ticks at most. A timeout
                    # alone isn't a reason to start another blocking copy.
                    wake_at = max(wake_at, min(before_wait + 2 * _FRAME_PERIOD,
                                               last_poll + _HOLD_PERIOD - _FRAME_PERIOD / 2,
                                               camera.timing.changed + _CAMERA_GAP,
                                               last_result + _RENDER_GAP))
                if guard.holding:
                    # A slow repeat can block both recovery and the safety
                    # card. Cap even a deferred poll at the pose's expiry.
                    wake_at = min(wake_at, guard.valid_until)
                delay = max(0.0, wake_at - before_wait)
                previously_live = out is not self.waiting
                if calibration:
                    self.cancel.wait(delay)
                    text = "测试卡 · 不采集画面"
                else:
                    batch = renderer.get(delay)
                    now = time.monotonic()
                    timing = camera.timing
                    # Match the absolute wake time above. Subtracting two
                    # timestamps can round down and keep a deferred poll
                    # spinning on the same already reached deadline.
                    camera_stalled = now >= timing.changed + _CAMERA_GAP
                    # Use the same absolute deadline as the local preview.
                    if now >= last_poll + _HOLD_PERIOD:
                        last_poll = now
                        # A pause can occur inside the wait itself. On wake,
                        # never resend the old frame. A distinct capture after
                        # a camera gap during that wait can start confirmation.
                        cutoff = before_wait
                        if now >= before_wait + _HOLD_PERIOD:
                            cutoff = timing.resumed if timing.resumed > before_wait else now
                        accept_after, route_ready = max(accept_after, cutoff), False
                        out, text = guard.select(None, False, "输出停顿，正在等待新画面", now, route)
                        # Give the other threads one bounded chance to wake.
                        # Repeated blocking writes must not extend this grace.
                        if not retry_until:
                            retry_until = now + _CAMERA_GAP
                    if timing.resumed > last_resume:
                        # A gap can begin and end between two output polls.
                        # Start confirmation and the render clock at the first
                        # new capture, not at a later polling deadline.
                        last_resume = timing.resumed
                        accept_after = max(accept_after, last_resume)
                        last_result, slow = max(last_result, last_resume), False
                        out, text = guard.select(None, False, "正在等待新画面", now, route)
                    # Camera interruptions can reset the display deadline but
                    # cannot keep a stuck render alive. Static input is idle
                    # once the last distinct frame has been processed.
                    if batch or timing.changed <= last_processed:
                        pending_since = None
                    elif pending_since is None:
                        pending_since = timing.changed
                    if now >= retry_until:
                        if now - timing.seen >= _CAMERA_TIMEOUT:
                            raise RuntimeError("摄像头已断开或没有返回画面。请检查设备后重新开启。")
                        if pending_since is not None and now - pending_since >= _RENDER_TIMEOUT:
                            raise RuntimeError("视频处理超时。请改用均衡画质或重新启动预览。")
                    if timing.seen >= accept_after and pending_since is None:
                        retry_until = 0.0
                    for result in batch or (None,):
                        if result is not None:
                            last_result = now
                            # The worker can finish while the device is still
                            # writing. Only its own timestamp measures cadence.
                            last_completed = now if result.completed is None else result.completed
                            last_processed = result.captured
                            slow = result.elapsed > _RENDER_GAP or (
                                result.captured >= accept_after and now - result.captured > _RENDER_GAP
                            )
                            self.capture_size = result.size
                            if result.backend != self._last_backend:
                                self.backend.emit(result.backend)
                                self._last_backend = result.backend
                            # Cumulative worker totals include jobs superseded
                            # in the bounded queue during a slow device write.
                            if result.totals is None:
                                elapsed += result.elapsed
                                samples += 1
                            else:
                                samples += result.totals[0] - totals[0]
                                elapsed += result.totals[1] - totals[1]
                                totals = result.totals
                        if camera_stalled or slow or now >= last_result + _RENDER_GAP:
                            if camera_stalled:
                                reason = ("正在等待摄像头恢复" if now >= timing.seen + _CAMERA_GAP
                                          else "摄像头画面未变化，正在等待新画面")
                            elif slow:
                                reason = "视频处理过慢，请切换到均衡画质"
                            else:
                                reason = "正在等待视频处理恢复"
                            out, text = guard.select(None, False, reason, now, route)
                            if not camera_stalled and not slow:
                                accept_after = max(accept_after, last_result + _RENDER_GAP)
                        elif result is not None and result.captured >= accept_after:
                            route_ready = True
                            out, text = guard.select(result.rendered, result.miss, result.reason, now,
                                                     route, completed=result.completed)
                        elif guard.expired(now):
                            out, text = guard.select(None, False, "正在重新定位", now, route)
                    if now - then >= 1:
                        span = now - then
                        self.stats.emit(samples / span, elapsed * 1000 / max(1, samples),
                                        previews / span, writes / span if device is not None else None)
                        samples, then, elapsed = 0, now, 0.0
                        previews = writes = 0
                if self.cancel.is_set():
                    break
                if text != prev:
                    self.status.emit(text)
                    prev = text
                publish_at = time.monotonic()
                if not calibration:
                    # Signal delivery can straddle a camera gap even during
                    # a short poll. Never publish the old result if input has
                    # stopped or resumed since selection. Recheck next poll.
                    timing = camera.timing
                    stale = out is not self.waiting and (
                        publish_at >= timing.changed + _CAMERA_GAP or timing.resumed > last_resume
                    )
                    if stale or publish_at >= last_poll + _HOLD_PERIOD or guard.expired(publish_at):
                        self._publish_preview(self.waiting)
                        continue
                if text:
                    # Renew on output polls, not on inference completions.
                    # A slow renderer is fine, but a known miss must still
                    # expire at the original deadline if the writer blocks.
                    preview_until = None
                    if out is not self.waiting:
                        preview_until = guard.valid_until if guard.holding else publish_at + _HOLD_PERIOD
                        if not guard.holding and out is not self._preview[0]:
                            previews += 1
                    self._publish_preview(out, preview_until)
                now = last_poll = publish_at
                protect = previously_live and out is self.waiting
                if covered_until and out is self.waiting and now < max(covered_until, guard.confirm_until):
                    continue
                if defer_copy and out is last_written:
                    continue
                deadline = clock.deadline(out, live and out is not self.waiting, ready_at=last_completed)
                # A blocked cover may have missed its retry tick while we
                # waited for a verdict. Once it is due and still needed,
                # don't move the blocking call one tick closer to re-entry.
                retry_ready = (live and out is self.waiting and slow_card_at and guard.recovering
                               and guard.confirm_until <= now and last_result >= slow_card_at + card_delay)
                fresh = (live and out is not self.waiting and not guard.holding
                         and last_result - last_processed < _CAMERA_GAP)
                # Skipped cover slots advanced the clock without a write.
                # Start a fresh cadence at the first confirmed composite.
                resume = fresh and slow_card_at and route_ready
                if not protect and now < deadline and not retry_ready and not resume:
                    continue
                clock.sent(out, now, restart=protect or resume, ready_at=last_completed if fresh else None)
                if device is not None and self.sharing.is_set():
                    try:
                        muted = held or self.hold.is_set() or released != self.hold.released_at
                        frame = self.waiting if not route_ready or muted else out
                        # A slow and a fast card can alternate. After the
                        # first good face, let the second one finish before
                        # risking another blocking copy of a visible card.
                        if (live and frame is self.waiting and guard.confirm_until > now
                                and last_written is self.waiting and _writer_busy(card_costs)):
                            continue
                        if not calibration and frame is self.waiting and slow_card_at:
                            # Retry when reads first stop, but not if the cover
                            # already succeeded during this outage. Otherwise
                            # another blocking write can consume both returning
                            # frames. Allow one in-flight job and two new ones.
                            new_outage = slow_card_at < timing.seen + _CAMERA_GAP <= now
                            stalled = camera_stalled or slow or now >= last_result + _RENDER_GAP
                            gap = _CARD_RETRY if stalled else card_delay
                            retry_at = max(slow_card_at + gap, guard.confirm_until)
                            # During a long absence the retry can fall just
                            # before the first returning frame completes.
                            # Wait for the next verdict or a stream gap.
                            pending = (live and guard.recovering and not camera_stalled and not slow
                                       and last_result < retry_at and now < last_result + _RENDER_GAP)
                            if not new_outage and (now < retry_at or pending):
                                continue
                        prior_card = slow_card_at
                        slow_card_at = self._write(device, frame)
                        done = time.monotonic()
                        card_delay = _CARD_RETRY
                        if live and guard.recovering and slow_card_at:
                            # Skip one duplicate if the visible cover consumed
                            # 5% of its retry window or blocked twice. Include
                            # the skipped write's estimated cost to stay near
                            # the following slot. A new outage still preempts.
                            cost = slow_card_at - now
                            if prior_card or cost >= .05 * _CARD_RETRY:
                                card_delay = min(_RENDER_TIMEOUT, 2 * _CARD_RETRY + cost)
                        covered_until = 0.0
                        covering = live and guard.recovering and frame is self.waiting and not slow_card_at
                        card_costs = (*card_costs[-1:], done - now) if covering else ()
                        if covering:
                            # The first cover has already been written. Back
                            # off on a half-tick cover only when live writes
                            # had already established the same bottleneck.
                            threshold = _FRAME_PERIOD / 2 if _writer_busy(write_costs) else _FRAME_PERIOD
                            covering = done >= now + threshold
                        if frame is not self.waiting or covering:
                            # Keep three pairs so alternating fast and slow
                            # calls have equal weight. Age out old spikes.
                            write_costs = (*write_costs[-5:], done - now)
                            if covering:
                                covered_until = done + _RENDER_GAP
                        else:
                            write_costs = ()
                        if frame is not self.waiting and not guard.holding and frame is not last_written:
                            writes += 1
                        last_written = frame
                    except Exception as e:
                        self._close_device(device)
                        device = None
                        self.sharing.clear()
                        self.output.emit(False, str(e))
        except Exception as e:
            if not self.cancel.is_set():
                self.problem.emit(str(e))
        finally:
            self.cancel.set()
            self._close_device(device)
            if renderer:
                renderer.stop.set()
            if camera:
                camera.close()
            if renderer:
                renderer.thread.join(0.5)
                # A driver may outlive the bounded joins. Never automatically
                # reopen that camera or load a second engine while it drains.
                self.preview_released = camera.released and not renderer.thread.is_alive()
            self._preview = (None, None)
