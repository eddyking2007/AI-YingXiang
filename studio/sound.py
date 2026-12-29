"""Audio worker and device selection, shared by Windows and macOS."""

from __future__ import annotations
import re
import sys
from pathlib import Path
from queue import Queue, Empty
import threading
from PySide6.QtCore import Qt, QSignalBlocker, QThread, QTimer, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QWidget, QVBoxLayout, QHBoxLayout, QSlider, QFileDialog, QMessageBox, QDialog
from .visuals import label, button, Picker
from .voice import VoiceEngine, can_scan_offline, virtual_audio


def call_output(name):
    """Suggest only the playback side documented in the setup guide."""
    pattern = r"\b(?:blackhole\s+2ch|vb-cable)\b" if sys.platform == "darwin" else r"\bcable input\b"
    return bool(re.search(pattern, name, re.IGNORECASE))


class AudioWorker(QThread):
    inventory = Signal(dict)
    status = Signal(dict)
    failure = Signal(str)
    complete = Signal(str)

    def __init__(self, root):
        super().__init__()
        self.engine = VoiceEngine(root)
        self.tasks = Queue()
        self.quit_flag = threading.Event()

    def post(self, name, *args):
        self.tasks.put((name, args))

    def stop(self):
        self.quit_flag.set()
        self.post("exit")

    def run(self):
        ready = False
        scan_only = False
        last_rev = -1
        downloading = None
        try:
            while not self.quit_flag.is_set():
                try:
                    name, args = self.tasks.get(timeout=0.25 if ready else 1)
                except Empty:
                    name, args = "poll", ()
                if self.quit_flag.is_set():
                    break
                if not ready and name == "poll":
                    continue
                try:
                    imported = None
                    if name == "cancel_preparation":
                        # Never prepare or retry a failed daemon to cancel it.
                        if self.engine.cancel_preparation():
                            ready = scan_only = False
                            downloading = None
                            last_rev = -1
                            self.status.emit(self.engine.status())
                        continue
                    if name == "devices" and not ready:
                        self.engine.prepare(cached_only=True)
                        ready = scan_only = True
                    elif name == "refresh" or (not ready and name != "stop") or (
                        scan_only and name in ("start", "import_model", "download_sample")
                    ):
                        info = self.engine.prepare()
                        scan_only = False
                        if name == "refresh" and info.get("error") and not info.get("ready"):
                            self.engine.retry_download()
                        ready = True
                        last_rev = -1
                    if self.quit_flag.is_set():
                        break
                    if name not in ("poll", "refresh", "devices"):
                        result = getattr(self.engine, name)(*args)
                        if name == "import_model":
                            imported = result
                        elif name == "download_sample":
                            downloading = args[0]
                        elif name == "cancel_sample":
                            downloading = None
                    info = self.engine.status()
                    if name == "start" and info["state"] == "stopped":
                        raise RuntimeError("变声未启动，请重新检查音色和设备。")
                    if info["models_rev"] != last_rev or name in ("devices", "import_model") or downloading:
                        inv = self.engine.inventory()
                        if imported:
                            inv["imported"] = imported
                        self.inventory.emit(inv)
                        last_rev = info["models_rev"]
                        if downloading:
                            row = next((v for v in inv["samples"] if v["id"] == downloading), None)
                            progress = (row or {}).get("progress") or {}
                            if not row or row.get("model_id") or progress.get("error"):
                                downloading = None
                            if not row:
                                self.failure.emit("音色已从列表移除。请刷新后重新选择。")
                            elif progress.get("error"):
                                self.failure.emit("音色下载失败。" + progress["error"])
                    if info["error"] and not info["ready"] and not info["total"]:
                        ready = False
                    self.status.emit(info)
                except Exception as exc:
                    if name in ("refresh", "devices", "poll"):
                        ready = False
                    downloading = None
                    if name in ("poll", "start", "set_pitch"):
                        self.engine.stop()
                    self.failure.emit(str(exc))
                finally:
                    if name != "poll":
                        self.complete.emit(name)
        finally:
            self.engine.close()


class Sound(QWidget):
    changed = Signal(str, float, float)
    warn = Signal(str)
    command_started = Signal()

    def __init__(self, root, prefs):
        super().__init__()
        self.root = Path(root)
        self.worker = AudioWorker(root)
        self.worker.inventory.connect(self.update_list)
        self.worker.status.connect(self.update_status)
        self.worker.failure.connect(self.failure)
        self.worker.complete.connect(self.done)
        self.prefs = prefs
        self.state = "stopped"
        self.ready = False
        self.pending = ""
        self.activated = False
        self.samples = []
        self.wanted_sample = None
        self.fail_note = ""
        self._missing_devices = {}
        self._unselected = set()
        self._progress = ""
        self._paused = False
        l = QVBoxLayout(self)
        l.setContentsMargins(0, 0, 0, 0)
        l.setSpacing(8)
        row = QHBoxLayout()
        row.addWidget(label("AI 音色", "title"))
        row.addStretch()
        self.importer = button("导入本地音色", self.import_model, "link", 25)
        self.importer.setToolTip("选择可信来源的 RVC v2 音色文件（.pth）")
        row.addWidget(self.importer)
        l.addLayout(row)
        self.load = button("加载音色和设备", self.reload, "regular", 40)
        l.addWidget(self.load)
        self.models = Picker()
        self.models.setAccessibleName("AI 音色")
        self.models.addItem("等待音色列表")
        self.models.currentIndexChanged.connect(self.reflect)
        l.addWidget(self.models)
        self.download = button("下载音色", self.download_model, "regular", 33)
        l.addWidget(self.download)
        row = QHBoxLayout()
        row.addWidget(label("音调", "key"))
        self.pitch_value = label("0 半音", "value")
        row.addStretch()
        row.addWidget(self.pitch_value)
        l.addLayout(row)
        self.pitch = QSlider(Qt.Horizontal)
        self.pitch.setAccessibleName("调节音调，单位为半音")
        self.pitch.setRange(-12, 12)
        self.pitch.setFixedHeight(19)
        self.pitch.valueChanged.connect(self.tune)
        self.delay = QTimer(self)
        self.delay.setSingleShot(True)
        self.delay.timeout.connect(self.apply_pitch)
        self.pitch.setValue(int(prefs.value("pitch", 0)))
        l.addWidget(self.pitch)
        row = QHBoxLayout()
        row.addWidget(label("麦克风输入", "key"))
        row.addStretch()
        self.refresh = button("刷新设备", self._refresh_clicked, "link", 24)
        row.addWidget(self.refresh)
        l.addLayout(row)
        self.source = Picker()
        self.sink = Picker()
        self.source.addItem("尚未检测麦克风")
        self.sink.addItem("尚未检测输出设备")
        self.source.setAccessibleName("麦克风输入")
        self.sink.setAccessibleName("变声输出")
        self.source.currentIndexChanged.connect(lambda i: self._device_changed("inputs", i))
        self.sink.currentIndexChanged.connect(lambda i: self._device_changed("outputs", i))
        l.addWidget(self.source)
        l.addWidget(label("变声输出", "key"))
        l.addWidget(self.sink)
        self.notice = label("", "key", True)
        self.notice.setAccessibleName("变声设置提示")
        self.notice.setMinimumHeight(38)
        l.addWidget(self.notice)
        self.run_btn = button("开启变声", self.toggle, "primary", 42)
        l.addWidget(self.run_btn)
        l.addStretch()
        self.reflect()

    def activate(self):
        if not self.activated:
            self.reload()

    def action(self, cmd, *args):
        if not self.activated:
            if cmd in ("stop", "cancel_sample"):
                return
            self.activated = True
            self.worker.start()
        self.pending = cmd
        self.fail_note = ""
        self.reflect()
        self.command_started.emit()
        self.worker.post(cmd, *args)

    def reload(self):
        if self.pending or self.wanted_sample or self.state in ("running", "loading", "starting"):
            return
        self._paused = False
        self.action("refresh")

    def cancel_preparation(self):
        if (self.activated and not self.ready and self.pending in ("", "refresh")
                and self.state in ("stopped", "error") and not self.wanted_sample):
            self.action("cancel_preparation")

    def refresh_devices(self) -> bool:
        """Rescan on foreground/manual refresh, without starting media or a download."""
        if self.pending or self.wanted_sample or self.state in ("running", "loading", "starting"):
            return False
        if self._paused or (not self.activated and not can_scan_offline(self.root)):
            return False
        self.action("devices")
        return True

    def _refresh_clicked(self):
        if self._paused or self.fail_note or self.state == "error":
            self.reload()
        else:
            self.refresh_devices()

    def tune(self, n):
        self.pitch_value.setText(f"{n:+} 半音" if n else "0 半音")
        self.prefs.setValue("pitch", n)
        self.delay.start(160)

    def apply_pitch(self):
        if self.state == "running":
            self.worker.post("set_pitch", self.pitch.value())

    def import_model(self):
        file, _ = QFileDialog.getOpenFileName(self, "导入可信来源的本地音色", "", "RVC v2 音色文件 (*.pth)")
        if file:
            self.wanted_sample = None
            self.action("import_model", Path(file))

    def select_sample(self):
        data = self.models.currentData()
        if data and data[0] == "sample":
            return next((r for r in self.samples if r["id"] == data[1]), None)

    def download_model(self):
        row = self.select_sample()
        if not row:
            return
        if self.wanted_sample == row["id"]:
            self.wanted_sample = None
            return self.action("cancel_sample", row["id"])
        dlg = QDialog(self)
        dlg.setWindowTitle("获取音色")
        dlg.setFixedWidth(395)
        col = QVBoxLayout(dlg)
        col.setSpacing(15)
        col.setContentsMargins(23, 22, 23, 22)
        col.addWidget(label(row["name"], "title"))
        col.addWidget(
            label(
                f"从 VCClient 音色库下载约 {row['bytes'] / 1e6:.0f} MB。使用前请确认该音色允许你的使用场景。",
                "dim",
                True,
            )
        )
        if row.get("terms_url"):
            col.addWidget(
                button(
                    "查看音色使用条款", lambda: QDesktopServices.openUrl(QUrl(row["terms_url"])), "quiet"
                )
            )
        row_buttons = QHBoxLayout()
        row_buttons.addWidget(button("取消", dlg.reject))
        row_buttons.addWidget(button("确认下载", dlg.accept, "primary"))
        col.addLayout(row_buttons)
        if dlg.exec() == QDialog.Accepted:
            self.wanted_sample = row["id"]
            self.action("download_sample", row["id"])

    def current_model(self):
        data = self.models.currentData()
        return data[1] if data and data[0] == "local" else None

    def missing_model(self):
        data = self.models.currentData()
        return bool(data and data[0] == "missing")

    def valid_route(self):
        source, target = self.source.currentData(), self.sink.currentData()
        return bool(source and target and source != target and not virtual_audio(self.source.currentText()))

    def audition_route(self):
        """Pin a local audition to the selected tone and physical endpoints."""
        name = self.sink.currentText()
        if self.sink.currentData() and not virtual_audio(name) and not call_output(name):
            return self.current_model(), self.source.currentData(), self.sink.currentData()
        return None

    def route_problem(self, *, wechat=True) -> str:
        """First actionable blocker, evaluated only from local UI state."""
        if self.pending:
            return {
                "refresh": "正在准备变声组件和音频设备…",
                "devices": "正在重新检测麦克风和输出设备…",
                "import_model": "正在导入音色…",
                "start": "正在启动变声…",
                "stop": "正在停止变声…",
                "download_sample": "正在下载音色…",
                "cancel_sample": "正在取消下载…",
                "cancel_preparation": "正在停止准备语音组件…",
            }.get(self.pending, "正在更新声音设置…")
        if self._paused:
            return "已停止准备语音组件。点「重新检测」可继续。"
        if self.fail_note or self.state == "error":
            return "变声遇到问题。请点「重新检测」，再检查音色和设备。"
        if not self.ready:
            if not self.activated:
                return "点击「加载音色和设备」或导入本地音色。首次准备需联网。"
            return self._progress or "变声组件尚未就绪，请刷新设备。"
        if self.wanted_sample:
            return "正在下载音色。完成后会自动选中。"
        if self.missing_model():
            return "上次音色已不可用。请重新选择或导入本地音色。"
        if not self.current_model():
            if self.select_sample():
                if not any(self.models.itemData(i)[0] == "local" for i in range(self.models.count())
                           if self.models.itemData(i)):
                    return "本机还没有音色，变声未启动。请下载所选音色或导入本地音色。"
                return "请先下载所选音色，或导入本地音色。"
            return "变声未启动。请先选择音色，或点「导入本地音色」。"
        if not self.source.currentData() or virtual_audio(self.source.currentText()):
            if "inputs" in self._missing_devices:
                return "上次的麦克风已断开。请重新选择或连接后刷新设备。"
            if self.source.count() <= 1:
                return "未检测到麦克风。请检查连接和系统权限，再刷新设备。"
            return "请选择要使用的实体麦克风。"
        if self.source.currentData() == self.sink.currentData():
            return "输入和输出是同一设备。请更换变声输出。"
        output = self.sink.currentText()
        if self.sink.currentData() and virtual_audio(output) and not call_output(output):
            return "请选择支持的虚拟声卡，或选择耳机试听。"
        if not self.sink.currentData() and "outputs" in self._missing_devices:
            return "上次的输出设备已断开。请重新选择或连接后刷新设备。"
        if wechat and not call_output(output):
            available = [
                self.sink.itemText(i)
                for i in range(1, self.sink.count())
                if call_output(self.sink.itemText(i)) and self.sink.itemData(i) != self.source.currentData()
            ]
            if not available:
                return "未找到虚拟声卡。请在「安装与检测」中准备微信语音。"
            device = "虚拟声卡" if len(available) > 1 else (
                "CABLE Input" if sys.platform == "win32" else available[0]
            )
            return f"微信通话请将变声输出选为 {device}。"
        if not self.sink.currentData():
            return "请选择输出设备。使用耳机可在本机试听。"
        return ""

    def _guidance(self) -> str:
        problem = self.route_problem()
        if self.state in ("loading", "starting") and not self.pending and not self.fail_note:
            return "正在加载音色，请稍候…"
        if not self.route_problem(wechat=False):
            if not call_output(self.sink.currentText()):
                if self.state == "running":
                    return "正在本机试听。通话前请先停止试听，再切换到虚拟声卡。"
                return "仅供本机试听，请先戴好耳机。微信通话请改选虚拟声卡。"
            mic = "CABLE Output" if sys.platform == "win32" else self.sink.currentText()
            prefix = "正在变声。" if self.state == "running" else "开启变声后，"
            return f"{prefix}微信麦克风请选 {mic}。"
        return problem

    def reflect(self, *_):
        stopped = self.state not in ("running", "loading", "starting")
        edit = stopped and not self.pending
        init = not self.activated and not self.ready
        self.load.setVisible(init)
        self.models.setVisible(not init)
        self.refresh.setVisible(not init)
        for ctrl in [self.source, self.sink, self.models]:
            ctrl.setEnabled(edit and self.activated and not self.wanted_sample)
        self.importer.setEnabled(edit and not self.wanted_sample)
        self.refresh.setEnabled(edit and not self.wanted_sample)
        if self._paused or self.fail_note or self.state == "error":
            self.refresh.setText("重新检测")
        else:
            self.refresh.setText("刷新设备")
        self.download.setVisible(bool(self.select_sample()))
        self.download.setEnabled(edit)
        row = self.select_sample()
        if row:
            if self.wanted_sample == row["id"]:
                p = row.get("progress") or {}
                total = p.get("total") or row.get("bytes") or 1
                self.download.setText(f"已下载 {100 * (p.get('bytes') or 0) / total:.0f}%    ·    取消")
            else:
                size = f"   ·   {row['bytes'] / 1e6:.0f} MB" if row.get("bytes") else ""
                self.download.setText("下载此音色" + size)
        self.notice.setText(self._guidance())
        self.notice.setToolTip(self.fail_note or self.notice.text())
        preview = self.sink.currentData() and not call_output(self.sink.currentText())
        self.run_btn.setText(("耳机试听" if preview else "开启变声") if stopped else "停止变声")
        self.run_btn.setEnabled(not self.pending and (not stopped or not self.route_problem(wechat=False)))
        self.pitch.setEnabled(self.state != "loading")

    def update_list(self, data):
        for key, ctrl in [("inputs", self.source), ("outputs", self.sink)]:
            with QSignalBlocker(ctrl):
                self._fill_devices(key, ctrl, data[key])
        self.samples = data["samples"]
        old = self.models.currentData()
        if old and old[0] == "missing":
            old = ("local", old[1])
        if self.wanted_sample:
            sample = next((i for i in self.samples if i["id"] == self.wanted_sample), {})
            if sample.get("model_id"):
                old = ("local", sample["model_id"])
                self.wanted_sample = None
        if data.get("imported"):
            old = ("local", data["imported"])
        if not old:
            old = ("local", self.prefs.value("model") or data.get("selected"))
        with QSignalBlocker(self.models):
            self.models.clear()
            for r in data["models"]:
                self.models.addItem(r.get("name") or r["id"], ("local", r["id"]))
            for r in self.samples:
                if not r.get("model_id"):
                    self.models.addItem("在线  ·  " + r["name"], ("sample", r["id"]))
            for i in range(self.models.count()):
                if old == self.models.itemData(i):
                    self.models.setCurrentIndex(i)
                    break
            else:
                if old[0] == "local" and old[1]:
                    self.models.insertItem(0, "上次音色不可用，请重新选择", ("missing", old[1]))
                    self.models.setCurrentIndex(0)
                elif not self.models.count():
                    self.models.addItem("没有可选音色")
        self.reflect()

    def _device_changed(self, key, index):
        # Programmatic repopulation blocks signals. Respect a manual reset to
        # the empty row when the main action refreshes devices before a call.
        self._missing_devices.pop(key, None)
        if index <= 0:
            self._unselected.add(key)
        else:
            self._unselected.discard(key)
        self.reflect()

    def _fill_devices(self, key, ctrl, devices):
        # Keep the lost ID even across repeated scans. A newly attached device
        # with a different ID must never silently take over a previous route.
        wanted = ctrl.currentData() or self._missing_devices.get(key) or self.prefs.value(key)
        is_mic = key == "inputs"
        ctrl.clear()
        ctrl.addItem("请选择麦克风" if is_mic else "请选择虚拟声卡或耳机", None)
        candidates = []
        for obj in devices:
            if virtual_audio(obj["name"]) and (is_mic or not call_output(obj["name"])):
                continue
            ctrl.addItem(obj["name"], obj["id"])
            if (is_mic and obj.get("default")) or (
                not is_mic and call_output(obj["name"]) and self.source.currentData() != obj["id"]
            ):
                candidates.append(ctrl.count() - 1)
        if key in self._unselected:
            return
        idx = ctrl.findData(wanted) if wanted else -1
        if wanted and idx < 1:
            self._missing_devices[key] = wanted
            ctrl.setItemText(0, "上次设备不可用，请重新选择")
        else:
            self._missing_devices.pop(key, None)
        suggestion = candidates[0] if not wanted and len(candidates) == 1 else 0
        ctrl.setCurrentIndex(idx if idx > 0 else suggestion)

    def failure(self, msg):
        self.fail_note = msg
        if self.pending == "start" or self.state in ("running", "loading", "starting"):
            self.state = "error"
            self.changed.emit("error", -120.0, 0.0)
        self.wanted_sample = None
        self.warn.emit(msg)
        self.reflect()

    def done(self, name):
        if self.pending == name:
            self.pending = ""
            if name == "cancel_preparation":
                self._paused = not self.ready and not self.fail_note and self.state == "stopped"
        self.reflect()

    def update_status(self, info):
        prior = self.state
        self.ready = info["ready"]
        if self.ready:
            self._paused = False
        self.state = info["state"]
        self._progress = info["message"] if not self.ready else ""
        if self.state == "error" and prior != "error":
            self.warn.emit(info["error"])
        self.reflect()
        self.changed.emit(self.state, float(info["level_db"]), float(info["proc_ms"]))

    def toggle(self):
        if self.state in ("running", "loading", "starting"):
            return self.action("stop")
        problem = self.route_problem(wechat=False)
        if problem:
            return self.warn.emit(problem)
        if not call_output(self.sink.currentText()):
            route = self.audition_route()
            q = QMessageBox.question(
                self,
                "本机试听",
                "当前输出未识别为虚拟声卡。为防止啸叫，请先戴耳机。继续试听吗？",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            if q != QMessageBox.Yes:
                return
            # Inventory changes can be delivered inside the modal event loop.
            if route is None or route != self.audition_route() or self.route_problem(wechat=False):
                return self.warn.emit("音色或设备已变化，请重新选择后再试听。")
        self.prefs.setValue("model", self.current_model())
        self.prefs.setValue("inputs", self.source.currentData())
        if call_output(self.sink.currentText()):
            # An earphone audition must not overwrite the WeChat route.
            self.prefs.setValue("outputs", self.sink.currentData())
        self.action(
            "start",
            self.current_model(),
            self.source.currentData(),
            self.sink.currentData(),
            self.pitch.value(),
        )

    def close_audio(self):
        if self.activated:
            self.worker.stop()
