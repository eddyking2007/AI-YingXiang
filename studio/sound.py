"""Audio worker and device selection, shared by Windows and macOS."""

from __future__ import annotations
import re
import sys
from pathlib import Path
from queue import Queue, Empty
import threading
from PySide6.QtCore import Qt, QThread, QTimer, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QWidget, QVBoxLayout, QHBoxLayout, QSlider, QFileDialog, QMessageBox, QDialog
from .visuals import label, button, Picker
from .voice import VoiceEngine


def virtual_audio(name):
    """Recognize both ends of common loopbacks, neither is a physical mic."""
    return any(
        token in name.lower()
        for token in ("blackhole", "cable input", "cable output", "vb-audio", "virtual cable", "vb-cable")
    )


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
                    if name == "refresh" or (not ready and name != "stop"):
                        info = self.engine.prepare()
                        if name == "refresh" and info.get("error") and not info.get("ready"):
                            self.engine.retry_download()
                        ready = True
                        last_rev = -1
                    if self.quit_flag.is_set():
                        break
                    if name not in ("poll", "refresh"):
                        getattr(self.engine, name)(*args)
                        if name == "download_sample":
                            downloading = args[0]
                        if name == "cancel_sample":
                            downloading = None
                    info = self.engine.status()
                    if name == "start" and info["state"] == "stopped":
                        raise RuntimeError("变声未启动，请重新检查音色和设备。")
                    if info["models_rev"] != last_rev or name == "import_model" or downloading:
                        inv = self.engine.inventory()
                        self.inventory.emit(inv)
                        last_rev = info["models_rev"]
                        if downloading:
                            row = next((v for v in inv["samples"] if v["id"] == downloading), None)
                            progress = (row or {}).get("progress") or {}
                            if not row or row.get("model_id") or progress.get("error"):
                                downloading = None
                            if progress.get("error"):
                                self.failure.emit("音色下载失败。" + progress["error"])
                    if info["error"] and not info["ready"] and not info["total"]:
                        ready = False
                    self.status.emit(info)
                except Exception as exc:
                    if name in ("poll", "start", "set_pitch"):
                        self.engine.stop()
                        if name == "poll":
                            ready = False
                        downloading = None
                    self.failure.emit(str(exc))
                finally:
                    if name != "poll":
                        self.complete.emit(name)
        finally:
            self.engine.close()


class Sound(QWidget):
    changed = Signal(str, float, float)
    warn = Signal(str)

    def __init__(self, root, prefs):
        super().__init__()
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
        l = QVBoxLayout(self)
        l.setContentsMargins(0, 0, 0, 0)
        l.setSpacing(8)
        row = QHBoxLayout()
        row.addWidget(label("AI 音色", "title"))
        row.addStretch()
        self.importer = button("导入 .pth", self.import_model, "link", 25)
        row.addWidget(self.importer)
        l.addLayout(row)
        self.models = Picker()
        self.models.addItem("等待加载音色列表")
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
        self.refresh = button("刷新设备", self.reload, "link", 24)
        row.addWidget(self.refresh)
        l.addLayout(row)
        self.source = Picker()
        self.sink = Picker()
        self.source.currentIndexChanged.connect(self.reflect)
        self.sink.currentIndexChanged.connect(self.reflect)
        l.addWidget(self.source)
        l.addWidget(label("变声输出", "key"))
        l.addWidget(self.sink)
        self.notice = label("准备就绪后可选择音色。", "dim", True)
        self.notice.setMaximumHeight(49)
        l.addWidget(self.notice)
        self.run_btn = button("开启变声", self.toggle, "primary", 42)
        l.addWidget(self.run_btn)
        l.addStretch()
        self.reflect()

    def activate(self):
        if not self.activated:
            self.activated = True
            self.worker.start()
            self.reload()

    def action(self, cmd, *args):
        self.pending = cmd
        self.fail_note = ""
        self.reflect()
        self.worker.post(cmd, *args)

    def reload(self):
        self.notice.setText("正在连接本机语音引擎…")
        self.action("refresh")

    def tune(self, n):
        self.pitch_value.setText(f"{n:+} 半音" if n else "0 半音")
        self.prefs.setValue("pitch", n)
        self.delay.start(160)

    def apply_pitch(self):
        if self.state == "running":
            self.worker.post("set_pitch", self.pitch.value())

    def import_model(self):
        file, _ = QFileDialog.getOpenFileName(self, "导入可信的 RVC v2 音色", "", "RVC v2 (*.pth)")
        if file:
            self.models.setCurrentIndex(-1)
            self.wanted_sample = None
            self.notice.setText("正在导入音色…")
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

    def valid_route(self):
        source, target = self.source.currentData(), self.sink.currentData()
        return bool(source and target and source != target and not virtual_audio(self.source.currentText()))

    def reflect(self, *_):
        stopped = self.state not in ("running", "loading", "starting")
        edit = stopped and not self.pending
        for ctrl in [self.source, self.sink, self.importer, self.models]:
            ctrl.setEnabled(edit and self.activated and not self.wanted_sample)
        self.refresh.setEnabled(edit and not self.wanted_sample)
        self.download.setVisible(bool(self.select_sample()))
        self.download.setEnabled(edit)
        row = self.select_sample()
        if row:
            if self.wanted_sample == row["id"]:
                p = row["progress"]
                self.download.setText(f"已下载 {100 * p['bytes'] / max(1, p['total']):.0f}%    ·    取消")
            else:
                self.download.setText(f"下载此音色   ·   {row['bytes'] / 1e6:.0f} MB")
        self.run_btn.setText("开启变声" if stopped else "停止变声")
        self.run_btn.setEnabled(
            not self.pending
            and (
                not stopped
                or (
                    self.ready
                    and bool(self.current_model())
                    and self.valid_route()
                )
            )
        )
        self.pitch.setEnabled(self.state != "loading")

    def update_list(self, data):
        for key, ctrl in [("inputs", self.source), ("outputs", self.sink)]:
            wanted = ctrl.currentData() or self.prefs.value(key)
            ctrl.clear()
            ctrl.addItem("请选择麦克风" if key == "inputs" else "请选择虚拟声卡或耳机", None)
            candidates = []
            for obj in data[key]:
                if key == "inputs" and virtual_audio(obj["name"]):
                    continue
                ctrl.addItem(obj["name"], obj["id"])
                if (key == "inputs" and obj["default"]) or (
                    key == "outputs" and call_output(obj["name"])
                ):
                    candidates.append(ctrl.count() - 1)
            idx = ctrl.findData(wanted) if wanted else -1
            # Never silently replace a previous device if it has disappeared.
            suggestion = candidates[0] if not wanted and len(candidates) == 1 else 0
            ctrl.setCurrentIndex(idx if idx > 0 else suggestion)
        self.samples = data["samples"]
        old = self.models.currentData()
        if self.wanted_sample:
            sample = next((i for i in self.samples if i["id"] == self.wanted_sample), {})
            if sample.get("model_id"):
                old = ("local", sample["model_id"])
                self.wanted_sample = None
        if not old:
            old = ("local", data.get("selected") or self.prefs.value("model"))
        self.models.blockSignals(True)
        self.models.clear()
        for r in data["models"]:
            self.models.addItem(r.get("name") or r["id"], ("local", r["id"]))
        for r in self.samples:
            if not r.get("model_id"):
                self.models.addItem("在线  ·  " + r["name"], ("sample", r["id"]))
        for i in range(self.models.count()):
            if old == self.models.itemData(i):
                self.models.setCurrentIndex(i)
        self.models.blockSignals(False)
        self.reflect()

    def failure(self, msg):
        if self.pending == "start" or self.state in ("running", "loading", "starting"):
            self.state = "error"
            self.changed.emit("error", -120.0, 0.0)
        self.fail_note = msg
        self.wanted_sample = None
        self.notice.setToolTip(msg)
        self.notice.setText("连接或操作失败，请刷新重试。")
        self.warn.emit(msg)
        self.reflect()

    def done(self, name):
        if self.pending == name:
            self.pending = ""
        self.reflect()

    def update_status(self, info):
        prior = self.state
        self.ready = info["ready"]
        self.state = info["state"]
        if self.state == "error" and prior != "error":
            self.warn.emit(info["error"])
        if not self.fail_note:
            if self.state == "error":
                self.notice.setText("变声失败，请检查设备或重新选择音色。")
            elif self.ready and self.state == "stopped":
                dev = "VB-Cable 或 BlackHole 2ch" if sys.platform == "darwin" else "CABLE Input"
                self.notice.setText("微信通话请输出到 " + dev + "。耳机仅供本机试听。")
            else:
                self.notice.setText(info["message"])
            self.notice.setToolTip(info["message"])
        self.changed.emit(self.state, float(info["level_db"]), float(info["proc_ms"]))
        self.reflect()

    def toggle(self):
        if self.state in ("running", "loading", "starting"):
            return self.action("stop")
        if not self.current_model():
            return self.warn.emit("请先下载或导入一个音色。")
        if not self.valid_route():
            return self.warn.emit("请选择实体麦克风和不同的变声输出设备。")
        if not call_output(self.sink.currentText()):
            q = QMessageBox.question(
                self,
                "本机试听",
                "当前输出未识别为虚拟声卡。为防止啸叫，请先戴耳机。继续试听吗？",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            if q != QMessageBox.Yes:
                return
        self.prefs.setValue("model", self.current_model())
        self.prefs.setValue("inputs", self.source.currentData())
        self.prefs.setValue("outputs", self.sink.currentData())
        self.notice.setText("正在加载音色…")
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
