"""First-run setup. No microphone, camera stream or call is opened here."""

from pathlib import Path
import sys

from PySide6.QtCore import Qt, QThread, Signal, QTimer, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QCheckBox, QDialog, QHBoxLayout, QVBoxLayout, QMessageBox, QProgressBar

from . import drivers, models
from .visuals import Picker, button, label

MAC = sys.platform == "darwin"
CABLE = "VB-Cable 或 BlackHole 2ch" if MAC else "VB-CABLE"
SAMPLE = "tsukuyomi"
VOICE_TERMS = (
    "https://huggingface.co/wok000/vcclient_model/resolve/"
    "c46962577db8cf3fba2b3fc3526af98eb6611840/v2.1/sample/tsukuyomi/terms_of_use.txt"
)
VOICE_KEY = "tsukuyomi_terms_c4696257"
WIZARD_KEY = "setup_03_seen"


class Preparation(QThread):
    """Download only components explicitly chosen by the user, never execute them."""
    update = Signal(str, str)
    result = Signal(str, str, str)

    def __init__(self, root, tasks=(), audio_key="cable"):
        super().__init__()
        self.root = Path(root) / "runtime"
        self.tasks = tuple(tasks)
        self.audio_key = audio_key

    def run(self):
        try:
            devices = drivers.detect()
        except Exception:
            devices = {}
        for key in ("obs", "cable"):
            if devices.get(key):
                self.result.emit(key, "detected", "")
                continue
            if key in self.tasks:
                continue
            if self.isInterruptionRequested():
                return
            # On reopening the wizard, make verified files available immediately.
            # A scan must never start a download.
            try:
                saved = drivers.fetch(
                    self.audio_key if key == "cable" else key, self.root / "installers",
                    lambda text: self.update.emit(key, text), self.isInterruptionRequested, offline=True,
                )
            except (OSError, ValueError, RuntimeError):
                saved = None
            self.result.emit(key, "installer" if saved else "missing", str(saved or ""))
        folder = self.root / "models"
        if "face" not in self.tasks:
            try:
                ok = all(models.verify(folder / Path(k).name, *v) for k, v in models.FILES.items())
                self.result.emit("face", "cached" if ok else "missing", "")
            except OSError as error:
                self.result.emit("face", "error", str(error))
        for key in self.tasks:
            if self.isInterruptionRequested():
                return
            if devices.get(key):
                continue
            progress = lambda text, k=key: self.update.emit(k, str(text))
            try:
                if key == "face":
                    models.prepare(folder, progress, self.isInterruptionRequested)
                    if not self.isInterruptionRequested():
                        self.result.emit(key, "cached", "")
                elif key in ("obs", "cable"):
                    installer = drivers.fetch(
                        self.audio_key if key == "cable" else key, self.root / "installers",
                        progress, self.isInterruptionRequested,
                    )
                    if not self.isInterruptionRequested():
                        self.result.emit(key, "installer", str(installer))
            except Exception as error:
                if not self.isInterruptionRequested():
                    self.result.emit(key, "error", str(error))


class Setup(QDialog):
    def __init__(self, studio):
        super().__init__(studio)
        self.studio = studio
        self.prefs = studio.prefs
        self.sound = studio.sound
        self.job = None
        self.outcome = {}
        self.boxes = {}
        self.states = {}
        self.actions = {}
        self.paths = {}
        self.audio_driver = None
        self.pending_voice = False
        self.requested = set()
        self.setWindowTitle("AI映像 · 首次设置")
        self.setFixedWidth(610)
        layout = QVBoxLayout(self)
        layout.setSpacing(13)
        layout.setContentsMargins(26, 24, 26, 22)
        layout.addWidget(label("准备通话组件", "main"))
        layout.addWidget(label("选择要用的功能。准备过程中不会开启摄像头或麦克风。", "dim", True))
        for key, title, tip in [
            ("face", "AI 换脸", "人脸模型约 469 MB，仅限非商业研究"),
            ("voice", "AI 变声", "VCClient 和共享模型，首次可获取示例音色"),
            ("obs", "微信视频", "OBS 虚拟摄像头，按系统提示启用组件"),
            ("cable", "微信语音", CABLE + " 虚拟声卡，安装后可能需要重启"),
        ]:
            row = QHBoxLayout()
            check = QCheckBox(title)
            check.setChecked(True)
            check.toggled.connect(self.refresh)
            self.boxes[key] = check
            row.addWidget(check)
            if MAC and key == "cable":
                self.audio_driver = Picker()
                self.audio_driver.addItem("VB-Cable", "vbmac")
                self.audio_driver.addItem("BlackHole 2ch", "cable")
                self.audio_driver.currentIndexChanged.connect(self.audio_changed)
                row.addWidget(self.audio_driver)
            row.addStretch()
            status = label("待检查" if key != "voice" else "按需准备", "value")
            self.states[key] = status
            row.addWidget(status)
            if key in ("obs", "cable"):
                action = button("打开安装包", lambda checked=False, k=key: self.open_file(k), "regular", 31)
                action.hide()
                self.actions[key] = action
                row.addWidget(action)
            layout.addLayout(row)
            layout.addWidget(label(tip, "small", True))
        self.note = label("驱动安装需要系统确认。只想先看画面，可以直接试用测试卡。", "dim", True)
        self.note.setMinimumHeight(44)
        self.note.setMaximumHeight(76)
        layout.addWidget(self.note)
        self.bar = QProgressBar()
        self.bar.setRange(0, 0)
        self.bar.setFixedHeight(4)
        self.bar.setTextVisible(False)
        self.bar.setStyleSheet("QProgressBar {background:#22313d;border:0;} QProgressBar::chunk{background:#7ae7c9}")
        layout.addWidget(self.bar)
        row = QHBoxLayout()
        self.rescan = button("重新检测", self.scan, "link", 39)
        self.demo = button("试用测试卡", self.test_card, "quiet", 39)
        self.skip = button("稍后设置", self.reject, "quiet", 39)
        self.start = button("一键准备", self.prepare, "primary", 39)
        row.addWidget(self.rescan)
        row.addStretch()
        for btn in (self.demo, self.skip, self.start):
            btn.setAutoDefault(False)
            row.addWidget(btn)
        layout.addLayout(row)
        self.pulse = QTimer(self)
        self.pulse.setInterval(250)
        self.pulse.timeout.connect(self.voice_step)
        self.scan()

    def audio_changed(self):
        self.paths.pop("cable", None)
        self.receive("cable", "missing", "")
        self.boxes["cable"].setChecked(True)
        self.refresh()

    def show_status(self, key, text):
        obj = self.states[key]
        obj.setText(obj.fontMetrics().elidedText(text, Qt.ElideRight, 230))
        obj.setToolTip(text)

    def receive(self, key, state, detail):
        self.outcome[key] = state
        labels = {
            "detected": "已检测到设备", "missing": "未检测到", "installer": "待安装",
            "cached": "已校验", "error": "失败，可重试", "ready": "已准备好",
        }
        self.show_status(key, labels[state])
        if state == "installer":
            self.paths[key] = Path(detail)
        else:
            self.paths.pop(key, None)
        if key in self.actions:
            self.actions[key].setVisible(state == "installer")
        if state == "error":
            self.states[key].setToolTip(detail)
            self.note.setText("准备失败，请检查网络并重试。" + detail[:70])
        if state == "detected" or (state == "cached" and self.prefs.value(models.TERMS_KEY, False, type=bool)):
            self.boxes[key].setChecked(False)

    def scan(self):
        self.requested.clear()
        self.note.setText("正在检测本机设备与模型…")
        self.run_tasks([])

    def run_tasks(self, tasks):
        key = self.audio_driver.currentData() if self.audio_driver else "cable"
        self.job = Preparation(self.studio.root, tasks, key)
        self.job.result.connect(self.receive)
        self.job.update.connect(self.show_status)
        self.job.finished.connect(self.finish)
        self.job.start()
        self.refresh()

    def refresh(self, *_):
        busy = self.job is not None or self.pending_voice
        if self.audio_driver:
            found = self.outcome.get("cable") == "detected"
            self.audio_driver.setVisible(not found)
            self.audio_driver.setEnabled(not busy)
        self.bar.setVisible(busy)
        self.rescan.setEnabled(not busy)
        self.demo.setEnabled(not busy)
        self.skip.setText("停止准备" if busy else "稍后设置")
        for key, check in self.boxes.items():
            check.setEnabled(not busy and self.outcome.get(key) not in ("detected", "ready"))
        selected = any(c.isChecked() and c.isEnabled() for c in self.boxes.values())
        self.start.setEnabled(not busy)
        self.start.setText("一键准备" if selected or busy else "进入主界面")

    def consent(self, selected):
        face = "face" in selected and not self.prefs.value(models.TERMS_KEY, False, type=bool)
        voice = ("voice" in selected and not self.sound.current_model()
                 and not self.prefs.value(VOICE_KEY, False, type=bool))
        if not (face or voice):
            return True
        box = QMessageBox(self)
        box.setWindowTitle("确认组件用途")
        box.setTextFormat(Qt.RichText)
        paragraphs = []
        if face:
            paragraphs.append(f'人脸模型只供非商业研究。请核对 <a href="{models.TERMS}">InsightFace 条款</a>。')
        if voice:
            paragraphs.append(
                '无本地音色时，通过 VCClient 下载「つくよみちゃん」示例音色（约 56 MB）。'
                f'仅在 VCClient 内使用，须遵守<a href="{VOICE_TERMS}">作者条款</a>。'
            )
        box.setText("<br><br>".join(paragraphs) + "<br><br>请只用获准的素材，并向对方说明使用了 AI。")
        ok = box.addButton("符合条款，继续", QMessageBox.AcceptRole)
        cancel = box.addButton("取消", QMessageBox.RejectRole)
        box.setDefaultButton(cancel)
        box.exec()
        if box.clickedButton() != ok:
            return False
        if face:
            self.prefs.setValue(models.TERMS_KEY, True)
        if voice:
            self.prefs.setValue(VOICE_KEY, True)
        return True

    def prepare(self):
        selected = {k for k, b in self.boxes.items() if b.isEnabled() and b.isChecked()}
        if not selected:
            return self.accept()
        if not self.consent(selected):
            return
        self.requested = selected
        for key in selected:
            self.outcome.pop(key, None)
        self.note.setText("正在准备已选组件。已校验的文件可重复使用，驱动下载后请点「打开安装包」。")
        if "voice" in selected:
            self.pending_voice = True
            self.show_status("voice", "准备引擎…")
            if self.sound.activated:
                self.sound.reload()
            else:
                self.sound.activate()
            self.pulse.start()
        self.run_tasks([k for k in ("face", "obs", "cable") if k in selected])

    def voice_step(self):
        sound = self.sound
        if sound.pending:
            return
        if sound.fail_note or sound.state == "error":
            self.receive("voice", "error", sound.fail_note or sound.notice.text())
        elif not sound.ready:
            self.show_status("voice", sound.notice.text())
            return
        elif sound.current_model():
            self.receive("voice", "ready", "")
            self.boxes["voice"].setChecked(False)
        elif sound.wanted_sample:
            self.show_status("voice", sound.download.text().split("·")[0].strip())
            return
        else:
            sample = next((x for x in sound.samples if x["id"] == SAMPLE), None)
            if not sample or sample.get("terms_url") != VOICE_TERMS or not self.prefs.value(VOICE_KEY, False, type=bool):
                self.receive("voice", "error", "请在声音页手动选择或导入可信音色。")
            else:
                sound.wanted_sample = SAMPLE
                sound.action("download_sample", SAMPLE)
                self.show_status("voice", "正在下载示例音色…")
                return
        self.pulse.stop()
        self.pending_voice = False
        self.summary()

    def finish(self):
        self.job.deleteLater()
        self.job = None
        self.summary()

    def summary(self):
        self.refresh()
        if self.job or self.pending_voice:
            if self.job is None and self.pending_voice:
                self.note.setText("语音组件仍在准备。可先打开已校验的驱动安装包。")
            return
        if self.property("stopping"):
            return super().reject()
        if "error" in self.outcome.values():
            errors = [self.states[k].toolTip() for k, s in self.outcome.items() if s == "error"]
            self.note.setText("部分组件未就绪。可重试或稍后设置。" + errors[0][:64])
            return
        for key in ("obs", "cable"):
            if self.outcome.get(key) == "installer":
                self.boxes[key].setChecked(False)
        if "installer" in self.outcome.values():
            self.note.setText("点「打开安装包」完成虚拟设备安装，再点「重新检测」。其余勾选的组件可点「一键准备」。")
        elif not self.requested:
            self.note.setText("按需勾选组件。只在本机预览和试听时，可取消微信视频和语音。")
        else:
            self.note.setText("已选组件准备完成。先预览再通话，微信内仍需自行确认设备。")
        self.refresh()

    def open_file(self, key):
        path = self.paths.get(key)
        if not path or not path.is_file() or not QDesktopServices.openUrl(QUrl.fromLocalFile(str(path))):
            self.note.setText("系统没有打开安装器，请检查下载文件并重试。")
        elif key == "cable":
            if MAC and path.suffix == ".dmg":
                self.note.setText("在打开的磁盘中双击 .pkg 安装虚拟声卡。按提示重启后，请在「安装与检测」里重新检测。")
            else:
                self.note.setText("按系统提示安装虚拟声卡并重启。重新打开 AI映像 后，请点「安装与检测」。")
        else:
            how = "将 OBS 拖入「应用程序」并打开。" if MAC else "按提示安装并打开 OBS。"
            self.note.setText(how + "首次启用虚拟摄像头并允许系统授权，然后停止 OBS 的虚拟摄像头并退出 OBS。")

    def test_card(self):
        self.accept()
        self.studio.try_card()

    def reject(self):
        if self.pending_voice:
            self.pending_voice = False
            self.pulse.stop()
            if self.sound.wanted_sample:
                self.sound.action("cancel_sample", self.sound.wanted_sample)
                self.sound.wanted_sample = None
        if self.job:
            self.setProperty("stopping", True)
            self.job.requestInterruption()
            self.note.setText("正在停止下载，等待当前连接返回…")
            return
        super().reject()
