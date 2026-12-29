"""First-run setup. No microphone, camera stream or call is opened here."""

from pathlib import Path
import sys
import time

from PySide6.QtCore import Qt, QSignalBlocker, QThread, Signal, QTimer, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QApplication, QCheckBox, QDialog, QHBoxLayout, QVBoxLayout, QMessageBox, QProgressBar, QFrame, QWidget

from . import drivers, models, vcclient
from .modes import BOTH, FACE, VOICE, MODE_KEY, MODES, mode_index
from .visuals import Picker, button, label

MAC = sys.platform == "darwin"
SAMPLE = "tsukuyomi"
VOICE_TERMS = (
    "https://huggingface.co/wok000/vcclient_model/resolve/"
    "c46962577db8cf3fba2b3fc3526af98eb6611840/v2.1/sample/tsukuyomi/terms_of_use.txt"
)
VOICE_KEY = "tsukuyomi_terms_c4696257"
WIZARD_KEY = "setup_04_seen"
REQUIRED = {
    BOTH: ("face", "voice", "obs", "cable"),
    FACE: ("face", "obs"),
    VOICE: ("voice", "cable"),
}
DRIVER_NAMES = {"obs": "摄像头", "cable": "声卡"}
OBS_HELP = (
    "请打开 OBS，点「启动虚拟摄像头」，按 macOS 提示允许摄像头扩展。"
    "如果已授权，请重启 OBS。启用后停止虚拟摄像头，退出 OBS 并回到这里。"
    if MAC else
    "请打开 OBS，点「启动虚拟摄像头」，再停止并退出 OBS。若没有此按钮，请通过 OBS 安装程序修复虚拟摄像头。"
)
CABLE_HELP = "已安装声卡驱动，系统尚未识别。请重启电脑后重新检测，并检查系统声音设置。"


def has_local_voice(root):
    """Only check for local files. VCClient must validate the actual model on use."""
    try:
        folder = Path(root) / "runtime/voice"
        tag = vcclient.system_tag()
        engine = folder / tag / Path(vcclient.ARTIFACTS[tag][2]).name
        data = folder / "data"
        needed = [engine, data / "shared/hubert_base.pt", data / "shared/astraf0.pt"]
        if not all(file.is_file() and file.stat().st_size for file in needed):
            return False
        return any(
            (file.parent / "meta.json").is_file() and file.is_file() and file.stat().st_size
            for file in (data / "models").glob("*/*.pth")
        )
    except (OSError, RuntimeError):
        return False


class Preparation(QThread):
    """Download only components explicitly chosen by the user, never execute them."""
    update = Signal(str, str)
    result = Signal(str, str, str)

    def __init__(self, root, tasks=(), audio_key="cable", scan=True):
        super().__init__()
        self.root = Path(root) / "runtime"
        self.tasks = tuple(tasks)
        self.audio_key = audio_key
        self.scan = scan

    def run(self):
        check_devices = self.scan or any(k in DRIVER_NAMES for k in self.tasks)
        try:
            devices = drivers.detect() if check_devices else {}
        except Exception:
            devices = {}
        try:
            installed = drivers.installed() if check_devices else {}
        except OSError:
            installed = {}
        for key in ("obs", "cable"):
            if not self.scan and key not in self.tasks:
                continue
            if devices.get(key):
                self.result.emit(key, "detected", "")
                continue
            if installed.get(key):
                self.result.emit(key, "installed", str(installed[key]) if key == "obs" else "")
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
                    lambda text, k=key: self.update.emit(k, text), self.isInterruptionRequested, offline=True,
                )
            except (OSError, ValueError, RuntimeError):
                saved = None
            self.result.emit(key, "installer" if saved else "missing", str(saved or ""))
        folder = self.root / "models"
        if self.scan and "face" not in self.tasks:
            try:
                ok = all(models.verify(folder / Path(k).name, *v) for k, v in models.FILES.items())
                self.result.emit("face", "cached" if ok else "missing", "")
            except OSError as error:
                self.result.emit("face", "error", str(error))
        for key in self.tasks:
            if self.isInterruptionRequested():
                return
            if devices.get(key) or installed.get(key):
                continue
            def progress(text, k=key):
                self.update.emit(k, str(text))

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
        self.opened = set()
        self.skipped = set()
        self.sample_requested = False
        self.setWindowTitle("AI映像 · 微信通话设置")
        self.setFixedWidth(560)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 22, 24, 20)
        layout.setSpacing(12)
        layout.addWidget(label("微信通话想用什么效果？", "main"))
        layout.addWidget(label("只准备所选功能。设置时不会开启摄像头或麦克风。", "dim"))
        self.mode = Picker()
        self.mode.setAccessibleName("微信通话效果")
        self.mode.addItems(MODES)
        self.mode.setCurrentIndex(mode_index(self.prefs))
        self.mode.currentIndexChanged.connect(self.change_mode)
        layout.addWidget(self.mode)

        panel = QFrame()
        panel.setObjectName("panel")
        col = QVBoxLayout(panel)
        col.setContentsMargins(16, 10, 16, 12)
        col.setSpacing(7)
        top = QHBoxLayout()
        top.addWidget(label("需要准备的项目", "key"))
        self.checked = label("", "small")
        top.addWidget(self.checked)
        top.addStretch()
        self.customize = button("自定义", self.refresh, "link", 27)
        self.customize.setCheckable(True)
        self.customize.setAutoDefault(False)
        top.addWidget(self.customize)
        col.addLayout(top)
        self.rows, self.titles = {}, {}
        for key, title in [
            ("face", "换脸模型"),
            ("voice", "变声引擎和音色"),
            ("obs", "虚拟摄像头"),
            ("cable", "虚拟声卡"),
        ]:
            self.rows[key] = item = QWidget()
            row = QHBoxLayout(item)
            row.setContentsMargins(0, 0, 0, 0)
            item.setMinimumHeight(35)
            self.titles[key] = label(title)
            row.addWidget(self.titles[key])
            self.boxes[key] = check = QCheckBox(title)
            check.toggled.connect(lambda checked, k=key: self.toggle_item(k, checked))
            row.addWidget(check)
            if MAC and key == "cable":
                self.audio_driver = Picker()
                self.audio_driver.setFixedHeight(32)
                self.audio_driver.setAccessibleName("声卡类型")
                self.audio_driver.addItem("VB-Cable", "vbmac")
                self.audio_driver.addItem("BlackHole 2ch", "cable")
                self.audio_driver.setCurrentIndex(1 if self.prefs.value("setup_cable") == "cable" else 0)
                self.audio_driver.currentIndexChanged.connect(self.audio_changed)
                row.addWidget(self.audio_driver)
            row.addStretch()
            self.states[key] = label("正在检查", "dim")
            row.addWidget(self.states[key])
            if key in DRIVER_NAMES:
                action = button("打开安装包", lambda checked=False, k=key: self.open_file(k), "regular", 32)
                action.setAccessibleName("打开" + title + "安装包")
                action.setAutoDefault(False)
                action.hide()
                self.actions[key] = action
                row.addWidget(action)
            col.addWidget(item)
        layout.addWidget(panel)
        self.note = label("", "dim", True)
        self.note.setMinimumHeight(48)
        self.note.setMaximumHeight(78)
        layout.addWidget(self.note)
        self.bar = QProgressBar()
        self.bar.setRange(0, 0)
        self.bar.setFixedHeight(4)
        self.bar.setTextVisible(False)
        self.bar.setStyleSheet("QProgressBar {background:#22313d;border:0;} QProgressBar::chunk{background:#7ae7c9}")
        layout.addWidget(self.bar)
        row = QHBoxLayout()
        self.rescan = button("重新检测", self.scan, "link", 40)
        self.demo = button("试用测试卡", self.test_card, "quiet", 40)
        self.skip = button("稍后设置", self.reject, "quiet", 40)
        self.start = button("开始准备", self.prepare, "primary", 40)
        self.start.setMinimumWidth(128)
        self.rescan.setAutoDefault(False)
        row.addWidget(self.rescan)
        row.addStretch()
        for btn in (self.demo, self.skip, self.start):
            btn.setAutoDefault(False)
            row.addWidget(btn)
        layout.addLayout(row)
        self.pulse = QTimer(self)
        self.pulse.setInterval(250)
        self.pulse.timeout.connect(self.voice_step)
        self.away = False
        self.scan_pending = False
        self.resume_scan = QTimer(self)
        self.resume_scan.setSingleShot(True)
        self.resume_scan.setInterval(300)
        self.resume_scan.timeout.connect(self.check_on_return)
        QApplication.instance().applicationStateChanged.connect(self.app_state)
        self.scan()

    @property
    def required(self):
        return REQUIRED[self.mode.currentIndex()]

    def change_mode(self, index):
        self.prefs.setValue(MODE_KEY, index)
        self.skipped.clear()
        self.customize.setChecked(False)
        self.refresh()
        self.adjustSize()

    def toggle_item(self, key, checked):
        if checked:
            self.skipped.discard(key)
        else:
            self.skipped.add(key)
        self.refresh()

    def audio_changed(self):
        self.prefs.setValue("setup_cable", self.audio_driver.currentData())
        self.opened.discard("cable")
        self.skipped.discard("cable")
        self.scan()

    def show_status(self, key, text):
        obj = self.states[key]
        limit = 155 if key == "cable" and self.customize.isChecked() else 235
        obj.setText(obj.fontMetrics().elidedText(text, Qt.ElideRight, limit))
        obj.setToolTip(text)

    def receive(self, key, state, detail):
        self.outcome[key] = state
        self.states[key].setToolTip(detail)
        if state == "installer" or (state == "installed" and key == "obs"):
            self.paths[key] = Path(detail)
        else:
            self.paths.pop(key, None)
            self.opened.discard(key)
        self.display(key)

    def display(self, key):
        state = self.outcome.get(key)
        if not state:
            return
        labels = {
            "detected": "已检测到设备", "missing": "待下载", "installer": "已下载，待安装",
            "cached": "已校验", "error": "准备失败", "ready": "音色已就绪", "local": "已有本地音色",
        }
        if state == "installed":
            text = "OBS 已安装，摄像头未识别" if key == "obs" else "已安装，声卡未识别"
        elif key in self.skipped and self.needs_work(key):
            text = "本次跳过"
        elif state == "cached" and self.needs_work(key):
            text = "已下载，待确认条款"
        elif key in self.opened:
            text = "待重新检测"
        elif state == "missing":
            cable = self.audio_driver.currentText() if self.audio_driver else "VB-CABLE"
            text = {
                "face": "待下载 · 469 MB", "voice": "待准备",
                "obs": "待下载 · OBS", "cable": "待下载 · " + cable,
            }[key]
        else:
            text = labels[state]
        obj = self.states[key]
        obj.setText(text)
        if state != "error":
            obj.setToolTip(text)
        color = "dim" if self.needs_work(key) else "value"
        if state in ("error", "installer", "installed") and key not in self.skipped:
            color = "warning"
        if obj.objectName() != color:
            obj.setObjectName(color)
            obj.style().unpolish(obj)
            obj.style().polish(obj)
        if key in self.actions:
            open_obs = state == "installed" and key == "obs"
            self.actions[key].setText("打开 OBS" if open_obs else "打开安装包")
            self.actions[key].setAccessibleName("打开 OBS" if open_obs else "打开虚拟" + DRIVER_NAMES[key] + "安装包")
            self.actions[key].setVisible((state == "installer" or open_obs) and key in self.required)

    def app_state(self, state):
        if not self.isVisible():
            return
        if state != Qt.ApplicationActive:
            self.away = True
            self.resume_scan.stop()
        elif self.away:
            self.away = False
            self.resume_scan.start()

    def check_on_return(self):
        if not self.isVisible() or self.property("stopping"):
            return
        if self.job or self.pending_voice:
            self.scan_pending = True
        else:
            self.scan()

    def scan(self):
        if self.job or self.pending_voice or self.property("stopping"):
            return
        self.resume_scan.stop()
        self.scan_pending = False
        self.requested.clear()
        self.opened.clear()
        self.paths.clear()
        for action in self.actions.values():
            action.hide()
        for key in DRIVER_NAMES:
            self.show_status(key, "正在检测…")
        self.checked.setText("正在检测…")
        self.note.setText("正在检查本机已有的文件和设备…")
        if self.sound.ready and self.sound.current_model() and not self.sound.fail_note and self.sound.state != "error":
            self.receive("voice", "ready", "")
        elif not self.sound.activated and has_local_voice(self.studio.root):
            self.receive("voice", "local", "")
        else:
            self.receive("voice", "missing", "")
        self.run_tasks([])

    def run_tasks(self, tasks):
        key = self.audio_driver.currentData() if self.audio_driver else "cable"
        self.job = Preparation(self.studio.root, tasks, key, scan=not self.requested)
        self.job.result.connect(self.receive)
        self.job.update.connect(self.show_status)
        self.job.finished.connect(self.finish)
        self.job.start()
        self.refresh()

    def needs_work(self, key):
        state = self.outcome.get(key)
        if state == "cached":
            return not self.prefs.value(models.TERMS_KEY, False, type=bool)
        return state not in ("detected", "ready", "local", "installer", "installed")

    def selected(self):
        return {k for k in self.required if k not in self.skipped and self.needs_work(k)}

    def waiting(self):
        return [k for k in self.required if self.outcome.get(k) == "installer"]

    def refresh(self, *_):
        busy = self.job is not None or self.pending_voice
        custom = self.customize.isChecked()
        self.mode.setEnabled(not busy)
        can_choose_cable = MAC and "cable" in self.required and self.outcome.get("cable") not in ("detected", "installed")
        self.customize.setVisible(can_choose_cable or any(self.needs_work(k) for k in self.required))
        self.customize.setEnabled(not busy)
        self.customize.setText("收起自定义" if custom else "自定义")
        if self.audio_driver:
            self.audio_driver.setVisible(custom and can_choose_cable)
            self.audio_driver.setEnabled(not busy)
        self.bar.setVisible(busy)
        self.rescan.setEnabled(not busy)
        self.demo.setEnabled(not busy)
        self.skip.setText(("停止准备" if self.requested else "停止检测") if busy else "稍后设置")
        selected = self.selected()
        for key, check in self.boxes.items():
            self.rows[key].setVisible(key in self.required)
            editable = custom and self.needs_work(key)
            self.titles[key].setVisible(not editable)
            check.setVisible(editable)
            check.setEnabled(not busy and key in self.required and self.needs_work(key))
            with QSignalBlocker(check):
                check.setChecked(key in selected)
            if not busy:
                self.display(key)
        self.start.setEnabled(not busy)
        self.start.setVisible(True)
        if busy:
            self.start.setText("准备中…" if self.requested else "检查中…")
            return
        failed = [key for key in self.required if key in selected and self.outcome.get(key) == "error"]
        waiting = self.waiting()
        unopened = [k for k in waiting if k not in self.opened]
        installed = [k for k in self.required if self.outcome.get(k) == "installed"]
        if failed:
            self.note.setText(self.titles[failed[0]].text() + "准备失败。" + self.states[failed[0]].toolTip()[:74])
            self.start.setText("重新准备")
        elif selected:
            self.start.setText("开始准备")
            text = "只下载所需文件。"
            if selected & {"obs", "cable"} or waiting:
                text += "请按系统提示安装虚拟设备。"
            if "face" in selected:
                text += "人脸模型仅限非商业研究。"
            if "obs" in installed:
                text += "请在 OBS 点「启动虚拟摄像头」并授权，返回此页会自动检测。"
            if "cable" in installed:
                text += CABLE_HELP
            self.note.setText(text)
        elif unopened:
            self.start.setText("打开" + DRIVER_NAMES[unopened[0]] + "安装包")
            self.note.setText("安装包已下载。按系统提示完成安装和授权，再点「重新检测」。")
        elif "obs" in installed:
            self.start.setText("打开 OBS")
            self.note.setText(OBS_HELP)
        elif waiting or installed:
            self.start.hide()
            self.note.setText(CABLE_HELP if installed else "安装完成后返回此页会自动检测。若系统提示重启，请重启后再打开 AI映像。")
        else:
            self.start.setText("进入主界面")
            if self.skipped:
                self.note.setText("已跳过部分项目。需要时可以在主界面的「安装与检测」继续。")
            else:
                self.note.setText("本机准备完成。请先预览或试听，通话时仍需确认微信使用的设备。")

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
        if self.job or self.pending_voice:
            return
        selected = self.selected()
        if not selected:
            for key in self.waiting():
                if key not in self.opened:
                    return self.open_file(key)
            if "obs" in self.required and self.outcome.get("obs") == "installed":
                return self.open_file("obs")
            if self.waiting() or ("cable" in self.required and self.outcome.get("cable") == "installed"):
                return self.scan()
            return self.accept()
        if not self.consent(selected):
            return
        self.requested = selected
        for key in selected:
            self.outcome.pop(key, None)
        self.note.setText("正在准备已选组件。已校验的文件可重复使用，驱动下载后请点「打开安装包」。")
        if "voice" in selected:
            self.sample_requested = False
            self.voice_started = time.monotonic()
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
        if self.pending_voice and time.monotonic() - self.voice_started > 600:
            self.cancel_sample()
            self.receive("voice", "error", "准备音色超时，请检查网络后重试。")
        elif sound.pending:
            return
        elif sound.fail_note or sound.state == "error":
            self.receive("voice", "error", sound.fail_note or sound.notice.text())
        elif not sound.ready:
            self.show_status("voice", sound.notice.text())
            return
        elif sound.current_model():
            self.receive("voice", "ready", "")
        elif sound.missing_model():
            self.receive("voice", "error", "上次的音色已不可用，请到「声音」重新选择。")
        elif sound.wanted_sample:
            if not any(x["id"] == sound.wanted_sample for x in sound.samples):
                sound.wanted_sample = None
                self.receive("voice", "error", "找不到示例音色，请到「声音」选择可用的音色。")
            else:
                self.show_status("voice", sound.download.text().split("·")[0].strip())
                return
        elif self.sample_requested:
            self.receive("voice", "error", "音色未能加载，请到「声音」重新选择。")
        else:
            sample = next((x for x in sound.samples if x["id"] == SAMPLE), None)
            if not sample or sample.get("terms_url") != VOICE_TERMS or not self.prefs.value(VOICE_KEY, False, type=bool):
                self.receive("voice", "error", "请在声音页手动选择或导入可信音色。")
            else:
                self.sample_requested = True
                sound.wanted_sample = SAMPLE
                sound.action("download_sample", SAMPLE)
                self.show_status("voice", "正在下载示例音色…")
                return
        self.pulse.stop()
        self.pending_voice = False
        self.summary()

    def finish(self):
        if self.job.scan:
            self.checked.setText(time.strftime("上次检测  %H:%M:%S"))
        self.job.deleteLater()
        self.job = None
        self.summary()
        if not self.requested and not self.property("stopping"):
            self.mode.setFocus(Qt.OtherFocusReason)

    def summary(self):
        self.refresh()
        if self.job or self.pending_voice:
            if self.job is None and self.pending_voice:
                text = "正在准备变声引擎和音色。"
                if self.waiting():
                    text += "可先打开已下载的安装包。"
                self.note.setText(text)
            return
        if self.property("stopping"):
            return super().reject()
        if self.scan_pending:
            self.check_on_return()

    def open_file(self, key):
        path = self.paths.get(key)
        if key == "obs" and self.outcome.get(key) == "installed":
            if path and path == drivers.installed().get("obs") and QDesktopServices.openUrl(QUrl.fromLocalFile(str(path))):
                self.note.setText(OBS_HELP)
            else:
                self.note.setText("未能启动 OBS。请手动打开 OBS，再点「重新检测」。")
            return
        if not path or not path.is_file() or not QDesktopServices.openUrl(QUrl.fromLocalFile(str(path))):
            self.receive(key, "error", "未能打开安装器，请重新准备。")
            self.refresh()
            return
        self.opened.add(key)
        self.refresh()
        if key == "cable":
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

    def cancel_sample(self):
        if self.sound.wanted_sample:
            self.sound.action("cancel_sample", self.sound.wanted_sample)
            self.sound.wanted_sample = None

    def reject(self):
        self.resume_scan.stop()
        self.scan_pending = False
        if self.pending_voice:
            self.pending_voice = False
            self.pulse.stop()
            self.cancel_sample()
        if self.job:
            self.setProperty("stopping", True)
            self.job.requestInterruption()
            self.note.setText("正在停止下载，等待当前连接返回…")
            return
        super().reject()
