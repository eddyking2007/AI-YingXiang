"""First-run setup. No microphone, camera stream or call is opened here."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
import time

from PySide6.QtCore import Qt, QSignalBlocker, QThread, Signal, QTimer, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QApplication, QButtonGroup, QCheckBox, QDialog, QFrame, QHBoxLayout,
    QProgressBar, QPushButton, QVBoxLayout, QWidget,
)

from . import drivers, models, vcclient
from .modes import BOTH, FACE, VOICE, MODE_KEY, MODES, mode_index
from .visuals import Picker, button, label
from .voice import can_scan_offline

MAC = sys.platform == "darwin"
SAMPLE = "tsukuyomi"
VOICE_TERMS = (
    "https://huggingface.co/wok000/vcclient_model/resolve/"
    "c46962577db8cf3fba2b3fc3526af98eb6611840/v2.1/sample/tsukuyomi/terms_of_use.txt"
)
VOICE_KEY = "tsukuyomi_terms_c4696257"
WIZARD_KEY = "setup_04_seen"
RESUME_KEY = "setup_in_progress"
PREVIEW_KEY = "setup_preview_only"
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


def should_show_setup(prefs):
    """Only a first launch or an interrupted preparation needs the setup window."""
    return (not prefs.value(WIZARD_KEY, False, type=bool)
            or prefs.value(RESUME_KEY, False, type=bool))


class ModeTabs(QFrame):
    """The same three visible choices as the main window, with no dropdown."""
    currentIndexChanged = Signal(int)

    def __init__(self, index):
        super().__init__()
        self.setObjectName("tabs")
        self.setAccessibleName("微信通话效果")
        self.group = QButtonGroup(self)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(4)
        for i, name in enumerate(MODES):
            item = QPushButton(name)
            item.setObjectName("tab")
            item.setCursor(Qt.PointingHandCursor)
            item.setMinimumHeight(36)
            item.setCheckable(True)
            item.setAutoDefault(False)
            item.setAccessibleName("通话模式，" + name)
            self.group.addButton(item, i)
            layout.addWidget(item, 1)
        self.group.idToggled.connect(self._selected)
        self.setCurrentIndex(index)

    def _selected(self, index, checked):
        if checked:
            self.setFocusProxy(self.group.button(index))
            if self.isVisible():
                self.setFocus(Qt.OtherFocusReason)
            self.currentIndexChanged.emit(index)

    def currentIndex(self):
        return self.group.checkedId()

    def setCurrentIndex(self, index):
        self.group.button(index).setChecked(True)


def has_local_voice(root):
    """Only check for local files. VCClient must validate the actual model on use."""
    try:
        if not can_scan_offline(root):
            return False
        data = Path(root) / "runtime/voice/data"
        return any(
            (file.parent / "meta.json").is_file() and file.is_file() and file.stat().st_size
            for file in (data / "models").glob("*/*.pth")
        )
    except (OSError, RuntimeError):
        return False


def model_files(root):
    """Invalidate the quick return check if any verified model disappeared or changed."""
    folder = Path(root) / "runtime/models"
    folder = models.installed_cache(folder, metadata_only=True) or folder
    try:
        info = [(folder / Path(k).name).stat() for k in models.FILES]
    except OSError:
        return None
    return folder, tuple((f.st_size, f.st_mtime_ns, f.st_ctime_ns, f.st_ino) for f in info)


class Preparation(QThread):
    """Download only components explicitly chosen by the user, never execute them."""
    update = Signal(str, str)
    result = Signal(str, str, str)

    def __init__(self, root, tasks=(), audio_key="cable", scan=True, devices_only=False,
                 required=REQUIRED[BOTH], cable_archive=None):
        super().__init__()
        self.root = Path(root) / "runtime"
        self.tasks = tuple(tasks)
        self.audio_key = audio_key
        self.scan = scan
        self.devices_only = devices_only
        self.required = required if scan else self.tasks
        self.cable_archive = cable_archive
        self.cable_installer = None

    def run(self):
        if self.cable_archive is not None:
            try:
                self.cable_installer = drivers.windows_cable_installer(
                    self.cable_archive, self.isInterruptionRequested,
                )
            except Exception as error:
                if not self.isInterruptionRequested():
                    self.result.emit("cable", "error", str(error))
            return
        keys = tuple(k for k in DRIVER_NAMES if k in self.required)
        try:
            devices = drivers.detect(keys) if keys else {}
        except Exception:
            devices = {}
        try:
            installed = drivers.installed(keys) if keys else {}
        except OSError:
            installed = {}
        for key in keys:
            if self.isInterruptionRequested():
                return
            if devices.get(key):
                self.result.emit(key, "detected", "")
                continue
            if installed.get(key):
                self.result.emit(key, "installed", str(installed[key]) if key == "obs" else "")
                continue
            if key in self.tasks:
                continue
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
        if self.scan and "face" in self.required and not self.devices_only and "face" not in self.tasks:
            try:
                remaining = 0
                cached = True
                shared = models.installed_cache(folder, self.isInterruptionRequested)
                if self.isInterruptionRequested():
                    return
                for name, (size, sha) in (() if shared else models.FILES.items()):
                    if self.isInterruptionRequested():
                        return
                    target = folder / Path(name).name
                    if not models.verify(target, size, sha):
                        cached = False
                        remaining += models.pending_bytes(target, size, sha)
                self.result.emit("face", "cached" if cached else "missing", str(remaining))
            except (OSError, RuntimeError) as error:
                self.result.emit("face", "error", str(error))
        tasks = [key for key in self.tasks if not devices.get(key) and not installed.get(key)]
        if len(tasks) > 1:
            # One lane for the large face model and a second for device installers.
            # Sound uses its own worker. Wait for completion before freeing Qt signals.
            with ThreadPoolExecutor(max_workers=2, thread_name_prefix="prepare") as pool:
                for task in [pool.submit(self.prepare_one, key) for key in tasks]:
                    task.result()
        elif tasks:
            self.prepare_one(tasks[0])

    def prepare_one(self, key):
        if self.isInterruptionRequested():
            return

        def progress(text):
            self.update.emit(key, str(text))

        try:
            if key == "face":
                models.prepare_video(self.root / "models", progress, self.isInterruptionRequested)
                if not self.isInterruptionRequested():
                    self.result.emit(key, "cached", "")
            elif key in DRIVER_NAMES:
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
    CHOOSE_VOICE = 2  # A manual selection is unfinished setup, not an installation success.
    LOCAL_PREVIEW = 3

    def __init__(self, studio):
        super().__init__(studio)
        self.studio = studio
        self.prefs = studio.prefs
        self.sound = studio.sound
        self.job = None
        self.outcome = {}
        self.preparation_errors = {}
        self.boxes = {}
        self.states = {}
        self.actions = {}
        self.paths = {}
        self.audio_driver = None
        self.pending_voice = False
        self.requested = set()
        self.opened = set()
        self.sample_requested = False
        self.remaining_bytes = 0
        self.verified_files = None
        try:
            self.bundled = bool(vcclient.bundled_server(vcclient.system_tag()))
        except (OSError, RuntimeError):
            self.bundled = False
        self.resume = self.prefs.value(RESUME_KEY, False, type=bool)
        # A preview is a temporary preparation scope, not a change to call mode.
        mode = mode_index(self.prefs)
        required = REQUIRED[mode]
        self.preview_only = (self.resume and "face" in required
                             and self.prefs.value(PREVIEW_KEY, False, type=bool))
        self.skipped = set(required) - {"face"} if self.preview_only else set()
        self.shown_terms = set()
        self.setWindowTitle("AI映像 · 微信通话设置")
        self.setFixedWidth(590)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 19, 24, 18)
        layout.setSpacing(10)
        layout.addWidget(label("微信通话想用什么效果？", "main"))
        layout.addWidget(label("设置时不会打开摄像头或麦克风。请使用获准素材，通话时告知对方使用了 AI。", "dim"))
        self.mode = ModeTabs(mode)
        self.mode.currentIndexChanged.connect(self.change_mode)
        layout.addWidget(self.mode)

        panel = QFrame()
        panel.setObjectName("panel")
        col = QVBoxLayout(panel)
        col.setContentsMargins(16, 10, 16, 12)
        col.setSpacing(7)
        top = QHBoxLayout()
        self.summary_title = label("正在检查本机", "key")
        top.addWidget(self.summary_title)
        top.addStretch()
        self.checked = label("", "small")
        top.addWidget(self.checked)
        self.rescan = button("重新检测", self.scan, "link", 27)
        self.rescan.setAutoDefault(False)
        top.addWidget(self.rescan)
        top.addSpacing(8)
        self.customize = button("自定义", self.refresh, "link", 27)
        self.customize.setCheckable(True)
        self.customize.setAutoDefault(False)
        top.addWidget(self.customize)
        col.addLayout(top)
        self.rows, self.titles = {}, {}
        for key, title in [
            ("face", "换脸模型"),
            ("voice", "变声模型和音色" if self.bundled else "变声引擎和音色"),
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
        self.note.setMinimumHeight(34)
        self.note.setMaximumHeight(78)
        layout.addWidget(self.note)
        self.terms = label("", "key", True)
        self.terms.setTextFormat(Qt.RichText)
        self.terms.setTextInteractionFlags(Qt.TextBrowserInteraction)
        self.terms.setOpenExternalLinks(True)
        self.terms.hide()
        layout.addWidget(self.terms)
        self.bar = QProgressBar()
        self.bar.setRange(0, 0)
        self.bar.setFixedHeight(4)
        self.bar.setTextVisible(False)
        self.bar.setStyleSheet("QProgressBar {background:#22313d;border:0;} QProgressBar::chunk{background:#7ae7c9}")
        layout.addWidget(self.bar)
        row = QHBoxLayout()
        self.demo = button("试用测试卡", self.test_card, "link", 40)
        self.demo.setToolTip("用测试图查看界面，无需模型和相机。")
        self.skip = button("稍后设置", self.reject, "quiet", 40)
        self.try_face = button("先试换脸预览", self.prepare_preview, "active", 42)
        self.try_face.setToolTip("只准备换脸模型，跳过音色和虚拟设备。进入主界面后再手动开启摄像头。")
        self.start = button("一键准备", self.prepare, "primary", 42)
        self.start.setMinimumWidth(128)
        row.addWidget(self.demo)
        row.addStretch()
        self.demo.setAutoDefault(False)
        for btn in (self.skip, self.try_face, self.start):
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
        self.set_resume(False)
        self.preparation_errors.clear()
        self.preview_only = False
        self.skipped.clear()
        self.customize.setChecked(False)
        if self.job and self.job.scan:
            # A change during the initial check supersedes it. Wait for the old
            # worker to finish before starting the newest requested mode.
            self.scan_pending = True
            self.job.requestInterruption()
            self.refresh()
        else:
            self.scan(reuse_verified=True)
        self.layout().activate()
        self.adjustSize()

    def set_resume(self, enabled):
        self.resume = enabled
        if enabled:
            self.prefs.setValue(RESUME_KEY, True)
        else:
            self.prefs.remove(RESUME_KEY)
        if enabled and self.preview_only:
            self.prefs.setValue(PREVIEW_KEY, True)
        else:
            self.prefs.remove(PREVIEW_KEY)
        self.prefs.sync()

    def toggle_item(self, key, checked, *, rescan=False):
        if checked:
            self.skipped.discard(key)
        else:
            self.skipped.add(key)
        if self.preview_only:
            self.preview_only = False
            self.set_resume(False)
            rescan = True
        if rescan:
            self.scan(reuse_verified=True)
        else:
            self.refresh()

    def audio_changed(self):
        self.prefs.setValue("setup_cable", self.audio_driver.currentData())
        self.preparation_errors.pop("cable", None)
        self.opened.discard("cable")
        self.toggle_item("cable", True, rescan=True)

    def show_status(self, key, text):
        obj = self.states[key]
        limit = 155 if key == "cable" and self.customize.isChecked() else 235
        obj.setText(obj.fontMetrics().elidedText(text, Qt.ElideRight, limit))
        obj.setToolTip(text)

    def receive(self, key, state, detail):
        if key == "face":
            self.verified_files = model_files(self.studio.root) if state == "cached" else None
            if state == "missing":
                self.remaining_bytes = int(detail) if detail else None
        # Returning from network settings triggers an offline scan. A file
        # still being absent does not explain why its preparation failed.
        if state == "missing" and key in self.preparation_errors:
            state, detail = "error", self.preparation_errors[key]
        elif state == "error" and key in self.requested:
            self.preparation_errors[key] = detail
        else:
            self.preparation_errors.pop(key, None)
        self.outcome[key] = state
        self.states[key].setToolTip(detail)
        if state == "installer" or (state == "installed" and key == "obs"):
            self.paths[key] = Path(detail)
        else:
            self.paths.pop(key, None)
            self.opened.discard(key)
        self.display(key)
        self.show_count()

    def show_count(self):
        count = sum(self.ready(k) for k in self.required)
        self.summary_title.setText(f"已就绪  {count} / {len(self.required)}")

    def display(self, key):
        state = self.outcome.get(key)
        if not state:
            return
        labels = {
            "detected": "已检测到设备", "missing": "待下载", "installer": "已下载，待安装",
            "cached": "已校验", "error": "准备失败", "ready": "音色已就绪", "local": "已有本地音色",
            "choose": "需要选择音色",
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
                "face": ("待检测" if self.remaining_bytes is None else
                         "已下载 · 待准备" if not self.remaining_bytes else
                         "待下载 · 不足 1 MB" if self.remaining_bytes < 1e6 else
                         f"待下载 · 约 {self.remaining_bytes / 1e6:.0f} MB"),
                "voice": "引擎已内置 · 待准备" if self.bundled else "待准备",
                "obs": "待下载 · OBS", "cable": "待下载 · " + cable,
            }[key]
        else:
            text = labels[state]
        obj = self.states[key]
        obj.setText(text)
        if state not in ("error", "choose"):
            obj.setToolTip(text)
        color = "dim" if self.needs_work(key) else "value"
        if state in ("error", "choose", "installer", "installed") and key not in self.skipped:
            color = "warning"
        if obj.objectName() != color:
            obj.setObjectName(color)
            obj.style().unpolish(obj)
            obj.style().polish(obj)
        if key in self.actions:
            open_obs = state == "installed" and key == "obs"
            self.actions[key].setText("打开 OBS" if open_obs else "打开安装包")
            self.actions[key].setAccessibleName("打开 OBS" if open_obs else "打开虚拟" + DRIVER_NAMES[key] + "安装包")
            self.actions[key].setVisible((state == "installer" or open_obs) and key in self.required
                                         and not self.preview_only)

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
            self.scan(reuse_verified=True)

    def scan(self, *, reuse_verified=False):
        if self.job or self.pending_voice or self.property("stopping"):
            return
        self.resume_scan.stop()
        self.scan_pending = False
        self.requested.clear()
        self.opened.clear()
        self.paths.clear()
        for action in self.actions.values():
            action.hide()
        devices_only = bool(
            reuse_verified and "face" in self.required and self.outcome.get("face") == "cached"
            and self.verified_files and self.verified_files == model_files(self.studio.root)
        )
        for key in self.required:
            if self.preview_only and key != "face":
                self.receive(key, "missing", "")  # Display as skipped until the user changes scope.
                continue
            if key in DRIVER_NAMES or (key == "face" and not devices_only):
                self.outcome.pop(key, None)
                self.show_status(key, "正在检测…")
        self.checked.setText("正在检测…")
        self.note.setText("正在检查本机已有的文件和设备…")
        if "voice" in self.required and not self.preview_only:
            if reason := self.voice_choice_reason():
                self.receive("voice", "choose", reason)
            elif (self.sound.ready and self.sound.current_model()
                    and not self.sound.fail_note and self.sound.state != "error"):
                self.receive("voice", "ready", "")
            elif not self.sound.activated and has_local_voice(self.studio.root):
                self.receive("voice", "local", "")
            else:
                self.receive("voice", "missing", "")
        self.run_tasks([], devices_only=devices_only)

    def run_tasks(self, tasks, *, devices_only=False, cable_archive=None):
        key = self.audio_driver.currentData() if self.audio_driver else "cable"
        self.job = Preparation(
            self.studio.root, tasks, key, scan=not self.requested,
            devices_only=devices_only, required=("face",) if self.preview_only else self.required,
            cable_archive=cable_archive,
        )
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

    def face_preview_scope(self):
        # Only an explicit opt-out of every other component selects preview.
        # A full call setup may also have just the face model left to prepare.
        return set(self.required) - self.skipped == {"face"}

    def waiting(self):
        return [k for k in self.required if self.outcome.get(k) == "installer"]

    def refresh(self, *_):
        busy = self.job is not None or self.pending_voice
        custom = self.customize.isChecked()
        self.mode.setEnabled(not busy or bool(self.job and self.job.scan and not self.property("stopping")))
        can_choose_cable = MAC and "cable" in self.required and self.outcome.get("cable") not in ("detected", "installed")
        self.customize.setVisible(can_choose_cable or any(self.needs_work(k) for k in self.required))
        self.customize.setEnabled(not busy)
        self.customize.setText("收起自定义" if custom else "自定义")
        if self.audio_driver:
            self.audio_driver.setVisible(custom and can_choose_cable)
            self.audio_driver.setEnabled(not busy)
        self.bar.setVisible(busy)
        self.rescan.setEnabled(not busy)
        if sys.platform == "win32":
            self.actions["cable"].setEnabled(self.job is None)
        self.demo.setVisible(self.mode.currentIndex() != VOICE)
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
        self.skip.show()
        self.terms.hide()
        self.shown_terms.clear()
        self.try_face.hide()
        self.show_count()
        if busy:
            self.start.setText("准备中…" if self.requested else "检查中…")
            return
        failed = [key for key in self.required if key in selected and self.outcome.get(key) == "error"]
        waiting = self.waiting()
        installed = [k for k in self.required if self.outcome.get(k) == "installed"]
        offer_preview = ("face" in self.required and "face" not in self.skipped
                         and any(k not in self.skipped and not self.ready(k)
                                 for k in self.required if k != "face"))
        if "voice" in selected and self.outcome.get("voice") == "choose":
            if "face" in selected:
                self.show_terms({"face"})
            self.note.setText(self.states["voice"].toolTip())
            self.start.setText("去声音页选择音色")
        elif selected:
            self.show_terms(selected)
            if failed:
                key = failed[0]
                self.note.setText(self.titles[key].text() + "准备失败。" + self.states[key].toolTip()[:74])
                self.start.setText("同意并重试" if self.shown_terms else "重试未完成项")
            elif self.preview_only:
                self.note.setText("上次选择了仅预览。继续时只准备换脸模型，不下载音色或虚拟设备。")
                self.start.setText("同意并继续换脸预览" if self.shown_terms else "继续准备换脸预览")
            elif self.face_preview_scope():
                self.note.setText("只准备换脸模型，完成后自动返回主界面。选择「选照片并预览」会开启相机，也可以只选照片。")
                self.start.setText("同意并准备换脸预览" if self.shown_terms else "准备换脸预览")
            elif selected == {"face"} and self.outcome.get("face") == "cached":
                self.note.setText("已找到本机换脸模型，只需确认使用条款，无需重新下载模型。")
                self.start.setText("同意并继续")
            else:
                choice = offer_preview and not self.skipped
                action = "准备通话" if choice else "一键准备"
                self.start.setText(("同意并" if self.shown_terms else "") + action)
                text = "本机预览只需换脸模型。准备通话会补齐上方缺少的组件。" if choice else "只下载缺少的文件。"
                if selected & {"obs", "cable"} or waiting:
                    text += "虚拟设备需按系统提示安装和授权，返回后自动检测。"
                elif "obs" in installed:
                    text += "在 OBS 点「启动虚拟摄像头」并授权，返回后自动检测。"
                elif "cable" in installed:
                    text += CABLE_HELP
                else:
                    text += "完成后自动返回主界面。" if not self.skipped else "已跳过的项目可稍后补齐。"
                self.note.setText(text)
        elif self.face_preview_scope():
            self.start.setText("进入换脸预览")
            self.note.setText("换脸模型已就绪。回到主界面，连接相机后可选照片并预览。画面仅在本机显示。")
        elif target := self.next_driver():
            self.actions[target].hide()  # Do not duplicate the primary action in its row.
            if self.outcome[target] == "installed":
                self.start.setText("打开 OBS")
                self.note.setText(OBS_HELP)
            else:
                self.start.setText("打开" + DRIVER_NAMES[target] + "安装包")
                self.note.setText("已下载并校验。按系统提示完成安装，切回这里会自动检测。")
        elif waiting or installed:
            self.start.setText("检查安装结果")
            self.note.setText(CABLE_HELP if installed else "安装后返回此页会自动检测。若系统要求重启，请重启后再打开 AI映像。")
        else:
            self.start.setText("进入主界面")
            self.skip.hide()
            if self.skipped:
                self.note.setText("已跳过部分项目。需要时可以在主界面的「安装与检测」继续。")
            else:
                self.note.setText("本机准备完成。请先预览或试听，通话时仍需确认微信使用的设备。")
        # Local preview needs only the face model. Keep this shortcut separate
        # from the main button, which can also accept the sample voice terms.
        if offer_preview:
            needs_terms = models.TERMS_KEY in self.needed_terms({"face"})
            self.try_face.setText("同意换脸条款，仅预览" if needs_terms else "先试换脸预览")
            self.try_face.setVisible(not needs_terms or models.TERMS_KEY in self.shown_terms)

    def ready(self, key):
        return not self.needs_work(key) and self.outcome.get(key) not in ("installer", "installed")

    def next_driver(self):
        for key in self.waiting():
            if key not in self.opened:
                return key
        if "obs" in self.required and self.outcome.get("obs") == "installed":
            return "obs"
        return None

    def needed_terms(self, selected):
        keys = set()
        if "face" in selected and not self.prefs.value(models.TERMS_KEY, False, type=bool):
            keys.add(models.TERMS_KEY)
        if ("voice" in selected and not self.sound.current_model()
                and not self.prefs.value(VOICE_KEY, False, type=bool)):
            keys.add(VOICE_KEY)
        return keys

    def show_terms(self, selected):
        self.shown_terms = self.needed_terms(selected)
        paragraphs = []
        if models.TERMS_KEY in self.shown_terms:
            paragraphs.append(
                f'换脸模型仅限非商业研究。<a style="color:#7ce5ca" href="{models.TERMS}">InsightFace 条款</a>'
            )
        if VOICE_KEY in self.shown_terms:
            paragraphs.append(
                '示例音色「つくよみちゃん」约 56 MB，仅限 VCClient 内使用。'
                f'<a style="color:#7ce5ca" href="{VOICE_TERMS}">音色条款</a>'
            )
        self.terms.setText("<br>".join(paragraphs))
        self.terms.setVisible(bool(paragraphs))

    def consent(self, selected, button=None):
        # Only the explicitly labelled button can confirm the on-screen terms.
        needed = self.needed_terms(selected)
        button = button or self.start
        prefix = "同意换脸条款" if button is self.try_face else "同意并"
        if needed and (not self.terms.isVisible() or not needed <= self.shown_terms
                       or not button.isVisible() or not button.text().startswith(prefix)):
            self.refresh()
            return False
        for key in needed:
            self.prefs.setValue(key, True)
        return True

    def prepare_preview(self):
        if self.job or self.pending_voice or not self.try_face.isVisible():
            return
        if not self.consent({"face"}, self.try_face):
            return
        self.preview_only = True
        self.skipped.update(k for k in self.required if k != "face")
        if self.ready("face"):
            return self.finish_preview()
        self.prepare()

    def finish_preview(self):
        self.set_resume(False)
        self.resume_scan.stop()
        self.done(self.LOCAL_PREVIEW)

    def prepare(self):
        if self.job or self.pending_voice:
            return
        selected = self.selected()
        if "voice" in selected and self.outcome.get("voice") == "choose":
            self.resume_scan.stop()
            if all(self.ready(k) for k in self.required if k != "voice" and k not in self.skipped):
                self.set_resume(False)
            return self.done(self.CHOOSE_VOICE)
        if not selected:
            if self.face_preview_scope():
                return self.finish_preview()
            if target := self.next_driver():
                return self.open_file(target)
            if self.waiting() or ("cable" in self.required and self.outcome.get("cable") == "installed"):
                return self.scan()
            return self.accept()
        if not self.consent(selected):
            return
        self.preview_only = self.face_preview_scope()
        self.set_resume(True)
        # A verified model may have only needed its original terms confirmed.
        selected = self.selected()
        if not selected:
            return self.summary()
        self.requested = selected
        for key in selected:
            self.preparation_errors.pop(key, None)
            self.outcome.pop(key, None)
            self.show_status(key, "正在准备…")
        self.note.setText("只准备换脸模型，完成后可选照片在本机预览。" if self.preview_only
                          else "正在准备所选项目。完成后可按提示安装虚拟设备。")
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

    def voice_choice_reason(self):
        """Do not retry an unavailable choice or silently substitute another model."""
        sound = self.sound
        if not sound.ready or sound.state == "error" or sound.current_model():
            return ""
        if sound.missing_model():
            return "上次的音色已不可用，请到「声音」重新选择。"
        sample = next((x for x in sound.samples if x["id"] == SAMPLE), None)
        # A sample can disappear from a fresh inventory mid-download. Keep
        # retry available for connection failures when it is still listed.
        if (self.sample_requested or not sound.fail_note) and (not sample or sample.get("terms_url") != VOICE_TERMS):
            return "示例音色不可用或条款已变更，请到「声音」选择或导入可信音色。"
        if self.sample_requested and not sound.wanted_sample and not sound.fail_note:
            return "音色未能加载，请到「声音」重新选择。"
        return ""

    def voice_step(self):
        sound = self.sound
        if self.pending_voice and time.monotonic() - self.voice_started > 600:
            self.cancel_sample()
            self.receive("voice", "error", "准备音色超时，请检查网络后重试。")
        elif sound.pending:
            return
        elif reason := self.voice_choice_reason():
            if sound.wanted_sample:
                sound.wanted_sample = None
                sound.reflect()
            self.receive("voice", "choose", reason)
        elif sound.fail_note or sound.state == "error":
            self.receive("voice", "error", sound.fail_note or sound.notice.text())
        elif not sound.ready:
            self.show_status("voice", sound.notice.text())
            return
        elif sound.current_model():
            self.receive("voice", "ready", "")
        elif sound.wanted_sample:
            self.show_status("voice", sound.download.text().split("·")[0].strip())
            return
        elif not self.prefs.value(VOICE_KEY, False, type=bool):
            self.receive("voice", "missing", "")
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
        installer = self.job.cable_installer
        self.job.deleteLater()
        self.job = None
        if installer and not self.property("stopping"):
            self.launch_installer("cable", installer)
            if not self.scan_pending:
                return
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
        if self.preview_only and self.ready("face"):
            return self.finish_preview()
        if self.scan_pending:
            return self.check_on_return()
        if self.resume and not self.skipped and all(self.ready(k) for k in self.required):
            self.accept()

    def open_file(self, key):
        path = self.paths.get(key)
        if key == "obs" and self.outcome.get(key) == "installed":
            if (path and path == drivers.installed(("obs",)).get("obs")
                    and QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))):
                self.set_resume(True)
                self.note.setText(OBS_HELP)
            else:
                self.note.setText("未能启动 OBS。请手动打开 OBS，再点「重新检测」。")
            return
        if key == "cable" and sys.platform == "win32" and path:
            if self.job or self.property("stopping"):
                return
            self.requested.add(key)
            self.note.setText("正在校验并解压虚拟声卡安装包…")
            self.run_tasks([], cable_archive=path)
            return
        self.launch_installer(key, path)

    def launch_installer(self, key, path):
        if (not path or path.suffix.lower() == ".zip" or not path.is_file()
                or not QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))):
            self.receive(key, "error", "未能打开安装器，请重新准备。")
            self.refresh()
            return
        self.set_resume(True)
        self.opened.add(key)
        self.refresh()
        if key == "cable":
            if MAC and path.suffix == ".dmg":
                self.note.setText("在打开的磁盘中双击 .pkg 安装虚拟声卡。若系统要求重启，请重启后打开 AI映像，程序会自动检测。")
            else:
                self.note.setText("按系统提示安装虚拟声卡。若系统要求重启，请重启后打开 AI映像，程序会自动检测。")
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
        elif not self.sound.ready:
            self.sound.cancel_preparation()

    def accept(self):
        self.set_resume(False)
        self.resume_scan.stop()
        super().accept()

    def reject(self):
        self.set_resume(False)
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
