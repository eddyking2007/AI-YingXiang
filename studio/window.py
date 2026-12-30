"""Single-window desktop client. Video, audio and virtual routing stay independent."""

from collections import Counter
from pathlib import Path
import sys
import time

from PySide6.QtCore import Qt, QTimer, QSettings, QSize
from PySide6.QtGui import QPixmap, QIcon
from PySide6.QtWidgets import (
    QApplication,
    QWidget,
    QFrame,
    QVBoxLayout,
    QHBoxLayout,
    QStackedWidget,
    QDialog,
    QMessageBox,
    QFileDialog,
    QCheckBox,
    QButtonGroup,
)
from .visuals import Screen, Picker, Meter, StatusLabel, brand, button, label
from .sound import Sound, call_output
from .updates import UpdateControl
from .video import camera_devices, VideoSession
from .inputs import CAMERA, MIC, InputChecks, request_access
from .models import TERMS, TERMS_KEY
from .setup import Setup, WIZARD_KEY, has_local_voice, model_files
from .modes import BOTH, FACE, VOICE, MODES, MODE_KEY, mode_index

MAC = sys.platform == "darwin"
MIC = "BlackHole 2ch" if MAC else "CABLE Output"
LINE = "BlackHole 2ch" if MAC else "CABLE Input"
CAMERA_ID_ROLE = Qt.ItemDataRole.UserRole + 1


def quality_index(prefs):
    # Until 0.4.1 every preview (including a test card) saved the default
    # 640×480 index. Retain non-default legacy choices and new explicit picks.
    explicit = prefs.contains("quality_choice")
    try:
        value = int(prefs.value("quality_choice" if explicit else "quality", 2))
    except (TypeError, ValueError, OverflowError):
        return 2
    return value if value in (1, 2) or (explicit and value == 0) else 2


def panel(name="panel", margin=18, spacing=14):
    frame = QFrame()
    frame.setObjectName(name)
    col = QVBoxLayout(frame)
    col.setContentsMargins(margin, margin, margin, margin)
    col.setSpacing(spacing)
    return frame, col


def line():
    obj = QFrame()
    obj.setObjectName("line")
    return obj


def row(*widgets):
    layout = QHBoxLayout()
    layout.setSpacing(10)
    for w in widgets:
        if w is None:
            layout.addStretch()
        else:
            layout.addWidget(w)
    return layout


def restyle(w, kind):
    if w.objectName() != kind:
        w.setObjectName(kind)
        w.style().unpolish(w)
        w.style().polish(w)


class Studio(QWidget):
    def __init__(self, root, voice_root=None, prefs=None, discover=camera_devices):
        super().__init__()
        self.root = root
        self.prefs = prefs or QSettings("AIYingXiang", "Studio")
        self.preview_first = self.prefs.value("preview_first", False, type=bool)
        self.preview_files = None
        self.discover = discover
        self.setObjectName("window")
        self.setWindowTitle("AI映像 · 微信通话助手")
        self.setWindowIcon(QIcon(brand()))
        self.setMinimumSize(944, 660)
        self.resize(1130, 724)
        self.video = None
        self.closing = False
        self.photo = ""
        self.last = None
        self.frame_error = ""
        self.shared = False
        self.joined = False
        self.pair_started_voice = False
        self.pair_error = ""
        self.waiting_voice = False
        self.audition_route = None
        self.resume_setup = False
        self.resume_quality = None
        self.card_return = None
        self.local_voice = has_local_voice(self.root)
        self.voice_timeout = QTimer(self)
        self.voice_timeout.setSingleShot(True)
        self.voice_timeout.timeout.connect(self.start_timeout)
        self.requesting = False
        self.refreshing_audio = False
        self.last_unavailable = None
        self.recheck = QTimer(self)
        self.recheck.setSingleShot(True)
        self.recheck.timeout.connect(self.returned)
        QApplication.instance().applicationStateChanged.connect(self.application_state)
        self.setAcceptDrops(True)
        page = QVBoxLayout(self)
        page.setContentsMargins(25, 20, 25, 19)
        page.setSpacing(17)
        mark = label()
        mark.setPixmap(brand(80).scaled(38, 38, Qt.KeepAspectRatio, Qt.SmoothTransformation))
        identity = QWidget()
        branding = QVBoxLayout(identity)
        branding.setContentsMargins(0, 0, 0, 0)
        branding.setSpacing(0)
        branding.addWidget(label("AI映像", "main"))
        self.updates = UpdateControl(self)
        branding.addWidget(self.updates)
        choices = QFrame()
        choices.setObjectName("tabs")
        switch = QHBoxLayout(choices)
        switch.setContentsMargins(4, 4, 4, 4)
        switch.setSpacing(3)
        self.modes = QButtonGroup(self)
        for index, name in enumerate(MODES):
            option = button(name, lambda checked=False, i=index: self.select_mode(i), "tab", 34)
            option.setCheckable(True)
            option.setAccessibleName("通话模式，" + name)
            self.modes.addButton(option, index)
            switch.addWidget(option)
        self.modes.button(mode_index(self.prefs)).setChecked(True)
        self.modes.checkedButton().setFocus()
        self.setup_btn = button("安装与检测", self.repair, "regular", 36)
        self.check_btn = button("设备实测", self.check_inputs, "regular", 36)
        self.reload_btn = button("刷新设备", self.refresh_all, "quiet", 36)
        head = row(
            mark, identity, None, choices, None, self.reload_btn, self.check_btn, self.setup_btn,
            button("微信怎么选", self.guide, "quiet", 36),
        )
        page.addLayout(head)
        middle = QHBoxLayout()
        middle.setSpacing(18)
        page.addLayout(middle, 1)
        left = QVBoxLayout()
        left.setSpacing(14)
        middle.addLayout(left, 1)
        header = QHBoxLayout()
        self.vstatus = StatusLabel("预览未开启")
        self.metrics = label("", "dim")
        self.monitor = label("本机预览", "title")
        header.addWidget(self.monitor)
        header.addSpacing(9)
        header.addWidget(self.vstatus, 1)
        header.addWidget(self.metrics)
        left.addLayout(header)
        self.preview = Screen()
        left.addWidget(self.preview, 1)
        audio, col = panel(margin=16, spacing=9)
        self.astatus = label("已关闭", "dim")
        self.timing = label("", "dim")
        self.meter = Meter()
        self.aquick = button("设置变声", self.audio_click, "regular", 38)
        arow = row(label("实时变声", "title"), self.astatus)
        arow.addSpacing(8)
        arow.addWidget(self.meter, 1)
        arow.addWidget(self.timing)
        arow.addWidget(self.aquick)
        col.addLayout(arow)
        left.addWidget(audio)
        bar, bar_col = panel(margin=18, spacing=17)
        bar.setFixedWidth(342)
        middle.addWidget(bar)
        tabs = QFrame()
        tabs.setObjectName("tabs")
        nav = QHBoxLayout(tabs)
        nav.setContentsMargins(4, 4, 4, 4)
        self.tabs = []
        for index, title in enumerate(["画面", "声音"]):
            b = button(title, lambda checked=False, i=index: self.tab(i), "tab", 34)
            b.setCheckable(True)
            self.tabs.append(b)
            nav.addWidget(b)
        self.tab_bar = tabs
        bar_col.addWidget(tabs)
        self.stack = QStackedWidget()
        bar_col.addWidget(self.stack, 1)
        self.stack.addWidget(self.build_video())
        self.sound = Sound(voice_root or self.root, self.prefs)
        self.sound.changed.connect(self.voice_changed)
        self.sound.warn.connect(self.warn)
        self.stack.addWidget(self.sound)
        # A single primary action is shared across the picture and sound tabs.
        self.sound.run_btn.hide()
        page.addWidget(line())
        self.message = label("先本地预览，确认后再输出到虚拟摄像头。", "dim", True)
        self.message.setMaximumHeight(52)
        self.details = button("详情", self.show_error, "link", 28)
        self.details.hide()
        self.play = button("开始预览", self.toggle_preview, "quiet", 44)
        self.first_preview = button("选照片并预览（开启相机）", self.pick_and_preview, "primary", 44)
        self.first_preview.setToolTip("选好照片后开启相机，仅在本机预览。不会开启麦克风或输出到微信。")
        self.send = button("开启虚拟摄像头", self.toggle_out, "primary", 44)
        self.send.setMinimumWidth(168)
        self.fix = button("检查设备", self.repair, "regular", 40)
        self.fix.hide()
        self.halt = button("全部停止", self.stop_all, "quiet", 44)
        self.halt.setEnabled(False)
        bottom = row()
        bottom.addWidget(self.message, 1)
        for obj in [self.details, self.fix, self.halt, self.play, self.first_preview, self.send]:
            bottom.addWidget(obj)
        page.addLayout(bottom)
        self.ticker = QTimer(self)
        # New images wake the GUI directly. Keep checking expiry even when
        # the output thread is blocked and can no longer send notifications.
        self.ticker.setTimerType(Qt.PreciseTimer)
        self.ticker.setInterval(16)
        self.ticker.timeout.connect(self.render)
        self.refresh_cams()
        self.camera.currentIndexChanged.connect(self.output_label)
        self.sound.command_started.connect(self.output_label)
        self.sound.worker.inventory.connect(self.output_label)
        self.sound.worker.complete.connect(self.refreshed)
        self.sound.worker.complete.connect(self.check_voice)
        self.sound.changed.connect(self.check_voice)
        for picker in (self.sound.source, self.sound.sink, self.sound.models):
            picker.currentIndexChanged.connect(self.output_label)
        self.select_mode(self.mode, user=False)
        old = self.prefs.value("last_photo", "")
        if old and Path(old).is_file():
            self.set_photo(old)

    def build_video(self):
        box = QWidget()
        col = QVBoxLayout(box)
        col.setContentsMargins(0, 0, 0, 0)
        col.setSpacing(10)
        self.forget = button("移除", self.clear_photo, "link", 23)
        self.forget.setVisible(False)
        col.addLayout(row(label("形象照片", "title"), None, self.forget))
        self.pick = button("＋   选择照片或拖入此处", self.pick_photo, "photo", 86)
        self.pick.setIconSize(QSize(68, 68))
        col.addWidget(self.pick)
        self.photo_tip = label("使用本人或已获同意的单人正脸照。", "small", True)
        self.photo_tip.setTextFormat(Qt.PlainText)
        col.addWidget(self.photo_tip)
        self.remember = QCheckBox("下次记住这张照片的路径")
        self.remember.setChecked(bool(self.prefs.value("last_photo", "")))
        self.remember.toggled.connect(self.remember_photo)
        col.addWidget(self.remember)
        col.addSpacing(2)
        self.refresh_camera = button("刷新设备", self.refresh_cams, "link", 22)
        self.test_card = button("试用测试卡", self.try_card, "link", 22)
        col.addLayout(row(label("摄像头输入", "key"), None, self.test_card, self.refresh_camera))
        self.camera = Picker()
        self.camera.setAccessibleName("实体摄像头或测试卡")
        self.camera.activated.connect(lambda _: setattr(self, "last_unavailable", None))
        col.addWidget(self.camera)
        self.quality = Picker()
        self.quality.addItem("流畅  ·  640×480", (640, 480))
        self.quality.addItem("均衡  ·  960×540", (960, 540))
        self.quality.addItem("高清  ·  1280×720", (1280, 720))
        self.quality.setCurrentIndex(quality_index(self.prefs))
        self.quality.setToolTip("转头卡顿可试均衡。仅本机预览时切换画质，会短暂关闭并重新打开摄像头。")
        self.quality.activated.connect(self.choose_quality)
        self.engine = Picker()
        self.engine.addItem("自动加速", "auto")
        self.engine.addItem("只用 CPU", "CPU")
        self.engine.setCurrentIndex(int(self.prefs.value("engine", 0)))
        self.advanced = button("更多画面设置", self.toggle_advanced, "link", 28)
        self.advanced.setCheckable(True)
        col.addWidget(self.advanced)
        self.options = QWidget()
        opts = QHBoxLayout(self.options)
        opts.setContentsMargins(0, 0, 0, 0)
        for name, ctrl, k in [("输出分辨率", self.quality, 3), ("计算模式", self.engine, 2)]:
            ctrl.setAccessibleName(name)
            l = QVBoxLayout()
            l.setSpacing(7)
            l.addWidget(label(name, "key"))
            l.addWidget(ctrl)
            opts.addLayout(l, k)
        self.options.hide()
        col.addWidget(self.options)
        col.addStretch()
        self.backend = label("短暂失焦时画面会暂停，持续失焦或多人入镜时遮挡。输出带有 AI 标识。", "dim", True)
        col.addWidget(self.backend)
        self.video_settings = [
            self.pick,
            self.camera,
            self.refresh_camera,
            self.test_card,
            self.quality,
            self.engine,
            self.forget,
        ]
        return box

    def toggle_advanced(self):
        expanded = self.advanced.isChecked()
        # Keep both controls fully visible at the minimum window height.
        self.pick.parentWidget().layout().setSpacing(6 if expanded else 10)
        self.pick.setMinimumHeight(62 if expanded else 86)
        self.pick.setIconSize(QSize(48, 48) if expanded else QSize(68, 68))
        self.options.setVisible(expanded)
        self.advanced.setText("收起画面设置" if expanded else "更多画面设置")

    @property
    def mode(self):
        return self.modes.checkedId()

    @property
    def using_card(self):
        if self.mode == VOICE:
            return False
        return self.video.spec is None if self.video else self.camera.currentData() is None

    @property
    def linked(self):
        # A diagnostic card must never open a microphone.
        return self.mode == BOTH and not self.using_card

    @property
    def audio_active(self):
        return self.sound.state in ("running", "loading", "starting") or self.sound.pending == "start"

    def local_audition(self):
        return (self.mode == BOTH and self.stack.currentWidget() is self.sound
                and self.sound.audition_route() is not None and not self.shared
                and not (self.video and (self.video.sharing.is_set() or self.video.cancel.is_set())))

    def setup_available(self):
        if (self.closing or self.requesting or self.resume_setup or self.waiting_voice
                or self.shared or self.joined or self.audio_active or self.refreshing_audio
                or self.sound.pending or self.sound.wanted_sample):
            return False
        return not self.video or (
            self.video.isRunning() and self.video.last is not None
            and not self.video.sharing.is_set() and not self.video.cancel.is_set()
        )

    def prefer_preview(self, enabled):
        self.preview_first = enabled
        self.prefs.setValue("preview_first", enabled)

    def first_preview_context(self):
        # A saved preference alone must never turn a photo picker into a
        # camera action. Only this wizard's verified files enable the shortcut.
        if (not self.preview_files or not self.preview_first or self.video or self.using_card
                or self.mode == VOICE or self.stack.currentIndex() != 0 or self.card_return
                or self.resume_quality is not None or not self.setup_available()
                or not self.prefs.value(TERMS_KEY, False, type=bool)
                or self.preview_files != model_files(self.root)):
            return None
        return (self.camera_choice(), self.mode, self.engine.currentData(),
                self.quality.currentData(), self.preview_files)

    def select_mode(self, index, user=True):
        self.modes.button(index).setChecked(True)
        if user:
            self.prefer_preview(False)
            self.prefs.setValue(MODE_KEY, index)
        self.tab_bar.setVisible(index == BOTH)
        self.tab(int(index == VOICE), activate=False)
        self.monitor.setText("声音状态" if index == VOICE else "本机预览")
        self.vstatus.setVisible(index != VOICE)
        self.preview.title = "只变声" if index == VOICE else "本机预览"
        self.preview.note = ("无需照片，摄像头保持关闭" if index == VOICE else
                             "选择照片后可先预览，画面只在本机处理")
        self.preview.update()
        self.meter.parentWidget().setVisible(index != FACE)
        self.aquick.setVisible(index == BOTH)
        if index == VOICE:
            self.hint("只处理声音。微信麦克风请选择虚拟声卡，扬声器仍用耳机。")
            if user and self.local_voice:
                self.sound.activate()
        elif self.using_card:
            self.hint("当前选择了测试卡，不会打开摄像头或麦克风。可连接摄像头后刷新设备。")
        elif self.preview_first:
            step = "点「开始预览」。" if self.photo else "选照片，再点「开始预览」。"
            self.hint(step + "接入微信时点「安装与检测」。")
        elif index == FACE:
            self.hint("只处理画面。微信麦克风仍可能传出原声，请在微信中确认。")
        else:
            self.hint("选好照片后可直接开启换脸和变声。启动前会先检查音色和设备。")
        self.output_label()

    def output_label(self, *_):
        busy = self.waiting_voice or bool(self.video) or self.audio_active
        for option in self.modes.buttons():
            option.setEnabled(not busy)
        self.halt.setVisible((self.shared or self.audio_active) and self.mode != VOICE)
        self.halt.setEnabled(busy)
        shortcut = not self.photo and self.first_preview_context() is not None
        self.first_preview.setVisible(shortcut)
        self.play.setVisible(not shortcut and self.mode != VOICE and not self.waiting_voice and not self.shared)
        self.setup_btn.setEnabled(self.setup_available())
        self.quality.setEnabled(self.can_change_preview() if self.video else not self.waiting_voice)
        self.setup_btn.setToolTip("将先结束本机预览，再打开安装与检测。"
                                  if self.video and self.setup_btn.isEnabled() else "")
        self.check_btn.setEnabled(not busy and not self.sound.pending)
        self.reload_btn.setEnabled(not busy and not self.sound.pending and not self.refreshing_audio)
        self.aquick.setEnabled(not self.sound.pending and not self.waiting_voice)
        audition = self.local_audition()
        if self.waiting_voice:
            title = "取消启动"
        elif (self.mode == VOICE or audition) and self.sound.pending == "stop":
            title = "正在停止…"
        elif self.mode != VOICE and self.shared:
            if self.video and not self.video.sharing.is_set():
                title = "正在停止…"
            elif self.audio_active and not self.pair_started_voice:
                title = "停止画面输出"
            else:
                title = "仅保留预览"
        elif audition and not self.sound.select_sample():
            title = "停止试听" if self.audio_active else "戴耳机试听"
        elif self.mode != VOICE and not audition and self.using_card:
            title = "输出测试卡"
        elif self.mode != VOICE and not audition and not self.photo:
            title = "仅选照片" if shortcut else "选择照片"
        elif self.mode != FACE and not self.sound.activated and not self.local_voice:
            title = "准备变声"
        elif self.mode != FACE and self.sound.select_sample() and not self.audio_active:
            title = "查看下载进度" if self.sound.wanted_sample else "下载所选音色"
        elif self.mode == VOICE:
            title = "停止变声" if self.audio_active else "开启微信变声"
            if self.sound.valid_route() and not call_output(self.sound.sink.currentText()) and not self.audio_active:
                title = "戴耳机试听"
        else:
            title = "开启换脸和变声" if self.mode == BOTH else "开启微信换脸"
        self.send.setText(title)
        active = self.shared or self.waiting_voice or self.audio_active
        preview = (self.preview_first and self.photo and self.mode != VOICE and not self.using_card
                   and self.stack.currentIndex() == 0 and not active)
        restyle(self.play, "primary" if preview else "quiet")
        restyle(self.send, "active" if active else "quiet" if preview or shortcut else "primary")

    def wechat_mic(self):
        if MAC and "vb-cable" in self.sound.sink.currentText().lower():
            return "VB-Cable"
        return MIC

    def paired_ready(self):
        if not self.linked:
            return True
        return not self.sound.route_problem() and self.sound.run_btn.isEnabled()

    def leave_pair(self):
        # A voice route that was already running belongs to the user. Only
        # the explicit stop-all action should stop it along with the video.
        self.joined = False
        stop_voice = self.pair_started_voice
        self.pair_started_voice = False
        if stop_voice and self.sound.pending != "stop" and not self.closing:
            self.sound.action("stop")

    def try_card(self):
        """Local card only. Configuring a virtual output requires another click."""
        if self.video or self.audio_active or self.waiting_voice:
            return
        self.card_return = (self.mode, self.camera.currentIndex())
        if self.mode == VOICE:
            self.select_mode(FACE, user=False)
        self.camera.setCurrentIndex(self.camera.count() - 1)
        self.begin(False)

    def application_state(self, state):
        if state == Qt.ApplicationActive and self.isVisible():
            self.recheck.start(650)

    def returned(self):
        if (not self.closing and not self.requesting and self.isActiveWindow()
                and not QApplication.activeModalWidget() and self.reload_btn.isEnabled()):
            self.refresh_all(quiet=True)

    def refresh_all(self, checked=False, *, quiet=False):
        if self.waiting_voice or self.audio_active or self.video or self.refreshing_audio:
            return
        self.refresh_cams()
        self.local_voice = has_local_voice(self.root)
        self.refreshing_audio = self.mode != FACE and self.sound.refresh_devices()
        self.reload_btn.setText("检测中…" if self.refreshing_audio else "刷新设备")
        self.output_label()
        self.announce_refresh = not quiet
        if not self.refreshing_audio:
            self.refreshed("devices")

    def refreshed(self, action):
        if action != "devices":
            return
        self.refreshing_audio = False
        self.reload_btn.setText("刷新设备")
        self.output_label()
        if self.closing or self.waiting_voice or self.video or self.audio_active:
            return
        msg = time.strftime("%H:%M:%S") + f" 已刷新 · 摄像头 {self.camera.count()-1} 个"
        if self.mode != FACE:
            if self.sound.fail_note:
                return self.warn(self.sound.fail_note, repair=True)
            if self.sound.activated:
                msg += f" · 麦克风 {max(0, self.sound.source.count()-1)} 个"
                local = self.local_audition() or (self.mode == VOICE and self.sound.audition_route() is not None)
                msg += " · " + (self.sound.route_problem(wechat=not local) or
                                ("本机试听设备已就绪" if local else "声音设备已就绪"))
            else:
                msg += " · 请在「安装与检测」中准备变声组件。"
        self.reload_btn.setToolTip(msg)
        if getattr(self, "announce_refresh", False):
            self.hint(msg)

    def check_inputs(self):
        if self.video or self.audio_active or self.waiting_voice:
            return
        choice = self.camera_choice()
        panel = InputChecks(self, self.recheck_camera(choice), recheck_camera=lambda: self.recheck_camera(choice))
        panel.exec()
        if panel.results:
            self.hint("　".join(kind + ("通过" if ok else "未通过") for kind, (ok, _) in panel.results.items()))
        panel.deleteLater()

    def permitted(self, kind):
        self.requesting = True
        try:
            request_access(kind)
        except Exception as error:
            self.warn(str(error))
            return False
        finally:
            self.requesting = False
        return not self.closing

    def refresh_cams(self):
        if self.last_unavailable:
            old, identity = self.last_unavailable
        elif self.camera.currentIndex() >= 0:
            old, identity = self.camera.currentText(), self.camera.currentData(CAMERA_ID_ROLE)
        else:
            old, identity = self.prefs.value("camera", ""), self.prefs.value("camera_id", "")
        self.camera.clear()
        try:
            # Older enumerators supply only (name, spec).
            devices = [(*item, "") if len(item) == 2 else item for item in self.discover()]
            counts = Counter(name for name, _, _ in devices)
            identities = Counter(key for _, _, key in devices if key)
            for name, spec, key in devices:
                # Preserve a choice between identical labels even when the
                # enumeration order changes. Use the capture index, not row.
                if counts[name] > 1:
                    name = f"设备 {spec[0] + 1} · {name}"
                self.camera.addItem(name, spec)
                if key and identities[key] == 1:
                    self.camera.setItemData(self.camera.count() - 1, key, CAMERA_ID_ROLE)
        except Exception as exc:
            self.warn(f"读取摄像头列表失败。{exc}")
        self.camera.addItem("测试卡 · 不开启摄像头", None)
        # Never fall back to a matching label when a known camera disappears.
        idx = self.camera.findData(identity, CAMERA_ID_ROLE) if identity else self.camera.findText(old)
        if idx >= 0:
            self.camera.setCurrentIndex(idx)
            self.last_unavailable = None
        elif identity or old or self.camera.count() == 1:
            self.last_unavailable = (old, identity) if old or identity else None
            self.camera.setCurrentIndex(self.camera.count() - 1)
            self.hint("未找到原摄像头。可先预览测试卡，或连接摄像头后刷新设备。")

    def camera_choice(self):
        return self.camera.currentText(), self.camera.currentData(), self.camera.currentData(CAMERA_ID_ROLE)

    def recheck_camera(self, choice):
        # A disconnected camera's index may now belong to another device.
        # Follow an identified camera across index changes. With no identity
        # require both the original label and the original capture spec.
        name, spec, identity = choice
        if spec is None:
            return None
        self.refresh_cams()
        label, current, key = self.camera_choice()
        same = key == identity if identity else (label, current) == (name, spec)
        return current if same else None

    def show_error(self):
        QMessageBox.information(self, "AI映像 · 设备提示", self.frame_error)

    def warn(self, info, repair=False):
        if self.closing:
            return
        self.fix.setVisible(repair)
        self.frame_error = str(info)
        text = str(info).replace("\n", " ")
        self.message.setText(str(info).splitlines()[0][:90])
        self.message.setToolTip(str(info))
        restyle(self.message, "warning")
        self.details.setVisible(len(text) > 90 or "\n" in str(info))

    def hint(self, text):
        self.fix.hide()
        self.message.setText(text)
        self.message.setToolTip("")
        restyle(self.message, "dim")
        self.details.hide()

    def tab(self, i, activate=True):
        self.stack.setCurrentIndex(i)
        for t, btn in enumerate(self.tabs):
            btn.setChecked(t == i)
        if i and activate and (self.sound.activated or self.local_voice):
            self.sound.activate()
        self.output_label()

    def photo_file(self, title):
        return QFileDialog.getOpenFileName(self, title, "", "照片 (*.jpg *.jpeg *.png *.webp *.bmp)")[0]

    def pick_photo(self):
        file = self.photo_file("选择单人正脸照")
        if file:
            self.set_photo(file)

    def preview_changed(self):
        if not self.closing:
            self.output_label()
            self.hint("设置或设备已变化，未自动开启相机。请确认后再预览。")

    def pick_and_preview(self):
        context = self.first_preview_context()
        if self.photo or context is None:
            return self.preview_changed()
        file = self.photo_file("选择单人正脸照后开启相机 · 仅本机预览")
        if not file:
            return
        # File and permission dialogs can run a nested Qt event loop.
        if self.photo or context != self.first_preview_context():
            return self.preview_changed()
        self.set_photo(file)
        if self.photo == file:
            self.begin(False, local_pick=(file, context))

    def remember_photo(self):
        self.prefs.setValue("last_photo", self.photo if self.remember.isChecked() else "")

    def clear_photo(self):
        self.preview_files = None
        self.photo = ""
        self.forget.hide()
        self.pick.setIcon(QIcon())
        self.pick.setText("＋   选择照片或拖入此处")
        self.photo_tip.setText("使用本人或已获同意的单人正脸照。")
        self.photo_tip.setToolTip("")
        self.remember_photo()
        self.output_label()

    def set_photo(self, file):
        from PySide6.QtGui import QImageReader

        reader = QImageReader(str(file))
        reader.setAutoTransform(True)
        reader.setScaledSize(reader.size().scaled(QSize(132, 132), Qt.KeepAspectRatio))
        image = reader.read()
        if image.isNull() or Path(file).suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}:
            self.warn("无法读取照片，请换用清晰的 JPG 或 PNG 文件。")
            return
        self.photo = str(file)
        self.forget.show()
        self.pick.setIcon(QIcon(QPixmap.fromImage(image)))
        self.pick.setText("    更换照片")
        self.set_photo_caption("")
        self.remember_photo()
        self.output_label()
        if self.mode == VOICE:
            return
        if self.camera.currentData() is None:
            self.hint("照片已选。请先选择实体摄像头，再开始预览。")
        else:
            self.hint("照片已选。请点击「开始预览」检查换脸效果。")
            if self.preview_first and self.stack.currentIndex() == 0:
                self.play.setFocus(Qt.OtherFocusReason)

    def dragEnterEvent(self, e):
        urls = e.mimeData().urls()
        if self.mode != VOICE and not self.video and not self.waiting_voice and len(urls) == 1 and urls[0].isLocalFile():
            e.acceptProposedAction()

    def dropEvent(self, e):
        if self.mode != VOICE and not self.video and not self.waiting_voice:
            self.tab(0)
            self.set_photo(e.mimeData().urls()[0].toLocalFile())
            e.acceptProposedAction()

    def audio_click(self):
        if self.sound.state in ("running", "loading", "starting"):
            self.sound.toggle()
        else:
            self.tab(1)
            self.hint("请检查音色、麦克风和变声输出。")

    def voice_changed(self, state, db, ms):
        if self.joined and self.video and self.video.sharing.is_set():
            if state == "running" and self.video.hold.is_set():
                self.video.hold.clear()
                self.hint(f"本机双路输出中。请在微信选择 OBS Virtual Camera 和 {self.wechat_mic()}。")
            elif state == "error" or (state == "stopped" and self.sound.pending != "start"):
                self.video.hold.set()
                self.video.sharing.clear()
                self.pair_error = "变声已中断，已请求停止虚拟画面。请在微信中复核设备。"
                self.send.setEnabled(False)
                self.leave_pair()
                self.warn(self.pair_error)
        active = state in ("running", "loading", "starting")
        self.astatus.setText(
            {"running": "运行中", "loading": "加载中", "error": "需检查", "starting": "启动中"}.get(
                state, "已关闭"
            )
        )
        restyle(self.astatus, "value" if active else "dim")
        self.timing.setText(f"{ms:.0f} ms / 块" if ms and state == "running" else "")
        self.meter.db = db if active else -120
        self.meter.update()
        self.aquick.setText("停止变声" if active else "设置变声")
        self.aquick.setEnabled(not self.sound.pending)
        self.output_label()
        if self.mode == VOICE:
            self.preview.title = self.astatus.text() if active else "只变声"
            self.preview.note = ("已输出到 " + self.sound.sink.currentText()) if state == "running" else "无需照片，摄像头保持关闭"
            self.preview.update()
            if state == "running" and self.sound.pending != "stop":
                self.hint("变声已输出。微信麦克风选 " + self.wechat_mic() + "。" if call_output(self.sound.sink.currentText()) else "仅在本机试听。")
            elif state == "stopped" and self.sound.pending == "stop" and not self.sound.fail_note:
                self.hint("变声已停止。请在微信中确认麦克风。")
        elif (self.sound.audition_route() is not None and state == "stopped"
              and self.sound.pending == "stop" and not self.sound.fail_note):
            self.hint("本机试听已停止。")

    def can_change_preview(self):
        return (self.video is not None and self.video.spec is not None
                and not self.card_return and self.setup_available()
                and self.send.isEnabled() and self.resume_quality is None)

    def preview_settings(self):
        return (self.photo, self.camera.currentData(), self.engine.currentData(), self.quality.currentData(),
                self.mode, self.camera.currentData(CAMERA_ID_ROLE))

    def choose_quality(self, index):
        if self.waiting_voice or (self.video and not self.can_change_preview()):
            # The popup may have opened before a route change.
            self.quality.setCurrentIndex(quality_index(self.prefs))
            return
        self.prefs.setValue("quality_choice", index)
        if not self.video or self.video.size == self.quality.currentData():
            return
        settings = self.preview_settings()
        if settings[:3] != (self.video.source, self.video.spec, self.video.provider):
            self.stop_video()
            self.hint("预览输入已变化，请确认后重新开始预览。")
            return
        self.stop_video()
        self.resume_quality = settings
        self.play.setEnabled(True)
        self.play.setText("结束预览")
        self.hint("正在切换画质，稍后恢复本机预览。")

    def toggle_preview(self):
        if self.video:
            self.stop_video()
        else:
            self.begin(False)

    def confirm_models(self):
        """Prompt once for the current model terms. The test card needs no download."""
        if self.prefs.value(TERMS_KEY, False, type=bool):
            return True
        box = QMessageBox(self)
        box.setWindowTitle("AI映像 · 首次使用人脸模型")
        box.setTextFormat(Qt.RichText)
        box.setText(
            '人脸预训练模型仅限非商业研究。请先阅读 <a href="' + TERMS + '">InsightFace 模型条款</a>。'
            "<br><br>确认用途符合条款后，将按需下载并校验约 469 MB 的模型。"
            "仅使用本人或已获许可的照片，并向通话对象说明使用了 AI。"
        )
        confirm = box.addButton("符合条款，继续", QMessageBox.AcceptRole)
        cancel = box.addButton("取消", QMessageBox.RejectRole)
        box.setDefaultButton(cancel)
        box.exec()
        if box.clickedButton() != confirm:
            return False
        self.prefs.setValue(TERMS_KEY, True)
        return True

    def begin(self, share, *, local_pick=None):
        choice = self.camera_choice()
        spec = choice[1]
        if spec is not None and not self.photo:
            self.tab(0)
            self.warn("请先选择形象照片，或在摄像头输入里选择测试卡。")
            return
        if spec is not None:
            if not self.confirm_models():
                self.hint("已取消。可先用测试卡检查设备，无需人脸模型。")
                return
            if not self.permitted(CAMERA):
                return
            if local_pick is not None and local_pick != (self.photo, self.first_preview_context()):
                return self.preview_changed()
            spec = self.recheck_camera(choice)
            if spec is None:
                self.hint("摄像头已变化，未开启画面。请确认「摄像头输入」后重试。")
                return
            self.prefs.setValue("camera", self.camera.currentText())
            self.prefs.setValue("camera_id", self.camera.currentData(CAMERA_ID_ROLE) or "")
        self.prefs.setValue("engine", self.engine.currentIndex())
        if share:
            self.hint("正在准备画面…")
        elif spec is None:
            self.hint("仅本机预览。测试卡不会开启摄像头或麦克风。")
        elif self.quality.currentData()[0] >= 1280:
            self.hint("仅本机预览。转头卡顿可直接改选「均衡」，将短暂重启预览。")
        else:
            self.hint("仅本机预览。可在「输出分辨率」中切换画质，预览会短暂重启。")
        self.video = VideoSession(
            self.root, self.photo, spec, self.quality.currentData(), self.engine.currentData()
        )
        self.video.status.connect(self.show_video_status)
        self.video.preview_ready.connect(self.preview_ready, Qt.QueuedConnection)
        self.video.photo_advice.connect(self.show_photo_advice)
        self.video.stats.connect(self.show_stats)
        self.video.output.connect(self.on_output)
        self.video.backend.connect(self.show_backend)
        self.video.problem.connect(self.video_failed)
        self.video.finished.connect(self.finished)
        if share:
            self.start_output()
            self.send.setText("连接中…")
            self.send.setEnabled(False)
        for ctrl in self.video_settings:
            ctrl.setEnabled(False)
        self.halt.setEnabled(True)
        self.play.setText("结束预览")
        self.vstatus.setText("正在启动…")
        self.ticker.start()
        self.video.start()
        self.output_label()

    def set_photo_caption(self, advice):
        name = Path(self.photo).name
        self.photo_tip.setText(advice or self.photo_tip.fontMetrics().elidedText(name, Qt.ElideMiddle, 288))
        self.photo_tip.setToolTip(name)

    def show_photo_advice(self, advice):
        session = self.sender()
        if self.video and session is self.video and session.source == self.photo and self.ticker.isActive():
            self.set_photo_caption(advice)

    def show_video_status(self, text):
        if self.ticker.isActive():
            self.vstatus.setText(text)

    def show_backend(self, name):
        self.backend.setText(name + "  ·  短暂失焦时暂停画面，持续失焦或多人入镜时遮挡。输出带有 AI 标识。")

    def show_stats(self, fps=None, ms=None, preview=None, obs=None):
        if not self.video or (self.sender() is self.video and not self.ticker.isActive()):
            return
        width, height = self.video.size
        fields = [f"输出 {width}×{height}"]
        capture = getattr(self.video, "capture_size", None)
        if capture:
            fields.insert(0, f"采集 {capture[0]}×{capture[1]}")
        if obs is not None:
            fields.append(f"OBS {obs:.1f} FPS")
        elif preview is not None:
            fields.append(f"预览 {preview:.1f} FPS")
        elif fps is not None:
            fields.append(f"{fps:.1f} FPS")
        self.metrics.setText("  ·  ".join(fields))
        details = []
        if fps is not None and ms is not None:
            details.append(f"本机每秒处理 {fps:.1f} 帧，平均每帧 {ms:.0f} 毫秒，包含未成功换脸的尝试。")
        if preview is not None:
            details.append(f"每秒向预览发布 {preview:.1f} 帧新画面。")
        if obs is not None:
            details.append(f"每秒成功写入 OBS 虚拟摄像头 {obs:.1f} 帧新画面。")
        details.append("新画面不计重复帧、暂停保留的画面和遮挡卡。微信实际接收效果可能不同。")
        self.metrics.setToolTip("\n".join(details))

    def preview_ready(self):
        if self.video and self.sender() is self.video:
            self.video.acknowledge_preview()
            self.render()

    def render(self):
        if self.video and self.ticker.isActive():
            frame, stalled = self.video.preview_state()
            if stalled:
                message = "输出停顿，预览已遮挡"
                if self.vstatus.toolTip() != message:
                    self.vstatus.setText(message)
            if frame is not None and frame is not self.last:
                if self.last is None:
                    self.output_label()
                if not self.metrics.text():
                    self.show_stats()
                self.preview.show_frame(frame)
                self.last = frame

    def toggle_out(self):
        if self.resume_quality is not None:
            return
        if self.waiting_voice:
            return self.cancel_start()
        audition = self.local_audition()
        if (self.mode == VOICE or audition) and self.sound.pending == "stop":
            return
        if (self.mode == VOICE or audition) and self.audio_active:
            self.sound.action("stop")
            self.hint("正在停止试听…" if audition else "正在停止变声…")
            self.output_label()
            return
        if self.video and self.video.sharing.is_set():
            self.send.setEnabled(False)
            self.video.sharing.clear()
            # A driver can block in send() or close(). Stop linked audio
            # now, leaving the button disabled until OBS confirms closure.
            self.leave_pair()
            self.send.setText("正在停止…")
            self.hint("正在停止画面输出，本机预览继续。")
            return
        if not audition and self.mode != VOICE and not self.using_card and not self.photo:
            return self.pick_photo()
        if self.linked or self.mode == VOICE or audition:
            if not self.sound.activated and not self.local_voice:
                return self.repair()
            if self.sound.select_sample():
                self.tab(1, activate=False)
                if not self.sound.pending and not self.sound.wanted_sample:
                    self.sound.download_model()
                return
            # A device refresh or tab change cannot turn an audition into a call.
            self.audition_route = self.sound.audition_route() if audition or self.mode == VOICE else None
            self.waiting_voice = True
            self.sound.setEnabled(False)
            for ctrl in self.video_settings:
                ctrl.setEnabled(False)
            self.output_label()
            self.hint("正在检查音色和设备…")
            self.voice_timeout.start(30000)
            if not self.sound.activated:
                self.sound.activate()
            elif not self.sound.pending and not self.audio_active:
                self.sound.reload()
            self.check_voice()
            return
        self.send_video()

    def cancel_start(self):
        self.finish_preflight()
        self.hint("已取消启动，未开始输出。")

    def finish_preflight(self):
        self.voice_timeout.stop()
        self.waiting_voice = False
        self.audition_route = None
        self.sound.setEnabled(True)
        if not self.video:
            for ctrl in self.video_settings:
                ctrl.setEnabled(True)
        self.output_label()

    def start_timeout(self):
        if self.waiting_voice:
            self.cancel_start()
            self.warn("音色或设备准备超时。请检查声音设置，再重试。", repair=True)

    def check_voice(self, *_):
        self.output_label()
        if self.closing or not self.waiting_voice or self.sound.pending:
            return
        snd = self.sound
        if not snd.ready and not snd.fail_note and snd.state != "error":
            return
        audition = self.audition_route
        self.finish_preflight()
        if audition is not None and audition != snd.audition_route():
            return self.warn("音色或设备已变化，请重新选择后再试听。")
        problem = snd.route_problem(wechat=audition is None and (self.mode != VOICE or not snd.valid_route()))
        if problem:
            self.tab(1, activate=False)
            missing_cable = audition is None and not any(
                call_output(snd.sink.itemText(i)) for i in range(snd.sink.count())
            )
            self.warn(problem, repair=not snd.current_model() or snd.sink.count() < 2
                      or bool(snd.fail_note) or missing_cable)
            return
        if not self.permitted(MIC):
            return
        if self.mode == VOICE or audition is not None:
            if audition is not None and audition != snd.audition_route():
                return self.warn("音色或设备已变化，请重新选择后再试听。")
            self.hint("正在准备变声。请在通话前核对微信的麦克风。")
            snd.toggle()
            if audition is not None and snd.pending == "start":
                self.hint("本机试听使用所选输出设备，不启动微信输出。")
            elif not self.audio_active and not snd.pending and self.message.objectName() != "warning":
                self.hint("未开始试听。" if audition is not None else "未开始变声。")
            self.output_label()
        else:
            self.send_video()

    def send_video(self):
        if not self.video:
            self.begin(True)
        else:
            self.send.setEnabled(False)
            self.start_output()
            self.send.setText("正在连接…")

    def start_output(self):
        self.pair_error = ""
        if self.linked:
            self.video.hold.set()
        else:
            self.video.hold.clear()
        self.video.sharing.set()
        self.output_label()

    def on_output(self, enabled, desc):
        if self.closing or not self.video or self.video.cancel.is_set():
            return
        if enabled and (not self.video.sharing.is_set() or self.video.isFinished()):
            # An OBS write failure can overtake a queued connection signal.
            # Do not start the microphone for a route that no longer exists.
            return
        self.shared = enabled
        # Discard the previous destination's rate until the new sample arrives.
        self.show_stats()
        self.send.setEnabled(True)
        self.output_label()
        if enabled:
            if self.linked:
                if not self.paired_ready():
                    self.pair_error = self.sound.route_problem() or "请检查音色和声音设备。"
                    self.video.sharing.clear()
                    return
                self.joined = True
                self.pair_started_voice = not self.audio_active
                if self.sound.state == "running":
                    self.video.hold.clear()
                    self.hint(f"本机双路输出中。请在微信选择 OBS Virtual Camera 和 {self.wechat_mic()}。")
                else:
                    self.hint("正在准备变声，虚拟摄像头暂时显示遮挡卡。")
                    if self.pair_started_voice:
                        self.sound.toggle()
                return
            self.hint("测试卡已输出，未打开摄像头或麦克风。" if self.using_card else "已输出画面。微信摄像头请选 OBS Virtual Camera。")
        elif desc:
            self.leave_pair()
            self.warn("未连接 OBS 虚拟摄像头。请检查安装和权限，或退出占用它的应用。\n" + desc, repair=True)
        else:
            self.leave_pair()
            if self.pair_error:
                self.warn(self.pair_error)
            elif self.audio_active and self.sound.pending != "stop":
                self.hint("虚拟摄像头已停止，单独开启的变声仍在运行。")
            else:
                self.hint("虚拟摄像头已停止，本机仍可预览。")

    def clear_preview(self):
        self.ticker.stop()
        self.last = None
        self.preview.show_frame(None)
        self.metrics.clear()
        self.metrics.setToolTip("")

    def video_failed(self, info):
        self.stop_video()
        self.warn(info.strip() or "视频处理失败，请检查设备并重试。")

    def stop_video(self):
        self.resume_quality = None
        if self.video:
            if self.waiting_voice:
                self.finish_preflight()
            self.video.stop()
            self.leave_pair()
            self.clear_preview()
            self.play.setEnabled(False)
            self.quality.setEnabled(False)
            self.send.setEnabled(False)
            self.setup_btn.setEnabled(False)
            self.vstatus.setText("正在停止…")
            self.hint("正在停止画面。")

    def finished(self):
        resume, self.resume_quality = self.resume_quality, None
        released = bool(resume and self.video and self.video.preview_released)
        # A pending sound check belonged to this preview. Its late result
        # must never start another camera session after a disconnect.
        if self.waiting_voice:
            self.finish_preflight()
        self.leave_pair()
        if self.video:
            self.video.deleteLater()
        self.video = None
        self.shared = False
        self.clear_preview()
        self.vstatus.setText("预览未开启")
        self.send.setEnabled(True)
        self.output_label()
        self.play.setText("开始预览")
        self.play.setEnabled(True)
        self.halt.setEnabled(self.sound.state in ("loading", "running"))
        for c in self.video_settings:
            c.setEnabled(True)
        if self.message.objectName() != "warning":
            self.hint("视频已停止。")
        if self.card_return and not self.closing:
            mode, camera = self.card_return
            self.card_return = None
            self.camera.setCurrentIndex(camera)
            self.select_mode(mode_index(self.prefs) if mode == VOICE else mode, user=False)
        if self.resume_setup and not self.closing:
            self.resume_setup = False
            QTimer.singleShot(0, self.setup_components)
        elif resume is not None and self.isVisible() and not self.closing:
            if not released:
                self.hint("画质已切换。摄像头或模型仍在退出，请稍后点「开始预览」。")
            elif self.setup_available() and self.preview_settings() == resume:
                self.begin(False)
            else:
                self.hint("画质已切换。设备或任务已变化，请确认后点「开始预览」。")

    def stop_all(self):
        if self.waiting_voice:
            self.cancel_start()
        self.joined = False
        self.pair_started_voice = False
        self.stop_video()
        if self.sound.activated and self.audio_active and self.sound.pending != "stop":
            self.sound.action("stop")

    def closeEvent(self, e):
        if not self.updates.can_close():
            e.ignore()
            return
        if not self.closing:
            self.closing = True
            self.stop_video()
            self.sound.close_audio()
            self.prefs.sync()
            self.setEnabled(False)
        if self.video or self.sound.worker.isRunning():
            e.ignore()
            QTimer.singleShot(80, self.close)
        else:
            e.accept()

    def repair(self):
        if not self.setup_available():
            return self.hint("请先等待当前任务结束或停止输出，再打开安装与检测。")
        if self.video:
            self.resume_setup = True
            self.stop_video()
            self.hint("正在结束本机预览，随后打开「安装与检测」。")
        else:
            self.setup_components()

    def setup_components(self):
        if self.closing or self.waiting_voice or self.video or self.sound.pending or self.sound.wanted_sample or self.sound.state in ("running", "loading", "starting"):
            self.hint("请先停止预览、输出或音色下载，再打开安装与检测。")
            return
        wizard = Setup(self)
        result = wizard.exec()
        self.preview_files = wizard.verified_files if result == Setup.LOCAL_PREVIEW and not self.photo else None
        completed = result == QDialog.Accepted and not wizard.skipped
        if result == Setup.LOCAL_PREVIEW:
            self.prefer_preview(True)
        elif completed or result == Setup.CHOOSE_VOICE:
            self.prefer_preview(False)
        self.prefs.setValue(WIZARD_KEY, True)
        wizard.deleteLater()
        self.local_voice = has_local_voice(self.root)
        if self.card_return:
            self.card_return = (mode_index(self.prefs), self.card_return[1])
        if not self.video and not self.closing:
            self.refresh_cams()
            self.select_mode(mode_index(self.prefs), user=False)
            if result == Setup.LOCAL_PREVIEW:
                if self.using_card:
                    self.hint("换脸模型已就绪。请连接并选择实体摄像头，再选照片预览。")
                elif not self.first_preview.isHidden():
                    self.pick.setFocus(Qt.OtherFocusReason)
                    self.hint("预览会开启相机，画面仅在本机显示。「仅选照片」和拖入照片都不会开启相机。")
                else:
                    (self.play if self.photo else self.pick).setFocus(Qt.OtherFocusReason)
                    first = "点「开始预览」。" if self.photo else "选照片，再点「开始预览」。"
                    self.hint(first + "本机预览无需虚拟设备。接入微信时点「安装与检测」继续。")
                return
            if result == Setup.CHOOSE_VOICE:
                self.tab(1, activate=False)
                if self.sound.fail_note:
                    self.sound.refresh_devices()
                self.sound.models.setFocus(Qt.OtherFocusReason)
                self.hint("请选择 AI 音色，或点「导入本地音色」。如有未完成的项目，点「安装与检测」继续。")
                return
            if self.mode != FACE and (self.sound.activated or (completed and self.local_voice)) and not self.sound.pending:
                self.sound.refresh_devices()
            if completed and not self.card_return:
                if self.mode == VOICE:
                    self.hint("请确认麦克风和虚拟声卡，点「开启微信变声」。微信的麦克风也要选虚拟声卡。")
                elif self.using_card:
                    self.hint("目前选中了测试卡。请连接并选择实体摄像头，再选照片预览。")
                else:
                    first = "点「开始预览」确认效果。" if self.photo else "先点「选择照片」，再点「开始预览」。"
                    self.hint(first + "开启输出后，微信摄像头请选择 OBS Virtual Camera。")

    def guide(self):
        dialog = QDialog(self)
        dialog.setWindowTitle("微信怎么选")
        dialog.setFixedWidth(480)
        col = QVBoxLayout(dialog)
        col.setContentsMargins(26, 24, 26, 24)
        col.setSpacing(14)
        col.addWidget(label("微信通话设备", "main"))
        col.addWidget(label("当前模式  ·  " + MODES[self.mode], "value"))
        col.addWidget(label("打开电脑版微信的通话设备菜单，按下方名称选择。", "dim", True))

        def device(title, name, description):
            col.addWidget(line())
            col.addLayout(row(label(title, "title"), None, label(name, "value")))
            col.addWidget(label(description, "key", True))

        if self.mode != VOICE:
            device("摄像头", "OBS Virtual Camera",
                   "首次打开 OBS 并启用虚拟摄像头，按提示授权。再停止它并退出 OBS，让 AI映像输出画面。")
        if self.mode != FACE:
            target = self.sound.sink.currentText()
            mic = self.wechat_mic() if not MAC or call_output(target) else "VB-Cable 或 BlackHole 2ch"
            body = ("与 AI映像的变声输出选同一张虚拟声卡。" if MAC else
                    "AI映像的变声输出选 CABLE Input，微信的麦克风选 CABLE Output。")
            device("麦克风", mic, body + "微信扬声器用耳机。")
        note = {BOTH: "先确认两路效果均已输出。", FACE: "只换脸时微信仍可能传出原声。",
                VOICE: "只变声时微信仍可能使用真实摄像头。"}[self.mode]
        col.addWidget(label(note + "微信可能切回默认设备。请向对方说明使用了 AI，并核对对方收到的效果。", "warning", True))
        actions = row()
        if self.setup_available():
            def open_setup():
                dialog.accept()
                QTimer.singleShot(0, self.repair)
            actions.addWidget(button("结束预览，去安装" if self.video else "缺少设备，去安装", open_setup, "regular"))
        actions.addStretch()
        actions.addWidget(button("知道了", dialog.accept, "primary"))
        col.addLayout(actions)
        dialog.exec()
