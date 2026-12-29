"""Single-window desktop client. Video, audio and virtual routing stay independent."""

from pathlib import Path
import sys

from PySide6.QtCore import Qt, QTimer, QSettings, QSize, QUrl
from PySide6.QtGui import QPixmap, QDesktopServices, QIcon
from PySide6.QtWidgets import (
    QWidget,
    QFrame,
    QVBoxLayout,
    QHBoxLayout,
    QStackedWidget,
    QDialog,
    QMessageBox,
    QFileDialog,
    QCheckBox,
)
from .visuals import Screen, Picker, Meter, brand, button, label
from .sound import Sound, call_output
from .video import cameras, VideoSession
from .models import TERMS, TERMS_KEY
from .setup import Setup, WIZARD_KEY

MAC = sys.platform == "darwin"
MIC = "BlackHole 2ch" if MAC else "CABLE Output"
LINE = "BlackHole 2ch" if MAC else "CABLE Input"
LINE_LINK = "https://vb-audio.com/Cable/"
OBS = "https://obsproject.com/download"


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


def open_url(url):
    return lambda: QDesktopServices.openUrl(QUrl(url))


def restyle(w, kind):
    if w.objectName() != kind:
        w.setObjectName(kind)
        w.style().unpolish(w)
        w.style().polish(w)


class Studio(QWidget):
    def __init__(self, root, voice_root=None, prefs=None, discover=cameras):
        super().__init__()
        self.root = root
        self.prefs = prefs or QSettings("AIYingXiang", "Studio")
        self.discover = discover
        self.setObjectName("window")
        self.setWindowTitle("AI映像 · 视频替身")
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
        self.pair_error = ""
        self.setAcceptDrops(True)
        page = QVBoxLayout(self)
        page.setContentsMargins(25, 20, 25, 19)
        page.setSpacing(17)
        mark = label()
        mark.setPixmap(brand(80).scaled(38, 38, Qt.KeepAspectRatio, Qt.SmoothTransformation))
        title = label("AI映像", "main")
        head = row(
            mark,
            title,
            label("  视频替身", "dim"),
            None,
            label("●   本机处理", "badge"),
            button("安装与检测", self.setup_components, "regular", 35),
            button("微信接入指南", self.guide, "quiet", 35),
        )
        page.addLayout(head)
        middle = QHBoxLayout()
        middle.setSpacing(18)
        page.addLayout(middle, 1)
        left = QVBoxLayout()
        left.setSpacing(14)
        middle.addLayout(left, 1)
        header = QHBoxLayout()
        self.vstatus = label("预览未开启", "dim")
        self.metrics = label("", "dim")
        header.addWidget(label("画面监看", "title"))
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
        bar_col.addWidget(tabs)
        self.stack = QStackedWidget()
        bar_col.addWidget(self.stack, 1)
        self.stack.addWidget(self.build_video())
        self.sound = Sound(voice_root or self.root, self.prefs)
        self.sound.changed.connect(self.voice_changed)
        self.sound.warn.connect(self.warn)
        self.stack.addWidget(self.sound)
        self.tab(0)
        page.addWidget(line())
        self.message = label("先本地预览，确认后再输出到虚拟摄像头。", "dim", True)
        self.message.setMaximumHeight(52)
        self.details = button("详情", self.show_error, "link", 28)
        self.details.hide()
        self.play = button("开始预览", self.toggle_preview, "quiet", 44)
        self.send = button("开启虚拟摄像头", self.toggle_out, "primary", 44)
        self.send.setMinimumWidth(168)
        self.halt = button("全部停止", self.stop_all, "quiet", 44)
        self.halt.setEnabled(False)
        bottom = row()
        bottom.addWidget(self.message, 1)
        for obj in [self.details, self.halt, self.play, self.send]:
            bottom.addWidget(obj)
        page.addLayout(bottom)
        self.ticker = QTimer(self)
        self.ticker.timeout.connect(self.render)
        self.ticker.start(33)
        self.refresh_cams()
        # A saved preference must not download a voice engine at app launch.
        self.sync.setChecked(self.prefs.value("join", False, type=bool))
        self.sync.toggled.connect(self.sync_change)
        self.output_label()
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
        col.addWidget(self.camera)
        self.quality = Picker()
        self.quality.addItem("流畅  ·  640 × 480", (640, 480))
        self.quality.addItem("均衡  ·  960 × 540", (960, 540))
        self.quality.addItem("高清  ·  1280 × 720", (1280, 720))
        self.quality.setCurrentIndex(int(self.prefs.value("quality", 0)))
        self.engine = Picker()
        self.engine.addItem("自动加速", "auto")
        self.engine.addItem("只用 CPU", "CPU")
        self.engine.setCurrentIndex(int(self.prefs.value("engine", 0)))
        opts = QHBoxLayout()
        for name, ctrl, k in [("输出分辨率", self.quality, 3), ("计算模式", self.engine, 2)]:
            l = QVBoxLayout()
            l.setSpacing(7)
            l.addWidget(label(name, "key"))
            l.addWidget(ctrl)
            opts.addLayout(l, k)
        col.addLayout(opts)
        self.sync = QCheckBox("开启虚拟摄像头时同时变声")
        col.addWidget(self.sync)
        col.addStretch()
        self.backend = label("未检测到单人脸时，画面自动切换为遮挡卡。输出带有 AI 标识。", "dim", True)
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

    def sync_change(self, value):
        self.prefs.setValue("join", value)
        self.output_label()
        if value:
            self.sound.activate()
            self.hint("请在「声音」中选好音色和虚拟声卡，再开启虚拟摄像头。")
        else:
            self.hint("只输出画面。请在微信中单独检查麦克风。")

    def output_label(self):
        if self.sync.isChecked():
            self.send.setText("停止双路输出" if self.shared else "开启双路输出")
        else:
            self.send.setText("停止虚拟摄像头" if self.shared else "开启虚拟摄像头")

    def wechat_mic(self):
        if MAC and "vb-cable" in self.sound.sink.currentText().lower():
            return "VB-Cable"
        return MIC

    def paired_ready(self):
        if not self.sync.isChecked():
            return True
        snd = self.sound
        if (
            snd.run_btn.isEnabled()
            and snd.ready
            and not snd.pending
            and snd.state not in ("starting", "loading")
            and call_output(snd.sink.currentText())
            and snd.valid_route()
        ):
            return True
        self.tab(1)
        self.warn("联动变声需要可用的音色、麦克风和 " + ("VB-Cable 或 " if MAC else "") + LINE + "。请先在声音面板完成设置。")
        return False

    def leave_pair(self):
        self.sync.setEnabled(True)
        if self.joined:
            self.joined = False
            if self.sound.pending != "stop" and not self.closing:
                self.sound.action("stop")

    def try_card(self):
        """Local card only. Configuring a virtual output requires another click."""
        self.camera.setCurrentIndex(self.camera.count() - 1)
        self.begin(False)

    def refresh_cams(self):
        old = self.camera.currentText() or self.prefs.value("camera", "")
        self.camera.clear()
        try:
            for name, spec in self.discover():
                self.camera.addItem(name, spec)
        except Exception as exc:
            self.warn(f"读取摄像头列表失败。{exc}")
        self.camera.addItem("测试卡 · 不开启摄像头", None)
        idx = self.camera.findText(old)
        if idx >= 0:
            self.camera.setCurrentIndex(idx)
        elif old or self.camera.count() == 1:
            self.camera.setCurrentIndex(self.camera.count() - 1)
            self.hint("未找到原摄像头。可先预览测试卡，或连接摄像头后刷新设备。")

    def show_error(self):
        QMessageBox.information(self, "AI映像 · 设备提示", self.frame_error)

    def warn(self, info):
        if self.closing:
            return
        self.frame_error = str(info)
        text = str(info).replace("\n", " ")
        self.message.setText(text[:53] + ("…" if len(text) > 53 else ""))
        self.message.setToolTip(str(info))
        restyle(self.message, "warning")
        self.details.setVisible(len(text) > 53)

    def hint(self, text):
        self.message.setText(text)
        self.message.setToolTip("")
        restyle(self.message, "dim")
        self.details.hide()

    def tab(self, i):
        self.stack.setCurrentIndex(i)
        for t, btn in enumerate(self.tabs):
            btn.setChecked(t == i)
        if i:
            self.sound.activate()

    def pick_photo(self):
        file, _ = QFileDialog.getOpenFileName(
            self, "选择单人正脸照", "", "照片 (*.jpg *.jpeg *.png *.webp *.bmp)"
        )
        if file:
            self.set_photo(file)

    def remember_photo(self):
        self.prefs.setValue("last_photo", self.photo if self.remember.isChecked() else "")

    def clear_photo(self):
        self.photo = ""
        self.forget.hide()
        self.pick.setIcon(QIcon())
        self.pick.setText("＋   选择照片或拖入此处")
        self.photo_tip.setText("使用本人或已获同意的单人正脸照。")
        self.remember_photo()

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
        self.photo_tip.setText(
            self.photo_tip.fontMetrics().elidedText(Path(file).name, Qt.ElideMiddle, 288)
        )
        self.remember_photo()
        if self.camera.currentData() is None:
            self.hint("照片已选。请先选择实体摄像头，再开始预览。")
        else:
            self.hint("照片已选。请点击「开始预览」检查换脸效果。")

    def dragEnterEvent(self, e):
        urls = e.mimeData().urls()
        if not self.video and len(urls) == 1 and urls[0].isLocalFile():
            e.acceptProposedAction()

    def dropEvent(self, e):
        if not self.video:
            self.tab(0)
            self.set_photo(e.mimeData().urls()[0].toLocalFile())
            e.acceptProposedAction()

    def audio_click(self):
        if self.sound.state in ("running", "loading", "starting"):
            self.sound.toggle()
        else:
            self.tab(1)
            self.hint("首次使用请下载或导入音色，再选择麦克风和输出设备。")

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
        self.halt.setEnabled(active or bool(self.video))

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

    def begin(self, share):
        spec = self.camera.currentData()
        if spec is not None and not self.photo:
            self.tab(0)
            self.warn("请先选择形象照片，或在摄像头输入里选择测试卡。")
            return
        if spec is not None:
            if not self.confirm_models():
                self.hint("已取消。可先用测试卡检查设备，无需人脸模型。")
                return
            self.prefs.setValue("camera", self.camera.currentText())
        self.prefs.setValue("quality", self.quality.currentIndex())
        self.prefs.setValue("engine", self.engine.currentIndex())
        self.hint("正在准备画面…" if share else "本机预览中，尚未输出到其他应用。")
        self.video = VideoSession(
            self.root, self.photo, spec, self.quality.currentData(), self.engine.currentData()
        )
        self.video.status.connect(self.video_status)
        self.video.stats.connect(self.show_stats)
        self.video.output.connect(self.on_output)
        self.video.backend.connect(self.show_backend)
        self.video.problem.connect(self.warn)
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
        self.video.start()

    def video_status(self, text):
        self.vstatus.setToolTip(text)
        self.vstatus.setText(
            self.vstatus.fontMetrics().elidedText(text, Qt.ElideRight, max(160, self.vstatus.width() - 1))
        )

    def show_backend(self, name):
        self.backend.setText(name + "  ·  检测不到单人脸时会显示遮挡卡。输出带有 AI 标识。")

    def show_stats(self, fps, ms):
        self.metrics.setText(f"{fps:.1f} FPS    {ms:.0f} ms / 帧")

    def render(self):
        if self.video:
            frame = self.video.last
            if frame is not None and frame is not self.last:
                self.preview.show_frame(frame)
                self.last = frame

    def toggle_out(self):
        if (not self.video or not self.video.sharing.is_set()) and not self.paired_ready():
            return
        if not self.video:
            self.begin(True)
        else:
            self.send.setEnabled(False)
            if self.video.sharing.is_set():
                self.video.sharing.clear()
                self.send.setText("正在停止…")
            else:
                self.start_output()
                self.send.setText("正在连接…")

    def start_output(self):
        self.sync.setEnabled(False)
        self.pair_error = ""
        if self.sync.isChecked():
            self.video.hold.set()
        else:
            self.video.hold.clear()
        self.video.sharing.set()

    def on_output(self, enabled, desc):
        if self.closing or not self.video or self.video.cancel.is_set():
            return
        self.shared = enabled
        self.output_label()
        self.send.setEnabled(True)
        restyle(self.send, "active" if enabled else "primary")
        if enabled:
            self.sync.setEnabled(False)
            if self.sync.isChecked():
                if not self.paired_ready():
                    self.pair_error = self.frame_error
                    self.video.sharing.clear()
                    return
                self.joined = True
                if self.sound.state == "running":
                    self.video.hold.clear()
                    self.hint(f"本机双路输出中。请在微信选择 OBS Virtual Camera 和 {self.wechat_mic()}。")
                else:
                    self.hint("正在准备变声，虚拟摄像头暂时显示遮挡卡。")
                    self.sound.toggle()
                return
            self.hint("正在输出画面。请在微信通话里选择 OBS Virtual Camera。")
        elif desc:
            self.leave_pair()
            self.warn("无法连接 OBS 虚拟摄像头。请查看「微信接入指南」。\n" + desc)
        else:
            self.leave_pair()
            if self.pair_error:
                self.warn(self.pair_error)
            else:
                self.hint("虚拟摄像头已停止，本机仍可预览。")

    def stop_video(self):
        if self.video:
            self.video.stop()
            self.play.setEnabled(False)
            self.send.setEnabled(False)
            self.vstatus.setText("正在停止…")
            self.hint("已请求停止视频。")

    def finished(self):
        self.leave_pair()
        if self.video:
            self.video.deleteLater()
        self.video = None
        self.last = None
        self.shared = False
        self.preview.show_frame(None)
        self.vstatus.setText("预览未开启")
        self.metrics.setText("")
        self.send.setEnabled(True)
        self.output_label()
        restyle(self.send, "primary")
        self.play.setText("开始预览")
        self.play.setEnabled(True)
        self.halt.setEnabled(self.sound.state in ("loading", "running"))
        for c in self.video_settings:
            c.setEnabled(True)
        if self.message.objectName() != "warning":
            self.hint("视频已停止。")

    def stop_all(self):
        self.joined = False
        self.stop_video()
        if self.sound.activated:
            self.sound.action("stop")

    def closeEvent(self, e):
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

    def setup_components(self):
        if self.video or self.sound.pending or self.sound.wanted_sample or self.sound.state in ("running", "loading", "starting"):
            self.hint("请先停止预览、输出或音色下载，再打开安装与检测。")
            return
        wizard = Setup(self)
        wizard.exec()
        self.prefs.setValue(WIZARD_KEY, True)
        wizard.deleteLater()
        if not self.video and not self.closing:
            self.refresh_cams()
            if self.sound.activated and not self.sound.pending and self.sound.ready:
                self.sound.reload()

    def guide(self):
        dialog = QDialog(self)
        dialog.setWindowTitle("微信接入指南")
        dialog.setFixedWidth(510)
        col = QVBoxLayout(dialog)
        col.setContentsMargins(26, 24, 26, 24)
        col.setSpacing(13)
        col.addWidget(label("连接电脑版微信", "main"))
        col.addWidget(label("点主窗口的「安装与检测」准备虚拟设备，按提示完成系统授权。", "dim", True))
        for title, body, link, caption in [
            (
                "1   安装 OBS Studio",
                "首次安装后打开 OBS，按提示启用虚拟摄像头组件。完成后停止 OBS 的虚拟摄像头并退出 OBS，让AI映像单独使用该设备。",
                OBS,
                "获取 OBS",
            ),
            (
                "2   安装虚拟声卡",
                "在「声音」里选择自己的麦克风和音色，变声输出选 " + ("VB-Cable 或 " if MAC else "") + LINE + "。安装后重启AI映像和微信。",
                LINE_LINK,
                "获取 VB-CABLE",
            ),
            (
                "3   在通话窗口选择设备",
                "先在AI映像开启需要的功能。接通后，在微信的摄像头菜单选择 OBS Virtual Camera，麦克风选择 "
                + ("与变声输出同名的虚拟声卡" if MAC else MIC)
                + "。扬声器仍选耳机。",
                None,
                None,
            ),
        ]:
            col.addWidget(line())
            line1 = row(label(title, "title"), None)
            if link:
                line1.addWidget(button(caption, open_url(link), "link", 26))
            col.addLayout(line1)
            col.addWidget(label(body, "key", True))
        col.addWidget(
            label(
                "微信可能先使用默认设备。请先与知情的朋友用测试卡试通话，确认对方实际看到和听到的内容。若微信没有列出设备，检查权限及版本兼容性。",
                "warning",
                True,
            )
        )
        col.addWidget(button("知道了", dialog.accept, "primary"))
        dialog.exec()
