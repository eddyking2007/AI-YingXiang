"""Non-blocking update control. A check alone can never install anything."""

import os
from pathlib import Path
import sys
from threading import Event, Thread
import time

from PySide6.QtCore import Qt, Signal, Slot, QUrl, QStandardPaths
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QApplication, QPushButton

from . import __version__, releases
from .macos_update import consume_result, launch_macos
from .windows_update import launch_windows


def installed() -> bool:
    """An unpacked copy or source checkout must never replace a different app."""
    if sys.platform == "darwin":
        target = Path.home() / "Applications/AI映像.app/Contents/MacOS/AI映像"
        return bool(getattr(sys, "frozen", False)) and Path(sys.executable).resolve() == target
    if sys.platform == "win32" and os.getenv("LOCALAPPDATA"):
        target = Path(os.environ["LOCALAPPDATA"]) / "Programs/AIYingXiang/app"
        return (Path(__file__).resolve().parents[1] == target and (target / ".installed").is_file()
                and Path(sys.executable).resolve() == target / "python/pythonw.exe")
    return False


def _discard(path):
    if path:
        try:
            path.unlink(missing_ok=True)
            path.parent.rmdir()
        except OSError:
            pass  # The Windows setup process may still have a handle open.


def _prune(cache):
    # Only remove our known staging files, never arbitrary contents or runtime data.
    try:
        for folder in cache.glob("update-*"):
            if (folder.is_symlink() or not folder.is_dir() or folder.resolve().parent != cache.resolve()
                    or time.time() - folder.stat().st_mtime < 24 * 3600):
                continue
            for name in (releases.WINDOWS_INSTALLER, releases.MAC_INSTALLER, "download.part"):
                _discard(folder / name)
    except OSError:
        pass


class UpdateControl(QPushButton):
    _done = Signal(object, str)
    _progress = Signal(int)

    def __init__(self, studio):
        super().__init__(studio)
        self.studio = studio
        self.cache = Path(QStandardPaths.writableLocation(QStandardPaths.CacheLocation)) / "updates"
        self.phase = "idle"
        self.release = self.package = None
        self.cancel = Event()
        self.manual = False
        self.setObjectName("link")
        self.setCursor(Qt.PointingHandCursor)
        self.setFixedHeight(21)
        self.setStyleSheet(
            "QPushButton#link {text-align:left; font-size:12px; padding:0 4px; border-radius:4px;}"
            "QPushButton#link:focus {border:1px solid #498c7d;}"
        )
        self.clicked.connect(self.choose)
        self._done.connect(self._finish, Qt.QueuedConnection)
        self._progress.connect(self._show_progress, Qt.QueuedConnection)
        self._reset()

    def _reset(self):
        self.phase = "idle"
        self.setEnabled(True)
        self.setText(f"v{__version__} · 检查更新")
        self.setToolTip("从 GitHub 检查最新版本")

    def startup(self):
        if self.studio.closing:
            return
        if installed():
            if sys.platform == "darwin":
                notice = consume_result()
            else:
                notice = (f"AI映像 已更新到 {__version__}。"
                          if os.environ.pop("AIYINGXIANG_UPDATED", "") == __version__ else None)
            if notice:
                self.studio.hint(notice)
        if self.phase == "idle":
            self._check(False)

    def _run(self, phase, work):
        self.phase = phase

        def worker():
            try:
                value, error = work(), ""
            except InterruptedError:
                value, error = None, "已取消更新。"
            except releases.ReleaseError as exc:
                value, error = None, str(exc)
            except Exception:
                value, error = None, "更新未完成，请稍后重试或从 GitHub 下载。"
            try:
                self._done.emit(value, error)
            except RuntimeError:
                if phase == "download":
                    _discard(value)  # The user closed the window during a network operation.

        Thread(target=worker, name="update-" + phase, daemon=True).start()

    def _check(self, manual):
        self.manual = manual
        self.setText("正在检查…")
        self.setEnabled(False)

        def fetch():
            _prune(self.cache)
            return releases.check_latest(__version__)

        self._run("check", fetch)

    def _offer(self):
        self.phase = "available"
        self.setEnabled(True)
        verb = ("安装" if self.package else "更新至") if installed() else "查看新版"
        self.setText(f"{verb} {self.release.version}")
        size = round(self.release.size / 1024 / 1024)
        self.setToolTip(f"当前 v{__version__}。点击更新，约 {size} MB。更新后自动重启，保留设置和模型。"
                        if installed() else "源码和移动过的副本请前往 GitHub 更新。")

    def _busy(self):
        w = self.studio
        return bool(w.video or w.shared or w.waiting_voice or w.audio_active or w.sound.pending
                    or w.sound.wanted_sample or w.requesting or w.refreshing_audio
                    or QApplication.activeModalWidget())

    @Slot()
    def choose(self):
        if self.studio.closing:
            return
        if self.phase == "idle":
            self._check(True)
        elif self.phase == "download":
            self.cancel.set()
            self.setText("正在取消…")
            self.setEnabled(False)
        elif self.phase == "available":
            if not installed():
                QDesktopServices.openUrl(QUrl(releases.RELEASES_URL))
            elif self._busy():
                self.studio.hint("请先停止预览和通话输出，等设备操作或组件下载结束后再更新。")
            elif self.package:
                self._install()
            else:
                self.cancel.clear()
                self.setText("下载中 · 取消")
                self.setToolTip("点击取消下载。校验通过后将安装并重新打开 AI映像。")
                self.studio.hint("正在下载更新。安装后自动重启，保留设置和已下载的模型。")
                self._run("download", lambda: releases.download(
                    self.release, self.cache, self._progress.emit, self.cancel.is_set))

    @Slot(int)
    def _show_progress(self, percent):
        if self.phase == "download" and not self.cancel.is_set():
            self.setText(f"{percent}% · 取消")

    def _install(self):
        if self._busy() or not installed():
            self._offer()
            self.studio.hint("新版已下载。请结束当前操作后，点击左上角安装。")
            return
        self.studio.prefs.sync()
        self.studio.setEnabled(False)
        self.setText("校验并安装…")
        self.studio.hint("正在校验安装包，完成后会自动重新打开 AI映像。")
        launch = launch_macos if sys.platform == "darwin" else launch_windows
        self._run("install", lambda: launch(self.package, self.release.sha256, self.release.version))

    @Slot(object, str)
    def _finish(self, result, error):
        phase = self.phase
        if self.studio.closing:
            if phase == "download":
                _discard(result)
            return
        if phase == "download" and self.cancel.is_set():
            _discard(result)
            self._offer()
            self.studio.hint("已取消更新。")
        elif error:
            if phase == "install":
                self.studio.setEnabled(True)
                _discard(self.package)
                self.package = None
            self.release = None
            self._reset()
            self.setToolTip(error)
            if phase != "check" or self.manual:
                self.studio.warn(error)
        elif phase == "check":
            self.release = result
            if result:
                self._offer()
                if self.manual:
                    self.studio.hint(f"发现新版 {result.version}，点击左上角的版本按钮即可继续。")
            else:
                self._reset()
                if self.manual:
                    self.studio.hint(f"当前版本 v{__version__}，暂未发现更新。")
        elif phase == "download":
            self.package = result
            self._install()
        elif phase == "install":
            self.package = None  # The external installer now owns the file.
            self.phase = "handoff"
            self.studio.close()

    def can_close(self):
        if self.phase == "install":
            return False
        self.cancel.set()
        _discard(self.package)
        self.package = None
        return True
