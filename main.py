"""AI映像 desktop entry point."""

from pathlib import Path
import sys

if __name__ == "__main__" and sys.argv[1:2] == ["--watch"] and getattr(sys, "frozen", False):
    from studio.vcclient import _watch

    raise SystemExit(_watch(*sys.argv[2:]))

from PySide6.QtCore import QLockFile, QStandardPaths, QTimer
from PySide6.QtGui import QFont
from PySide6.QtWidgets import QApplication, QMessageBox
from studio import __version__
from studio.visuals import STYLE
from studio.window import Studio
from studio.setup import should_show_setup

ROOT = Path(__file__).resolve().parent


def data_root() -> Path:
    """Keep writable caches outside a frozen application bundle."""
    if getattr(sys, "frozen", False) or (ROOT / ".installed").is_file():
        return Path(QStandardPaths.writableLocation(QStandardPaths.AppLocalDataLocation))
    return ROOT


def run():
    app = QApplication(sys.argv)
    app.setApplicationName("AI映像")
    app.setOrganizationName("AIYingXiang")
    app.setApplicationVersion(__version__)
    app.setStyle("Fusion")
    app.setFont(QFont("PingFang SC" if sys.platform == "darwin" else "Microsoft YaHei UI", 11))
    app.setStyleSheet(STYLE)
    if "--check-updates" in sys.argv:
        from studio.releases import check_latest, ReleaseError
        from studio.updates import installed
        try:
            new = check_latest(__version__)
        except ReleaseError as error:
            print(error, file=sys.stderr)
            return 1
        print("Update check", __version__, "installed", installed(), "available", new.version if new else "none")
        return 0
    lock = QLockFile(
        str(Path(QStandardPaths.writableLocation(QStandardPaths.TempLocation)) / "ai-yingxiang.lock")
    )
    lock.setStaleLockTime(0)
    if not lock.tryLock(0):
        QMessageBox.information(None, "AI映像", "AI映像已在运行，请切换到原窗口。")
        return 1
    try:
        if "--check-inputs" in sys.argv:
            from studio.inputs import check_inputs
            return check_inputs(app)
        if "--check-models" in sys.argv:
            from tools.self_check import check as check_models

            check_models(data_root(), provider="CPU" if "--cpu" in sys.argv else "auto")
        if "--check-ui" in sys.argv:
            from tools.self_check import check_setup

            check_setup(app)
            window = Studio(data_root(), discover=lambda: [])
        else:
            window = Studio(data_root())
    except Exception as exc:
        if "--check-ui" in sys.argv or "--check-models" in sys.argv:
            print(str(exc), file=sys.stderr)
        else:
            QMessageBox.critical(None, "AI映像启动失败", str(exc))
        return 1
    window.show()
    smoke = "--check-ui" in sys.argv
    result = 0
    if not smoke:
        QTimer.singleShot(800, window.updates.startup)
    if not smoke and should_show_setup(window.prefs):
        QTimer.singleShot(0, window.setup_components)
    if smoke:
        import pyvirtualcam
        from studio.swap import SwapEngine

        print("Boot check", pyvirtualcam.__version__, SwapEngine.__name__, flush=True)
        result = 2

        def check():
            nonlocal result
            if window.video and window.video.last is not None:
                print("Local test card ready", flush=True)
                result = 0
                timer.stop()
                window.close()

        timer = QTimer(window)
        timer.timeout.connect(check)
        timer.start(100)
        QTimer.singleShot(0, window.try_card)
        QTimer.singleShot(10000, window.close)
    exit_code = app.exec()
    return exit_code or result


if __name__ == "__main__":
    raise SystemExit(run())
