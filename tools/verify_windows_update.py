"""Exercise one-click update on a fresh GitHub-hosted Windows runner only.

Use the packaged runtime to run this before any other installation. The first
client sees a synthetic older version and reads release bytes locally. The UI,
download checks, file lock, NSIS replacement, restart and profile are real.
"""

import ctypes
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def click_update(setup, app):
    """Run inside the installed pythonw.exe. Only simulate the network and version."""
    sys.path.insert(0, str(app))
    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QApplication
    import main
    from studio import __version__, releases, updates

    require(updates.installed(), "Did not start from the installed runtime")
    with setup.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    name = releases.WINDOWS_INSTALLER
    url = f"{releases._BASE}/download/v{__version__}/{name}"
    release = {
        "draft": False, "prerelease": False, "tag_name": f"v{__version__}",
        "assets": [{"state": "uploaded", "name": name, "browser_download_url": url,
                    "size": setup.stat().st_size, "digest": "sha256:" + digest}],
    }

    def local_response(request):
        if request == releases._API:
            return io.BytesIO(json.dumps(release).encode())
        require(request == url, "Unexpected download URL")
        stream = setup.open("rb")
        stream.headers = {"Content-Length": str(setup.stat().st_size)}
        return stream

    releases._open = local_response
    updates.__version__ = "0.0.1"
    qt = QApplication([])
    qt.setApplicationName("AI映像")
    qt.setOrganizationName("AIYingXiang")
    window = main.Studio(main.data_root(), discover=lambda: [])
    button = window.updates
    window.show()

    def click_once():
        if button.phase == "available" and not button._busy():
            timer.stop()
            button.click()

    timer = QTimer(window)
    timer.timeout.connect(click_once)
    timer.start(100)
    button.startup()
    QTimer.singleShot(90_000, qt.quit)
    qt.exec()
    require(button.phase == "handoff", f"Update stopped at {button.phase}: {button.toolTip()}")
    # Keep the client process alive briefly so NSIS has to wait for the PID.
    time.sleep(3)
    require((app / "old-build").is_file(), "Setup replaced a running app")


def close_restarted_window(lock):
    """Only close the window belonging to the newly started, single-instance app."""
    from ctypes import wintypes as wt

    ui = ctypes.WinDLL("user32")
    ui.FindWindowW.restype = wt.HWND
    ui.FindWindowW.argtypes = [wt.LPCWSTR, wt.LPCWSTR]
    ui.GetWindowThreadProcessId.argtypes = [wt.HWND, ctypes.POINTER(wt.DWORD)]
    ui.PostMessageW.argtypes = [wt.HWND, wt.UINT, wt.WPARAM, wt.LPARAM]
    deadline = time.monotonic() + 180
    while time.monotonic() < deadline:
        hwnd = ui.FindWindowW(None, "AI映像 · 微信通话助手")
        if hwnd and lock.is_file():
            pid = wt.DWORD()
            ui.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
            require(pid.value == int(lock.read_bytes().splitlines()[0]), "Unexpected window owner")
            require(ui.PostMessageW(hwnd, 0x0010, 0, 0), "Cannot request WM_CLOSE")
            while lock.exists() and time.monotonic() < deadline:
                time.sleep(0.1)
            require(not lock.exists(), "Restarted app did not exit")
            return
        time.sleep(0.1)
    raise RuntimeError("No restarted AI映像 window")


def verify(setup, app, local):
    from PySide6.QtCore import QSettings, QStandardPaths
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from studio.setup import WIZARD_KEY

    prefs = QSettings("AIYingXiang", "Studio")
    profile = local / "AIYingXiang/AI映像/runtime"
    lock = Path(QStandardPaths.writableLocation(QStandardPaths.TempLocation)) / "ai-yingxiang.lock"
    require(not (app.parent.exists() or prefs.allKeys() or profile.exists() or lock.exists()),
            "A clean runner with no prior install or user profile is required")
    subprocess.run([setup, "/S"], timeout=180, check=True)
    marker = app / "old-build"
    marker.touch()
    prefs.setValue(WIZARD_KEY, True)
    prefs.setValue("quality_choice", 1)
    prefs.setValue("upgrade_probe", "测试配置")
    prefs.sync()
    models = [profile / "models/det_10g.onnx", profile / "voice/data/models/test/model.pth"]
    for model in models:
        model.parent.mkdir(parents=True, exist_ok=True)
        model.write_bytes(b"simulated local model")

    env = dict(os.environ, QT_QPA_PLATFORM="windows", https_proxy="http://127.0.0.1:1", no_proxy="")
    subprocess.run([app / "python/pythonw.exe", "-IB", "-X", "utf8", Path(__file__).resolve(),
                    setup, "--click"], cwd=app, env=env, check=True, timeout=130,
                   stdout=sys.stdout, stderr=sys.stderr)
    close_restarted_window(lock)
    require(not marker.exists() and not (app.parent / "previous").exists(), "Setup did not commit")
    prefs.sync()
    require(prefs.value("quality_choice", type=int) == 1 and prefs.value("upgrade_probe") == "测试配置",
            "QSettings were lost")
    require(all(model.read_bytes() == b"simulated local model" for model in models), "Model was lost")
    subprocess.run([app / "python/python.exe", "-E", "-s", "-B", "-X", "utf8",
                    app / "main.py", "--check-ui"], check=True, timeout=60,
                   env=dict(os.environ, QT_QPA_PLATFORM="offscreen"))
    subprocess.run([app / "Uninstall.exe", "/S"], check=True, timeout=90)
    deadline = time.monotonic() + 60
    while app.parent.exists() and time.monotonic() < deadline:
        time.sleep(0.2)
    require(not app.parent.exists(), "Uninstall left the app behind")
    print("Verified Windows one-click handoff, NSIS restart, QSettings and two model files.")


if __name__ == "__main__":
    require(sys.platform == "win32" and os.getenv("GITHUB_ACTIONS") == "true"
            and os.getenv("AIYINGXIANG_CI_HOST") == "github-hosted",
            "Only run this test in the GitHub-hosted Windows packaging job")
    local = Path(os.environ["LOCALAPPDATA"])
    app = local / "Programs/AIYingXiang/app"
    setup = Path(sys.argv[1]).resolve(strict=True)
    if sys.argv[2:] == ["--click"]:
        click_update(setup, app)
    else:
        verify(setup, app, local)
