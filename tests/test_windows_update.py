"""Exercise the Windows handoff without running an installer or editing a profile."""

from contextlib import nullcontext
import hashlib
import os
from pathlib import Path
import sys
import tempfile
from unittest import TestCase, skipUnless
from unittest.mock import patch

from studio import windows_update as win
from studio.releases import ReleaseError, WINDOWS_INSTALLER


class WindowsUpdateTests(TestCase):
    def setUp(self):
        folder = self.enterContext(tempfile.TemporaryDirectory(prefix="中文 更新 & 测试 "))
        self.setup = Path(folder).resolve() / WINDOWS_INSTALLER
        self.version = "0.5.1"
        self.body = b"MZ" + "AIYingXiang UpdatePID/v1 0.5.1\0".encode("utf-16-le") + b"payload"
        self.setup.write_bytes(self.body)
        self.sha = hashlib.sha256(self.body).hexdigest()
        if sys.platform != "win32":
            self.enterContext(patch.object(win, "_lock_installer", return_value=nullcontext()))
            self.enterContext(patch.object(win.sys, "platform", "win32"))
        self.start = self.enterContext(patch.object(win.subprocess, "Popen"))

    def test_handoff_runs_only_verified_exe_away_from_app_directory(self):
        win.launch_windows(self.setup, self.sha, self.version)
        self.start.assert_called_once()
        args, kwargs = self.start.call_args
        self.assertEqual(args[0], [str(self.setup), "/S", f"/UPDATEPID={os.getpid()}"])
        self.assertEqual(kwargs["cwd"], self.setup.parent)
        self.assertFalse(kwargs["shell"])
        self.assertTrue(kwargs["close_fds"])

    def test_tampered_after_download(self):
        self.setup.write_bytes(self.body + b"unexpected")
        with self.assertRaisesRegex(ReleaseError, "SHA-256"):
            win.launch_windows(self.setup, self.sha, self.version)
        self.start.assert_not_called()

    def test_wrong_or_old_build_rejected_even_with_matching_digest(self):
        for data, version in ((self.body, "0.5.10"), (b"MZold installer", "0.4.3"),
                              (self.body[2:], self.version), (self.body, "0.5.1 /S")):
            with self.subTest(version=version), self.assertRaisesRegex(ReleaseError, "版本"):
                self.setup.write_bytes(data)
                win.launch_windows(self.setup, hashlib.sha256(data).hexdigest(), version)
        self.start.assert_not_called()

    def test_renamed_or_missing_download_and_wrong_platform(self):
        other = self.setup.rename(self.setup.with_name("setup.exe"))
        for path in (other, self.setup, Path(WINDOWS_INSTALLER)):
            with self.subTest(path=path), self.assertRaises(ReleaseError):
                win.launch_windows(path, self.sha, self.version)
        with patch.object(win.sys, "platform", "darwin"), self.assertRaisesRegex(ReleaseError, "仅适用"):
            win.launch_windows(other, self.sha, self.version)
        self.start.assert_not_called()

    def test_launch_failure_is_reported_to_the_running_client(self):
        self.start.side_effect = PermissionError("no launch")
        with self.assertRaisesRegex(ReleaseError, "无法打开"):
            win.launch_windows(self.setup, self.sha, self.version)

    @skipUnless(sys.platform == "win32", "Win32 file sharing")
    def test_installer_locked_through_create_process(self):
        def attempt_write(*args, **kwargs):
            with self.assertRaises(PermissionError):
                self.setup.write_bytes(b"changed")
            with self.assertRaises(PermissionError):
                self.setup.unlink()

        self.start.side_effect = attempt_write
        win.launch_windows(self.setup, self.sha, self.version)
        self.setup.unlink()

    def test_installer_protocol_and_replacement_order(self):
        source = Path(__file__).resolve().parents[1] / "tools/windows_installer.nsi"
        script = source.read_text(encoding="utf-8")
        self.assertIn("RequestExecutionLevel user", script)
        self.assertIn('"/UPDATEPID="', script)
        self.assertIn("AIYingXiang UpdatePID/v1 ${VERSION}", script)
        self.assertIn("SetSilent normal", script)
        self.assertIn("WaitForSingleObject(p r1, i 30000)", script)
        self.assertIn("CloseHandle(p r1)", script)
        self.assertIn('SetEnvironmentVariableW(w "AIYINGXIANG_UPDATED"', script)
        self.assertNotIn("TerminateProcess", script)
        actions = [
            r'IfFileExists "$INSTDIR\app\runtime\*.*" conflict',
            "Call WaitForClient",
            "nsExec::ExecToLog",
            r'Rename "$INSTDIR\app" "$Old"',
            r'Rename "$Stage" "$INSTDIR\app"',
            r'Rename "$Old" "$INSTDIR\app"',
        ]
        offsets = [script.index(action) for action in actions]
        self.assertEqual(offsets, sorted(offsets))
