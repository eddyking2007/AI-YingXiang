"""Exercise the detached Mac helper in a private home, without installing or launching apps."""

import hashlib
import os
from pathlib import Path
import plistlib
import subprocess
import sys
import tempfile
from unittest import TestCase, skipUnless
from unittest.mock import patch

from studio import macos_update as mac


@skipUnless(sys.platform == "darwin", "macOS Installer and plutil")
class MacUpdateTests(TestCase):
    def setUp(self):
        folder = self.enterContext(tempfile.TemporaryDirectory(prefix="中文 ' $() ; 更新 "))
        self.home = Path(folder).resolve()
        self.enterContext(patch.object(Path, "home", return_value=self.home))
        self.enterContext(patch.object(mac.platform, "machine", return_value="arm64"))
        self.enterContext(patch.object(mac.platform, "mac_ver", return_value=("14.0", (), "")))
        self.pkg = self.home / "下载 ' $(false)" / mac.MAC_INSTALLER
        self.pkg.parent.mkdir(mode=0o700)
        self.pkg.write_bytes(b"xar!test archive")
        self.sha = hashlib.sha256(self.pkg.read_bytes()).hexdigest()
        self.app = self.home / "Applications/AI映像.app"
        self.plist = self.app / "Contents/Info.plist"
        self.plist.parent.mkdir(parents=True)
        self.set_version("1.2.3")
        self.domain = b"CurrentUserHomeDirectory\n"
        self.bom = ".\n./AI映像.app\n./AI映像.app/Contents/Info.plist\n"
        self.enterContext(patch.object(mac, "_read", side_effect=self.metadata))

    def set_version(self, version):
        self.plist.write_bytes(plistlib.dumps({
            "CFBundleIdentifier": mac._APP_ID, "CFBundleShortVersionString": version,
        }))

    def metadata(self, binary, *args):
        if binary == "/usr/sbin/installer":
            self.assertEqual(args, ("-dominfo", "-pkg", self.pkg))
            return self.domain
        if binary == "/usr/bin/lsbom":
            return self.bom.encode()
        self.assertEqual((binary, *args[:2]), ("/usr/sbin/pkgutil", "--expand", self.pkg))
        dest = args[2]
        (dest / "Client.pkg").mkdir(parents=True)
        (dest / "Distribution").write_text(f"""
            <installer-gui-script>
              <domains enable_currentUserHome="true" enable_localSystem="false" enable_anywhere="false"/>
              <options hostArchitectures="arm64" require-scripts="false"/>
              <pkg-ref id="{mac._APP_ID}.user" version="1.2.3" auth="none">#Client.pkg</pkg-ref>
            </installer-gui-script>""")
        (dest / "Client.pkg/PackageInfo").write_text(f"""
            <pkg-info identifier="{mac._APP_ID}.user" version="1.2.3"
                      install-location="/Applications" relocatable="false">
              <bundle path="./AI映像.app" id="{mac._APP_ID}" CFBundleShortVersionString="1.2.3"/>
            </pkg-info>""")
        return b""

    def test_reject_wrong_architecture_digest_format_and_folder_before_exit(self):
        with patch.object(subprocess, "Popen") as spawn:
            with patch.object(mac.platform, "machine", return_value="x86_64"), self.assertRaises(RuntimeError):
                mac.launch_macos(self.pkg, self.sha, "1.2.3")
            with self.assertRaisesRegex(RuntimeError, "校验失败"):
                mac.launch_macos(self.pkg, "0" * 64, "1.2.3")
            with self.assertRaisesRegex(RuntimeError, "格式"):
                mac.launch_macos(self.pkg, self.sha, "1.2.3;exit")
            self.pkg.parent.chmod(0o755)
            with self.assertRaisesRegex(RuntimeError, "路径"):
                mac.launch_macos(self.pkg, self.sha, "1.2.3")
            self.pkg.parent.chmod(0o700)
            link = self.pkg.rename(self.home / "real.pkg")
            self.pkg.symlink_to(link)
            with self.assertRaisesRegex(RuntimeError, "路径"):
                mac.launch_macos(self.pkg, self.sha, "1.2.3")
            spawn.assert_not_called()

    def test_reject_wrong_version_extra_domain_and_outside_payload(self):
        with patch.object(subprocess, "Popen") as spawn:
            with self.assertRaisesRegex(RuntimeError, "不匹配"):
                mac.launch_macos(self.pkg, self.sha, "1.2.4")
            self.domain += b"LocalSystem\n"
            with self.assertRaisesRegex(RuntimeError, "当前用户"):
                mac.launch_macos(self.pkg, self.sha, "1.2.3")
            self.bom += "./AI映像.app/../other.app\n"
            with self.assertRaisesRegex(RuntimeError, "不匹配"):
                mac.launch_macos(self.pkg, self.sha, "1.2.3")
            spawn.assert_not_called()

    def helper(self, *, tamper=False, busy=False, fail=None):
        with patch.object(subprocess, "Popen") as spawn:
            mac.launch_macos(self.pkg, self.sha, "1.2.3")
        args, kwargs = spawn.call_args
        cmd = args[0]
        self.assertTrue(kwargs["start_new_session"])
        self.assertEqual(cmd[:2], ["/bin/sh", "-c"])
        self.assertEqual(cmd[4], str(os.getpid()))
        if busy:
            cmd[2] = cmd[2].replace("-lt 300", "-lt 0")
        else:
            cmd[4] = "99999999"
        if tamper:
            self.pkg.write_bytes(b"xar!changed after app exit")
        for command, name in (
            ("/usr/sbin/installer", "install"),
            ("/usr/bin/codesign", "verify"),
            ("/usr/bin/open", "start"),
        ):
            stub = self.home / name
            stub.write_text(f'printf "%s\\n" "$@" > "$HOME/{name}.args"\nexit {int(fail == name)}\n')
            cmd[2] = cmd[2].replace(command + " ", f'/bin/sh "$HOME/{name}" ')
        self.assertNotIn("/usr/sbin/installer", cmd[2])
        self.assertNotIn("/usr/bin/open ", cmd[2])
        completed = subprocess.run(cmd, timeout=5, **kwargs)
        self.assertFalse(self.pkg.exists())
        message = mac.consume_result()
        self.assertIsNone(mac.consume_result())
        self.assertIsNotNone(message)
        self.assertNotIn(str(self.home), message)
        return completed.returncode, message

    def test_post_exit_verification_restart_and_preservation(self):
        profile = mac._result_file().parent
        profile.mkdir(parents=True)
        files = [profile / "model.onnx", profile / "settings.ini"]
        for file in files:
            file.write_bytes(b"preserve")
        code, message = self.helper()
        self.assertEqual(code, 0)
        self.assertIn("1.2.3", message)
        self.assertFalse(self.pkg.parent.exists())
        self.assertEqual((self.home / "install.args").read_text().splitlines(),
                         ["-pkg", str(self.pkg), "-target", "CurrentUserHomeDirectory"])
        self.assertEqual((self.home / "start.args").read_text().strip(), str(self.app))
        for file in files:
            self.assertEqual(file.read_bytes(), b"preserve")

    def test_app_still_running(self):
        self.assertIn("还在运行", self.helper(busy=True)[1])
        self.assertFalse((self.home / "install.args").exists())

    def test_tampered_after_handoff_not_installed_and_only_pkg_removed(self):
        other = self.pkg.parent / "leave-me"
        other.touch()
        self.assertIn("校验失败", self.helper(tamper=True)[1])
        self.assertFalse((self.home / "install.args").exists())
        self.assertTrue(other.is_file())

    def test_installer_failed(self):
        self.assertIn("安装失败", self.helper(fail="install")[1])
        self.assertFalse((self.home / "start.args").exists())

    def test_wrong_installed_version_not_launched(self):
        self.set_version("1.2.2")
        self.assertIn("未能核实", self.helper()[1])
        self.assertFalse((self.home / "start.args").exists())

    def test_code_validation_failed(self):
        self.assertIn("未能核实", self.helper(fail="verify")[1])
        self.assertFalse((self.home / "start.args").exists())

    def test_launch_failed(self):
        self.assertIn("自动打开失败", self.helper(fail="start")[1])
