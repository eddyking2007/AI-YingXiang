"""Offline checks for the cross-platform installer tools. Never start an installer."""

from pathlib import Path
from tempfile import TemporaryDirectory
import struct
from unittest import TestCase
from unittest.mock import patch
from zipfile import ZipFile

from studio import __version__
from tools import build_macos, build_windows_installer
from tools.verify_windows_installer import check_pe
from tools.windows_runtime import install, resolve


class InstallerTests(TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.requirements = self.root / "requirements.txt"
        self.requirements.write_text(
            'camera==1.0; sys_platform == "win32"\nobjc==1.0; sys_platform == "darwin"\n',
            encoding="utf-8",
        )
        self.wheel("camera", 'native>=1.0; platform_system == "Windows"', 'extra; extra == "test"')

    def wheel(self, name, *deps, platform="win_amd64"):
        with ZipFile(self.root / f"{name}-1.0-py3-none-{platform}.whl", "w") as package:
            package.writestr(
                f"{name}-1.0.dist-info/METADATA", f"Name: {name}\nVersion: 1.0\n"
                + "".join(f"Requires-Dist: {item}\n" for item in deps),
            )

    def test_shared_version_and_output(self):
        self.assertEqual(build_macos.VERSION, __version__)
        self.assertEqual(build_windows_installer.VERSION, __version__)
        self.assertIn(f"-{__version__}-", build_windows_installer.TARGET.name)

    def test_cross_build_uses_target_markers_and_dependencies(self):
        self.wheel("native")
        self.wheel("unused")
        self.assertEqual(resolve(self.root, self.requirements), ["camera==1.0", "native==1.0"])

    def test_reject_non_windows_or_missing_transitive_dependency(self):
        self.wheel("native", platform="macosx_14_0_arm64")
        with self.assertRaisesRegex(ValueError, "native"):
            resolve(self.root, self.requirements)

    def test_stage_keeps_native_data_and_removes_build_host_scripts(self):
        self.wheel("native")
        python = self.root / "python"
        site = python / "Lib/site-packages"
        paths = ("share/man/demo", "module.dist-info/licenses/LICENSE", "qt.dll", "package.pth",
                 "bin/wrapper", "Scripts/wrapper.exe", "onnx/backend/test/fixture.onnx")
        for name in paths:
            (site / name).parent.mkdir(parents=True, exist_ok=True)
            (site / name).write_bytes(b"data")
        with patch("tools.windows_runtime.pip_command", return_value=["python", "-m", "pip"]), patch(
            "tools.windows_runtime.subprocess.run"
        ) as run:
            install(self.root, self.requirements, python)
            args = run.call_args.args[0]
            self.assertIn("--platform=win_amd64", args)
            self.assertIn("--no-index", args)
            self.assertIn("native==1.0", args)
        self.assertEqual((python / "share/man/demo").read_bytes(), b"data")
        for name in paths[1:4]:
            self.assertEqual((site / name).read_bytes(), b"data")
        for name in paths[4:]:
            self.assertFalse((site / name).exists())

    def test_bad_machine_or_console_launcher_rejected(self):
        target = self.root / "pythonw.exe"
        data = bytearray(256)
        data[:2] = b"MZ"
        struct.pack_into("<I", data, 60, 80)
        data[80:86] = b"PE\x00\x00\x64\x86"
        target.write_bytes(data)
        with self.assertRaisesRegex(ValueError, "GUI"):
            check_pe(target)
        struct.pack_into("<H", data, 80 + 24 + 68, 2)
        target.write_bytes(data)
        check_pe(target)
        data[84:86] = b"\x64\xaa"
        target.write_bytes(data)
        with self.assertRaisesRegex(ValueError, "x64"):
            check_pe(target)
