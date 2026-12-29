"""Offline tests for the two pinned Face Mesh digests and packaging paths."""

from hashlib import sha256
from io import BytesIO
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from studio import mesh_model as model
from tools import pack_windows


class MeshModelTests(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.cache = self.root / "runtime/models"
        self.cache.mkdir(parents=True)
        self.path = self.cache / model.NAME
        self.assets = self.root / "assets"
        self.assets.mkdir()
        self.license = self.assets / model.LICENSE
        shutil.copyfile(model.ROOT / "assets" / model.LICENSE, self.license)
        self.mesh = b"mesh-onnx"
        self.pack = b"unused-detector" + self.mesh
        self.enterContext(patch.multiple(
            model, ROOT=self.root, SIZE=len(self.mesh), SHA256=sha256(self.mesh).hexdigest(),
            PACK_SIZE=len(self.pack), PACK_SHA256=sha256(self.pack).hexdigest(),
        ))
        self.urlopen = self.enterContext(patch("urllib.request.urlopen"))

    def response(self, data, url=model.URL):
        response = BytesIO(data)
        response.geturl = lambda: url
        self.urlopen.return_value = response

    def test_lookup_is_offline_and_rechecks_bytes(self):
        self.assertIsNone(model.model_path())
        self.path.write_bytes(self.mesh)
        self.assertEqual(model.model_path(), self.path)
        self.path.write_bytes(b"x" * len(self.mesh))
        self.assertIsNone(model.model_path())
        with patch.object(model, "verify", side_effect=PermissionError):
            self.assertIsNone(model.model_path())
        self.urlopen.assert_not_called()

    def test_explicit_fetch_keeps_only_verified_mesh_and_reuses_cache(self):
        self.response(self.pack)
        self.assertEqual(model.prepare(), self.path)
        self.assertEqual(self.urlopen.call_args.args[0].full_url, model.URL)
        self.assertEqual(list(self.cache.iterdir()), [self.path])
        self.assertEqual(self.path.read_bytes(), self.mesh)
        (self.cache / "unused.onnx").write_bytes(b"excluded")
        target = self.root / "stage/assets"
        model.bundle(target)
        self.assertEqual({f.name for f in target.iterdir()}, {model.NAME, model.LICENSE})
        self.assertEqual((target / model.NAME).read_bytes(), self.mesh)
        self.assertEqual((target / model.LICENSE).read_bytes(), self.license.read_bytes())
        self.urlopen.assert_called_once()

    def test_bad_downloads_never_replace_an_existing_file(self):
        self.path.write_bytes(b"previous")
        for data, url in (
            (b"x" + self.pack[1:], model.URL),  # Tail alone still has the correct hash.
            (self.pack + b"x", model.URL), (self.pack[:-1], model.URL),
            (self.pack, "http://test.invalid"),
        ):
            self.response(data, url)
            with self.assertRaises(ValueError):
                model.prepare()
        self.response(self.pack)
        with patch.object(model, "SHA256", "0" * 64), self.assertRaisesRegex(ValueError, "模型大小"):
            model.prepare()
        self.assertEqual(list(self.cache.iterdir()), [self.path])
        self.assertEqual(self.path.read_bytes(), b"previous")

    def test_windows_portable_and_installed_asset_precedes_the_cache(self):
        self.path.write_bytes(self.mesh)
        bundled = self.assets / model.NAME
        bundled.write_bytes(self.mesh)
        self.assertEqual(model.model_path(), bundled)
        bundled.write_bytes(b"invalid")
        self.assertIsNone(model.model_path())
        (self.root / ".installed").touch()
        bundled.unlink()
        self.assertIsNone(model.model_path())
        self.urlopen.assert_not_called()

    def test_frozen_mac_uses_only_application_resources(self):
        self.path.write_bytes(self.mesh)
        contents = self.root / "AI映像.app/Contents"
        target = contents / "Resources/assets"
        model.bundle(target)
        with patch.object(sys, "frozen", True, create=True), patch.object(sys, "platform", "darwin"), \
                patch.object(sys, "executable", str(contents / "MacOS/AI映像")):
            self.assertEqual(model.model_path(), target / model.NAME)
            (target / model.NAME).write_bytes(b"invalid")
            self.assertIsNone(model.model_path())
        self.urlopen.assert_not_called()

    def test_build_refuses_corrupt_model_or_license(self):
        self.path.write_bytes(self.mesh)
        target = self.root / "stage/assets"
        model.bundle(target)
        (target / model.NAME).write_bytes(b"invalid")
        with self.assertRaisesRegex(ValueError, "Face Mesh 模型"):
            model.verify_bundle(target)
        (target / model.NAME).write_bytes(self.mesh)
        (target / model.LICENSE).unlink()
        with self.assertRaisesRegex(ValueError, "Face Mesh 许可"):
            model.verify_bundle(target)
        self.license.write_bytes(b"x" * self.license.stat().st_size)
        with self.assertRaisesRegex(ValueError, "Face Mesh 许可"):
            model.bundle(target)
        self.urlopen.assert_not_called()

    def test_corrupt_copy_cannot_replace_an_existing_verified_bundle(self):
        self.path.write_bytes(self.mesh)
        target = self.root / "stage/assets"
        model.bundle(target)
        with patch("shutil.copyfile", side_effect=lambda src, dst: dst.write_bytes(b"truncated")):
            with self.assertRaisesRegex(ValueError, "Face Mesh 模型"):
                model.bundle(target)
        model.verify_bundle(target)
        self.assertEqual({f.name for f in target.iterdir()}, {model.NAME, model.LICENSE})
        self.urlopen.assert_not_called()

    def test_windows_zip_manifest_excludes_external_weights_and_download_pack(self):
        self.path.write_bytes(self.mesh)
        (self.cache / "other.onnx").write_bytes(b"unrelated")
        (self.assets / "mediapipe-face.pack").write_bytes(self.pack)
        win = self.root / "runtime/win-x64"
        (win / "wheels").mkdir(parents=True)
        (win / "python311.tar.gz").write_bytes(b"runtime")
        for name in ("onnxruntime_directml", "pyside6_essentials"):
            (win / "wheels" / f"{name}-test-win_amd64.whl").touch()
        (self.root / "Windows启动.bat").write_text(sha256(b"runtime").hexdigest())
        with patch.object(pack_windows, "ROOT", self.root), \
                patch("studio.profile_model.bundle_files", return_value=()):
            files = pack_windows.package_files(self.root)
        self.assertEqual(files["assets/" + model.NAME], self.path)
        self.assertEqual(files["assets/" + model.LICENSE], self.license)
        self.assertEqual([name for name in files if name.endswith((".pack", ".onnx"))],
                         ["assets/" + model.NAME])
        self.urlopen.assert_not_called()
