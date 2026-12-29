"""Offline profile detector lookup, staging and checksum enforcement."""

from hashlib import sha256
from io import BytesIO
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from studio import profile_model as model


class ProfileModelTests(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.cache = self.root / "runtime/models"
        self.cache.mkdir(parents=True)
        self.path = self.cache / model.NAME
        self.assets = self.root / "assets"
        self.assets.mkdir()
        shutil.copyfile(model.ROOT / "assets" / model.LICENSE, self.assets / model.LICENSE)
        self.data = b"synthetic-model"
        self.enterContext(patch.multiple(model, ROOT=self.root, SIZE=len(self.data),
                                         SHA256=sha256(self.data).hexdigest()))
        self.urlopen = self.enterContext(patch("urllib.request.urlopen"))

    def response(self, data, url=model.URL):
        response = BytesIO(data)
        response.geturl = lambda: url
        self.urlopen.return_value = response

    def test_source_lookup_never_downloads_and_rechecks_contents(self):
        self.assertIsNone(model.profile_path())
        self.path.write_bytes(self.data)
        self.assertEqual(model.profile_path(), self.path)
        self.path.write_bytes(b"x" * len(self.data))
        self.assertIsNone(model.profile_path())
        with patch.object(model, "verify", side_effect=PermissionError):
            self.assertIsNone(model.profile_path())
        self.urlopen.assert_not_called()

    def test_explicit_download_and_staging_copy_only_pinned_files(self):
        self.response(self.data)
        (self.cache / "other.onnx").write_bytes(b"never package this")
        self.assertEqual(model.prepare(), self.path)
        self.assertEqual(self.urlopen.call_args.args[0].full_url, model.URL)
        target = self.root / "app/assets"
        model.bundle(target)
        self.assertEqual({x.name for x in target.iterdir()}, {model.NAME, model.LICENSE})
        self.assertEqual((target / model.NAME).read_bytes(), self.data)
        self.assertIn("Copyright (c) 2020 Shiqi Yu", (target / model.LICENSE).read_text(encoding="utf-8"))
        self.urlopen.assert_called_once()

    def test_fetch_rejects_wrong_size_hash_and_redirect_without_overwriting(self):
        self.path.write_bytes(b"old")
        for data, url in (
            (b"x" * len(self.data), model.URL), (self.data + b"x", model.URL),
            (self.data[:-1], model.URL), (self.data, "http://test.invalid"),
        ):
            self.response(data, url)
            with self.assertRaises(ValueError):
                model.prepare()
            self.assertEqual(list(self.cache.iterdir()), [self.path])
            self.assertEqual(self.path.read_bytes(), b"old")

    def test_windows_portable_and_installed_lookup_use_verified_assets(self):
        self.path.write_bytes(self.data)
        asset = self.assets / model.NAME
        asset.write_bytes(self.data)
        self.assertEqual(model.profile_path(), asset)
        (self.root / ".installed").touch()
        self.assertEqual(model.profile_path(), asset)
        asset.unlink()
        self.assertIsNone(model.profile_path())
        self.urlopen.assert_not_called()

    def test_mac_bundle_does_not_fall_back_to_local_cache(self):
        self.path.write_bytes(self.data)
        contents = self.root / "AI映像.app/Contents"
        target = contents / "Resources/assets"
        model.bundle(target)
        with patch.object(sys, "frozen", True, create=True), patch.object(sys, "platform", "darwin"), \
                patch.object(sys, "executable", str(contents / "MacOS/AI映像")):
            self.assertEqual(model.profile_path(), target / model.NAME)
            (target / model.NAME).write_bytes(b"corrupt")
            self.assertIsNone(model.profile_path())
        self.urlopen.assert_not_called()

    def test_build_rejects_tampered_asset_or_missing_license(self):
        self.path.write_bytes(self.data)
        target = self.root / "stage/assets"
        model.bundle(target)
        (target / model.NAME).write_bytes(b"corrupt")
        with self.assertRaisesRegex(ValueError, "YuNet 模型"):
            model.verify_bundle(target)
        (target / model.NAME).write_bytes(self.data)
        (target / model.LICENSE).unlink()
        with self.assertRaisesRegex(ValueError, "YuNet 许可"):
            model.verify_bundle(target)
        (self.assets / model.LICENSE).write_bytes(b"unrelated")
        with self.assertRaisesRegex(ValueError, "YuNet 许可"):
            model.bundle(target)
        self.urlopen.assert_not_called()
