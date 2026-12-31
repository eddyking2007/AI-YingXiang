"""Source checkout reuses verified per-user video weights without writes or network."""

from hashlib import sha256
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from PySide6.QtCore import QStandardPaths

from studio import models, superres
from studio.setup import Preparation, model_files
from studio.video import VideoSession
from tools import self_check


class SourceCacheTests(TestCase):
    def setUp(self):
        temp = Path(self.enterContext(TemporaryDirectory()))
        self.source, self.profile = temp / "source", temp / "user" / "AI映像"
        self.local = self.source / "runtime/models"
        self.shared = self.profile / "runtime/models"
        self.local.mkdir(parents=True)
        self.shared.mkdir(parents=True)
        files = {}
        for key in ("collection/detection.onnx", "collection/features.onnx", "swap.onnx"):
            data = key.encode()
            files[key] = len(data), sha256(data).hexdigest()
            (self.shared / Path(key).name).write_bytes(data)
        self.sr = self.local / superres.NAME
        self.sr.write_bytes(b"upsample")
        self.enterContext(patch.multiple(models, ROOT=self.source, FILES=files))
        self.enterContext(patch.multiple(superres, ROOT=self.source, SIZE=8,
                                         SHA256=sha256(b"upsample").hexdigest()))
        self.enterContext(patch.object(sys, "frozen", False, create=True))
        app = self.enterContext(patch("PySide6.QtCore.QCoreApplication"))
        app.applicationName.return_value = "AI映像"
        app.organizationName.return_value = "AIYingXiang"
        self.paths = self.enterContext(patch.object(QStandardPaths, "writableLocation",
                                                    return_value=str(self.profile)))
        self.enterContext(patch("urllib.request.urlopen", side_effect=AssertionError("network")))

    def scan(self, tasks=()):
        worker = Preparation(self.source, tasks=tasks, required=("face",))
        results = []
        worker.result.connect(lambda *args: results.append(args))
        worker.run()
        self.assertEqual(len(results), 1)
        return results[0]

    def test_wizard_engine_and_self_check_agree_and_never_prepare_a_duplicate(self):
        def snapshot():
            return {f: (f.read_bytes(), f.stat().st_mtime_ns)
                    for root in (self.local, self.shared) for f in root.iterdir()}

        before = snapshot()
        with patch.object(models, "prepare", side_effect=AssertionError("download")):
            self.assertEqual(self.scan(), ("face", "cached", "0"))
            self.paths.assert_called_once_with(QStandardPaths.AppLocalDataLocation)
            self.assertEqual(self.scan(("face",)), ("face", "cached", ""))
            with patch.object(models, "verify", side_effect=AssertionError("UI rehash")):
                self.assertTrue(model_files(self.source))
            with patch("studio.swap.SwapEngine") as engine:
                session = VideoSession(self.source, None, None)
                self.assertIs(session._engine(), engine.return_value)
                engine.assert_called_once_with(self.shared, provider="auto", enhance=True)
            with patch.object(self_check, "SwapEngine", side_effect=LookupError) as probe:
                with self.assertRaises(LookupError):
                    self_check.check(self.source, provider="CPU")
                probe.assert_called_once_with(self.shared, provider="CPU", enhance=True)
            self.assertEqual(superres.find_model(self.shared), self.sr)
            self.assertEqual(before, snapshot())
            self.sr.write_bytes(b"modified")
            self.assertIsNone(superres.find_model(self.shared))

    def test_a_partial_download_stays_untouched_when_installed_cache_is_complete(self):
        (self.local / "swap.onnx").write_bytes(b"swap.onnx")
        partial = self.local / "detection.part"
        partial.write_bytes(b"partial")
        with patch.object(models, "prepare", side_effect=AssertionError("download")):
            self.assertEqual(self.scan(), ("face", "cached", "0"))
            self.assertEqual(models.prepare_video(self.local, print, lambda: False), self.shared)
        self.assertEqual(partial.read_bytes(), b"partial")
        self.assertFalse((self.local / "features.onnx").exists())

    def test_corruption_or_removal_invalidates_and_download_targets_only_source(self):
        previous = model_files(self.source)
        weight = self.shared / "swap.onnx"
        weight.write_bytes(b"x" * weight.stat().st_size)
        self.assertEqual(self.scan()[1], "missing")
        with patch.object(models, "prepare") as download:
            self.scan(("face",))
            self.assertEqual(download.call_args.args[0], self.local)
        weight.unlink()
        self.assertNotEqual(model_files(self.source), previous)
        self.assertIsNone(models.installed_cache(self.local))

    def test_source_custom_frozen_and_installed_paths_are_independent(self):
        self.assertIsNone(models.installed_cache(self.shared))
        self.assertIsNone(models.installed_cache(self.source / "custom"))
        with patch.object(sys, "frozen", True):
            self.assertIsNone(models.installed_cache(self.local))
        (self.source / ".installed").touch()
        self.assertIsNone(models.installed_cache(self.local))
        (self.source / ".installed").unlink()
        for f in self.shared.iterdir():
            (self.local / f.name).write_bytes(f.read_bytes())
        self.assertEqual(self.scan(), ("face", "cached", "0"))
        self.paths.assert_not_called()

    def test_linked_weight_and_cancelled_scan_do_not_enable_reuse(self):
        with patch.object(models, "prepare") as prepare:
            models.prepare_video(self.local, print, lambda: True)
            prepare.assert_not_called()
        weight = self.shared / "swap.onnx"
        real = weight.rename(self.profile / weight.name)
        try:
            weight.symlink_to(real)
        except OSError:
            self.skipTest("Symlinks unavailable")
        self.assertIsNone(models.installed_cache(self.local))
        self.assertIsNone(model_files(self.source))
