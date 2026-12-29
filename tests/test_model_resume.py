"""Exercise model resume without network, large downloads or actual user files."""

from hashlib import sha256
from io import BytesIO
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
from urllib.error import HTTPError

from studio import models

DATA = b"model-abcdefghij"
PIN = (len(DATA), sha256(DATA).hexdigest())
KEY = "test/model.onnx"


def reply(data, start=None, *, length=None):
    stream = BytesIO(data)
    stream.status = 200 if start is None else 206
    stream.headers = {"Content-Length": str(len(data) if length is None else length)}
    if start is not None:
        stream.headers["Content-Range"] = f"bytes {start}-{len(DATA)-1}/{len(DATA)}"
    stream.geturl = lambda: "https://cdn.example.org/file"
    return stream


class ResumeTests(TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(TemporaryDirectory()))
        self.part = self.folder / "model.part"
        self.target = self.folder / "model.onnx"
        self.enterContext(patch.object(models, "FILES", {KEY: PIN}))
        self.open = self.enterContext(patch("urllib.request.urlopen"))
        self.messages = []

    def prepare(self, cancelled=lambda: False):
        models.prepare(self.folder, self.messages.append, cancelled)

    def ranges(self):
        return [call.args[0].get_header("Range") for call in self.open.call_args_list]

    def success(self):
        self.assertEqual(self.target.read_bytes(), DATA)
        self.assertFalse(self.part.exists())

    def test_estimate_is_read_only_and_complete_part_requires_verification(self):
        self.assertEqual(models.pending_bytes(self.target, *PIN), len(DATA))
        for payload, expected in [(DATA[:5], len(DATA) - 5), (DATA, 0),
                                  (DATA[::-1], len(DATA)), (DATA + b"!", len(DATA))]:
            self.part.write_bytes(payload)
            self.assertEqual(models.pending_bytes(self.target, *PIN), expected)
            self.assertFalse(self.target.exists())
            self.assertEqual(self.part.read_bytes(), payload)
        self.open.assert_not_called()

    def test_interrupted_response_recovers_next_attempt(self):
        self.open.side_effect = [reply(DATA[:6], length=len(DATA)), reply(DATA[6:], 6)]
        self.prepare()
        self.assertEqual(self.ranges(), [None, "bytes=6-"])
        self.success()

    def test_cancel_reopen_and_resume(self):
        self.open.side_effect = [reply(DATA[:5], length=len(DATA)), reply(DATA[5:], 5)]
        self.prepare(lambda: any("31%" in msg for msg in self.messages))
        self.assertEqual(self.part.read_bytes(), DATA[:5])
        self.assertFalse(self.target.exists())
        self.assertEqual(self.open.call_count, 1)
        self.prepare()
        self.assertEqual(self.ranges(), [None, "bytes=5-"])
        self.success()

    def test_failure_after_retries_keeps_partial_then_verifies_final(self):
        self.open.side_effect = [reply(DATA[:8], length=len(DATA)), TimeoutError(), TimeoutError(),
                                 reply(DATA[8:], 8)]
        with self.assertRaisesRegex(RuntimeError, "下载中断"):
            self.prepare()
        self.assertEqual(self.part.read_bytes(), DATA[:8])
        self.assertFalse(self.target.exists())
        self.prepare()
        self.assertEqual(self.ranges(), [None, "bytes=8-", "bytes=8-", "bytes=8-"])
        self.success()

    def test_unsupported_range_restarts_in_same_response(self):
        self.part.write_bytes(DATA[:4])
        self.open.return_value = reply(DATA)
        self.prepare()
        self.assertEqual(self.ranges(), ["bytes=4-"])
        self.success()

    def test_rejected_range_retries_from_zero(self):
        self.part.write_bytes(DATA[:6])
        self.open.side_effect = [HTTPError("https://example.org", 416, "", {}, None), reply(DATA)]
        self.prepare()
        self.assertEqual(self.ranges(), ["bytes=6-", None])
        self.success()

    def test_partial_corruption_detected_only_by_final_hash(self):
        self.part.write_bytes(b"bad!")
        self.open.side_effect = [reply(DATA[4:], 4), reply(DATA)]
        self.prepare()
        self.assertEqual(self.ranges(), ["bytes=4-", None])
        self.success()

    def test_bad_range_never_appended_or_published(self):
        self.part.write_bytes(DATA[:6])
        self.open.side_effect = [reply(DATA[6:], 5) for _ in range(3)]
        with self.assertRaisesRegex(RuntimeError, "范围异常"):
            self.prepare()
        self.assertFalse(self.target.exists())
        self.assertEqual(self.part.read_bytes(), DATA[:6])

    def test_complete_verified_partial_committed_without_network(self):
        self.part.write_bytes(DATA)
        self.prepare()
        self.prepare()
        self.success()
        self.open.assert_not_called()

    def test_complete_corruption_cannot_replace_original(self):
        self.target.write_bytes(b"old")
        self.part.write_bytes(b"x"*len(DATA))
        self.open.side_effect = [reply(b"x"*len(DATA)) for _ in range(3)]
        with self.assertRaisesRegex(RuntimeError, "校验"):
            self.prepare()
        self.assertEqual(self.target.read_bytes(), b"old")
        self.assertEqual(self.ranges(), [None, None, None])

    def test_unsafe_response_does_not_replace_temporary_data(self):
        self.part.write_bytes(DATA[:4])
        insecure = reply(DATA)
        insecure.geturl = lambda: "http://example.org/file"
        self.open.side_effect = [insecure, reply(DATA, length=500), reply(DATA+b"+", length=len(DATA))]
        with self.assertRaisesRegex(RuntimeError, "校验"):
            self.prepare()
        self.assertFalse(self.target.exists())
        self.assertLessEqual(self.part.stat().st_size, len(DATA))

    def test_reject_symbolic_link_in_existing_cache_and_partial(self):
        victim = self.folder / "local"
        victim.write_bytes(DATA)
        for path in (self.part, self.target):
            try:
                path.symlink_to(victim)
            except OSError:
                self.skipTest("Symlink creation unavailable")
            with self.assertRaisesRegex(RuntimeError, "链接"):
                self.prepare()
            self.assertFalse(models.verify(path, *PIN))
            self.assertEqual(victim.read_bytes(), DATA)
            path.unlink()
        self.open.assert_not_called()

    def test_partial_hard_link_not_overwritten(self):
        victim = self.folder / "local"
        victim.write_bytes(DATA[:4])
        os.link(victim, self.part)
        with self.assertRaisesRegex(RuntimeError, "链接"):
            self.prepare()
        self.assertEqual(victim.read_bytes(), DATA[:4])
        self.open.assert_not_called()
