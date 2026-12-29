"""Run without microphone, speaker, WeChat, or network downloads."""

from __future__ import annotations

import http.client
import os
import socket
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from studio.vcclient import install_server, system_tag
from studio.voice import VoiceEngine, _snapshot


def shared_status(state="stopped"):
    return {
        "state": state,
        "shared_models": {
            "hubert": {"bytes": 190, "total": 190, "state": "ready"},
            "astraf0": {"bytes": 5, "total": 5, "state": "ready"},
        },
        "perf": {"proc_ms_p50": 34},
        "output_level_db": -15,
    }


class VoiceTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.voice = VoiceEngine(self.root)
        self.addCleanup(self.voice.close)

    def test_unverified_binary_is_never_run(self):
        archive = self.root / "bad.zip"
        archive.write_bytes(b"notvcclient")
        with self.assertRaisesRegex(RuntimeError, "校验"):
            install_server(self.root, "windows-x86_64", archive)
        self.assertFalse((self.root / "windows-x86_64/vcclient-server.exe").exists())

    def test_download_state_and_failures(self):
        data = shared_status()
        self.assertTrue(_snapshot(data)["ready"])
        shared = data["shared_models"]["hubert"]
        shared.update(state="downloading", bytes=77)
        self.assertEqual(_snapshot(data)["bytes"], 82)
        self.assertFalse(_snapshot(data)["ready"])
        shared.update(state="error", error="offline")
        self.assertIn("offline", _snapshot(data)["error"])
        self.assertEqual(_snapshot(data)["state"], "error")

    def test_cancel_shared_download_preserves_ready_or_active_service(self):
        self.voice._proc = Mock()
        self.voice._proc.poll.return_value = None
        self.voice._online = True
        proc = self.voice._proc
        for state, ready in (("running", False), ("loading", False), ("starting", False), ("stopped", True)):
            with self.subTest(state=state), patch.object(
                self.voice, "status", return_value={"ready": ready, "state": state}
            ):
                self.assertFalse(self.voice.cancel_preparation())
                proc.stdin.close.assert_not_called()
        with patch.object(self.voice, "status", return_value={"ready": False, "state": "stopped"}):
            self.assertTrue(self.voice.cancel_preparation())
        proc.stdin.close.assert_called_once()
        proc.wait.assert_called_once()
        self.assertFalse(self.voice._closed)
        self.assertIsNone(self.voice._proc)

    def test_route_explicitly_disables_passthrough(self):
        devices = [
            {"id": "a", "input": "48k", "name": "mic", "default_input": True},
            {"id": "b", "output": "48k", "name": "BlackHole 2ch"},
        ]
        calls = []

        def request(method, path, data=None, **_):
            calls.append((method, path, data))
            if path == "audio/devices":
                return {"devices": devices}
            if path == "models":
                return {"models": [{"id": "voice", "name": "Test"}]}
            if path == "samples":
                return {"samples": []}
            if path.startswith("start?"):
                return {"status": shared_status("loading")}
            return {}

        with (
            patch.object(self.voice, "_request", request),
            patch.object(self.voice, "status", return_value=_snapshot(shared_status())),
        ):
            inventory = self.voice.inventory()
            self.assertEqual(inventory["outputs"][0]["name"], "BlackHole 2ch")
            self.assertEqual(len(inventory["inputs"]), 1)
            self.assertTrue(inventory["inputs"][0]["default"])
            for endpoint in (None, "missing", "a"):
                with self.assertRaises(ValueError):
                    self.voice.start("voice", "a", endpoint)
            self.assertTrue(all(method == "GET" for method, _, _ in calls))
            result = self.voice.start("voice", "a", "b", 5)
            self.assertEqual(result["state"], "loading")
            settings, route = calls[-3][2], calls[-2][2]
            self.assertEqual(settings["pitch_shift"], 5)
            self.assertFalse(settings["passthrough"])
            self.assertIsNone(route["monitor_device"])
            self.assertEqual((route["input_device"], route["output_device"]), ("a", "b"))

    def test_no_live_service_after_stop_timeout(self):
        self.voice._online = True
        process = self.voice._proc = Mock()
        process.poll.return_value = None
        with patch.object(self.voice, "_request", side_effect=RuntimeError("timeout")):
            self.voice.stop()
        self.assertFalse(self.voice._alive())
        self.assertEqual(self.voice.status()["state"], "stopped")

    def test_new_model_must_be_pth(self):
        wrong = self.root / "wrong.onnx"
        wrong.touch()
        with self.assertRaises(ValueError):
            self.voice.import_model(wrong)


class LocalServerTests(unittest.TestCase):
    def test_private_server_and_model_inventory(self):
        # Isolate an existing installation. No sample audio, no model download.
        source = Path(__file__).resolve().parents[1] / "runtime" / "voice"
        if not source.is_dir():
            self.skipTest("VCClient not installed")
        try:
            tag = system_tag()
        except RuntimeError as exc:
            self.skipTest(str(exc))
        required = (
            tag + ("/vcclient-server.exe" if os.name == "nt" else "/vcclient-server"),
            "data/shared/hubert_base.pt",
            "data/shared/astraf0.pt",
        )
        if not all((source / key).is_file() for key in required):
            self.skipTest("VCClient and the two core weights must already be installed")
        with TemporaryDirectory() as tmp:
            voice = VoiceEngine(Path(tmp))
            for key in required:
                dest = voice.directory / key
                dest.parent.mkdir(parents=True, exist_ok=True)
                try:
                    os.link(source / key, dest)
                except OSError:
                    self.skipTest("Test volume does not support hard links")
            try:
                with patch("urllib.request.urlopen", side_effect=AssertionError("unexpected download")):
                    voice.prepare()
                self.assertEqual(voice.status()["state"], "stopped")
                self.assertTrue(voice.inventory()["samples"])
                status = voice._request("GET", "status")
                self.assertIsNone(status["input_device"])
                self.assertIsNone(status["output_device"])
                conn = http.client.HTTPConnection("127.0.0.1", voice._port, timeout=2)
                try:
                    conn.request("GET", "/api/v1/info")
                    self.assertEqual(conn.getresponse().status, 401)
                finally:
                    conn.close()
                # Simulate an abrupt UI exit by dropping the only writer, without
                # calling stop(), close() or terminate() on the child first.
                voice._proc.stdin.close()
                voice._proc.wait(timeout=5)
                with self.assertRaises(OSError):
                    socket.create_connection(("127.0.0.1", voice._port), timeout=1).close()
            finally:
                voice.close()
            self.assertFalse(voice._alive())


if __name__ == "__main__":
    unittest.main()
