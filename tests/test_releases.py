"""Offline checks with GitHub-shaped release metadata and disposable installers."""

from dataclasses import replace
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request

from studio import releases as updates

WINDOWS = "AI-YingXiang-Windows-x64-Setup.exe"
MAC = "AI-YingXiang-macOS-arm64.pkg"
BASE = "https://github.com/eddyking2007/AI-YingXiang/releases/download/v0.10.0/"
CDN = "https://release-assets.githubusercontent.com/github-production-release-asset/123/file?sig=123"
PAYLOAD = b"installer" * 35000
SHA = sha256(PAYLOAD).hexdigest()


def asset(name):
    return dict(name=name, state="uploaded", size=len(PAYLOAD), digest="sha256:" + SHA,
                browser_download_url=BASE + name)


class Response(BytesIO):
    status = 200

    def __init__(self, body, url=CDN, **headers):
        super().__init__(body)
        self.url = url
        self.headers = headers

    def geturl(self):
        return self.url


class ReleaseTests(TestCase):
    def setUp(self):
        self.open = self.enterContext(patch("studio.releases.build_opener")).return_value.open
        self.mac = asset(MAC)
        self.data = dict(draft=False, prerelease=False, tag_name="v0.10.0",
                         assets=[asset("SHA256SUMS.txt"), asset(WINDOWS), self.mac])

    def latest(self, system="darwin", machine="arm64", version="0.9.9"):
        self.open.return_value = Response(json.dumps(self.data).encode(), updates._API)
        return updates.check_latest(version, platform_name=system, machine=machine)

    def test_specific_assets_numeric_version_and_public_request(self):
        self.assertEqual(self.latest(), updates.Release("0.10.0", MAC, BASE + MAC, len(PAYLOAD), SHA))
        self.assertEqual(self.latest("win32", "AMD64").name, WINDOWS)
        self.assertEqual(self.latest("win32", "x86_64").name, WINDOWS)
        request = self.open.call_args.args[0]
        self.assertEqual(request.full_url, "https://api.github.com/repos/eddyking2007/AI-YingXiang/releases/latest")
        self.assertIsNone(request.data)
        self.assertEqual(dict(request.header_items()), {"User-agent": "AI-YingXiang",
                                                         "Accept": "application/vnd.github+json"})
        self.assertGreater(self.open.call_args.kwargs["timeout"], 0)

    def test_no_downgrade_or_unstable_tag(self):
        for current in ("0.10.0", "0.10.1", "1.0.0"):
            self.assertIsNone(self.latest(version=current))
        for field in ("draft", "prerelease"):
            self.data[field] = True
            self.assertIsNone(self.latest())
            self.data[field] = False
        for tag in (None, "1.0.0", "v1", "v1.0", "v01.0.0", "v1.0.0-rc.1", "v1.0.0+dev",
                    "v1.0.0\n", "v１.0.0", "v1.0.0/../", "v1.0.0.0"):
            with self.subTest(tag=tag):
                self.data["tag_name"] = tag
                self.assertIsNone(self.latest())

    def test_no_guessing_on_unsupported_system_or_invalid_current_version(self):
        for system, machine in [("darwin", "x86_64"), ("linux", "arm64"), ("win32", "ARM64"),
                                ("win32", "i386")]:
            with self.assertRaises(updates.ReleaseError):
                self.latest(system, machine)
        with self.assertRaises(updates.ReleaseError):
            self.latest(version="unknown")
        self.open.assert_not_called()

    def test_no_release_rate_limit_and_unreachable(self):
        self.open.side_effect = HTTPError(updates._API, 404, "", {}, None)
        self.assertIsNone(self.latest())
        self.open.side_effect = HTTPError(updates._API, 403, "", {}, None)
        with self.assertRaisesRegex(updates.ReleaseError, "限制"):
            self.latest()
        self.open.side_effect = TimeoutError("raw text")
        with self.assertRaisesRegex(updates.ReleaseError, "网络"):
            self.latest()

    def test_missing_or_corrupt_metadata(self):
        for raw in (b"bad json", b"[]", b"{}", b" " * (updates._MAX_METADATA + 1)):
            self.open.return_value = Response(raw, updates._API)
            with self.assertRaises(updates.ReleaseError):
                updates.check_latest("0.9.9", platform_name="darwin", machine="arm64")

    def test_missing_duplicate_pending_or_tampered_asset(self):
        for key, values in {
            "name": ["../" + MAC, MAC + ".zip", MAC.lower()],
            "state": ["new", None],
            "size": [None, 0, -1, 1.5, True, updates._MAX_PACKAGE + 1],
            "digest": [None, "", SHA, "md5:" + SHA, "sha256:bad", "sha256:" + "0" * 65],
            "browser_download_url": ["https://mirror.invalid/" + MAC, BASE + WINDOWS, BASE + MAC + "?x",
                                     BASE.replace("v0.10.0", "v0.9.9") + MAC, BASE.replace("https", "http") + MAC],
        }.items():
            for value in values:
                with self.subTest(key=key, value=value), patch.dict(self.mac, {key: value}):
                    with self.assertRaises(updates.ReleaseError):
                        self.latest()
        self.data["assets"].append(asset(MAC))
        with self.assertRaises(updates.ReleaseError):
            self.latest()

    def test_redirects_checked_before_following_each_hop(self):
        redirect = updates._Redirects().redirect_request
        request = Request(BASE + WINDOWS)
        new = redirect(request, None, 302, "", {}, CDN)
        self.assertEqual(new.full_url, CDN)
        for target in ("http://objects.githubusercontent.com/file", "https://github.com/different/asset",
                       "https://objects.githubusercontent.com.evil.test/", "https://objects.githubusercontent.com@evil.test/",
                       "https://objects.githubusercontent.com:6543/file", "file:///tmp/test"):
            with self.subTest(target=target), self.assertRaises(updates.ReleaseError):
                redirect(new, None, 302, "", {}, target)
        with self.assertRaises(updates.ReleaseError):
            redirect(Request(updates._API), None, 302, "", {}, CDN)


class DownloadTests(TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch("studio.releases.sys.platform", "win32"))
        self.enterContext(patch("studio.releases.platform.machine", return_value="AMD64"))
        self.open = self.enterContext(patch("studio.releases.build_opener")).return_value.open
        self.release = updates.Release("0.10.0", WINDOWS, BASE + WINDOWS, len(PAYLOAD), SHA)
        self.kept = self.folder / WINDOWS
        self.kept.write_bytes(b"existing")
        self.progress = []

    def fetch(self, cancelled=lambda: False):
        return updates.download(self.release, self.folder, self.progress.append, cancelled)

    def assert_clean(self):
        self.assertEqual(list(self.folder.iterdir()), [self.kept])
        self.assertEqual(self.kept.read_bytes(), b"existing")
        self.assertNotIn(100, self.progress)

    def test_verified_download_and_distinct_destination(self):
        self.open.return_value = Response(PAYLOAD, **{"Content-Length": str(len(PAYLOAD))})
        path = self.fetch()
        self.assertEqual(path.read_bytes(), PAYLOAD)
        self.assertEqual(path.name, WINDOWS)
        self.assertEqual(path.parent.parent, self.folder)
        self.assertEqual(list(path.parent.iterdir()), [path])
        self.assertEqual(self.kept.read_bytes(), b"existing")
        self.assertEqual(self.progress, sorted(set(self.progress)))
        self.assertTrue(all(type(i) is int for i in self.progress))
        self.assertEqual((self.progress[0], self.progress[-1]), (0, 100))
        self.assertEqual(self.open.call_args.args[0].full_url, BASE + WINDOWS)

    def test_hash_size_host_http_and_network_errors_remove_partial(self):
        for response in (Response(PAYLOAD[:-1]), Response(PAYLOAD + b"!"), Response(b"x" * len(PAYLOAD)),
                         Response(PAYLOAD, "https://mirror.invalid/file"),
                         Response(PAYLOAD, **{"Content-Length": "1"})):
            self.open.return_value = response
            with self.assertRaises(updates.ReleaseError):
                self.fetch()
            self.assert_clean()
        for failure in (HTTPError(BASE + WINDOWS, 404, "", {}, None), TimeoutError()):
            self.open.side_effect = failure
            with self.assertRaises(updates.ReleaseError):
                self.fetch()
            self.assert_clean()

    def test_cancel_before_or_during_download(self):
        with self.assertRaises(InterruptedError):
            self.fetch(lambda: True)
        self.open.assert_not_called()
        self.open.return_value = Response(PAYLOAD)
        with self.assertRaises(InterruptedError):
            self.fetch(lambda: len(self.progress) >= 2)
        self.assert_clean()

    def test_revalidate_before_network_or_file_access(self):
        for changes in [dict(url="https://evil.test/"), dict(name="../bad"),
                        dict(name=MAC, url=BASE + MAC), dict(size=0), dict(sha256="")]:
            with self.assertRaises(updates.ReleaseError):
                updates.download(replace(self.release, **changes), self.folder, self.progress.append, lambda: False)
        self.open.assert_not_called()
        self.assert_clean()
