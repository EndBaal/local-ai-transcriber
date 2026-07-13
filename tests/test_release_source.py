from __future__ import annotations

import json
import urllib.error
from pathlib import Path
from unittest import TestCase
from unittest.mock import Mock, patch

from tests.helpers import WorkspaceTempDir
from transcriber_app.release_source import (
    GitHubReleaseSource,
    HttpStatusError,
    HttpsTransport,
    NoStableReleaseError,
    ReleaseSourceError,
)


class FakeTransport:
    def __init__(self, payload: object) -> None:
        self.payload = payload
        self.calls = []

    def get_bytes(self, url, *, maximum, headers):
        self.calls.append((url, maximum, headers))
        return json.dumps(self.payload).encode()


class FakeResponse:
    status = 200

    def __init__(self, body: bytes, *, content_length: int | None = None) -> None:
        self.body = body
        self.offset = 0
        self.headers = {}
        if content_length is not None:
            self.headers["Content-Length"] = str(content_length)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return None

    def read(self, size=-1):
        if size < 0:
            size = len(self.body) - self.offset
        chunk = self.body[self.offset : self.offset + size]
        self.offset += len(chunk)
        return chunk


def release_payload(**changes):
    repo = "trusted/project"
    tag = "v0.4.0"
    assets = [
        {
            "name": "update-manifest.json",
            "size": 100,
            "browser_download_url": f"https://github.com/{repo}/releases/download/{tag}/update-manifest.json",
        },
        {
            "name": "update-manifest.json.sig",
            "size": 89,
            "browser_download_url": f"https://github.com/{repo}/releases/download/{tag}/update-manifest.json.sig",
        },
        {
            "name": "app.zip",
            "size": 123,
            "browser_download_url": f"https://github.com/{repo}/releases/download/{tag}/app.zip",
        },
    ]
    value = {"draft": False, "prerelease": False, "tag_name": tag, "assets": assets}
    value.update(changes)
    return value


class GitHubReleaseSourceTests(TestCase):
    def test_latest_stable_parses_explicit_assets_and_headers(self) -> None:
        transport = FakeTransport(release_payload())
        source = GitHubReleaseSource("trusted/project", transport=transport)
        release = source.latest_stable()
        self.assertEqual(release.tag_name, "v0.4.0")
        self.assertEqual(release.require_asset("app.zip").size, 123)
        self.assertIn("User-Agent", transport.calls[0][2])

    def test_missing_and_duplicate_manifest_assets_are_rejected(self) -> None:
        missing = release_payload()
        missing["assets"] = missing["assets"][1:]
        with self.assertRaisesRegex(ReleaseSourceError, "fehlt"):
            GitHubReleaseSource("trusted/project", transport=FakeTransport(missing)).latest_stable()

        duplicate = release_payload()
        duplicate["assets"].append(dict(duplicate["assets"][0]))
        with self.assertRaisesRegex(ReleaseSourceError, "Doppeltes"):
            GitHubReleaseSource("trusted/project", transport=FakeTransport(duplicate)).latest_stable()

    def test_drafts_prereleases_and_foreign_hosts_are_rejected(self) -> None:
        for changes in ({"draft": True}, {"prerelease": True}):
            with self.subTest(changes=changes), self.assertRaisesRegex(ReleaseSourceError, "stabiles"):
                GitHubReleaseSource(
                    "trusted/project", transport=FakeTransport(release_payload(**changes))
                ).latest_stable()
        foreign = release_payload()
        foreign["assets"][0]["browser_download_url"] = "https://example.com/file"
        with self.assertRaisesRegex(ReleaseSourceError, "nicht erlaubte"):
            GitHubReleaseSource("trusted/project", transport=FakeTransport(foreign)).latest_stable()

    def test_repository_must_be_fixed_owner_and_name(self) -> None:
        for value in ("", "owner", "../repo", "https://github.com/a/b"):
            with self.subTest(value=value), self.assertRaises(ReleaseSourceError):
                GitHubReleaseSource(value)

    def test_missing_latest_release_is_distinct_from_network_failure(self) -> None:
        transport = Mock()
        transport.get_bytes.side_effect = HttpStatusError(404)
        source = GitHubReleaseSource("trusted/project", transport=transport)

        with self.assertRaisesRegex(NoStableReleaseError, "noch kein"):
            source.latest_stable()

        transport.get_bytes.side_effect = HttpStatusError(503)
        with self.assertRaises(HttpStatusError) as caught:
            source.latest_stable()
        self.assertEqual(caught.exception.status_code, 503)


class HttpsTransportTests(TestCase):
    def test_get_bytes_enforces_body_and_declared_limits(self) -> None:
        transport = HttpsTransport()
        transport._opener = Mock()
        transport._opener.open.return_value = FakeResponse(b"hello", content_length=5)
        self.assertEqual(
            transport.get_bytes("https://api.github.com/x", maximum=5, headers={}), b"hello"
        )
        transport._opener.open.return_value = FakeResponse(b"123456")
        with self.assertRaisesRegex(ReleaseSourceError, "zu gross"):
            transport.get_bytes("https://api.github.com/x", maximum=5, headers={})
        transport._opener.open.return_value = FakeResponse(b"x", content_length=6)
        with self.assertRaisesRegex(ReleaseSourceError, "zu gross"):
            transport.get_bytes("https://api.github.com/x", maximum=5, headers={})

    def test_download_streams_exact_size_and_reports_progress(self) -> None:
        with WorkspaceTempDir("transport") as root:
            transport = HttpsTransport()
            transport._opener = Mock()
            transport._opener.open.return_value = FakeResponse(b"payload", content_length=7)
            progress = []
            target = root / "file.partial"
            transport.download(
                "https://github.com/x", destination=target, expected_size=7, headers={},
                progress=lambda current, total: progress.append((current, total)),
            )
            self.assertEqual(target.read_bytes(), b"payload")
            self.assertEqual(progress[-1], (7, 7))

    def test_download_rejects_declared_mismatch_oversize_and_truncation(self) -> None:
        with WorkspaceTempDir("bad_transport") as root:
            transport = HttpsTransport()
            transport._opener = Mock()
            cases = [
                (FakeResponse(b"abc", content_length=4), 3, "gemeldete"),
                (FakeResponse(b"abcd"), 3, "groesser"),
                (FakeResponse(b"ab"), 3, "unvollstaendig"),
            ]
            for index, (response, expected, message) in enumerate(cases):
                with self.subTest(message=message):
                    transport._opener.open.return_value = response
                    with self.assertRaisesRegex(ReleaseSourceError, message):
                        transport.download(
                            "https://github.com/x", destination=root / f"{index}.part",
                            expected_size=expected, headers={},
                        )

    def test_network_errors_are_mapped(self) -> None:
        transport = HttpsTransport()
        transport._opener = Mock()
        transport._opener.open.side_effect = OSError("offline")
        with self.assertRaisesRegex(ReleaseSourceError, "nicht erreicht"):
            transport.get_bytes("https://api.github.com/x", maximum=10, headers={})

    def test_http_error_preserves_status_instead_of_reporting_network_outage(self) -> None:
        transport = HttpsTransport()
        transport._opener = Mock()
        transport._opener.open.side_effect = urllib.error.HTTPError(
            "https://api.github.com/x", 404, "Not Found", {}, None
        )
        with self.assertRaises(HttpStatusError) as caught:
            transport.get_bytes("https://api.github.com/x", maximum=10, headers={})
        self.assertEqual(caught.exception.status_code, 404)
        self.assertNotIn("nicht erreicht", str(caught.exception))
