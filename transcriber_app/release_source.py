from __future__ import annotations

import json
import re
import ssl
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Callable, Mapping
from urllib.parse import urlparse

from .update_manifest import MANIFEST_NAME, SIGNATURE_NAME, UpdateValidationError


_REPOSITORY_RE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
_ALLOWED_DOWNLOAD_HOSTS = {"github.com"}
_ALLOWED_REDIRECT_HOSTS = {
    "api.github.com",
    "github.com",
    "release-assets.githubusercontent.com",
    "objects.githubusercontent.com",
}
MAX_API_BYTES = 1024 * 1024


class ReleaseSourceError(RuntimeError):
    pass


class HttpStatusError(ReleaseSourceError):
    def __init__(self, status_code: int) -> None:
        self.status_code = status_code
        super().__init__(f"GitHub antwortete mit HTTP-Status {status_code}.")


class NoStableReleaseError(ReleaseSourceError):
    pass


class _SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        parsed = urlparse(newurl)
        if parsed.scheme != "https" or parsed.hostname not in _ALLOWED_REDIRECT_HOSTS:
            raise ReleaseSourceError("GitHub-Weiterleitung auf eine nicht erlaubte Adresse.")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


@dataclass(frozen=True)
class ReleaseAsset:
    name: str
    url: str
    size: int


@dataclass(frozen=True)
class GitHubRelease:
    tag_name: str
    assets: Mapping[str, ReleaseAsset]

    def require_asset(self, name: str) -> ReleaseAsset:
        try:
            return self.assets[name]
        except KeyError as exc:
            raise ReleaseSourceError(f"Release-Asset fehlt: {name}") from exc


def _validate_download_url(url: str, repository: str, tag_name: str) -> None:
    parsed = urlparse(url)
    if parsed.scheme != "https" or parsed.hostname not in _ALLOWED_DOWNLOAD_HOSTS:
        raise ReleaseSourceError("GitHub lieferte eine nicht erlaubte Downloadadresse.")
    expected_prefix = f"/{repository}/releases/download/{tag_name}/"
    if not parsed.path.startswith(expected_prefix) or parsed.query or parsed.fragment:
        raise ReleaseSourceError("GitHub lieferte eine unerwartete Release-Adresse.")


class HttpsTransport:
    def __init__(self, *, timeout: float = 30.0) -> None:
        self.timeout = timeout
        self._context = ssl.create_default_context()
        self._opener = urllib.request.build_opener(
            _SafeRedirectHandler(), urllib.request.HTTPSHandler(context=self._context)
        )

    def get_bytes(self, url: str, *, maximum: int, headers: Mapping[str, str]) -> bytes:
        request = urllib.request.Request(url, headers=dict(headers), method="GET")
        try:
            with self._opener.open(request, timeout=self.timeout) as response:
                if response.status != 200:
                    raise HttpStatusError(response.status)
                declared = response.headers.get("Content-Length")
                if declared and int(declared) > maximum:
                    raise ReleaseSourceError("Die Serverantwort ist zu gross.")
                body = response.read(maximum + 1)
        except urllib.error.HTTPError as exc:
            raise HttpStatusError(exc.code) from exc
        except (urllib.error.URLError, OSError, ValueError) as exc:
            raise ReleaseSourceError(f"GitHub konnte nicht erreicht werden: {exc}") from exc
        if len(body) > maximum:
            raise ReleaseSourceError("Die Serverantwort ist zu gross.")
        return body

    def download(
        self,
        url: str,
        *,
        destination,
        expected_size: int,
        headers: Mapping[str, str],
        progress: Callable[[int, int], None] | None = None,
    ) -> None:
        request = urllib.request.Request(url, headers=dict(headers), method="GET")
        received = 0
        try:
            with self._opener.open(request, timeout=self.timeout) as response:
                if response.status != 200:
                    raise HttpStatusError(response.status)
                declared = response.headers.get("Content-Length")
                if declared and int(declared) != expected_size:
                    raise ReleaseSourceError("Die gemeldete Downloadgroesse stimmt nicht.")
                with destination.open("wb") as output:
                    while True:
                        chunk = response.read(1024 * 1024)
                        if not chunk:
                            break
                        received += len(chunk)
                        if received > expected_size:
                            raise ReleaseSourceError("Der Download ist groesser als angekuendigt.")
                        output.write(chunk)
                        if progress:
                            progress(received, expected_size)
        except urllib.error.HTTPError as exc:
            raise HttpStatusError(exc.code) from exc
        except (urllib.error.URLError, OSError, ValueError) as exc:
            raise ReleaseSourceError(f"Update-Download fehlgeschlagen: {exc}") from exc
        if received != expected_size:
            raise ReleaseSourceError("Der Update-Download ist unvollstaendig.")


class GitHubReleaseSource:
    def __init__(self, repository: str, *, transport: HttpsTransport | None = None) -> None:
        if (
            not _REPOSITORY_RE.fullmatch(repository)
            or any(part in {".", ".."} for part in repository.split("/"))
        ):
            raise ReleaseSourceError("Die verbindliche GitHub-Releasequelle ist nicht konfiguriert.")
        self.repository = repository
        self.transport = transport or HttpsTransport()
        self.headers = {
            "Accept": "application/vnd.github+json",
            "User-Agent": "LocalAITranscriber-Updater/1",
            "X-GitHub-Api-Version": "2022-11-28",
        }

    def latest_stable(self) -> GitHubRelease:
        url = f"https://api.github.com/repos/{self.repository}/releases/latest"
        try:
            raw = self.transport.get_bytes(url, maximum=MAX_API_BYTES, headers=self.headers)
        except HttpStatusError as exc:
            if exc.status_code == 404:
                raise NoStableReleaseError(
                    "GitHub enthaelt noch kein veroeffentlichtes stabiles Release."
                ) from exc
            raise
        try:
            data = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ReleaseSourceError("GitHub lieferte ungueltige Release-Metadaten.") from exc
        if not isinstance(data, dict) or data.get("draft") is not False or data.get("prerelease") is not False:
            raise ReleaseSourceError("GitHub lieferte kein stabiles Release.")
        tag_name = data.get("tag_name")
        raw_assets = data.get("assets")
        if not isinstance(tag_name, str) or not tag_name or not isinstance(raw_assets, list):
            raise ReleaseSourceError("GitHub-Release-Metadaten sind unvollstaendig.")
        assets: dict[str, ReleaseAsset] = {}
        for item in raw_assets:
            if not isinstance(item, dict):
                raise ReleaseSourceError("Ein GitHub-Release-Asset ist ungueltig.")
            name, asset_url, size = item.get("name"), item.get("browser_download_url"), item.get("size")
            if not isinstance(name, str) or not isinstance(asset_url, str):
                raise ReleaseSourceError("Ein GitHub-Release-Asset ist unvollstaendig.")
            if isinstance(size, bool) or not isinstance(size, int) or size < 0:
                raise ReleaseSourceError("Ein GitHub-Release-Asset besitzt keine gueltige Groesse.")
            if name in assets:
                raise ReleaseSourceError(f"Doppeltes GitHub-Release-Asset: {name}")
            _validate_download_url(asset_url, self.repository, tag_name)
            assets[name] = ReleaseAsset(name=name, url=asset_url, size=size)
        release = GitHubRelease(tag_name=tag_name, assets=assets)
        release.require_asset(MANIFEST_NAME)
        release.require_asset(SIGNATURE_NAME)
        return release

    def fetch_small_asset(self, asset: ReleaseAsset, *, maximum: int) -> bytes:
        if asset.size > maximum:
            raise ReleaseSourceError(f"Release-Asset ist zu gross: {asset.name}")
        body = self.transport.get_bytes(asset.url, maximum=maximum, headers=self.headers)
        if len(body) != asset.size:
            raise ReleaseSourceError(f"Release-Asset besitzt eine unerwartete Groesse: {asset.name}")
        return body
