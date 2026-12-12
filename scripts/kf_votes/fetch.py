"""Find and download the kommunfullmäktige protocols.

The city's "Nämndhandlingar" portal lists the meetings of a year
(``snNamnd=Kommunfullmäktige&snAr=<year>``); each meeting page links its
documents on www4.goteborg.se, among them the protocol
(``KF_protokoll_20251127.pdf``). The portal keeps session state in its URLs,
so a crawl starts at the landing page, reads the form's own action and the
page's ``<base href>``, and follows links with cookies.

Downloaded protocols are cached as ``<cache>/<meeting date>.pdf``.
``manifest.json`` (next to the outputs) records, per meeting, the protocol's
URL, file name, size, SHA-256 and retrieval time; it is what a build reads.
A cached file whose hash is not the manifest's is fetched again.

An update (``--update``) reads the listings of the current year (and of the
previous year in January) and visits the pages of meetings that have no
protocol in the manifest yet; ``--crawl-all`` visits every meeting from
FIRST_YEAR. Requests are at least HTTP_MIN_INTERVAL_SECONDS apart.
"""

from __future__ import annotations

import hashlib
import http.cookiejar
import json
import logging
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Callable

from .constants import (
    DOCUMENT_HOST,
    FIRST_YEAR,
    HTTP_ATTEMPTS,
    HTTP_MIN_INTERVAL_SECONDS,
    HTTP_RETRY_WAITS_SECONDS,
    HTTP_TIMEOUT_SECONDS,
    PORTAL_NAMND,
    PORTAL_URL,
    PROTOCOL_FILENAME,
    ROLE_MANIFEST,
    USER_AGENT,
)

LOGGER = logging.getLogger(__name__)
SCHEMA_VERSION = "1.0"


class FetchError(RuntimeError):
    pass


class PortalUnreachable(FetchError):
    """Every attempt failed without an answer from the server (connection
    refused or unreachable, timeout) or with HTTP 5xx/429: the portal is down,
    not changed. An HTTP 4xx or a page that cannot be read is a FetchError."""


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class Http:
    """GET with cookies, a minimum interval between requests and retries."""

    def __init__(self, *, sleep: Callable[[float], None] = time.sleep, monotonic: Callable[[], float] = time.monotonic):
        self._opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(http.cookiejar.CookieJar()))
        self._sleep, self._monotonic = sleep, monotonic
        self._last = None

    def get(self, url: str) -> tuple[str, bytes]:
        """(final URL, body)."""
        first = self._monotonic()
        for attempt in range(1, HTTP_ATTEMPTS + 1):
            if self._last is not None:
                wait = HTTP_MIN_INTERVAL_SECONDS - (self._monotonic() - self._last)
                if wait > 0:
                    self._sleep(wait)
            started = self._last = self._monotonic()
            request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            try:
                with self._opener.open(request, timeout=HTTP_TIMEOUT_SECONDS) as response:
                    return response.geturl(), response.read()
            except urllib.error.HTTPError as error:
                if error.code < 500 and error.code != 429:
                    raise FetchError(f"GET {url}: HTTP {error.code}") from error
                problem = f"HTTP {error.code}"
            except (urllib.error.URLError, TimeoutError, ConnectionError) as error:
                problem = _connection_problem(error, self._monotonic() - started)
            if attempt == HTTP_ATTEMPTS:
                total = self._monotonic() - first
                raise PortalUnreachable(f"GET {url}: {problem}; {attempt} attempts over {total:.0f} s")
            wait = HTTP_RETRY_WAITS_SECONDS[attempt - 1]
            LOGGER.warning("GET %s: %s; attempt %d of %d, retrying in %.0f s", url, problem, attempt, HTTP_ATTEMPTS, wait)
            self._sleep(wait)
        raise AssertionError("unreachable")


def _connection_problem(error: Exception, elapsed: float) -> str:
    """What went wrong, said plainly. A host with IPv4 and IPv6 addresses
    reports only its last address's error: on a runner without IPv6, an IPv4
    connection that never answered shows up as "Network is unreachable"
    after the whole timeout, so a failure that took the timeout is a timeout."""
    reason = getattr(error, "reason", error)
    if elapsed >= HTTP_TIMEOUT_SECONDS - 1:
        return f"no answer within {HTTP_TIMEOUT_SECONDS:.0f} s (last error: {reason})"
    return f"{reason} (after {elapsed:.1f} s)"


# --- the portal ------------------------------------------------------------------

_BASE = re.compile(r'<base\s+href="([^"]+)"', re.I)
_FORM = re.compile(r'<form[^>]*class="c-form"[^>]*action="([^"]+)"', re.I)
_MEETING = re.compile(r'<a[^>]*href="([^"]*)"[^>]*>\s*Sammanträde\s+(\d{4}-\d\d-\d\d)\s*</a>', re.I)
_PDF = re.compile(r'(https://www4\.goteborg\.se/[^"?#<>\s]*\$File/[^"?#<>\s]*\.pdf)', re.I)


def _html(body: bytes) -> str:
    return body.decode("utf-8", "replace").replace("&amp;", "&")


def _base(page: str, url: str) -> str:
    match = _BASE.search(page)
    return urllib.parse.urljoin(url, match.group(1)) if match else url


def filename_of(url: str) -> str:
    return urllib.parse.unquote(url.rsplit("/", 1)[1])


def protocol_links(pdf_urls: list[str]) -> list[str]:
    """The protocol among a meeting's documents, by file name."""
    return sorted({url for url in pdf_urls if PROTOCOL_FILENAME.match(filename_of(url))})


def list_meetings(http: Http, year: int) -> dict[str, str]:
    """{meeting date: meeting page URL} for one year."""
    url, body = http.get(PORTAL_URL)
    page = _html(body)
    form = _FORM.search(page)
    if not form:
        raise FetchError(f"no search form on {PORTAL_URL}")
    query = urllib.parse.urlencode({"snNamnd": PORTAL_NAMND, "snAr": str(year), "sitePage": "0"})
    listing_url = urllib.parse.urljoin(_base(page, url), form.group(1)) + "?" + query
    url, body = http.get(listing_url)
    listing = _html(body)
    base = _base(listing, url)
    return {when: urllib.parse.urljoin(base, href) for href, when in _MEETING.findall(listing)}


def meeting_documents(http: Http, meeting_url: str) -> list[str]:
    _, body = http.get(meeting_url)
    return sorted(set(_PDF.findall(_html(body))))


# --- the cache and manifest --------------------------------------------------------


@dataclass
class ProtocolStore:
    cache_dir: Path
    manifest_path: Path
    http_factory: Callable[[], Http] = Http
    protocols: dict[str, dict] = field(default_factory=dict)
    _http: Http | None = None

    def __post_init__(self) -> None:
        self.cache_dir, self.manifest_path = Path(self.cache_dir), Path(self.manifest_path)
        if self.manifest_path.is_file():
            manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            if manifest.get("role") != ROLE_MANIFEST:
                raise FetchError(f"{self.manifest_path}: not a {ROLE_MANIFEST}")
            self.protocols = dict(manifest.get("protocols", {}))

    @property
    def http(self) -> Http:
        if self._http is None:
            self._http = self.http_factory()
        return self._http

    def path(self, meeting: str) -> Path:
        return self.cache_dir / f"{meeting}.pdf"

    def _download(self, meeting: str, url: str) -> None:
        if not url.startswith(DOCUMENT_HOST):
            raise FetchError(f"{meeting}: protocol URL {url} is not on {DOCUMENT_HOST}")
        _, data = self.http.get(url)
        if not data.startswith(b"%PDF"):
            raise FetchError(f"{meeting}: {url} is not a PDF")
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        path = self.path(meeting)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_bytes(data)
        tmp.replace(path)
        digest = sha256_hex(data)
        previous = self.protocols.get(meeting)
        if previous and previous["url"] == url and previous["sha256"] == digest:
            return
        if previous and previous["sha256"] == digest:
            LOGGER.info("%s: same protocol at a new URL (%s)", meeting, filename_of(url))
        elif previous:
            LOGGER.warning("%s: protocol changed (%s -> %s)", meeting, previous["sha256"][:12], digest[:12])
        self.protocols[meeting] = {
            "url": url,
            "filename": filename_of(url),
            "bytes": len(data),
            "sha256": digest,
            "retrieved_at_utc": utc_now_iso(),
        }

    def _cached_ok(self, meeting: str) -> bool:
        path, record = self.path(meeting), self.protocols.get(meeting)
        return bool(record) and path.is_file() and sha256_hex(path.read_bytes()) == record["sha256"]

    def ensure_cached(self, *, offline: bool = False) -> None:
        """Every protocol in the manifest present in the cache with its hash."""
        for meeting, record in sorted(self.protocols.items()):
            if self._cached_ok(meeting):
                continue
            if offline:
                raise FetchError(f"{meeting}: {self.path(meeting)} missing or not the manifest's file (offline)")
            self._download(meeting, record["url"])

    def update(self, years: list[int], *, revisit_days: int = 0, today: date | None = None) -> list[str]:
        """Look for protocols of the meetings in ``years``; returns the meetings
        whose protocol was added or replaced. A meeting already in the manifest
        is revisited only if it is at most ``revisit_days`` old."""
        today = today or datetime.now(timezone.utc).date()
        before = {meeting: record["sha256"] for meeting, record in self.protocols.items()}
        for year in years:
            for meeting, url in sorted(list_meetings(self.http, year).items()):
                if date.fromisoformat(meeting) > today:
                    continue
                known = meeting in self.protocols
                if known and (today - date.fromisoformat(meeting)).days > revisit_days:
                    continue
                links = protocol_links(meeting_documents(self.http, url))
                if not links:
                    LOGGER.info("%s: no protocol published yet", meeting)
                    continue
                if len(links) > 1:
                    raise FetchError(f"{meeting}: more than one protocol: {[filename_of(u) for u in links]}")
                if known and self.protocols[meeting]["url"] == links[0] and self._cached_ok(meeting):
                    continue
                self._download(meeting, links[0])
        return sorted(m for m, r in self.protocols.items() if before.get(m) != r["sha256"])

    def write_manifest(self) -> None:
        payload = {
            "schema_version": SCHEMA_VERSION,
            "role": ROLE_MANIFEST,
            "portal": PORTAL_URL,
            "protocols": dict(sorted(self.protocols.items())),
        }
        text = json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=1) + "\n"
        if self.manifest_path.is_file() and self.manifest_path.read_text(encoding="utf-8") == text:
            return
        self.manifest_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.manifest_path.with_name(self.manifest_path.name + ".tmp")
        tmp.write_text(text, encoding="utf-8")
        tmp.replace(self.manifest_path)


def years_to_update(today: date) -> list[int]:
    """The current year's listing, and in January also the previous year's
    (a December meeting's protocol is published in January)."""
    years = [today.year - 1, today.year] if today.month == 1 else [today.year]
    return [year for year in years if year >= FIRST_YEAR]


def all_years(today: date) -> list[int]:
    return list(range(FIRST_YEAR, today.year + 1))
