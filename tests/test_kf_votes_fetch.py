"""Finding and caching the protocols, against a fake portal (no network)."""

from __future__ import annotations

import hashlib
import io
import json
import tempfile
import unittest
import urllib.error
from datetime import date
from pathlib import Path

from scripts.kf_votes.constants import HTTP_ATTEMPTS, HTTP_RETRY_WAITS_SECONDS, HTTP_TIMEOUT_SECONDS, PORTAL_URL
from scripts.kf_votes.fetch import (
    FetchError,
    Http,
    PortalUnreachable,
    ProtocolStore,
    list_meetings,
    protocol_links,
    years_to_update,
)

DOCS = "https://www4.goteborg.se/prod/Intraservice/Namndhandlingar/samrumportal.nsf"
LANDING = """<html><head><base href="https://goteborg.se/wps/portal/start/x/!ut/p/z1/abc/"></head>
<form class="c-form" action="p0/IZ7_SEARCH=CZ6_X/">"""
LISTING = """<base href="https://goteborg.se/wps/portal/start/x/!ut/p/z1/def/">
<a href="?meeting=1">Sammanträde 2026-11-26</a> <a href="?meeting=2">
  Sammanträde 2026-12-10 </a> <a href="?meeting=3">Sammanträde 2027-01-28</a>"""
MEETING_1 = f"""<a href="{DOCS}/A1/$File/Snabbprotokoll_20261126.pdf?open">s</a>
<a href="{DOCS}/A2/$File/KF_protokoll_20261126_.signerad.pub.pdf">p</a>
<a href="{DOCS}/A3/$File/Protokoll_20261126_omedelbar_justering.signerad.pub.pdf">oj</a>"""
MEETING_2 = f"""<a href="{DOCS}/B1/$File/Handling_2026_nr_1.pdf">h</a>"""
PDF = b"%PDF-1.7 protocol"


class FakeHttp:
    def __init__(self, pages: dict[str, bytes]):
        self.pages, self.requests = pages, []

    def get(self, url: str) -> tuple[str, bytes]:
        self.requests.append(url)
        for prefix, body in self.pages.items():
            if url.startswith(prefix):
                return url, body
        raise FetchError(f"GET {url}: HTTP 404")


def portal() -> FakeHttp:
    return FakeHttp(
        {
            PORTAL_URL: LANDING.encode(),
            "https://goteborg.se/wps/portal/start/x/!ut/p/z1/abc/p0/IZ7_SEARCH=CZ6_X/?snNamnd=Kommunfullm": LISTING.encode(),
            "https://goteborg.se/wps/portal/start/x/!ut/p/z1/def/?meeting=1": MEETING_1.encode(),
            "https://goteborg.se/wps/portal/start/x/!ut/p/z1/def/?meeting=2": MEETING_2.encode(),
            "https://goteborg.se/wps/portal/start/x/!ut/p/z1/def/?meeting=3": b"",
            f"{DOCS}/A2/": PDF,
        }
    )


class PortalTests(unittest.TestCase):
    def test_listing_follows_the_form_and_base(self) -> None:
        meetings = list_meetings(portal(), 2026)
        self.assertEqual(sorted(meetings), ["2026-11-26", "2026-12-10", "2027-01-28"])
        self.assertTrue(meetings["2026-11-26"].endswith("/def/?meeting=1"))

    def test_protocol_is_picked_by_file_name(self) -> None:
        urls = [f"{DOCS}/{x}" for x in ("A/$File/Snabbprotokoll_20261126.pdf", "B/$File/KF_protokoll_20261126_.signerad.pub.pdf",
                                        "C/$File/Protokoll_20261126_omedelbar_justering.pdf", "D/$File/KF_Protokoll_20230608.pdf",
                                        "E/$File/Yttrandeprotokoll_KF_20251127.pdf")]
        self.assertEqual([u.split("/")[-3] for u in protocol_links(urls)], ["B", "D"])

    def test_years_to_update(self) -> None:
        self.assertEqual(years_to_update(date(2026, 12, 10)), [2026])
        self.assertEqual(years_to_update(date(2027, 1, 5)), [2026, 2027])


class StoreTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.cache, self.manifest = root / "cache", root / "out" / "manifest.json"
        self.http = portal()

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def store(self) -> ProtocolStore:
        return ProtocolStore(self.cache, self.manifest, http_factory=lambda: self.http)

    def test_update_downloads_new_protocols_once(self) -> None:
        store = self.store()
        changed = store.update([2026], revisit_days=45, today=date(2026, 12, 10))
        self.assertEqual(changed, ["2026-11-26"])  # 12-10 has no protocol yet; 2027 is in the future
        record = store.protocols["2026-11-26"]
        self.assertEqual(record["filename"], "KF_protokoll_20261126_.signerad.pub.pdf")
        self.assertEqual(record["sha256"], hashlib.sha256(PDF).hexdigest())
        self.assertEqual((self.cache / "2026-11-26.pdf").read_bytes(), PDF)
        store.write_manifest()
        manifest = json.loads(self.manifest.read_text(encoding="utf-8"))
        self.assertEqual(manifest["role"], "kf_votes_source_manifest")

        # A later run: the known meeting is older than revisit_days and not visited again.
        self.http.requests.clear()
        again = self.store()
        self.assertEqual(again.update([2026], revisit_days=45, today=date(2027, 2, 1)), [])
        self.assertFalse(any("meeting=1" in url or "/A2/" in url for url in self.http.requests))

    def test_missing_cache_is_downloaded_and_offline_refuses(self) -> None:
        store = self.store()
        store.update([2026], today=date(2026, 12, 10))
        store.write_manifest()
        (self.cache / "2026-11-26.pdf").unlink()
        with self.assertRaisesRegex(FetchError, "offline"):
            self.store().ensure_cached(offline=True)
        fresh = self.store()
        fresh.ensure_cached()
        self.assertEqual((self.cache / "2026-11-26.pdf").read_bytes(), PDF)
        self.assertEqual(fresh.protocols, store.protocols)

    def test_a_moved_but_identical_protocol_is_not_a_change(self) -> None:
        store = self.store()
        store.protocols["2026-11-26"] = {
            "url": f"{DOCS}/OLD/$File/KF_protokoll_20261126_.signerad.pub.pdf", "filename": "KF_protokoll_20261126_.signerad.pub.pdf",
            "bytes": len(PDF), "sha256": hashlib.sha256(PDF).hexdigest(), "retrieved_at_utc": "2026-12-10T00:00:00Z",
        }
        with self.assertNoLogs("scripts.kf_votes.fetch", "WARNING"):
            changed = store.update([2026], revisit_days=45, today=date(2026, 12, 11))
        self.assertEqual(changed, [])
        self.assertEqual(store.protocols["2026-11-26"]["url"], f"{DOCS}/A2/$File/KF_protokoll_20261126_.signerad.pub.pdf")

    def test_two_protocols_for_one_meeting_fail(self) -> None:
        self.http.pages["https://goteborg.se/wps/portal/start/x/!ut/p/z1/def/?meeting=1"] = (
            MEETING_1 + f'<a href="{DOCS}/A9/$File/KF_protokoll_20261126.pdf">p2</a>'
        ).encode()
        with self.assertRaisesRegex(FetchError, "more than one protocol"):
            self.store().update([2026], today=date(2026, 12, 10))

    def test_not_a_pdf_fails(self) -> None:
        self.http.pages[f"{DOCS}/A2/"] = b"<html>error</html>"
        with self.assertRaisesRegex(FetchError, "not a PDF"):
            self.store().update([2026], today=date(2026, 12, 10))



class FakeClock:
    def __init__(self) -> None:
        self.now, self.sleeps = 1000.0, []

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


class FakeOpener:
    """Plays ``outcomes`` in turn: bytes is a 200 response, an exception is
    raised after ``elapsed`` seconds of the clock."""

    def __init__(self, clock: FakeClock, outcomes: list) -> None:
        self.clock, self.outcomes, self.calls = clock, list(outcomes), 0

    def open(self, request, timeout):
        self.calls += 1
        assert timeout == HTTP_TIMEOUT_SECONDS
        outcome, elapsed = self.outcomes.pop(0)
        self.clock.now += elapsed
        if isinstance(outcome, BaseException):
            raise outcome
        return _Response(request.full_url, outcome)


class _Response(io.BytesIO):
    def __init__(self, url: str, body: bytes) -> None:
        super().__init__(body)
        self._url = url

    def geturl(self) -> str:
        return self._url


def http_with(outcomes: list) -> tuple[Http, FakeClock, FakeOpener]:
    clock = FakeClock()
    http = Http(sleep=clock.sleep, monotonic=clock.monotonic)
    http._opener = opener = FakeOpener(clock, outcomes)
    return http, clock, opener


# What the 2026-12-11 23:20 UTC run saw: the IPv4 address gave no answer for
# the whole timeout, then the IPv6 address failed at once (no IPv6 on the
# runner), and only that last error was reported.
UNREACHABLE = urllib.error.URLError(OSError(101, "Network is unreachable"))


class HttpRetryTests(unittest.TestCase):
    def test_an_outage_is_ridden_out(self) -> None:
        http, clock, opener = http_with([(UNREACHABLE, HTTP_TIMEOUT_SECONDS), (UNREACHABLE, HTTP_TIMEOUT_SECONDS), (b"ok", 0.2)])
        with self.assertLogs("scripts.kf_votes.fetch", "WARNING") as logs:
            self.assertEqual(http.get(PORTAL_URL), (PORTAL_URL, b"ok"))
        self.assertEqual(opener.calls, 3)
        self.assertEqual(clock.sleeps, list(HTTP_RETRY_WAITS_SECONDS[:2]))
        self.assertIn(f"no answer within {HTTP_TIMEOUT_SECONDS:.0f} s (last error: [Errno 101] Network is unreachable)", logs.output[0])
        self.assertIn(f"attempt 1 of {HTTP_ATTEMPTS}, retrying in 60 s", logs.output[0])

    def test_a_portal_that_stays_down_is_unreachable(self) -> None:
        http, clock, opener = http_with([(UNREACHABLE, HTTP_TIMEOUT_SECONDS)] * HTTP_ATTEMPTS)
        with self.assertLogs("scripts.kf_votes.fetch", "WARNING"):
            with self.assertRaises(PortalUnreachable) as caught:
                http.get(PORTAL_URL)
        self.assertEqual(opener.calls, HTTP_ATTEMPTS)
        self.assertEqual(clock.sleeps, list(HTTP_RETRY_WAITS_SECONDS))
        waited = sum(HTTP_RETRY_WAITS_SECONDS) + HTTP_ATTEMPTS * HTTP_TIMEOUT_SECONDS
        self.assertIn(f"no answer within {HTTP_TIMEOUT_SECONDS:.0f} s", str(caught.exception))
        self.assertIn(f"{HTTP_ATTEMPTS} attempts over {waited:.0f} s", str(caught.exception))
        self.assertGreaterEqual(sum(HTTP_RETRY_WAITS_SECONDS), 20 * 60)

    def test_a_quick_refusal_is_named_as_such(self) -> None:
        refused = urllib.error.URLError(ConnectionRefusedError(111, "Connection refused"))
        http, _, _ = http_with([(refused, 0.05)] * HTTP_ATTEMPTS)
        with self.assertLogs("scripts.kf_votes.fetch", "WARNING"):
            with self.assertRaisesRegex(PortalUnreachable, r"Connection refused \(after 0\.1 s\)"):
                http.get(PORTAL_URL)

    def test_server_errors_are_retried(self) -> None:
        busy = urllib.error.HTTPError(PORTAL_URL, 503, "Service Unavailable", {}, None)
        http, clock, _ = http_with([(busy, 0.1), (b"ok", 0.1)])
        with self.assertLogs("scripts.kf_votes.fetch", "WARNING"):
            self.assertEqual(http.get(PORTAL_URL)[1], b"ok")
        self.assertEqual(clock.sleeps, [HTTP_RETRY_WAITS_SECONDS[0]])

    def test_a_missing_page_is_not_an_outage(self) -> None:
        missing = urllib.error.HTTPError(PORTAL_URL, 404, "Not Found", {}, None)
        http, clock, opener = http_with([(missing, 0.1)])
        with self.assertRaises(FetchError) as caught:
            http.get(PORTAL_URL)
        self.assertNotIsInstance(caught.exception, PortalUnreachable)
        self.assertEqual((opener.calls, clock.sleeps), (1, []))


if __name__ == "__main__":
    unittest.main()
