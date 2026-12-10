"""Finding and caching the protocols, against a fake portal (no network)."""

from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from datetime import date
from pathlib import Path

from scripts.kf_votes.constants import PORTAL_URL
from scripts.kf_votes.fetch import (
    FetchError,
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


if __name__ == "__main__":
    unittest.main()
