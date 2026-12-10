"""From parsed protocols to the riksdag-schema outputs and the website layout."""

from __future__ import annotations

import json
import tempfile
import unittest
from datetime import date
from pathlib import Path
from unittest import mock

from scripts.kf_votes import build as kf_build
from scripts.kf_votes.build import (
    AVSER_PROCEDUR,
    VOTERING_MOTFORSLAG,
    export_site,
    meeting_votes,
    person_id,
    session_label,
    session_start_year,
    term_label,
    term_sessions,
)
from scripts.kf_votes.fetch import ProtocolStore
from scripts.kf_votes.parse import parse_protocol_text
from tests import kf_votes_fixtures as fx

SUBSTANCE = "Ja för bifall till kommunstyrelsens förslag. Nej för bifall till yrkandet från Axel Josefson m.fl."
PROCEDURE = "Ja för ärendets avgörande idag och Nej för ärendets återremiss."
RECORD = {"url": "https://www4.goteborg.se/x/$File/KF_protokoll_20250911.pdf", "filename": "KF_protokoll_20250911.pdf",
          "sha256": "0" * 64, "bytes": 1, "retrieved_at_utc": "2026-12-10T00:00:00Z"}


def meeting_text(variant: int) -> str:
    """Four votes: substance (S/V/MP vs the rest), a procedural one, a
    motförslag vote, and a second substance vote where C and SD side with
    S/V/MP; plus a fifth table whose rows belong to no announced result."""
    a = fx.rows({4: "Avstår"} if variant else None)
    b = fx.rows()
    c = fx.rows({seat: "Avstår" for seat in range(1, 47)})
    d = fx.rows({seat: "Ja" for seat in list(range(56, 64)) + [79, 80, 81]})
    e = fx.rows()
    votes = [
        ("Huvudvotering", SUBSTANCE, fx.tally(a), 2),
        ("Omröstning", PROCEDURE, fx.tally(b), 3),
        ("Omröstning - motförslag i huvudvoteringen", SUBSTANCE, fx.tally(c), 4),
        ("Omröstning", SUBSTANCE, fx.tally(d), 5),
        ("Omröstning", SUBSTANCE, fx.tally(fx.rows({1: "Nej"})), 6),
    ]
    paragraphs = [fx.paragraph(100 + i, f"Ärende {i}", [vote]) for i, vote in enumerate(votes)]
    tables = [fx.old_table(2, a), fx.old_table(3, b), fx.old_table(4, c), fx.old_table(5, d),
              fx.old_table(6, e, totals=fx.tally(fx.rows({1: "Nej"})))]
    return fx.protocol(paragraphs, tables)


class LabelTests(unittest.TestCase):
    def test_sessions_and_terms_start_on_15_october(self) -> None:
        self.assertEqual(session_start_year(date(2026, 10, 14)), 2025)
        self.assertEqual(session_start_year(date(2026, 10, 15)), 2026)
        self.assertEqual(session_label(2025), "2025/26")
        self.assertEqual(term_label("2025/26"), "2022-26")
        self.assertEqual(term_label("2026/27"), "2026-30")
        self.assertEqual(term_sessions("2022-26"), ("2022/23", "2023/24", "2024/25", "2025/26"))

    def test_person_id(self) -> None:
        self.assertEqual(person_id("Veronica Öjeskär"), "veronica-ojeskar")
        self.assertEqual(person_id("Robert Andersson Hammarstrand"), "robert-andersson-hammarstrand")


class MeetingTests(unittest.TestCase):
    def test_votes_classification_and_exclusion(self) -> None:
        meeting = meeting_votes("2025-09-11", parse_protocol_text(meeting_text(0)), RECORD)
        self.assertEqual([v.votering_id for v in meeting.votes], [f"2025-09-11-b{n}" for n in (2, 3, 4, 5)])
        self.assertEqual([e["id"] for e in meeting.excluded], ["2025-09-11-b6"])
        by_id = {v.votering_id: v for v in meeting.votes}
        self.assertTrue(by_id["2025-09-11-b2"].in_analysis_set)
        self.assertEqual(by_id["2025-09-11-b3"].avser, AVSER_PROCEDUR)
        self.assertEqual(by_id["2025-09-11-b4"].votering, VOTERING_MOTFORSLAG)
        self.assertFalse(by_id["2025-09-11-b3"].in_analysis_set or by_id["2025-09-11-b4"].in_analysis_set)
        vote = by_id["2025-09-11-b2"]
        self.assertEqual((vote.rm, vote.beteckning, vote.punkt, vote.title), ("2024/25", "§ 100", "2", "Ärende 0"))
        self.assertEqual(vote.punkt_title, SUBSTANCE)
        self.assertEqual(len(vote.ballots), 81)
        self.assertEqual(vote.ballots[0].intressent_id, "anna-ahl")


class BuildTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.cache, self.out, self.site = root / "cache", root / "out", root / "site"
        self.cache.mkdir()
        meetings = {"2025-09-11": 0, "2025-11-27": 1, "2026-10-29": 1}
        self.texts = {}
        for day, variant in meetings.items():
            (self.cache / f"{day}.pdf").write_bytes(b"%PDF fake")
            self.texts[str(self.cache / f"{day}.pdf")] = meeting_text(variant)
        self.store = ProtocolStore(self.cache, self.out / "manifest.json")
        self.store.protocols = {day: dict(RECORD, url=RECORD["url"].replace("20250911", day.replace("-", ""))) for day in meetings}

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def run_build(self, stamp: str) -> dict:
        with mock.patch.object(kf_build, "pdf_text", side_effect=lambda path: self.texts[str(path)]):
            return kf_build.build(self.store, self.out, generated_at_utc=stamp, code={"code_commit": "x"}, today=date(2026, 12, 10))

    def load(self, relative: str) -> dict:
        return json.loads((self.out / relative).read_text(encoding="utf-8"))

    def test_outputs(self) -> None:
        self.run_build("2026-12-10T06:11:00Z")
        self.assertEqual(
            sorted(p.relative_to(self.out).as_posix() for p in self.out.rglob("*.json")),
            ["2024-25/summary.json", "2024-25/votes.json", "2025-26/summary.json", "2025-26/votes.json",
             "2026-27/summary.json", "2026-27/votes.json", "term-2022-26/summary.json", "term-2026-30/summary.json"],
        )
        votes = self.load("2025-26/votes.json")
        self.assertEqual(votes["role"], "riksdag_votes_session_votes")
        self.assertEqual(votes["seats"], 81)
        self.assertEqual(votes["body"], "Göteborgs kommunfullmäktige")
        self.assertTrue(all(len(v["ballots"]) == 81 for v in votes["votes"]))
        self.assertTrue(all(len(roster) == 81 for roster in votes["rosters"]))
        self.assertEqual(votes["votes"][0]["document_url"], self.store.protocols["2025-11-27"]["url"])
        self.assertEqual([e["id"] for e in votes["excluded_votes"]], ["2025-11-27-b6"])

        term = self.load("term-2022-26/summary.json")
        self.assertEqual(term["scope"], {"kind": "term", "label": "2022-26", "sessions": ["2024/25", "2025/26"], "term_complete": True})
        self.assertEqual(term["counts"]["votes_all"], 8)
        self.assertEqual(term["counts"]["votes_analysis"], 4)
        self.assertEqual(term["rules"]["seats"], 81)
        self.assertIn("motförslag", term["rules"]["analysis_set"])
        self.assertEqual(set(term["parties"]), {"S", "M", "V", "D", "SD", "MP", "L", "KD", "C"})
        self.assertTrue(term["map"]["available"])
        self.assertIsNone(term["blocs"])
        self.assertFalse(self.load("term-2026-30/summary.json")["scope"]["term_complete"])
        session = self.load("2025-26/summary.json")
        self.assertEqual(session["map"].get("orientation_reference"), "term-2022-26")

        export_site(self.out, self.site)
        index = json.loads((self.site / "index.json").read_text(encoding="utf-8"))
        self.assertEqual(index["source"]["path"], "data/processed/kf_votes")
        self.assertEqual([s["rm"] for s in index["sessions"]], ["2024/25", "2025/26", "2026/27"])
        self.assertEqual([t["label"] for t in index["terms"]], ["2022-26", "2026-30"])
        self.assertEqual(index["latest_vote_date"], "2026-10-29")

    def test_rebuild_without_changes_leaves_files_alone(self) -> None:
        self.run_build("2026-12-10T06:11:00Z")
        before = {p: p.read_bytes() for p in self.out.rglob("*.json")}
        self.run_build("2026-12-11T06:11:00Z")
        self.assertEqual(before, {p: p.read_bytes() for p in self.out.rglob("*.json")})


if __name__ == "__main__":
    unittest.main()
