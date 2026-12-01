"""The early-cycle reconstruction: its committed extensions and its archive rules."""

from __future__ import annotations

import csv
import hashlib
import json
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path

from scripts.early_history import geography
from scripts.early_history.aggregate_burn_in import BURN_IN_VERSION
from scripts.early_history.history import EARLY_ELECTIONS, RECONSTRUCTED, cycle_dates, finalize_archive
from scripts.early_history.tree import (
    BURN_IN_TIMESERIES,
    COPIED,
    EARLY_GEOGRAPHY,
    EXTENSION_ROOT,
    GEOGRAPHY_VOTES,
    PRODUCTION_ROOT,
    build_tree,
)
from scripts.simulator.model_inputs import AGGREGATE_TIMESERIES

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "early_history" / geography.RAW_FILENAME
RESULTS = PRODUCTION_ROOT / "elections" / "riksdag_election_results.csv"
ARCHIVES = EXTENSION_ROOT / "archives"


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class BurnInRowsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.rows = _rows(BURN_IN_TIMESERIES)
        cls.metadata = json.loads((EXTENSION_ROOT / "aggregate_burn_in_metadata.json").read_text(encoding="utf-8"))

    def test_metadata_describes_the_committed_rows(self) -> None:
        self.assertEqual(self.metadata["timeseries_sha256"], _sha256(BURN_IN_TIMESERIES))
        self.assertEqual(self.metadata["rows"], len(self.rows))
        self.assertEqual(self.metadata["hyperparameter_source"], "first_production_segment_hindsight")

    def test_one_row_per_day_from_the_2006_result_to_the_first_production_row(self) -> None:
        days = [date.fromisoformat(r["date"]) for r in self.rows]
        self.assertEqual(days[0], date(2006, 9, 24))
        self.assertEqual(days[-1], date(2010, 9, 25))
        self.assertTrue(all(b - a == timedelta(days=1) for a, b in zip(days, days[1:])))
        production_first = _rows(PRODUCTION_ROOT / AGGREGATE_TIMESERIES)[0]["date"]
        self.assertEqual(days[-1] + timedelta(days=1), date.fromisoformat(production_first))

    def test_the_rows_are_tagged_and_never_report_a_poll_before_it_was_published(self) -> None:
        for row in self.rows:
            extra = json.loads(row["source_extra_json"])
            self.assertEqual(extra["aggregate_version"], BURN_IN_VERSION)
            self.assertLessEqual(extra["information_date"], row["date"])
            if extra["latest_poll_publication"] is not None:
                self.assertLessEqual(extra["latest_poll_publication"], row["date"])

    def test_before_the_first_poll_the_row_is_the_2006_result(self) -> None:
        result = {r["party"]: float(r["vote_share"]) for r in _rows(RESULTS) if r["election_year"] == "2006"}
        first = self.rows[0]
        for party in ("M", "L", "C", "KD", "S", "V", "MP", "SD"):
            self.assertAlmostEqual(float(first[party]), result[party], delta=0.01)


class EarlyGeographyTest(unittest.TestCase):
    def test_the_raw_pages_validate_against_the_certified_national_results(self) -> None:
        geography.validate(json.loads(RAW.read_text(encoding="utf-8")), RESULTS)

    def test_the_processed_rows_are_exactly_what_the_raw_file_produces(self) -> None:
        with tempfile.TemporaryDirectory() as scratch:
            produced = geography.process(RAW, RESULTS, Path(scratch))
            self.assertEqual(produced.read_bytes(), EARLY_GEOGRAPHY.read_bytes())

    def test_a_disagreement_between_the_two_archives_is_refused(self) -> None:
        raw = json.loads(RAW.read_text(encoding="utf-8"))
        raw["constituencies"]["05"]["check_2006_page"]["votes"]["S"] += 1
        with self.assertRaisesRegex(ValueError, "disagrees"):
            geography.validate(raw, RESULTS)


class ElectionResultFilesTest(unittest.TestCase):
    def test_the_committed_files_are_exactly_what_the_raw_sources_produce(self) -> None:
        from scripts.early_history import results

        with tempfile.TemporaryDirectory() as scratch:
            for path in results.build_results(Path(scratch)):
                self.assertEqual(path.read_bytes(), (EXTENSION_ROOT / "results" / path.name).read_bytes(), path.name)

    def test_certified_seat_distributions(self) -> None:
        from scripts.early_history.results import seats_by_year

        seats = seats_by_year()
        self.assertEqual(seats[2006]["SD"], 0)
        self.assertEqual(seats[2010]["SD"], 20)
        self.assertEqual(seats[2014]["S"], 113)
        self.assertEqual(seats[2018]["M"], 70)
        self.assertEqual(seats[2022]["SD"], 73)
        self.assertTrue(all(sum(by_party.values()) == 349 for by_party in seats.values()))


class ReconstructionTreeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.scratch = tempfile.TemporaryDirectory()
        cls.tree = build_tree(Path(cls.scratch.name) / "processed")

    @classmethod
    def tearDownClass(cls) -> None:
        cls.scratch.cleanup()

    def test_copied_files_are_byte_identical_to_production(self) -> None:
        for relative in COPIED:
            self.assertEqual((self.tree / relative).read_bytes(), (PRODUCTION_ROOT / relative).read_bytes(), relative)

    def test_every_production_opinion_row_is_unchanged(self) -> None:
        production = (PRODUCTION_ROOT / AGGREGATE_TIMESERIES).read_text(encoding="utf-8")
        extended = (self.tree / AGGREGATE_TIMESERIES).read_text(encoding="utf-8")
        self.assertTrue(extended.endswith(production.partition("\n")[2]))
        self.assertEqual(extended.partition("\n")[0], production.partition("\n")[0])

    def test_every_production_geography_row_is_unchanged(self) -> None:
        production = _rows(PRODUCTION_ROOT / GEOGRAPHY_VOTES)
        extended = _rows(self.tree / GEOGRAPHY_VOTES)
        self.assertEqual(extended[:len(production)], production)
        self.assertEqual({r["election_year"] for r in extended[len(production):]}, {"2006", "2010"})

    def test_the_2010_cycle_starts_when_opinion_state_first_has_ten_residual_polls(self) -> None:
        self.assertEqual(cycle_dates(date(2010, 9, 19), self.tree)[0], date(2007, 1, 21))

    def test_later_cycles_start_a_week_after_the_previous_election(self) -> None:
        self.assertEqual(cycle_dates(date(2014, 9, 14), self.tree)[0], date(2010, 9, 26))

    def test_refuses_to_overwrite(self) -> None:
        with self.assertRaises(FileExistsError):
            build_tree(self.tree)


class FinalizeArchiveTest(unittest.TestCase):
    def test_only_a_final_current_production_point_may_be_relabelled(self) -> None:
        payload = {"series": [{"date": "2010-09-18", "provenance": "current_production"},
                              {"date": "2010-09-19", "provenance": RECONSTRUCTED}]}
        with self.assertRaisesRegex(ValueError, "Unexpected provenance"):
            finalize_archive(payload, election=date(2010, 9, 19), tree=Path("unused"), seed=1)


@unittest.skipUnless(ARCHIVES.is_dir(), "no early archives committed")
class CommittedArchivesTest(unittest.TestCase):
    def test_each_archive_is_valid_and_fully_reconstructed(self) -> None:
        from scripts.forecast_history.contract import validate_history_contract

        for election in EARLY_ELECTIONS:
            path = ARCHIVES / str(election.year) / "coalition-timeseries.json"
            with self.subTest(election=election):
                payload = json.loads(path.read_text(encoding="utf-8"))
                validate_history_contract(payload)
                self.assertEqual(payload["election_date"], election.isoformat())
                self.assertEqual(payload["series"][-1]["date"], election.isoformat())
                self.assertEqual({p["provenance"] for p in payload["series"]}, {RECONSTRUCTED})
                self.assertEqual(set(payload["reconstruction_inputs"]["dates"]),
                                 {p["date"] for p in payload["series"]})
                self.assertTrue(payload["source_worktree_clean"])


if __name__ == "__main__":
    unittest.main()
