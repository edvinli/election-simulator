"""Materialize the processed-data tree the early cycles are reconstructed on.

The tree mirrors ``data/processed`` for exactly the files the simulator and
the history builder read. Two of them are extended, never altered:

* ``poll_aggregate/v0_2/swedishpolls_aggregate_timeseries.csv`` is the
  burn-in rows (2006-09-24..2010-09-25) followed byte for byte by the
  production rows;
* ``geography/constituency_party_votes_2014_2022.csv`` is the production
  file followed by the 2006 and 2010 rows. The frozen projection reads the
  file by that name; the rows for 2014-2026 are unchanged.

Every other file is a byte copy. Rows dated 2010-09-26 or later, and every
2014-2026 geography row, are therefore exactly what production reads.
"""

from __future__ import annotations

import csv
import io
import shutil
from datetime import date, timedelta
from pathlib import Path

from scripts.simulator.model_inputs import AGGREGATE_METADATA, AGGREGATE_POLLS, AGGREGATE_TIMESERIES, SWEDISHPOLLS_POLLS

ROOT = Path(__file__).resolve().parents[2]
PRODUCTION_ROOT = ROOT / "data" / "processed"
EXTENSION_ROOT = PRODUCTION_ROOT / "early_history"
BURN_IN_TIMESERIES = EXTENSION_ROOT / "aggregate_burn_in_timeseries.csv"
EARLY_GEOGRAPHY = EXTENSION_ROOT / "constituency_party_votes_2006_2010.csv"
GEOGRAPHY_VOTES = Path("geography") / "constituency_party_votes_2014_2022.csv"

COPIED = (
    AGGREGATE_POLLS,
    AGGREGATE_METADATA,
    SWEDISHPOLLS_POLLS,
    Path("elections") / "riksdag_election_results.csv",
    Path("geography") / "constituency_electorates_2014_2026.csv",
    Path("mandates") / "historical_certified_mandates.csv",
)


def _concatenate(head: Path, tail: Path, destination: Path) -> None:
    """``head`` then ``tail`` under one header; both must have the same header."""

    head_text = head.read_text(encoding="utf-8")
    tail_text = tail.read_text(encoding="utf-8")
    head_header, _, head_body = head_text.partition("\n")
    tail_header, _, tail_body = tail_text.partition("\n")
    if head_header != tail_header:
        raise ValueError(f"{head.name} and {tail.name} have different columns")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(head_header + "\n" + head_body + tail_body, encoding="utf-8")


def _dates(text: str) -> list[date]:
    return [date.fromisoformat(row["date"]) for row in csv.DictReader(io.StringIO(text))]


def build_tree(destination: Path | str, *, production_root: Path = PRODUCTION_ROOT,
               extension_root: Path = EXTENSION_ROOT) -> Path:
    destination = Path(destination)
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError(f"Refusing to build into a non-empty directory: {destination}")
    for relative in COPIED:
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(production_root / relative, target)

    timeseries = destination / AGGREGATE_TIMESERIES
    _concatenate(extension_root / BURN_IN_TIMESERIES.name, production_root / AGGREGATE_TIMESERIES, timeseries)
    days = _dates(timeseries.read_text(encoding="utf-8"))
    if any(b - a != timedelta(days=1) for a, b in zip(days, days[1:])):
        raise ValueError("The extended opinion series is not one row per consecutive day")

    _concatenate(production_root / GEOGRAPHY_VOTES, extension_root / EARLY_GEOGRAPHY.name,
                 destination / GEOGRAPHY_VOTES)
    return destination
