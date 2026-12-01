"""Reconstruct one early cycle's forecast history as a frozen archive.

The archive has the schema of the live history artifact and is built by the
same ``build_history``, with three differences that follow from the cycle
being long decided:

* Every point is ``reconstructed_current_model``, the election-day point
  included. No forecast was published for these elections, so no point may
  carry a publication's provenance; ``build_history`` would otherwise label
  the last date ``current_production``.
* A cycle's first point is the first scheduled date on which the canonical
  OpinionState can be estimated. It needs ten residual polls, and SwedishPolls
  reports all eight parties only from September 2006, so the 2010 cycle
  begins on 2007-01-21. Later cycles begin a week after the previous election
  as usual. Dates are never skipped after the first.
* The polls and the opinion series drawn on the chart start the day after the
  previous election, so the 2010 cycle's chart opens in September 2006 with
  the polls the first forecast was built from.
"""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path
from typing import Any, Callable

from scripts.forecast_history.contract import deterministic_history_sha256, validate_history_contract
from scripts.forecast_history.effective_inputs import EffectiveInputs
from scripts.forecast_history.generate import (
    build_history,
    build_history_dates,
    filter_swedishpolls_period,
    serialize_poll_of_polls_timeseries,
    serialize_swedishpolls,
)
from scripts.pollofpolls.state import estimate_opinion
from scripts.simulator.config import DEFAULT_SIMULATION_SEED
from scripts.simulator.election_cycles import history_start_for, previous_election_date
from scripts.simulator.model_inputs import SWEDISHPOLLS_POLLS, opinion_inputs

EARLY_ELECTIONS: tuple[date, ...] = (
    date(2010, 9, 19), date(2014, 9, 14), date(2018, 9, 9), date(2022, 9, 11),
)
HISTORY_SAMPLES = 10_000
RECONSTRUCTED = "reconstructed_current_model"


def _estimable(day: date, tree: Path) -> bool:
    inputs = opinion_inputs(tree)
    try:
        estimate_opinion(as_of=day.isoformat(), timeseries_file=inputs.timeseries, polls_file=inputs.polls)
    except ValueError as exc:
        if "Insufficient eligible historical residual polls" in str(exc):
            return False
        raise
    return True


def cycle_dates(election: date, tree: Path) -> list[date]:
    """The cycle's schedule from its first estimable date, inclusive of election day."""

    scheduled = build_history_dates(start_date=history_start_for(election), latest_date=election,
                                    election_date=election)
    first = next((index for index, day in enumerate(scheduled) if _estimable(day, tree)), None)
    if first is None:
        raise ValueError(f"OpinionState cannot be estimated on any date of the {election.year} cycle")
    return scheduled[first:]


def finalize_archive(payload: dict[str, Any], *, election: date, tree: Path, seed: int) -> dict[str, Any]:
    """Relabel the election-day point and widen the drawn inputs to the cycle opening."""

    archive = dict(payload)
    series = [dict(point) for point in archive["series"]]
    for point in series:
        if point["provenance"] != RECONSTRUCTED:
            if point["provenance"] != "current_production" or point is not series[-1]:
                raise ValueError(f"Unexpected provenance {point['provenance']!r} on {point['date']}")
            point["provenance"] = RECONSTRUCTED
    archive["series"] = series
    fingerprints = EffectiveInputs(tree, election_date=election, seed=seed)
    archive["reconstruction_inputs"] = {
        "version": payload["reconstruction_inputs"]["version"],
        "dates": {
            point["date"]: payload["reconstruction_inputs"]["dates"].get(point["date"])
            or fingerprints.fingerprint(date.fromisoformat(point["date"]))
            for point in series
        },
    }
    opening = previous_election_date(election) + timedelta(days=1)
    end = date.fromisoformat(archive["poll_date_range"]["end_date"])
    archive["polls"] = filter_swedishpolls_period(serialize_swedishpolls(tree / SWEDISHPOLLS_POLLS), opening, end)
    archive["poll_of_polls"] = serialize_poll_of_polls_timeseries(
        opinion_inputs(tree).timeseries, start_date=opening, end_date=end)
    archive["poll_date_range"] = {"start_date": opening.isoformat(), "end_date": end.isoformat()}
    archive.pop("deterministic_content_sha256", None)
    archive["deterministic_content_sha256"] = deterministic_history_sha256(archive)
    validate_history_contract(archive)
    return archive


def build_cycle_archive(
    election: date,
    tree: Path,
    *,
    workers: int,
    samples: int = HISTORY_SAMPLES,
    seed: int = DEFAULT_SIMULATION_SEED,
    dates: list[date] | None = None,
    progress: Callable[[int, int, str], None] | None = None,
) -> dict[str, Any]:
    if election not in EARLY_ELECTIONS:
        raise ValueError(f"{election} is not an early cycle")
    dates = dates if dates is not None else cycle_dates(election, tree)
    payload = build_history(
        election_date=election,
        start_date=dates[0],
        dates=dates,
        samples=samples,
        seed=seed,
        poll_file=tree / SWEDISHPOLLS_POLLS,
        timeseries_file=opinion_inputs(tree).timeseries,
        archive_dir=None,
        production_latest_samples=samples,
        model_data_dir=tree,
        workers=workers,
        progress_callback=progress,
    )
    return finalize_archive(payload, election=election, tree=tree, seed=seed)
