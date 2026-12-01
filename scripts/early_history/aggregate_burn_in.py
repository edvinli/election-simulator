"""SwedishPollsAggregate-v0.2 rows for its burn-in, 2006-09-24..2010-09-25.

The production aggregate anchors on the 2006 result and fits its five
hyperparameters by maximum likelihood when each later result becomes
available, so its first row is 2010-09-26: before that no fit exists. The
SwedishPolls table reports SD only from September 2006, so the filter cannot
start earlier either.

These rows run the same filter, from the same 2006 anchor, over the same
eligible polls, and report the same consensus reading. Two things are taken
from the production build rather than refitted:

* the hyperparameters are the first production segment's (fitted on
  2010-09-26). That is hindsight: the five scalars use polls published up to
  the 2010 result. Each row's *state* is still causal -- the row for day T
  filters only polls published by T;
* the consensus weights follow the v0.2 rule (each pollster's share of
  effective sample among known polls with fieldwork in the preceding 365
  days), but on each information date rather than once per segment: on
  2006-09-24 no eligible poll is known yet, so a segment-start weighting does
  not exist. Until the first poll is published the row reports the latent
  support, which the 2006 result anchors.

The rows carry their own version tag so they can never be mistaken for a
production row, and the production rows from 2010-09-26 are not touched.
"""

from __future__ import annotations

import csv
import json
from datetime import date, timedelta
from pathlib import Path
from typing import Sequence

import numpy as np

from scripts.poll_aggregate.build import (
    AggregateResult,
    AggregateRow,
    Segment,
    _CheckpointedRunner,
    _known,
    _start,
    consensus_weights_at,
    write_timeseries,
)
from scripts.poll_aggregate.config import METADATA_FILENAME, SPEC_V02, TIMESERIES_FILENAME
from scripts.poll_aggregate.data import AggregateInputError, Observation, load_elections, load_polls, sha256_file
from scripts.poll_aggregate.model import SupportFilter
from scripts.poll_aggregate.outputs import stored_fits

BURN_IN_VERSION = "SwedishPollsAggregate-v0.2-burn-in"
HYPERPARAMETER_SOURCE = "first_production_segment_hindsight"


def build_burn_in(
    polls: Sequence[Observation],
    elections: Sequence[Observation],
    production_fits: dict,
    *,
    consensus_window_days: int = SPEC_V02.consensus_window_days or 365,
) -> AggregateResult:
    """Daily rows from the anchor result's availability to the first refit."""

    everything = sorted([*polls, *elections], key=Observation.sort_key)
    houses = sorted({o.house for o in polls})
    available = sorted(e.available for e in elections)
    if len(available) < 2:
        raise AggregateInputError("The burn-in needs the anchor and the first refit election")
    start, first_refit = available[0], available[1]
    if first_refit not in production_fits:
        raise AggregateInputError(f"No production fit recorded for {first_refit}")
    params = production_fits[first_refit][0]
    known = _known(everything, start)
    reference = max((o for o in known if o.kind == "election"), key=lambda o: o.obs_date)
    model = SupportFilter(houses, reference.shares, params)
    start_day, start_shares = _start(known)
    runner = _CheckpointedRunner(model, start_day, start_shares)

    end = first_refit - timedelta(days=1)
    change_dates = sorted({o.available for o in everything if start <= o.available <= end} | {start})
    rows: list[AggregateRow] = []
    weights_by_date: dict[str, dict[str, float] | None] = {}
    for index, info_date in enumerate(change_dates):
        info = _known(everything, info_date)
        state = runner.run(info)
        polls_known = [o for o in info if o.kind == "poll"]
        latest = max((o.available for o in polls_known), default=None)
        weights = consensus_weights_at(polls, info_date, consensus_window_days) if polls_known else None
        weights_by_date[info_date.isoformat()] = weights
        until = change_dates[index + 1] - timedelta(days=1) if index + 1 < len(change_dates) else end
        day = info_date
        while day <= until:
            if weights is None:
                mean, cov = model.support_at(state, day)
            else:
                mean, cov = model.consensus_reading_at(state, day, weights)
            rows.append(AggregateRow(day, mean, np.sqrt(np.diag(cov)), info_date, start, len(polls_known), latest))
            day += timedelta(days=1)
    stats: dict = {
        "min_named_share": float(min(r.mean.min() for r in rows)),
        "min_other_share": float(min(100.0 - r.mean.sum() for r in rows)),
    }
    if stats["min_named_share"] <= 0.0 or stats["min_other_share"] < 0.0:
        raise AggregateInputError(f"Burn-in left the simplex: {stats}")
    stats["consensus_weights_by_information_date"] = weights_by_date
    segment = Segment(start, params, float("nan"), len(known), reference.key, 0, True, None)
    return AggregateResult(rows, [segment], houses, stats)


def build_burn_in_outputs(
    polls_file: Path,
    election_results: Path,
    manifests: Sequence[Path],
    production_dir: Path,
    output_dir: Path,
) -> dict:
    """Write the burn-in rows and their metadata; return the metadata."""

    elections = load_elections(election_results, manifests)
    dataset = load_polls(polls_file, [e.obs_date for e in elections])
    production_metadata = Path(production_dir) / METADATA_FILENAME
    fits = stored_fits(production_metadata, SPEC_V02)
    result = build_burn_in(dataset.polls, elections, fits)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    timeseries = output_dir / "aggregate_burn_in_timeseries.csv"
    write_timeseries(result, timeseries, version=BURN_IN_VERSION)
    _check_continuity(timeseries, Path(production_dir) / TIMESERIES_FILENAME)
    segment = result.segments[0]
    metadata = {
        "aggregate_version": BURN_IN_VERSION,
        "reported_level": "consensus_reading",
        "hyperparameter_source": HYPERPARAMETER_SOURCE,
        "hyperparameters_exact": dict(segment.params.to_dict()),
        "hyperparameters_fitted_on": sorted(fits)[0].isoformat(),
        "segment_start": segment.fit_date.isoformat(),
        "reference_election": segment.reference_election,
        "consensus_weight_rule": "v0.2 rule, recomputed on each information date; latent support before the first poll",
        "consensus_weights_by_information_date": {
            day: ({h: round(w, 6) for h, w in weights.items()} if weights else None)
            for day, weights in result.stats["consensus_weights_by_information_date"].items()
        },
        "first_date": result.rows[0].day.isoformat(),
        "last_date": result.rows[-1].day.isoformat(),
        "rows": len(result.rows),
        "polls_used": sum(1 for o in dataset.polls if o.available <= result.rows[-1].day),
        "inputs": {
            "polls": {"path": Path(polls_file).name, "sha256": sha256_file(polls_file)},
            "election_results": {"path": Path(election_results).name, "sha256": sha256_file(election_results)},
            "production_metadata": {"path": f"poll_aggregate/v0_2/{METADATA_FILENAME}",
                                    "sha256": sha256_file(production_metadata)},
        },
        "timeseries_sha256": sha256_file(timeseries),
        "stats": {k: round(v, 4) for k, v in result.stats.items() if isinstance(v, float)},
    }
    (output_dir / "aggregate_burn_in_metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
    return metadata


def _check_continuity(burn_in: Path, production: Path) -> None:
    """The burn-in must end the day before the production series begins."""

    with burn_in.open(encoding="utf-8") as handle:
        last = list(csv.DictReader(handle))[-1]["date"]
    with production.open(encoding="utf-8") as handle:
        first = next(csv.DictReader(handle))["date"]
    if date.fromisoformat(last) + timedelta(days=1) != date.fromisoformat(first):
        raise AggregateInputError(f"Burn-in ends {last}; production starts {first}")
