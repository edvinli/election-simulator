# Forecast history from 2006

The website's "Vägen till valdagen" chart joins frozen archives of earlier
cycles to the live history (`history/cycles.json` on the website). Until now
the only archive was the 2026 cycle, so the chart began in September 2022.
This note describes the archives that extend it back to the 2006 election:
the 2010, 2014, 2018 and 2022 cycles.

They are **retrospective reconstructions** with the current model. No
forecast was published for these elections. The model, its calibration and
its noise pool were developed after them, so the archives are not evidence of
out-of-sample skill. They show how today's model would have read the polls
along the way.

## What runs

Each point is the canonical `simulate_election` (10,000 draws, seed 12345,
target-routed exactly as any forecast of that election: geography baseline =
previous election, chronological election-noise pool, 1.2.0 residual rule for
targets before 2030). Points are built by the unchanged `build_history`:
weekly anchors from the cycle start, daily over the final 112 days, and
election day itself. Every point is `reconstructed_current_model`, the
election-day point included; no point carries a publication's provenance.

Nothing reads a changed production input. The reconstruction runs on its own
processed-data tree (`scripts/early_history/tree.py`), which copies the
production files byte for byte and extends two of them:

| file | extension | production rows |
|---|---|---|
| `poll_aggregate/v0_2/swedishpolls_aggregate_timeseries.csv` | 2006-09-24..2010-09-25 prepended | unchanged, from 2010-09-26 |
| `geography/constituency_party_votes_2014_2022.csv` | 2006 and 2010 appended | unchanged |

The extensions are committed under `data/processed/early_history/`.

### Opinion series 2006-2010

SwedishPollsAggregate-v0.2 anchors on the 2006 result and fits its
hyperparameters when each later result becomes available, so its first row is
2010-09-26. The burn-in rows (`aggregate_burn_in.py`) run the same filter from
the same anchor over the same eligible SwedishPolls polls. Two departures,
both recorded in `aggregate_burn_in_metadata.json`:

- **Hindsight hyperparameters.** The five scalars are the first production
  segment's, fitted on 2010-09-26 with polls up to the 2010 result. Each row's
  state is still causal: the row for day T filters only polls published by T.
- **Consensus weights per information date.** The v0.2 rule (share of
  effective sample among known polls with fieldwork in the preceding 365
  days) is applied on each information date instead of once per segment,
  because on 2006-09-24 no eligible poll is known. Until the first
  post-election poll (2006-10-22) the row reports the latent support, which
  the 2006 result anchors.

The last burn-in row (2010-09-25) and the first production row (2010-09-26)
differ by at most a few tenths of a point.

SwedishPolls reports SD only from September 2006, so the series cannot start
before the 2006 election.

### Geography 2006 and 2010

The 2010 and 2014 targets need the 2006 and 2010 constituency votes as their
baselines. They come from Valmyndigheten's historical result pages
(historik.val.se), the source of the committed 2014 constituency votes:

- the 2010 constituency pages give both elections, with SD broken out of
  "other parties" for 2006;
- the 2006 pages are fetched as an independent check and must agree party by
  party once SD is folded back into "other";
- each year's 29 constituencies must sum exactly to the certified national
  result in `elections/riksdag_election_results.csv`.

Raw file: `data/raw/early_history/val2006_2010_constituencies_votes.json`.
For targets up to 2022 the projection's constituency totals come from the
baseline's valid votes, so no electorate data is needed.

### Election results 2006-2022

The chart draws each election's certified result on its election day, and
the 2006 result opens the axis. `results.py` writes them in the schema of
the website's `results/2026.json`:

- votes and shares from `elections/riksdag_election_results.csv`;
- seats from Valmyndigheten: the committed 2006 national page and 2022
  `RD_S.json`, and the 2010, 2014 and 2018 seat pages (`valda.html`) of
  historik.val.se, stored under `data/raw/early_history/`. Each seat page
  also lists the previous election's seats, and those must agree.

Output: `data/processed/early_history/results/<year>.json`.

## Where each cycle starts

| target | first point | why |
|---|---|---|
| 2010-09-19 | 2007-01-21 | first weekly anchor with ten residual polls for OpinionState |
| 2014-09-14 | 2010-09-26 | a week after the 2010 election |
| 2018-09-09 | 2014-09-21 | a week after the 2014 election |
| 2022-09-11 | 2018-09-16 | a week after the 2018 election |

OpinionState estimates its 8×8 poll-noise covariance from at least ten
residual polls. Before September 2006 SwedishPolls has no poll with all eight
parties, so the first ten residuals exist only in January 2007. The 2010
archive's polls and opinion series nevertheless start on 2006-09-18, so the
chart opens in September 2006 with the polls the first forecast was built
from. Relaxing the ten-poll minimum would change a frozen model file and is
not done.

## The archives

Committed under `data/processed/early_history/archives/<year>/`, built at
model commit `a65521f` from a clean worktree (11 workers, about 30 minutes
per cycle on one machine). On election day, seat intervals p05–p50–p95 for the
two blocs the chart opens on, with the certified seats in brackets, and the
number of parties whose result lies inside its 90 % vote interval:

| target | points | first point | M+KD+L+SD | S+V+MP+C | parties inside 90 % |
|---|---|---|---|---|---|
| 2010 | 289 | 2007-01-21 | 166–172–176 (170) | 173–177–183 (179) | 7/8 |
| 2014 | 305 | 2010-09-26 | 147–159–168 (168) | 181–190–202 (181) | 6/8 |
| 2018 | 305 | 2014-09-21 | 161–173–187 (174) | 162–176–188 (175) | 5/8 |
| 2022 | 306 | 2018-09-16 | 161–173–186 (176) | 163–176–188 (173) | 8/8 |

The six misses are the familiar polling errors: MP overstated in 2010 and
2014, SD understated in 2014, S and M understated and V overstated in 2018.
26 of 32 inside a 90 % interval is below nominal coverage even though the
model was calibrated after these elections; the chronological noise pool has
only two or three earlier elections to draw from for these targets. This is
a description of the reconstruction, not a calibration result.

## Known limitations

- Fixed constituency seats for 2010 and 2014 fall back to the 2026
  distribution, as `fixed_seats_for` always has for years before 2018. Fixed
  seats move seats between constituencies, not between parties, except in
  the rare overhang case.
- The dynamics pool for these points includes the burn-in rows, so a 2022
  point here may differ slightly from one reconstructed on the production
  tree, whose series starts in 2010.
- The 2026 archive on the website is untouched.

## Reproducing

```sh
uv run python -m scripts.early_history aggregate          # burn-in rows
uv run python -m scripts.early_history geography [--fetch]  # 2006/2010 votes
uv run python -m scripts.early_history results [--fetch]    # 2006-2022 results
uv run python -m scripts.early_history history --election 2010-09-19 --workers 11
```

`history` writes `data/processed/early_history/archives/<year>/coalition-timeseries.json`
from a clean worktree; the archive records that commit as `model_commit`.
The website copies each archive to `files/election-simulator/history/<year>/`
and each result to `files/election-simulator/results/<year>.json`, and lists
both in `history/cycles.json` with their SHA-256 (`cycles` and `results`).
The website joins every archive whose election precedes the live one; a
live history for an election that is itself archived is drawn alone.
