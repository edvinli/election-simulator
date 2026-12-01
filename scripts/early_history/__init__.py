"""Forecast histories for the 2010-2022 elections, so the chart starts in 2006.

The production chart joins frozen archives of earlier cycles to the live
history (``history/cycles.json`` on the website). This package reconstructs
the cycles before 2026 -- targets 2010, 2014, 2018 and 2022 -- with the
canonical simulator on SwedishPolls, the production opinion source.

Nothing here changes a production input. The reconstruction runs on its own
processed-data tree, materialized by :mod:`scripts.early_history.tree` from
the production files plus two additive extensions that are committed under
``data/processed/early_history/``:

* the 2006-09-24..2010-09-25 rows of SwedishPollsAggregate-v0.2, which the
  production aggregate treats as burn-in (:mod:`.aggregate_burn_in`);
* the certified 2006 and 2010 constituency votes, the geography baselines of
  the 2010 and 2014 targets (:mod:`.geography`).

See ``docs/early_history_2006.md``.
"""
