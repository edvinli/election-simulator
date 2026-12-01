"""``python -m scripts.early_history``: build the extensions and the early archives."""

from __future__ import annotations

import argparse
import json
import tempfile
import time
from datetime import date
from pathlib import Path
from typing import Sequence

from scripts.forecast_history.contract import write_history_json
from scripts.poll_aggregate.config import DEFAULT_2026_RESULT_MANIFEST, DEFAULT_ELECTION_RESULTS_FILE, DEFAULT_POLLS_FILE

from . import geography, results
from .aggregate_burn_in import build_burn_in_outputs
from .history import EARLY_ELECTIONS, build_cycle_archive
from .tree import EXTENSION_ROOT, PRODUCTION_ROOT, ROOT, build_tree

RAW_DIR = ROOT / "data" / "raw" / "early_history"
ARCHIVE_ROOT = EXTENSION_ROOT / "archives"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("aggregate", help="build the 2006-2010 aggregate rows")
    fetch = commands.add_parser("geography", help="process the 2006/2010 constituency votes")
    fetch.add_argument("--fetch", action="store_true", help="re-fetch the pages from historik.val.se first")
    result = commands.add_parser("results", help="write the 2006-2022 result files for the website")
    result.add_argument("--fetch", action="store_true", help="re-fetch the seat pages from historik.val.se first")
    tree = commands.add_parser("tree", help="materialize the reconstruction tree")
    tree.add_argument("destination", type=Path)
    history = commands.add_parser("history", help="reconstruct one cycle's archive")
    history.add_argument("--election", required=True, choices=[d.isoformat() for d in EARLY_ELECTIONS])
    history.add_argument("--workers", type=int, default=8)
    history.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)

    if args.command == "aggregate":
        metadata = build_burn_in_outputs(DEFAULT_POLLS_FILE, DEFAULT_ELECTION_RESULTS_FILE,
                                         [DEFAULT_2026_RESULT_MANIFEST],
                                         PRODUCTION_ROOT / "poll_aggregate" / "v0_2", EXTENSION_ROOT)
        print(json.dumps({k: metadata[k] for k in ("first_date", "last_date", "rows", "timeseries_sha256")}))
    elif args.command == "geography":
        raw = geography.fetch(RAW_DIR) if args.fetch else RAW_DIR / geography.RAW_FILENAME
        print(geography.process(raw, DEFAULT_ELECTION_RESULTS_FILE, EXTENSION_ROOT))
    elif args.command == "results":
        if args.fetch:
            results.fetch_seat_pages()
        for path in results.build_results(EXTENSION_ROOT / "results"):
            print(path)
    elif args.command == "tree":
        print(build_tree(args.destination))
    else:
        election = date.fromisoformat(args.election)
        output = args.output or ARCHIVE_ROOT / str(election.year) / "coalition-timeseries.json"
        started = time.time()

        def progress(done: int, total: int, day: str) -> None:
            print(f"[{election.year}] {done}/{total} {day} {time.time() - started:.0f}s", flush=True)

        with tempfile.TemporaryDirectory(prefix="early-history-tree-") as scratch:
            payload = build_cycle_archive(election, build_tree(Path(scratch) / "processed"),
                                          workers=args.workers, progress=progress)
        write_history_json(output, payload)
        print(json.dumps({"output": str(output), "points": len(payload["series"]),
                          "first": payload["series"][0]["date"], "last": payload["series"][-1]["date"],
                          "sha256": payload["deterministic_content_sha256"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
