"""Whether an unreachable portal fails the KF votes run.

goteborg.se is sometimes down for a while (it gave no answer for about ten
minutes around 23:20 UTC on 2026-12-11, after the 06:11 UTC run had been
started 17 hours late). One such night should not fail the run and open an
issue: the build then rebuilds from the cached protocols, exits with
EXIT_PORTAL_UNREACHABLE, and the workflow's step OUTAGE_STEP asks here.

The run is tolerated (a warning, exit 0) when the previous completed run of
the workflow succeeded and did not itself run OUTAGE_STEP, or when there is no
previous run. It fails (exit 1, so the failure issue is opened or commented)
when the previous run failed or was itself tolerated: the portal has then been
unreachable, or the job broken, for two runs in a row. Cancelled and skipped
runs are passed over. If GitHub cannot be asked, the run fails.

Usage (in the workflow, GH_TOKEN set):
    python -m scripts.kf_votes.outage --repository OWNER/REPO --run-id ID
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from typing import Callable, Sequence

WORKFLOW_FILE = "kf-votes.yml"
OUTAGE_STEP = "Portal unreachable: built from the cached protocols"
DECIDING = ("success", "failure", "timed_out", "startup_failure")

Api = Callable[[str], object]


def gh_api(path: str) -> object:
    result = subprocess.run(["gh", "api", path], capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"gh api {path}: {result.stderr.strip()}")
    return json.loads(result.stdout)


def previous_run(api: Api, repository: str, run_id: int) -> dict | None:
    """The latest completed run before this one that succeeded or failed."""
    page = api(f"repos/{repository}/actions/workflows/{WORKFLOW_FILE}/runs?status=completed&per_page=20")
    for run in page.get("workflow_runs", []):
        if int(run["id"]) != run_id and run.get("conclusion") in DECIDING:
            return run
    return None


def ran_outage_step(api: Api, repository: str, run: dict) -> bool:
    jobs = api(f"repos/{repository}/actions/runs/{run['id']}/jobs")
    return any(
        step.get("name") == OUTAGE_STEP and step.get("conclusion") == "success"
        for job in jobs.get("jobs", [])
        for step in job.get("steps", []) or []
    )


def decide(api: Api, repository: str, run_id: int) -> tuple[bool, str]:
    """(tolerated, why)."""
    run = previous_run(api, repository, run_id)
    if run is None:
        return True, "no earlier completed run"
    where = run.get("html_url") or f"run {run['id']}"
    if run["conclusion"] != "success":
        return False, f"the previous run also failed ({run['conclusion']}): {where}"
    if ran_outage_step(api, repository, run):
        return False, f"the portal was also unreachable in the previous run: {where}"
    return True, f"the previous run reached the portal: {where}"


def main(argv: Sequence[str] | None = None, api: Api = gh_api) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repository", required=True)
    parser.add_argument("--run-id", type=int, required=True)
    args = parser.parse_args(argv)
    try:
        tolerated, why = decide(api, args.repository, args.run_id)
    except (RuntimeError, KeyError, ValueError, AttributeError) as error:
        tolerated, why = False, f"could not read the previous run ({error})"
    if tolerated:
        print(f"::warning::goteborg.se was unreachable; built from the cached protocols. Tolerated once: {why}.")
        return 0
    print(f"::error::goteborg.se was unreachable; built from the cached protocols. Not tolerated: {why}.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
