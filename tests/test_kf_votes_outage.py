"""Whether an unreachable goteborg.se fails the KF votes run (no network)."""

from __future__ import annotations

import contextlib
import io
import unittest

from scripts.kf_votes import outage
from scripts.kf_votes.outage import OUTAGE_STEP, decide, main

REPO = "edvinli/election-simulator"
CURRENT = 900


class FakeApi:
    def __init__(self, runs: list[dict], steps: dict[int, list[dict]] | None = None, broken: bool = False):
        self.runs, self.steps, self.broken, self.paths = runs, steps or {}, broken, []

    def __call__(self, path: str) -> object:
        self.paths.append(path)
        if self.broken:
            raise RuntimeError("HTTP 502")
        if path.endswith("/jobs"):
            run_id = int(path.split("/runs/")[1].split("/")[0])
            return {"jobs": [{"steps": self.steps.get(run_id, [])}]}
        return {"workflow_runs": self.runs}


def run(run_id: int, conclusion: str) -> dict:
    return {"id": run_id, "conclusion": conclusion, "html_url": f"https://github.com/{REPO}/actions/runs/{run_id}"}


OK_STEPS = [{"name": "Build", "conclusion": "success"}, {"name": OUTAGE_STEP, "conclusion": "skipped"}]
OUTAGE_STEPS = [{"name": "Build", "conclusion": "success"}, {"name": OUTAGE_STEP, "conclusion": "success"}]


class DecideTests(unittest.TestCase):
    def test_tolerated_after_a_run_that_reached_the_portal(self) -> None:
        api = FakeApi([run(899, "success")], {899: OK_STEPS})
        tolerated, why = decide(api, REPO, CURRENT)
        self.assertTrue(tolerated, why)
        self.assertIn("/runs/899", why)
        self.assertEqual(api.paths[0], f"repos/{REPO}/actions/workflows/kf-votes.yml/runs?status=completed&per_page=20")

    def test_not_tolerated_after_a_failed_run(self) -> None:
        tolerated, why = decide(FakeApi([run(899, "failure")]), REPO, CURRENT)
        self.assertFalse(tolerated)
        self.assertIn("also failed", why)

    def test_not_tolerated_twice_in_a_row(self) -> None:
        tolerated, why = decide(FakeApi([run(899, "success")], {899: OUTAGE_STEPS}), REPO, CURRENT)
        self.assertFalse(tolerated)
        self.assertIn("also unreachable", why)

    def test_cancelled_runs_and_the_current_run_are_passed_over(self) -> None:
        api = FakeApi([run(CURRENT, "failure"), run(899, "cancelled"), run(898, "skipped"), run(897, "success")], {897: OK_STEPS})
        tolerated, why = decide(api, REPO, CURRENT)
        self.assertTrue(tolerated)
        self.assertIn("/runs/897", why)

    def test_tolerated_with_no_earlier_run(self) -> None:
        self.assertEqual(decide(FakeApi([]), REPO, CURRENT), (True, "no earlier completed run"))


class MainTests(unittest.TestCase):
    def call(self, api: FakeApi) -> tuple[int, str]:
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            status = main(["--repository", REPO, "--run-id", str(CURRENT)], api=api)
        return status, out.getvalue()

    def test_tolerated_is_a_warning(self) -> None:
        status, out = self.call(FakeApi([run(899, "success")], {899: OK_STEPS}))
        self.assertEqual(status, 0)
        self.assertTrue(out.startswith("::warning::goteborg.se was unreachable"), out)

    def test_not_tolerated_is_an_error(self) -> None:
        status, out = self.call(FakeApi([run(899, "failure")]))
        self.assertEqual(status, 1)
        self.assertTrue(out.startswith("::error::"), out)

    def test_github_unavailable_fails(self) -> None:
        status, out = self.call(FakeApi([], broken=True))
        self.assertEqual(status, 1)
        self.assertIn("could not read the previous run", out)

    def test_the_step_name_is_the_workflows(self) -> None:
        from pathlib import Path

        workflow = (Path(__file__).resolve().parents[1] / ".github/workflows/kf-votes.yml").read_text(encoding="utf-8")
        self.assertIn(f'- name: "{outage.OUTAGE_STEP}"', workflow)
        self.assertIn("steps.build.outputs.portal == 'unreachable'", workflow)


if __name__ == "__main__":
    unittest.main()
