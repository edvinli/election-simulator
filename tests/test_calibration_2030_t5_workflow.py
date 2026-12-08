"""Contract tests for the Calibration 2030 T5 shadow capture workflow."""

from __future__ import annotations

import re
import unittest
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS = REPOSITORY_ROOT / ".github" / "workflows"
WORKFLOW = WORKFLOWS / "calibration-2030-t5-shadow.yml"

FORBIDDEN_GROUPS = (
    "election-simulator-production",
    "election-simulator-render",
    "election-simulator-fallback-preflight",
    "election-simulator-reconstruction-canary",
    "riksdag-votes",
    "nightly",
)


def without_comments(text: str) -> str:
    return "\n".join(line for line in text.splitlines() if not line.lstrip().startswith("#"))


def minutes(hour: int, minute: int) -> int:
    return hour * 60 + minute


class Calibration2030T5WorkflowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.raw = WORKFLOW.read_text(encoding="utf-8")
        cls.yaml = without_comments(cls.raw)

    def test_own_concurrency_group_only(self) -> None:
        groups = re.findall(r"^\s*group:\s*(\S+)\s*$", self.yaml, re.MULTILINE)
        self.assertEqual(groups, ["calibration-2030-t5-shadow"])
        self.assertRegex(
            self.yaml,
            r"(?m)^concurrency:\n  group: calibration-2030-t5-shadow\n  cancel-in-progress: false$",
        )
        for group in FORBIDDEN_GROUPS:
            self.assertNotIn(group, self.yaml)

    def test_triggers_and_disjoint_schedule(self) -> None:
        on = self.yaml.split("\non:\n", 1)[1].split("\nconcurrency:", 1)[0]
        self.assertIn("  schedule:", on)
        self.assertIn("  workflow_dispatch:", on)
        self.assertNotRegex(on, r"(?m)^  (push|pull_request|workflow_run):")
        self.assertIn("- capture", on)
        self.assertIn("- verify", on)

        crons = re.findall(r'^\s*-\s*cron:\s*"([^"]+)"', on, re.MULTILINE)
        self.assertEqual(crons, ["23 0 * * *", "23 12 * * *"])
        tick_minutes = []
        for cron in crons:
            minute, hour, day, month, weekday = cron.split()
            self.assertEqual((day, month, weekday), ("*", "*", "*"), cron)
            t = minutes(int(hour), int(minute))
            self.assertFalse(minutes(18, 30) <= t < minutes(22, 0), cron)
            tick_minutes.append(t)
        self.assertEqual(abs(tick_minutes[1] - tick_minutes[0]), 12 * 60)

    def test_shadow_branch_isolation_and_push_safety(self) -> None:
        self.assertIn("SHADOW_BRANCH: shadow/2030", self.yaml)
        self.assertIn("ref: shadow/2030", self.yaml)
        self.assertIn('git push origin "HEAD:refs/heads/$SHADOW_BRANCH"', self.yaml)
        for forbidden in ("--force", "push -f", "+refs/", "refs/heads/main", "HEAD:main", "origin main"):
            self.assertNotIn(forbidden, self.yaml, forbidden)

    def test_capture_soft_retry_rules(self) -> None:
        self.assertIn("EVENT_NAME: ${{ github.event_name }}", self.yaml)
        capture_step = self.yaml.split("- name: Capture", 1)[1].split("\n      - name: Verify", 1)[0]
        self.assertIn('grep -q "no certified 2030 production generation" "$RUNNER_TEMP/capture.err"', capture_step)
        self.assertIn('[ "$EVENT_NAME" = "schedule" ]', capture_step)
        self.assertIn('grep -q "inside the protected interval" "$RUNNER_TEMP/capture.err"', capture_step)
        # Both soft-retry paths must fail on Sunday (day 7).
        self.assertEqual(capture_step.count('[ "$(date -u +%u)" != "7" ]'), 2)
        self.assertIn('exit "$status"', capture_step)


if __name__ == "__main__":
    unittest.main()
