"""The scheduled Göteborg KF workflow's contract: its lock, its clock, its paths, its token.

Asserted against the workflow text, as the other workflow tests in this suite
are (PyYAML is not a dependency). Comments are stripped before asserting what
the YAML does, so an explanation cannot satisfy an assertion.
"""

from __future__ import annotations

import re
import shlex
import unittest
from pathlib import Path

from scripts.kf_votes.constants import DATA_BRANCH, PROCESSED_DIR_RELATIVE, WEBSITE_DIR_RELATIVE
from scripts.kf_votes.publish import KF
from scripts.riksdag_votes.publish import PROTECTED_BRANCHES, RIKSDAG, PublishError, check_target, prepare_data_branch

WORKFLOW_CONCURRENCY_GROUP = "kf-votes"
ALLOWED_TARGETS = KF.targets
ALLOWED_PATHS = KF.paths

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS = REPOSITORY_ROOT / ".github" / "workflows"
WORKFLOW = WORKFLOWS / "kf-votes.yml"

FORBIDDEN_GROUPS = (
    "election-simulator-production",
    "election-simulator-render",
    "election-simulator-fallback-preflight",
    "election-simulator-reconstruction-canary",
    "calibration-2030-t5-shadow",
    "nightly",
    "riksdag-votes",
)


def without_comments(text: str) -> str:
    return "\n".join(line for line in text.splitlines() if not line.lstrip().startswith("#"))


def minutes(hour: int, minute: int) -> int:
    return hour * 60 + minute


class KfWorkflowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.raw = WORKFLOW.read_text(encoding="utf-8")
        cls.yaml = without_comments(cls.raw)
        # Shell continuation lines joined, so one command is one line.
        cls.commands = cls.yaml.replace("\\\n", " ")

    def test_own_concurrency_group_only(self) -> None:
        groups = re.findall(r"^\s*group:\s*(\S+)\s*$", self.yaml, re.MULTILINE)
        self.assertEqual(groups, [WORKFLOW_CONCURRENCY_GROUP])
        self.assertRegex(self.yaml, r"(?m)^concurrency:\n  group: kf-votes\n  cancel-in-progress: false$")
        for group in FORBIDDEN_GROUPS:
            self.assertNotIn(group, self.yaml)

    def test_group_is_not_used_by_any_other_workflow(self) -> None:
        for path in WORKFLOWS.glob("*.yml"):
            if path == WORKFLOW:
                continue
            groups = re.findall(r"^\s*group:\s*(\S+)\s*$", without_comments(path.read_text(encoding="utf-8")), re.MULTILINE)
            self.assertNotIn(WORKFLOW_CONCURRENCY_GROUP, groups, path.name)

    def test_triggers(self) -> None:
        on = self.yaml.split("\non:\n", 1)[1].split("\nconcurrency:", 1)[0]
        self.assertIn("  schedule:", on)
        self.assertIn("  workflow_dispatch:", on)
        self.assertNotRegex(on, r"(?m)^  (push|pull_request|workflow_run):")
        dry_run = on.split("dry_run:", 1)[1].split("crawl_all:", 1)[0]
        self.assertIn("default: true", dry_run)
        self.assertIn("type: boolean", dry_run)

    def test_schedule_avoids_the_protected_interval_and_the_0400_run(self) -> None:
        crons = re.findall(r'^\s*-\s*cron:\s*"([^"]+)"', self.yaml, re.MULTILINE)
        self.assertTrue(crons)
        for cron in crons:
            minute, hour, day, month, weekday = cron.split()
            self.assertEqual((day, month, weekday), ("*", "*", "*"), cron)
            for h in (int(x) for x in hour.split(",")):
                for m in (int(x) for x in minute.split(",")):
                    t = minutes(h, m)
                    self.assertFalse(minutes(18, 30) <= t < minutes(22, 0), cron)
                    self.assertGreaterEqual(abs(t - minutes(4, 0)), 120, f"{cron} is too close to the 04:00 publication")
                    # Before the hourly publication poll checks start at 07:00.
                    self.assertLess(t, minutes(7, 0), cron)

    def test_dry_run_gates_every_push(self) -> None:
        self.assertIn("DRY_RUN: ${{ github.event_name == 'workflow_dispatch' && inputs.dry_run && 'true' || 'false' }}", self.yaml)
        steps = self.yaml.split("\n      - ")
        pushing = [step for step in steps if "publish commit" in step]
        self.assertEqual(len(pushing), 2)
        conditions = {}
        for step in pushing:
            conditions[step.split("\n", 1)[0]] = re.search(r"^\s*if: (.*)$", step, re.MULTILINE).group(1)
        for condition in conditions.values():
            self.assertIn("env.DRY_RUN != 'true'", condition)
        # Only the website push waits for the publication/render quiet window;
        # nothing else writes the data branch.
        website = next(c for name, c in conditions.items() if "website" in name)
        data = next(c for name, c in conditions.items() if "data branch" in name)
        self.assertIn("steps.quiet.outputs.quiet == 'yes'", website)
        self.assertNotIn("quiet", data)

    def commit_targets(self) -> set[tuple[str, str, str]]:
        commits = [line for line in self.commands.splitlines() if "scripts.kf_votes.publish commit" in line]
        self.assertEqual(len(commits), 2)
        targets = set()
        for line in commits:
            words = shlex.split(line.split("uv run ", 1)[1])
            targets.add((words[words.index("--repo") + 1], words[words.index("--path") + 1], words[words.index("--branch") + 1]))
        return targets

    def test_nothing_is_ever_pushed_to_main(self) -> None:
        self.assertEqual(
            self.commit_targets(),
            {("$DATA_DIR", PROCESSED_DIR_RELATIVE, DATA_BRANCH), ("../website", WEBSITE_DIR_RELATIVE, "master")},
        )
        self.assertEqual(DATA_BRANCH, "data/kf-votes")
        for forbidden in ("--branch main", "refs/heads/main", "HEAD:main", "origin main", "push origin"):
            self.assertNotIn(forbidden, self.commands, forbidden)
        # main is only ever checked out, at the code it runs.
        checkout = self.yaml.split("- name: Check out simulator", 1)[1].split("\n      - ", 1)[0]
        self.assertIn("ref: main", checkout)
        # Outputs are read from and written to the data-branch worktree; the
        # main checkout is asserted clean after the build.
        self.assertIn("scripts.kf_votes.publish prepare --repo . --worktree \"$DATA_DIR\"", self.commands)
        self.assertIn('--output-dir "$DATA_DIR/data/processed/kf_votes"', self.commands)
        self.assertIn('test -z "$(git status --porcelain --untracked-files=all)"', self.commands)
        # publish.py refuses main itself, whatever the YAML says.
        self.assertIn("main", PROTECTED_BRANCHES)
        self.assertNotIn("main", ALLOWED_TARGETS.values())

    def test_only_the_kf_paths_are_staged(self) -> None:
        self.assertEqual(set(ALLOWED_PATHS), {PROCESSED_DIR_RELATIVE, WEBSITE_DIR_RELATIVE})
        self.assertEqual((PROCESSED_DIR_RELATIVE, WEBSITE_DIR_RELATIVE), ("data/processed/kf_votes", "files/goteborg-kf"))
        self.assertEqual(ALLOWED_TARGETS, {PROCESSED_DIR_RELATIVE: DATA_BRANCH, WEBSITE_DIR_RELATIVE: "master"})
        # No raw staging, committing or pushing: all of it goes through publish.py.
        for forbidden in ("git add", "git commit", "git push", "--force", "push -f", "+refs/"):
            self.assertNotIn(forbidden, self.commands, forbidden)
        for _repo, path, branch in self.commit_targets():
            self.assertEqual(ALLOWED_TARGETS[path], branch)
        # The website copy touches only files/goteborg-kf.
        copies = [line.strip() for line in self.commands.splitlines() if re.match(r"\s*(cp|rsync|mv|rm)\b", line)]
        self.assertEqual(copies, ['cp -R "$SITE_DIR/." website/files/goteborg-kf/'])

    def test_publish_accepts_only_the_kf_targets(self) -> None:
        self.assertEqual(check_target("data/processed/kf_votes", "data/kf-votes", KF), ("data/processed/kf_votes", "data/kf-votes"))
        self.assertEqual(check_target("files/goteborg-kf", "master", KF), ("files/goteborg-kf", "master"))
        for path, branch in (
            ("data/processed/kf_votes", "main"),
            ("data/processed/kf_votes", "data/riksdag-votes"),
            ("files/goteborg-kf", "main"),
            ("files/riksdag", "master"),
            ("data/processed/riksdag_votes", "data/riksdag-votes"),
        ):
            with self.assertRaises(PublishError, msg=(path, branch)):
                check_target(path, branch, KF)
        # And the riksdag pipeline does not accept the KF targets.
        with self.assertRaises(PublishError):
            check_target("files/goteborg-kf", "master", RIKSDAG)
        with self.assertRaises(PublishError):
            prepare_data_branch(REPOSITORY_ROOT, REPOSITORY_ROOT / "nowhere", branch="data/riksdag-votes", pipeline=KF)

    def test_website_token(self) -> None:
        self.assertEqual(sorted(set(re.findall(r"secrets\.(\w+)", self.yaml))), ["WEBSITE_REPO_TOKEN"])
        website = self.yaml.split("- name: Check out website", 1)[1].split("\n      - ", 1)[0]
        self.assertIn("repository: edvinli/edvinli.github.io", website)
        self.assertIn("ref: master", website)
        self.assertIn("token: ${{ secrets.WEBSITE_REPO_TOKEN }}", website)

    def test_permissions_setup_and_failure_issue(self) -> None:
        permissions = self.yaml.split("\npermissions:\n", 1)[1].split("\njobs:", 1)[0]
        self.assertIn("contents: write", permissions)
        self.assertIn("issues: write", permissions)
        self.assertIn("uses: astral-sh/setup-uv@v5", self.yaml)
        self.assertIn("uv python install 3.12", self.yaml)
        self.assertIn("uv sync --frozen --python 3.12", self.yaml)
        self.assertIn('title="Göteborg KF votes update failing"', self.yaml)
        self.assertIn("apt-get install -y -q --no-install-recommends poppler-utils", self.yaml)
        self.assertRegex(self.yaml, r"(?m)^\s*if: failure\(\)$")

    def test_an_unreachable_portal_is_decided_by_the_outage_step(self) -> None:
        steps = self.yaml.split("\n      - ")
        build = next(step for step in steps if step.startswith("name: Build\n"))
        self.assertIn("id: build", build)
        self.assertIn('if [ "$status" -eq 75 ]; then', build)
        self.assertIn('echo "portal=unreachable" >> "$GITHUB_OUTPUT"', build)
        self.assertIn('exit "$status"', build)
        decide = next(step for step in steps if "scripts.kf_votes.outage" in step)
        self.assertIn("if: steps.build.outputs.portal == 'unreachable'", decide)
        self.assertIn("GH_TOKEN: ${{ github.token }}", decide)
        self.assertIn("actions: read", self.yaml.split("\npermissions:\n", 1)[1].split("\njobs:", 1)[0])
        # Before every step that publishes, so a run that is not tolerated publishes nothing.
        self.assertLess(self.yaml.index("scripts.kf_votes.outage"), self.yaml.index("publish commit"))

    def test_protocols_are_archived_on_the_data_branch(self) -> None:
        build = next(step for step in self.yaml.split("\n      - ") if step.startswith("name: Build\n"))
        self.assertIn('--cache-dir "$DATA_DIR/data/processed/kf_votes/protocols"', build)
        self.assertNotIn("actions/cache", self.yaml)
        # Committed with the outputs: the one data-branch path covers them.
        self.assertIn("publish commit --repo \"$DATA_DIR\" --path data/processed/kf_votes", self.yaml)

    def test_runs_every_kf_test_module(self) -> None:
        modules = sorted(p.stem for p in (REPOSITORY_ROOT / "tests").glob("test_kf_votes_*.py"))
        modules.append("test_riksdag_votes_publish")  # the shared git steps
        for module in modules:
            self.assertIn(f"tests.{module}", self.yaml, module)

    def test_header_documents_the_trigger_facts(self) -> None:
        self.assertIn("GITHUB_TOKEN\n#     push starts no workflow", self.raw)
        self.assertIn("full.yml", self.raw)
        self.assertIn("NEVER commits or pushes to simulator main", self.raw)
        self.assertIn("data/kf-votes if that branch exists", self.raw)


if __name__ == "__main__":
    unittest.main()
