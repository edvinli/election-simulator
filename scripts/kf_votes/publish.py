"""Git steps of the scheduled kommunfullmäktige workflow (``.github/workflows/kf-votes.yml``).

    python -m scripts.kf_votes.publish prepare --repo simulator --worktree data-branch
    python -m scripts.kf_votes.publish status --repo data-branch --path data/processed/kf_votes
    python -m scripts.kf_votes.publish commit --repo data-branch --path data/processed/kf_votes \\
        --branch data/kf-votes --message "..."
    python -m scripts.kf_votes.publish wait --repository edvinli/election-simulator
    python -m scripts.kf_votes.publish commit --repo website --path files/goteborg-kf --branch master --message "..."

The riksdag workflow's steps (``scripts.riksdag_votes.publish``, which
documents them) with this pipeline's two targets: the outputs on the
append-only branch ``data/kf-votes`` and the website copy under
``files/goteborg-kf`` on master. Nothing else, and never simulator main.
"""

from __future__ import annotations

import sys

from scripts.riksdag_votes.publish import Pipeline, main

from .constants import DATA_BRANCH, MANIFEST_FILENAME, PROCESSED_DIR_RELATIVE, WEBSITE_BRANCH, WEBSITE_DIR_RELATIVE

KF = Pipeline(
    data_branch=DATA_BRANCH,
    targets={PROCESSED_DIR_RELATIVE: DATA_BRANCH, WEBSITE_DIR_RELATIVE: WEBSITE_BRANCH},
    not_worth_a_commit_alone=(f"{PROCESSED_DIR_RELATIVE}/{MANIFEST_FILENAME}",),
)

if __name__ == "__main__":
    sys.exit(main(pipeline=KF))
