# T5 amendment 004: operations — resilient CI schedule and protected-interval retry

**Status: FINAL.** Decided by the user on 2026-12-08 (approval of the fix plan
for run `48144320491`). Finalized at 2026-12-08T20:04:28Z.

**Effect.** It takes effect when committed with all of the following:

- its JSON record,
  `data/processed/calibration_2030/t5_amendments/004-operations-schedule-resilience.json`;
- that record's SHA-256 companion,
  `data/processed/calibration_2030/t5_amendments/004-operations-schedule-resilience.sha256`;
- its entry in `data/processed/calibration_2030/t5_amendments/index.json`.

**Scope.** It is append-only. It amends
`docs/calibration_2030_t5_shadow_preregistration.md` (frozen, body SHA-256
`bf93c128…`) §7, updating the CI schedule and refusal handling recorded in
T5 amendment 003 (`docs/calibration_2030_t5_amendment_003.md`). It changes no
arm, target, seed, metric, cadence, archive rule or decision rule, and makes
no change to `diagnostics/calibration_2030/t5_shadow.py`.

## Evidence motivating the change

Since T5 amendment 003 took effect on 2026-11-19, all five workflow failures
(`45248165846`, `45465283628`, `46505645189`, `47916546564`, `48144320491`)
had the same cause: GitHub Actions delivered the single daily `07:23 UTC`
cron tick 8–14 hours late, starting the `Capture` step inside the protected
interval `18:30–22:00 UTC`, where `t5_shadow.py` correctly refuses with exit
code `3`. Under amendment 003, only the missing-anchor refusal was tolerated
Monday–Saturday, so every delayed run failed and commented on issue `#60`.

## What changes

In `.github/workflows/calibration-2030-t5-shadow.yml` on `main`:

- **Two daily ticks 12 hours apart.** Replace `- cron: "23 7 * * *"` with:
  - `- cron: "23 0 * * *"` (00:23 UTC); and
  - `- cron: "23 12 * * *"` (12:23 UTC).

  Both nominal times lie outside `18:30–22:00 UTC`. Their bad-lag bands into
  `[18:30, 22:00)` (`[18h07m, 21h37m)` and `[6h07m, 9h37m)`) are disjoint, so
  under any constant schedule delivery lag at least one tick lands outside the
  protected interval. Weeks that already have a committed capture skip the
  `Capture` step.
- **Tolerates scheduled protected-interval refusals Monday–Saturday.** On
  `schedule` runs Monday–Saturday (`date -u +%u != 7`), an exit-`3` refusal
  whose stderr contains `"inside the protected interval"` is reported as a
  warning (`committed=no`, exit `0`, followed by `Verify the archive`) and
  retried on the next scheduled run.
- **Sunday and manual dispatches still fail loudly.** On Sunday (day `7`,
  the last day before a week is missed under §3.1/§4.2) and on manual
  `workflow_dispatch` runs, a protected-interval refusal still fails the
  workflow.
- **Runner guard unchanged.** `diagnostics/calibration_2030/t5_shadow.py`
  continues to enforce the `18:30–22:00 UTC` refusal unconditionally.
