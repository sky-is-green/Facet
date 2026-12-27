# Quality-plus failure-only pilot — stopped 2026-12-26

Stopped at user request to switch to the overthinking logit-bias line; partial
results are preserved and are **not** a complete failure-set score.

Completed phases:
- IFEval 95 strict-failed prompts at 4096: 44 strict pass, 12 loose-only, 39 fail (324 s).
- Vision150 8 failed items at 4096: 1 solved, 7 fail.
- Tools100 41 strict-failed items: 3 solved, 38 fail.
- Coding25 15 diagnostic failures at 32K: 0 solved, 5 wrong, 10 cap.
- AIME+GPQA 44 failures at 64K: **16/44 completed** when stopped; remaining 28 not run.
- reasoning100 12 failures at 96K: not started.

Partial analysis: `logs/quality-plus/analyze-partial-16.log`.
