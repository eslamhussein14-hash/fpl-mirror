# FPL decision system: team #14

Entry 4413318, mini-league 965440 (14 managers). Everything runs on GitHub Actions; no computer is needed.

| File | What it does | Runs on GitHub |
| --- | --- | --- |
| `.github/workflows/snapshot.yml` | Copies official FPL data into `data/` | 8 times a day, often late |
| `.github/workflows/elite.yml` | Runs `fpl_system.py all` after each snapshot | Yes |
| `fpl_system.py` | Self-checks, top-200 tracking, prediction archive, source registry. `decide` prints the one decision report, privately | `all` only |
| `fpl_model.py` | Data checks, projections (v1.4), in-season backtest and calibration | Through `fpl_system.py` |
| `fpl_backtest.py` | Point-in-time accuracy, captain and transfer tests on six past seasons | No, run on request |
| `fpl_tests.py` | 18 regression tests | When code changes |
| `my_moves.json` | No longer used; safe to delete | No |
| `fpl_validate.py` | Model v1.0, kept for the record | No |

Records are write-once: `data/elite/cohort_gw*.json` (managers fixed before a deadline), `data/elite/squads_gw*.json` (their teams after it) and `data/predictions/`. Tables in `data/elite/*.csv` and `data/predictions/archive.csv` are rebuilt from those records, and a check fails the run if they disagree. `data/sources.csv` lists every source and when it last worked.

Values are labelled OBSERVED, DERIVED, ESTIMATED, MISSING, UNAVAILABLE or STALE. A missing value is never read as zero. If a critical check fails, no recommendation is made.

## Is the last run good?

Open `data/run_status.json`, or the Actions tab. SUCCESS: everything published. PARTIAL: an optional step failed and its old files were kept. FAILED: a critical step stopped the run. A step publishes all of its files or none.

## What is proven

- Projections beat a season average in all six past seasons.
- Regular transfers beat making none in all six. The optimizer is NOT proven to beat buying players in form, and the 2.5-point threshold is provisional.
- Captaining Haaland unless another player is projected 1.0 higher beat always captaining him in all four seasons tested.
- Chips, top-200 behaviour and win probabilities are experimental and not used in the advice.

The folder layout stays flat on purpose: it is maintained from a phone, and GitHub's mobile upload handles single files best. Earlier model versions: v1.0 `fpl_validate.py`; v1.1 commit `e7e0b073`; v1.2 commit `ecdeaf20`; v1.3 commit `85532bcc`.

This repository is public, so decisions and planned transfers are not published here.

## Origin

Forked from Unholy-smoke/fpl-mirror, which was written for a manager named Ben and a nine-manager league. The snapshot workflow and `tools/` come from there. Comments mentioning Ben, nine managers or a Windows PC are inherited and do not apply. `data/rivals/` also keeps old files from that league; only entries in league 965440 are used. Do not press "Sync fork" without checking that `config.json` still holds the two numbers above.
