# FPL decision system: team #14

Entry 4413318, mini-league 965440 (14 managers). Everything runs on GitHub Actions; no computer is needed.

| File | What it does | Runs on GitHub |
| --- | --- | --- |
| `.github/workflows/snapshot.yml` | Copies official FPL data into `data/` | 8 times a day, often late |
| `.github/workflows/elite.yml` | Runs `fpl_system.py all` after each snapshot | Yes |
| `fpl_system.py` | Top-200 tracking and prediction archive. `decide` prints transfer options privately | `all` only |
| `fpl_model.py` | Data checks, projections, in-season backtest | Through `fpl_system.py` |
| `fpl_backtest.py` | Tests on three unseen past seasons | No, run on request |
| `my_moves.json` | Transfers already made but not public until the deadline | Read by `decide` |
| `fpl_validate.py` | Model v1.0, kept for the record | No |

Records are write-once: `data/elite/cohort_gw*.json` (managers fixed before a deadline), `data/elite/squads_gw*.json` (their teams after it) and `data/predictions/`. Tables in `data/elite/*.csv` are rebuilt from those records.

This repository is public, so decisions and planned transfers are not published here.

## Origin

Forked from Unholy-smoke/fpl-mirror, which was written for a manager named Ben and a nine-manager league. The snapshot workflow and `tools/` come from there. Comments mentioning Ben, nine managers or a Windows PC are inherited and do not apply. `data/rivals/` also keeps old files from that league; only entries in league 965440 are used. Do not press "Sync fork" without checking that `config.json` still holds the two numbers above.
