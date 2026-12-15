# FixFirst backtest

History is the earliest 80% of `data/jobs.csv` by date, then job id: 1600 jobs, 2025-12-16 through 2026-10-04.
The test set is the latest 20%: 400 jobs, 2026-10-04 through 2026-12-15.
Predictor index: load_index on the history slice only (1600 jobs).
Baseline recommends the 3 most common parts for that appliance in the history slice. Ties break by part number.

hit@1: the top recommendation is a part that was actually used.
hit@3: at least one part that was actually used is in the top 3.
Simulated first-time-fix: every part that was actually used is in the top 3.

| Appliance | Model | Jobs | hit@1 | hit@3 | Simulated first-time-fix |
|---|---|---:|---:|---:|---:|
| refrigerator | FixFirst | 84 | 77.4% | 97.6% | 92.9% |
| refrigerator | Baseline | 84 | 19.0% | 58.3% | 48.8% |
| washer | FixFirst | 78 | 85.9% | 96.2% | 96.2% |
| washer | Baseline | 78 | 14.1% | 44.9% | 34.6% |
| dryer | FixFirst | 71 | 77.5% | 95.8% | 93.0% |
| dryer | Baseline | 71 | 19.7% | 52.1% | 52.1% |
| dishwasher | FixFirst | 104 | 78.8% | 92.3% | 92.3% |
| dishwasher | Baseline | 104 | 19.2% | 48.1% | 40.4% |
| range | FixFirst | 63 | 84.1% | 100.0% | 100.0% |
| range | Baseline | 63 | 6.3% | 39.7% | 39.7% |
| overall | FixFirst | 400 | 80.5% | 96.0% | 94.5% |
| overall | Baseline | 400 | 16.2% | 49.0% | 43.0% |
