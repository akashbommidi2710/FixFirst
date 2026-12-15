# FixFirst

FixFirst tells a Sears Home Services technician which parts to load on the truck before a job. It takes the brand, the appliance, the model number, an optional error code, and a short description of the symptom, then returns a carry list of at most three parts. Each part comes with a confidence and a reason a technician can read.

All of the history is synthetic. Every part number is invented and starts with `MOCK-`.

## Status

The catalogue, the job history, and the predict contract are in the tree. Scoring is the next piece. `fixfirst.predictor.predict` raises `NotImplementedError` until that lands. The HTTP service, the test suite, and the backtest are later commits.

| Piece | Where it stands |
| --- | --- |
| Fault catalogue | 30 faults and 40 `MOCK-` parts in `fixfirst/catalog.py` |
| Job history | 2,000 closed jobs in `data/jobs.csv` |
| Predict contract | Frozen models in `fixfirst/schemas.py` |
| Scoring | Stub in `fixfirst/predictor.py` |
| HTTP service, tests, backtest | Later commits |

## Layout

- `fixfirst/catalog.py` holds the faults, parts, and error codes.
- `fixfirst/schemas.py` holds the frozen request and response models.
- `fixfirst/predictor.py` is the scoring entry point.
- `data/generate_mock.py` writes the job history.
- `data/jobs.csv` is the committed history of 2,000 jobs.
- `requirements.txt` lists FastAPI, Uvicorn, Pydantic v2, scikit-learn, pytest, and httpx.

## Setup

Use Python 3.11 or newer, from the repo root:

```bash
pip install -r requirements.txt
python data/generate_mock.py
```

The generator uses random seed 42. The same seed and the same calendar day reproduce `data/jobs.csv`. The committed file matches 15 December 2026. Running the script on a later day rewrites the date column and leaves the other columns unchanged.

## Catalogue

Five appliances: refrigerator, washer, dryer, dishwasher, and range. Six faults each. A fault has three to five symptom phrases, at least one error code, and one or two parts. The part weights on a fault sum to 1, highest weight first.

The history uses Kenmore, Whirlpool, LG, Samsung, GE, and Frigidaire. A model number looks like `KM-RF-5506`: a brand code, an appliance code, and four digits. Eight model numbers repeat inside each brand and appliance, so the same family shows up on many jobs.

About 40% of jobs leave the error code blank. About 70% were fixed on the first visit. Symptom text includes shorthand and small typos, so later matching has to tolerate a messy complaint.

Three parts carry an extra safety flag for when scoring starts writing notes:

- `MOCK-RF-1011` Compressor is a sealed-system part. Its reason must include "Requires EPA 608-certified technician".
- `MOCK-DR-2220` Gas valve coil kit, `MOCK-RG-3001` Oven igniter, and `MOCK-RG-3030` Surface burner igniter are gas parts. Their reasons must include "Gas safety check required on arrival".

## Predict contract

These models stay as they are unless a task explicitly changes them.

A predict request has `brand`, `appliance`, `model_number`, `symptom` (at least 3 characters), and an optional `error_code`.

A predict response has:

- `parts`, a list of `part_number`, `part_name`, `confidence` from 0 to 1, and `reason`
- `explanation`
- `similar_jobs_count`
- `model_family_matched`

A health response has `status` and `jobs_loaded`.

When scoring is filled in, confidences are sorted from high to low, ties break on part number, and the carry list stops at three parts. A reason cites a matched error code or a count of similar past jobs. If the model family is unknown, the explanation says the result fell back to appliance-level data. The wording stays in plain English.

## Keeping this file current

Update this README in the same commit that changes behavior, commands, data, or layout. Refresh the Status table and add one line at the top of Recent changes.

## Recent changes

- README now describes the current tree, and later commits keep it up to date.
- Catalogue, 2,000-job history, and the frozen predict contract. Scoring is still a stub.
- Foundation: project rules, dependencies, and agent instructions.
