# FixFirst

FixFirst tells a Sears Home Services technician which parts to load on the truck before a job. It takes the brand, the appliance, the model number, an optional error code, and a short description of the symptom, then returns a carry list of at most three parts. Each part comes with a confidence and a reason a technician can read.

All of the history is synthetic. Every part number is invented and starts with `MOCK-`.

## Status

The default is hybrid. The model sees every catalogue part for that appliance and chooses at most three, using the symptom, brand, appliance, model number, and error code. It is not shown past jobs. A clear symptom and error code should score 0.85 or higher. A plausible extra part sits around 0.55 to 0.75. Below 0.40 means the complaint is too vague. If the call fails, the response keeps the deterministic list and says the re-ranker was unavailable. That fallback mixes the error code (0.40), similar past jobs (0.45), and how often each part is used (0.15). Samsung, LG, and Whirlpool panel codes win over the generic catalogue on that path. When the top part is below 0.40, `low_confidence` is true and the page shows the note on a `#005B99` badge. The published backtest is the deterministic scorer: 80.8% hit@1, 96.0% hit@3, and 94.5% simulated first-time-fix on the latest 20% of the history.

| Piece | Where it stands |
| --- | --- |
| Fault catalogue | 30 faults and 40 `MOCK-` parts in `fixfirst/catalog.py` |
| Job history | 2,000 closed jobs in `data/jobs.csv` |
| Predict contract | `fixfirst/schemas.py`, including `low_confidence` and `predictor_mode` |
| Scoring | Retrieval in `fixfirst/predictor.py`. Hybrid asks the model to choose from the full catalogue |
| HTTP service | `fixfirst/api.py`. Phone-first page in Sears blue `#005B99`, with a charcoal dark mode |
| Tests and backtest | `tests/` and `eval/backtest.py` |

## Layout

- `fixfirst/catalog.py` holds the faults, parts, and error codes.
- `fixfirst/schemas.py` holds the request and response models, including `low_confidence` and `predictor_mode`.
- `fixfirst/predictor.py` scores the carry list and, in hybrid mode, asks the model to choose.
- `fixfirst/llm_ranker.py` is the only place that calls the model.
- `fixfirst/text.py` normalises symptom text before matching.
- `fixfirst/api.py` serves `/predict`, `/health`, and the technician page.
- `ui/index.html` is the phone-first technician page. Model numbers and error codes are dropdowns for the chosen brand and appliance, with a type-your-own option. Light mode is white with Sears blue `#005B99`. Dark mode is charcoal, and the same blue stays on the banner, buttons, and bars.
- `data/generate_mock.py` writes the job history.
- `data/jobs.csv` is the committed history of 2,000 jobs.
- `tests/` covers scoring, the model client, brand codes, the low-confidence flag, text, the page, and the backtest.
- `eval/backtest.py` scores FixFirst against a most-common-parts baseline. It stays deterministic unless you pass `--mode hybrid`.
- `requirements.txt` lists FastAPI, Uvicorn, Pydantic v2, scikit-learn, pytest, httpx, openai, and python-dotenv.

## Setup

Use Python 3.11 or newer, from the repo root:

```bash
pip install -r requirements.txt
python data/generate_mock.py
uvicorn fixfirst.api:app --reload
pytest -q
python eval/backtest.py
```

The service listens on http://localhost:8000.

Copy `.env.example` to `.env` for hybrid mode. Set `LLM_BASE_URL`, `LLM_API_KEY`, and `LLM_MODEL` there. `PREDICTOR_MODE=deterministic` skips the model. Do not commit `.env`.

The generator uses random seed 42. The same seed and the same calendar day reproduce `data/jobs.csv`. The committed file matches 15 December 2026. Running the script on a later day rewrites the date column and leaves the other columns unchanged.

## Catalogue

Five appliances: refrigerator, washer, dryer, dishwasher, and range. Six faults each. A fault has three to five symptom phrases, at least one error code, and one or two parts. The part weights on a fault sum to 1, highest weight first.

The history uses Kenmore, Whirlpool, LG, Samsung, GE, and Frigidaire. A model number looks like `KM-RF-5506`: a brand code, an appliance code, and four digits. Eight model numbers repeat inside each brand and appliance, so the same family shows up on many jobs.

About 40% of jobs leave the error code blank. About 70% were fixed on the first visit. Symptom text includes shorthand and small typos. ``fridg`` and ``frig`` become fridge, ``dw`` becomes dishwasher, ``n/c`` becomes not cooling, ``lkg`` becomes leaking, and ``nh`` becomes not heating.

Samsung, LG, and Whirlpool each have at least two panel codes per appliance. A Samsung washer that will not drain shows `5C`, and an LG washer with the same fault shows `OE`. Any other brand, or a code the brand does not list, falls back to the generic catalogue code. The reason names which map matched.

Three parts add a safety note on the reason:

- `MOCK-RF-1011` Compressor is a sealed-system part. Its reason includes "Requires EPA 608-certified technician".
- `MOCK-DR-2220` Gas valve coil kit, `MOCK-RG-3001` Oven igniter, and `MOCK-RG-3030` Surface burner igniter are gas parts. Their reasons include "Gas safety check required on arrival".

## Predict contract

These models stay as they are unless a task explicitly changes them.

A predict request has `brand`, `appliance`, `model_number`, `symptom` (at least 3 characters), and an optional `error_code`.

A predict response has:

- `parts`, a list of `part_number`, `part_name`, `confidence` from 0 to 1, and `reason`
- `explanation`
- `similar_jobs_count`
- `model_family_matched`
- `low_confidence`, true when the top part's confidence is below 0.40
- `predictor_mode`, `hybrid` or `deterministic`

A health response has `status` and `jobs_loaded`.

The carry list stops at three parts. Confidences run from 0 to 1, highest first, and ties break on part number.

In hybrid mode the model writes one sentence a technician can use. Sealed-system and gas notes are added afterward when the part needs them. The explanation says the model chose the parts from that appliance's catalogue. It does not mention similar jobs. `similar_jobs_count` is still the number of retrieved neighbours.

On the deterministic path, a reason cites a matched error code or a count of similar past jobs. If the model family is unknown, that explanation says the result fell back to appliance-level data.

When the top confidence is below 0.40, `low_confidence` is true, the explanation asks the dispatcher to call the customer before the truck rolls, and the page shows that note on a `#005B99` badge.

## Keeping this file current

Update this README in the same commit that changes behavior, commands, data, or layout. Refresh the Status table and add one line at the top of Recent changes.

## Recent changes

- The page lists known model numbers and error codes for the chosen brand and appliance. The model also receives the model number, and a clear match should score 0.85 or higher.
- README now matches the hybrid ranker: the model chooses from the full catalogue and is not shown past jobs. The deterministic mix is the fallback, and the published backtest is that fallback.
- README status, layout, and setup now match the hybrid ranker and the phone page.
- Hybrid ranking asks the model to choose from the full appliance catalogue. Any failure keeps the deterministic carry list.
- Dark mode is a charcoal page with separate cards. Sears blue #005B99 stays the banner, buttons, and bars.
- Symptom text now expands more technician shorthand, including fridg, lkg, and nh. Held-out hit@3 stayed 96.0%. hit@1 moved from 80.5% to 80.8%.
- The technician page uses Sears navy and white.
- README status now describes brand-specific codes and the low-confidence warning together.
- Predictions now include `low_confidence`. It is true when the top part is below 0.40, and the technician page shows an amber warning.
- Samsung, LG, and Whirlpool have their own error codes, and other codes still use the generic catalogue. The predict contract is unchanged. Held-out hit@3 stayed 96.0%.
- Scoring, the HTTP service, tests, and the backtest are in the tree. The predict contract is unchanged. On 400 held-out jobs, FixFirst hit@1 is 80.5%, hit@3 is 96.0%, and simulated first-time-fix is 94.5%.
- README now describes the current tree, and later commits keep it up to date.
- Catalogue, 2,000-job history, and the frozen predict contract. Scoring is still a stub.
- Foundation: project rules, dependencies, and agent instructions.
