# FixFirst — agent instructions

## What this is
FixFirst predicts which parts a Sears Home Services technician should carry for a job,
from brand, appliance, model number, error code and symptom text.

## Hard rules
- Synthetic data only. All part numbers start with MOCK-. Never use or fetch real data.
- LLM calls are allowed only inside fixfirst/llm_ranker.py, server-side, with a deterministic fallback.
- The retrieval scorer stays pure Python and deterministic (seed 42). No other network calls at runtime.
- The API contract in fixfirst/schemas.py is frozen. Do not change it unless the task explicitly says so.
- Only edit the files your task names. If you need to touch another file, stop and say why.
- README.md is the exception. Update it in the same commit when behavior, commands, data, or layout change, even if the task did not name it, and say so in the summary.
- Never push to main. Work on a branch and open a PR.
- Do not add dependencies beyond requirements.txt without stating why in your summary.

## Stack and commands
- Python 3.11, FastAPI, Pydantic v2, scikit-learn, pytest.
- Install: pip install -r requirements.txt
- Generate data: python data/generate_mock.py
- Run API: uvicorn fixfirst.api:app --reload   (UI at http://localhost:8000)
- Tests: pytest -q
- Backtest: python eval/backtest.py
- Default mode is hybrid. Set PREDICTOR_MODE=deterministic to skip the LLM. The backtest stays deterministic unless you pass --mode hybrid.

## Conventions
- Type hints everywhere; small pure functions; docstrings on public functions.
- Every behaviour change comes with a test.
- Keep explanations human-readable: a technician should understand every "reason".
- Keep README.md current. Refresh the Status table and add one line at the top of Recent changes in the same commit.

## Definition of done
- pytest passes, the backtest runs, and your summary lists the files changed and how you verified them.
- README.md matches the change.
