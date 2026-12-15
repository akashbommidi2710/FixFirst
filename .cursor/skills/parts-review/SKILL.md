---
name: parts-review
description: Review FixFirst predictions or code changes against Sears Home Services business rules. Use when asked to review predictions, a PR, or the predictor output.
---
# Parts review: Sears business rules

Check each prediction (or the code that produces predictions) against these rules.
Report a table: Rule | PASS/FAIL | Evidence. Then list concrete fixes.

1. Never more than 3 parts on the carry list.
2. Every part_number must exist in fixfirst/catalog.py and start with MOCK-.
3. Confidences are between 0 and 1 and sorted in descending order.
4. Sealed-system parts (sealed_system=true) must carry the note "Requires EPA 608-certified technician".
5. Gas parts (gas=true) must carry the note "Gas safety check required on arrival".
6. Every reason must cite evidence: a matched error code or a count of similar past jobs.
7. If the model family is unknown, the explanation must say it fell back to appliance-level data.
8. Explanations must be plain English, with no internal variable names.

To review live predictions: start the API, POST these 5 cases to /predict and review the outputs:
- Kenmore refrigerator, "fridge warm freezer fine", ER-FF
- Whirlpool washer, "wont drain water stays in drum"
- GE range, "oven wont heat smell gas"
- Samsung refrigerator, "clicking no cooling compressor hot"
- LG dishwasher, model "ZZ-UNKNOWN-1", "not cleaning dishes"
