"""Predict the parts a technician should carry for one job.

Three signals are mixed for every catalogue part on the appliance:

* error code (0.40): catalogue probability of the part given the code
* similar jobs (0.45): TF-IDF cosine neighbours among past jobs of that appliance
* appliance prior (0.15): how often the part was used on that appliance

The TF-IDF index is built once, from ``data/jobs.csv``, with seed 42.
Hybrid is the default: the top candidates are re-ranked by the server-side
model, and any failure falls back to this score. Set ``PREDICTOR_MODE=deterministic``
to skip the model.
"""

from __future__ import annotations

import csv
import os
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from fixfirst.catalog import APPLIANCES, Fault, Part, fault_for_error_code, faults_for_appliance
from fixfirst.schemas import PartPrediction, PredictResponse
from fixfirst.text import normalise_symptom

JOBS_PATH = Path(__file__).resolve().parents[1] / "data" / "jobs.csv"

_ERROR_WEIGHT = 0.40
_SIMILAR_WEIGHT = 0.45
_PRIOR_WEIGHT = 0.15
_NEIGHBOURS = 50
_CANDIDATE_LIMIT = 8
_LLM_JOBS = 5
_FAMILY_WEIGHT = 1.5
_SEED = 42
_FALLBACK_NOTE = (
    " The re-ranker was unavailable, so this is the deterministic carry list."
)

_EPA_NOTE = "Requires EPA 608-certified technician."
_GAS_NOTE = "Gas safety check required on arrival."


@dataclass(frozen=True)
class _Job:
    """One closed job, reduced to the fields the scorer needs."""

    job_id: str
    appliance: str
    family: str
    parts: tuple[str, ...]
    brand: str
    symptom: str
    error_code: str


@dataclass(frozen=True)
class _Neighbours:
    """How the top similar jobs voted, plus the weight of that vote."""

    support: dict[str, int]
    boosted: dict[str, float]
    total_weight: float
    count: int
    top_jobs: tuple[_Job, ...] = ()


@dataclass
class _Index:
    """Job history plus the TF-IDF matrix built from it."""

    path: Path
    jobs: tuple[_Job, ...]
    vectorizer: TfidfVectorizer | None
    matrix: object | None
    rows_for_appliance: dict[str, tuple[int, ...]]
    families_for_appliance: dict[str, frozenset[str]]
    prior: dict[str, dict[str, float]]


_INDEX: _Index | None = None


def model_family(model_number: str) -> str:
    """Return the brand-appliance prefix of a model number.

    ``KM-RF-5506`` belongs to family ``KM-RF``. A number without that prefix
    is returned unchanged, uppercased, so it can be compared with history.
    """
    pieces = [piece for piece in model_number.strip().upper().split("-") if piece]
    if len(pieces) >= 2:
        return f"{pieces[0]}-{pieces[1]}"
    return "-".join(pieces)


def load_index(path: Path | None = None) -> _Index:
    """Load the job history and build the TF-IDF index once.

    A later call with the same path returns the index already in memory.
    """
    global _INDEX
    chosen = (path or JOBS_PATH).resolve()
    if _INDEX is not None and _INDEX.path == chosen:
        return _INDEX
    random.seed(_SEED)
    np.random.seed(_SEED)
    _INDEX = _build_index(chosen)
    return _INDEX


def jobs_loaded() -> int:
    """Return how many historical jobs are in memory, loading them if needed."""
    return len(load_index().jobs)


def _configured_mode() -> str:
    """Return the scorer for this process. Hybrid is the default.

    ``PREDICTOR_MODE=deterministic`` keeps the retrieval list and makes no
    model call. Any other value, including an unset variable, uses hybrid.
    """
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).resolve().parents[1] / ".env")
    if os.getenv("PREDICTOR_MODE", "hybrid").strip().lower() == "deterministic":
        return "deterministic"
    return "hybrid"


def _hybrid_response(
    *,
    brand: str,
    appliance: str,
    symptom: str,
    submitted_code: str,
    family: str,
    family_matched: bool,
    code: str | None,
    fault_name: str | None,
    neighbours: _Neighbours,
    error_weights: dict[str, float],
    prior: dict[str, float],
    catalogue: tuple[Part, ...],
    ranked: list[PartPrediction],
    explanation: str,
    limit: int,
) -> PredictResponse:
    """Re-rank the top candidates, or return the deterministic list with a note."""
    from fixfirst.llm_ranker import CandidatePart, SimilarJob, rerank, with_safety_notes

    pool = _rank_parts(
        catalogue,
        error_weights=error_weights,
        neighbours=neighbours,
        prior=prior,
        code=code,
        fault_name=fault_name,
        top_k=_CANDIDATE_LIMIT,
    )
    by_number = {part.part_number: part for part in catalogue}
    candidates = [
        CandidatePart(
            part_number=item.part_number,
            part_name=item.part_name,
            sealed_system=by_number[item.part_number].sealed_system,
            gas=by_number[item.part_number].gas,
        )
        for item in pool
        if item.part_number in by_number
    ]
    similar_jobs = [
        SimilarJob(
            brand=job.brand,
            symptom=job.symptom,
            error_code=job.error_code,
            parts_used=job.parts,
        )
        for job in neighbours.top_jobs
    ]
    chosen = rerank(
        symptom=symptom,
        brand=brand,
        appliance=appliance,
        error_code=submitted_code or None,
        candidates=candidates,
        similar_jobs=similar_jobs,
    )
    if not chosen:
        return PredictResponse(
            parts=ranked,
            explanation=f"{explanation}{_FALLBACK_NOTE}",
            similar_jobs_count=neighbours.count,
            model_family_matched=family_matched,
            predictor_mode="hybrid",
        )
    parts = [
        PartPrediction(
            part_number=item.part_number,
            part_name=by_number[item.part_number].part_name,
            confidence=item.confidence,
            reason=with_safety_notes(
                item.reason,
                sealed_system=by_number[item.part_number].sealed_system,
                gas=by_number[item.part_number].gas,
            ),
        )
        for item in chosen[:limit]
        if item.part_number in by_number
    ]
    if not parts:
        return PredictResponse(
            parts=ranked,
            explanation=f"{explanation}{_FALLBACK_NOTE}",
            similar_jobs_count=neighbours.count,
            model_family_matched=family_matched,
            predictor_mode="hybrid",
        )
    hybrid_explanation = _explanation(
        brand=brand,
        appliance=appliance,
        family=family,
        family_matched=family_matched,
        neighbour_count=neighbours.count,
        code=code,
        fault_name=fault_name,
        submitted_code=submitted_code,
        parts=parts,
    )
    return PredictResponse(
        parts=parts,
        explanation=hybrid_explanation,
        similar_jobs_count=neighbours.count,
        model_family_matched=family_matched,
        predictor_mode="hybrid",
    )


def predict(
    brand: str,
    appliance: str,
    model_number: str,
    symptom: str,
    error_code: str | None = None,
    top_k: int = 3,
) -> PredictResponse:
    """Return the parts a technician should carry for one job.

    Args:
        brand: Appliance brand, for example Kenmore.
        appliance: refrigerator, washer, dryer, dishwasher, or range.
        model_number: Full model number. The family is the brand-appliance prefix.
        symptom: Free-text complaint.
        error_code: Panel code when the customer reported one.
        top_k: Maximum number of parts to return.

    Raises:
        ValueError: If ``appliance`` is not one of the five catalogue appliances.
    """
    appliance_key = appliance.strip().lower()
    if appliance_key not in APPLIANCES:
        known = ", ".join(APPLIANCES)
        raise ValueError(f"Unknown appliance {appliance!r}. Expected one of: {known}.")

    index = load_index()
    family = model_family(model_number)
    family_matched = family in index.families_for_appliance.get(appliance_key, frozenset())
    error_weights, code, fault_name = _error_signal(error_code, appliance_key)
    neighbours = _similar_jobs(
        index,
        appliance_key,
        normalise_symptom(symptom),
        family,
        family_matched,
    )
    limit = max(0, top_k)
    prior = index.prior.get(appliance_key, {})
    catalogue = _candidates(appliance_key)
    ranked = _rank_parts(
        catalogue,
        error_weights=error_weights,
        neighbours=neighbours,
        prior=prior,
        code=code,
        fault_name=fault_name,
        top_k=limit,
    )
    submitted_code = (error_code or "").strip()
    explanation = _explanation(
        brand=brand.strip(),
        appliance=appliance_key,
        family=family,
        family_matched=family_matched,
        neighbour_count=neighbours.count,
        code=code,
        fault_name=fault_name,
        submitted_code=submitted_code,
        parts=ranked,
    )
    if _configured_mode() != "hybrid":
        return PredictResponse(
            parts=ranked,
            explanation=explanation,
            similar_jobs_count=neighbours.count,
            model_family_matched=family_matched,
            predictor_mode="deterministic",
        )
    return _hybrid_response(
        brand=brand.strip(),
        appliance=appliance_key,
        symptom=symptom,
        submitted_code=submitted_code,
        family=family,
        family_matched=family_matched,
        code=code,
        fault_name=fault_name,
        neighbours=neighbours,
        error_weights=error_weights,
        prior=prior,
        catalogue=catalogue,
        ranked=ranked,
        explanation=explanation,
        limit=limit,
    )


def _build_index(path: Path) -> _Index:
    """Read the CSV and fit TF-IDF on the normalised symptoms."""
    jobs: list[_Job] = []
    symptoms: list[str] = []
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            jobs.append(
                _Job(
                    job_id=row["job_id"].strip(),
                    appliance=row["appliance"].strip().lower(),
                    family=model_family(row["model_number"]),
                    parts=tuple(
                        part.strip() for part in row["parts_used"].split(";") if part.strip()
                    ),
                    brand=row.get("brand", "").strip(),
                    symptom=row.get("symptom", "").strip(),
                    error_code=row.get("error_code", "").strip(),
                )
            )
            symptoms.append(normalise_symptom(row["symptom"]))

    vectorizer: TfidfVectorizer | None = None
    matrix: object | None = None
    if symptoms:
        vectorizer = TfidfVectorizer(
            lowercase=False,
            norm="l2",
            use_idf=True,
            smooth_idf=True,
            sublinear_tf=False,
            ngram_range=(1, 1),
            min_df=1,
            token_pattern=r"(?u)\b[a-z0-9][a-z0-9]+\b",
            dtype=np.float64,
        )
        matrix = vectorizer.fit_transform(symptoms)

    rows: dict[str, list[int]] = defaultdict(list)
    families: dict[str, set[str]] = defaultdict(set)
    use_counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for index, job in enumerate(jobs):
        rows[job.appliance].append(index)
        if job.family:
            families[job.appliance].add(job.family)
        for part_number in job.parts:
            use_counts[job.appliance][part_number] += 1

    prior = {
        appliance: {part: count / total for part, count in counts.items()}
        for appliance, counts in use_counts.items()
        if (total := sum(counts.values()))
    }
    return _Index(
        path=path,
        jobs=tuple(jobs),
        vectorizer=vectorizer,
        matrix=matrix,
        rows_for_appliance={name: tuple(indexes) for name, indexes in rows.items()},
        families_for_appliance={name: frozenset(found) for name, found in families.items()},
        prior=prior,
    )


def _candidates(appliance: str) -> tuple[Part, ...]:
    """Return each catalogue part for an appliance once, in part-number order."""
    found: dict[str, Part] = {}
    for fault in faults_for_appliance(appliance):
        for item in fault.parts:
            found.setdefault(item.part.part_number, item.part)
    return tuple(found[number] for number in sorted(found))


def _error_signal(
    error_code: str | None,
    appliance: str,
) -> tuple[dict[str, float], str | None, str | None]:
    """Return part weights, the display code, and a plain-English fault name.

    Unknown codes, blank codes, and codes that belong to another appliance
    contribute no weight.
    """
    submitted = (error_code or "").strip()
    if not submitted:
        return {}, None, None
    fault: Fault | None = fault_for_error_code(submitted)
    if fault is None or fault.appliance != appliance:
        return {}, None, None
    weights = {item.part.part_number: item.weight for item in fault.parts}
    return weights, submitted.upper(), fault.fault_id.replace("_", " ")


def _similar_jobs(
    index: _Index,
    appliance: str,
    symptom: str,
    family: str,
    family_matched: bool,
) -> _Neighbours:
    """Take the closest past jobs for this appliance and tally the parts they used.

    Jobs from the requested model family count 1.5 times when that family is
    present in the history. The tally itself stays an unweighted job count so
    a reason can say "used in 31 of 47 similar past jobs".
    """
    rows = index.rows_for_appliance.get(appliance, ())
    if not rows or index.vectorizer is None or index.matrix is None:
        return _Neighbours(support={}, boosted={}, total_weight=0.0, count=0)

    query = index.vectorizer.transform([symptom])
    similarities = cosine_similarity(query, index.matrix[list(rows)]).ravel()
    order = sorted(
        range(len(rows)),
        key=lambda position: (-float(similarities[position]), index.jobs[rows[position]].job_id),
    )
    chosen = order[:_NEIGHBOURS]

    support: dict[str, int] = defaultdict(int)
    boosted: dict[str, float] = defaultdict(float)
    total_weight = 0.0
    for position in chosen:
        job = index.jobs[rows[position]]
        weight = _FAMILY_WEIGHT if family_matched and job.family == family else 1.0
        total_weight += weight
        for part_number in job.parts:
            support[part_number] += 1
            boosted[part_number] += weight
    top_jobs = tuple(index.jobs[rows[position]] for position in chosen[:_LLM_JOBS])
    return _Neighbours(
        support=dict(support),
        boosted=dict(boosted),
        total_weight=total_weight,
        count=len(chosen),
        top_jobs=top_jobs,
    )


def _rank_parts(
    parts: tuple[Part, ...],
    *,
    error_weights: dict[str, float],
    neighbours: _Neighbours,
    prior: dict[str, float],
    code: str | None,
    fault_name: str | None,
    top_k: int,
) -> list[PartPrediction]:
    """Mix the three signals and return the strongest parts."""
    scored: list[tuple[float, Part, int]] = []
    for part in parts:
        number = part.part_number
        similar = (
            neighbours.boosted.get(number, 0.0) / neighbours.total_weight
            if neighbours.total_weight
            else 0.0
        )
        raw = (
            _ERROR_WEIGHT * error_weights.get(number, 0.0)
            + _SIMILAR_WEIGHT * similar
            + _PRIOR_WEIGHT * prior.get(number, 0.0)
        )
        confidence = round(min(1.0, max(0.0, raw)), 6)
        scored.append((confidence, part, neighbours.support.get(number, 0)))

    scored.sort(key=lambda item: (-item[0], item[1].part_number))
    chosen = scored[:top_k]
    return [
        PartPrediction(
            part_number=part.part_number,
            part_name=part.part_name,
            confidence=confidence,
            reason=_reason(
                part,
                code=code,
                fault_name=fault_name,
                on_fault=part.part_number in error_weights,
                used_in=used_in,
                neighbour_count=neighbours.count,
            ),
        )
        for confidence, part, used_in in chosen
        if confidence > 0 or not any(item[0] > 0 for item in scored)
    ]


def _reason(
    part: Part,
    *,
    code: str | None,
    fault_name: str | None,
    on_fault: bool,
    used_in: int,
    neighbour_count: int,
) -> str:
    """Cite the error code or the similar-job count, then any safety note."""
    if code and fault_name and on_fault and neighbour_count:
        text = (
            f"Error code {code} points to {fault_name}; "
            f"used in {used_in} of {neighbour_count} similar past jobs."
        )
    elif code and fault_name and on_fault:
        text = f"Error code {code} points to {fault_name}."
    elif neighbour_count:
        text = f"Used in {used_in} of {neighbour_count} similar past jobs."
    else:
        text = "No similar past jobs were found for this appliance."
    if part.sealed_system:
        text = f"{text} {_EPA_NOTE}"
    if part.gas:
        text = f"{text} {_GAS_NOTE}"
    return text


def _explanation(
    *,
    brand: str,
    appliance: str,
    family: str,
    family_matched: bool,
    neighbour_count: int,
    code: str | None,
    fault_name: str | None,
    submitted_code: str,
    parts: list[PartPrediction],
) -> str:
    """Summarise the carry list in language a technician can check."""
    label = f"{brand} {appliance}".strip() if brand else appliance
    names = _join_names([part.part_name for part in parts])
    if names:
        lead = f"Carry {names} for this {label}."
    else:
        lead = f"No parts stood out for this {label}."

    if family_matched:
        history = (
            f" The model family {family} has repair history, so jobs from that "
            "family counted more heavily."
        )
    else:
        history = (
            " The model family is unknown because it has no history, so the "
            "recommendation fell back to appliance-level data."
        )

    if neighbour_count:
        compared = f" Compared with {neighbour_count} similar past jobs."
    else:
        compared = " There were no similar past jobs for this appliance."

    if code and fault_name:
        evidence = f" Error code {code} points to {fault_name}."
    elif submitted_code:
        evidence = (
            f" Error code {submitted_code.upper()} is not one this {appliance} uses, "
            "so it did not change the recommendation."
        )
    else:
        evidence = ""
    return f"{lead}{history}{compared}{evidence}"


def _join_names(names: list[str]) -> str:
    """Join part names as 'a, b, and c'."""
    if not names:
        return ""
    if len(names) == 1:
        return names[0]
    if len(names) == 2:
        return f"{names[0]} and {names[1]}"
    return f"{', '.join(names[:-1])}, and {names[-1]}"
