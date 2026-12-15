"""Parts predictor.

The scoring logic is intentionally absent in this phase. Callers get a clear
error until a later change fills in ``predict``.
"""

from fixfirst.schemas import PredictResponse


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
        NotImplementedError: Always, until the predictor is implemented.
    """
    raise NotImplementedError
