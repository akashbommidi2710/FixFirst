"""Brand-specific error codes, with the generic catalogue as the fallback."""

from __future__ import annotations

from collections import Counter

from fixfirst.catalog import APPLIANCES, BRAND_ERROR_CODES, fault_for_error_code, resolve_error_code
from fixfirst.predictor import predict


def test_each_brand_has_two_codes_per_appliance() -> None:
    """Samsung, LG, and Whirlpool each list at least two codes on every appliance."""
    counts = Counter((brand, appliance) for brand, appliance, _code, _fault in BRAND_ERROR_CODES)
    for brand in ("Samsung", "LG", "Whirlpool"):
        for appliance in APPLIANCES:
            assert counts[(brand, appliance)] >= 2


def test_brand_specific_code_selects_that_brands_fault() -> None:
    """A Samsung drain code and an LG drain code name the same washer fault."""
    samsung = resolve_error_code("5c", "samsung", "washer")
    lg = resolve_error_code(" OE ", "LG", "washer")
    assert samsung is not None and lg is not None
    assert samsung.source == "brand" and samsung.brand == "Samsung"
    assert samsung.fault.fault_id == "drain_failure"
    assert lg.source == "brand" and lg.brand == "LG"
    assert lg.fault.fault_id == "drain_failure"
    assert fault_for_error_code("5C") is None


def test_brand_specific_code_beats_the_generic_code() -> None:
    """Whirlpool ER-FF is listed for that brand, so it wins over the generic map."""
    whirlpool = resolve_error_code("er-ff", "Whirlpool", "refrigerator")
    kenmore = resolve_error_code("ER-FF", "Kenmore", "refrigerator")
    assert whirlpool is not None and kenmore is not None
    assert whirlpool.source == "brand" and whirlpool.brand == "Whirlpool"
    assert kenmore.source == "generic" and kenmore.brand is None
    assert whirlpool.fault.fault_id == kenmore.fault.fault_id == "defrost_failure"


def test_generic_code_is_the_fallback() -> None:
    """A catalogue code with no brand entry still resolves for every brand."""
    match = resolve_error_code("ND", "Samsung", "washer")
    assert match is not None
    assert match.source == "generic"
    assert match.fault.fault_id == "drain_failure"


def test_unknown_code_resolves_to_nothing() -> None:
    """A code in neither map is ignored, including a brand code on the wrong appliance."""
    assert resolve_error_code("NO-SUCH-CODE", "Samsung", "washer") is None
    assert resolve_error_code("5C", "Samsung", "refrigerator") is None
    assert resolve_error_code("   ", "LG", "washer") is None


def test_reason_names_the_brand_match(indexed_history: int) -> None:
    """The carry-list reason says the code is the Samsung one."""
    assert indexed_history > 0
    response = predict(
        brand="Samsung",
        appliance="washer",
        model_number="SM-WA-1001",
        symptom="wont drain water stays in drum",
        error_code="5C",
    )
    assert any("Samsung code 5C points to drain failure" in part.reason for part in response.parts)
    assert "Samsung code 5C points to drain failure" in response.explanation


def test_reason_names_the_generic_fallback(indexed_history: int) -> None:
    """A shared catalogue code is described as generic when the brand has no entry."""
    assert indexed_history > 0
    response = predict(
        brand="Samsung",
        appliance="washer",
        model_number="SM-WA-1001",
        symptom="wont drain water stays in drum",
        error_code="nd",
    )
    assert any("Generic code ND points to drain failure" in part.reason for part in response.parts)
    assert all("Samsung code" not in part.reason for part in response.parts)


def test_unknown_code_does_not_invent_a_match(indexed_history: int) -> None:
    """An unknown code leaves the carry list alone and says so."""
    assert indexed_history > 0
    job = {
        "brand": "Samsung",
        "appliance": "washer",
        "model_number": "SM-WA-1001",
        "symptom": "wont drain water stays in drum",
    }
    without_code = predict(**job, error_code=None)
    unknown = predict(**job, error_code="NO-SUCH-CODE")
    assert [part.model_dump() for part in unknown.parts] == [
        part.model_dump() for part in without_code.parts
    ]
    assert all("points to" not in part.reason for part in unknown.parts)
    assert "did not change the recommendation" in unknown.explanation
