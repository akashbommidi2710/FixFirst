"""Synthetic fault catalogue for FixFirst.

Every part number is invented and starts with MOCK-. Nothing here is a real
Sears or manufacturer part.
"""

from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal, Mapping

APPLIANCES: tuple[str, ...] = (
    "refrigerator",
    "washer",
    "dryer",
    "dishwasher",
    "range",
)


@dataclass(frozen=True, slots=True)
class Part:
    """A carryable part. ``sealed_system`` and ``gas`` drive the safety notes."""

    part_number: str
    part_name: str
    sealed_system: bool = False
    gas: bool = False


@dataclass(frozen=True, slots=True)
class FaultPart:
    """A part that resolves a fault, with its share of historical use."""

    part: Part
    weight: float


@dataclass(frozen=True, slots=True)
class Fault:
    """One failure mode: how it shows up, which codes it throws, which parts fix it."""

    appliance: str
    fault_id: str
    symptoms: tuple[str, ...]
    error_codes: tuple[str, ...]
    parts: tuple[FaultPart, ...]


def _part(
    part_number: str,
    part_name: str,
    weight: float,
    *,
    sealed_system: bool = False,
    gas: bool = False,
) -> FaultPart:
    return FaultPart(Part(part_number, part_name, sealed_system, gas), weight)


def _faults() -> tuple[Fault, ...]:
    """Return the catalogue in appliance order. Weights on each fault sum to 1."""
    return (
        Fault(
            "refrigerator",
            "defrost_failure",
            (
                "fridge warm freezer fine",
                "frost on back wall",
                "fridge not cooling",
                "ice buildup on the evaporator cover",
                "freezer cold but fresh food section warm",
            ),
            ("ER-FF", "dF"),
            (
                _part("MOCK-RF-1001", "Defrost thermostat", 0.6),
                _part("MOCK-RF-1002", "Defrost heater", 0.4),
            ),
        ),
        Fault(
            "refrigerator",
            "compressor_failure",
            (
                "clicking no cooling",
                "compressor hot",
                "both compartments warm and the compressor clicks",
                "hums then clicks and the fridge stays warm",
            ),
            ("ER-CF", "C1"),
            (
                _part("MOCK-RF-1010", "Start relay", 0.7),
                _part("MOCK-RF-1011", "Compressor", 0.3, sealed_system=True),
            ),
        ),
        Fault(
            "refrigerator",
            "evaporator_fan_failure",
            (
                "freezer cold fridge warm and the fan is quiet",
                "loud squealing from the freezer compartment",
                "evaporator fan not spinning",
                "warm fridge with a noisy fan",
            ),
            ("ER-EF", "EF"),
            (
                _part("MOCK-RF-1020", "Evaporator fan motor", 0.8),
                _part("MOCK-RF-1021", "Evaporator fan blade", 0.2),
            ),
        ),
        Fault(
            "refrigerator",
            "condenser_fan_failure",
            (
                "runs constantly and never gets cold",
                "condenser fan not spinning",
                "no warm air blowing under the refrigerator",
                "both sections slowly warming up",
            ),
            ("ER-CN",),
            (_part("MOCK-RF-1030", "Condenser fan motor", 1.0),),
        ),
        Fault(
            "refrigerator",
            "door_gasket_leak",
            (
                "sweating around the door",
                "frost forming along the gasket",
                "door not sealing when it closes",
                "runs all day and food spoils early",
            ),
            ("ER-DG",),
            (_part("MOCK-RF-1040", "Door gasket", 1.0),),
        ),
        Fault(
            "refrigerator",
            "ice_maker_failure",
            (
                "no ice",
                "ice maker not filling",
                "hollow ice cubes",
                "ice maker jammed with a frozen clump",
            ),
            ("ER-IM", "ICE"),
            (
                _part("MOCK-RF-1050", "Ice maker assembly", 0.7),
                _part("MOCK-RF-1051", "Ice maker water inlet valve", 0.3),
            ),
        ),
        Fault(
            "washer",
            "drain_failure",
            (
                "wont drain water stays in drum",
                "water stays in drum",
                "clothes soaking wet at the end of the cycle",
                "washes but will not empty",
                "standing water left after spin",
            ),
            ("ND", "5E", "F9E1"),
            (
                _part("MOCK-WA-2001", "Drain pump", 0.75),
                _part("MOCK-WA-2002", "Drain pump filter", 0.25),
            ),
        ),
        Fault(
            "washer",
            "lid_lock_failure",
            (
                "lid wont lock",
                "washer will not start",
                "lid lock light keeps blinking",
                "clicks but the lid stays unlocked",
            ),
            ("dL", "LD"),
            (_part("MOCK-WA-2010", "Lid lock assembly", 1.0),),
        ),
        Fault(
            "washer",
            "inlet_valve_failure",
            (
                "wont fill with water",
                "no water entering the tub",
                "fills slowly then stops",
                "humming and no water comes in",
            ),
            ("LF", "4E"),
            (_part("MOCK-WA-2020", "Water inlet valve", 1.0),),
        ),
        Fault(
            "washer",
            "drive_failure",
            (
                "drum not spinning",
                "humming and no agitation",
                "clothes still wet after the spin",
                "burning smell when it tries to spin",
            ),
            ("ER-DM",),
            (
                _part("MOCK-WA-2030", "Drive motor", 0.6),
                _part("MOCK-WA-2031", "Drive belt", 0.4),
            ),
        ),
        Fault(
            "washer",
            "door_boot_leak",
            (
                "water leaking from the door",
                "puddle on the floor in front of the washer",
                "moldy smell from the door boot",
                "door seal is torn",
            ),
            ("ER-DB",),
            (_part("MOCK-WA-2040", "Door boot seal", 1.0),),
        ),
        Fault(
            "washer",
            "control_board_failure",
            (
                "dead no lights on the panel",
                "buttons not responding",
                "stops in the middle of the cycle",
                "panel flashes and then goes blank",
            ),
            ("ER-CB", "F1"),
            (_part("MOCK-WA-2050", "Main control board", 1.0),),
        ),
        Fault(
            "dryer",
            "thermal_fuse_open",
            (
                "runs but no heat",
                "tumbles and the air stays cold",
                "no heat after the vent was clogged",
                "drum turns but the clothes stay wet",
            ),
            ("ER-TF",),
            (
                _part("MOCK-DR-2201", "Thermal fuse", 0.7),
                _part("MOCK-DR-2202", "High-limit thermostat", 0.3),
            ),
        ),
        Fault(
            "dryer",
            "heating_element_failure",
            (
                "low heat and long dry times",
                "clothes still damp after a full cycle",
                "heating element not glowing",
                "needs two cycles to get clothes dry",
            ),
            ("ER-HE",),
            (_part("MOCK-DR-2210", "Heating element", 1.0),),
        ),
        Fault(
            "dryer",
            "gas_valve_failure",
            (
                "gas dryer no heat",
                "ignites and then the flame goes out",
                "no flame at the burner",
                "smell gas and the dryer stays cold",
            ),
            ("ER-GV",),
            (_part("MOCK-DR-2220", "Gas valve coil kit", 1.0, gas=True),),
        ),
        Fault(
            "dryer",
            "belt_failure",
            (
                "drum not turning",
                "thump and then the drum stops",
                "burning rubber smell",
                "motor runs but the drum stays still",
            ),
            ("ER-BT",),
            (
                _part("MOCK-DR-2230", "Drive belt", 0.8),
                _part("MOCK-DR-2231", "Idler pulley", 0.2),
            ),
        ),
        Fault(
            "dryer",
            "blower_wheel_failure",
            (
                "weak airflow out of the vent",
                "dryer overheats and shuts off",
                "long dry times and the cabinet gets hot",
                "squealing from the blower housing",
            ),
            ("ER-BW",),
            (_part("MOCK-DR-2240", "Blower wheel", 1.0),),
        ),
        Fault(
            "dryer",
            "moisture_sensor_failure",
            (
                "stops while the clothes are still damp",
                "shuts off too soon",
                "sensor bars look coated and the load stays wet",
                "cycle ends early and the load is wet",
            ),
            ("ER-MS",),
            (_part("MOCK-DR-2250", "Moisture sensor", 1.0),),
        ),
        Fault(
            "dishwasher",
            "wash_pump_failure",
            (
                "not cleaning dishes",
                "food left on the plates",
                "weak spray during the wash",
                "dishes come out still dirty",
                "pump hums and there is no spray",
            ),
            ("ER-SP",),
            (
                _part("MOCK-DW-4001", "Wash pump", 0.65),
                _part("MOCK-DW-4002", "Spray arm", 0.35),
            ),
        ),
        Fault(
            "dishwasher",
            "drain_failure",
            (
                "water left in the bottom",
                "wont drain at the end of the cycle",
                "standing water around the filter",
                "dishes sitting in dirty water",
            ),
            ("OD", "ER-DD"),
            (_part("MOCK-DW-4010", "Drain pump", 1.0),),
        ),
        Fault(
            "dishwasher",
            "inlet_valve_failure",
            (
                "not filling with water",
                "no water at the start of the cycle",
                "hums and the tub stays dry",
                "stops right away with an empty tub",
            ),
            ("ER-DI",),
            (_part("MOCK-DW-4020", "Water inlet valve", 1.0),),
        ),
        Fault(
            "dishwasher",
            "heater_failure",
            (
                "dishes not dry",
                "wash water stays cool",
                "glasses come out cloudy",
                "no steam during the cycle",
            ),
            ("ER-DH", "HE"),
            (_part("MOCK-DW-4030", "Heating element", 1.0),),
        ),
        Fault(
            "dishwasher",
            "door_latch_failure",
            (
                "wont start when the door is closed",
                "beeps and will not run",
                "door not latching",
                "cycle stops if the door is bumped",
            ),
            ("ER-DL",),
            (_part("MOCK-DW-4040", "Door latch", 1.0),),
        ),
        Fault(
            "dishwasher",
            "filter_clog",
            (
                "gritty film left on the dishes",
                "bad smell from the filter",
                "poor wash and debris sitting in the sump",
                "water does not seem to circulate",
            ),
            ("ER-FL",),
            (_part("MOCK-DW-4050", "Filter assembly", 1.0),),
        ),
        Fault(
            "range",
            "igniter_failure",
            (
                "oven won't heat",
                "smell gas no flame",
                "oven wont heat smell gas",
                "oven takes a long time before it lights",
                "clicking in the oven and no flame",
            ),
            ("ER-IG", "IGN"),
            (_part("MOCK-RG-3001", "Oven igniter", 1.0, gas=True),),
        ),
        Fault(
            "range",
            "bake_element_failure",
            (
                "electric oven not heating on bake",
                "bake element not glowing",
                "bottom of the oven stays cool",
                "food comes out undercooked on bake",
            ),
            ("ER-BE",),
            (_part("MOCK-RG-3010", "Bake element", 1.0),),
        ),
        Fault(
            "range",
            "broil_element_failure",
            (
                "broil not working",
                "top element stays dark",
                "wont brown on broil",
                "broil turns on but there is no heat",
            ),
            ("ER-BR",),
            (_part("MOCK-RG-3020", "Broil element", 1.0),),
        ),
        Fault(
            "range",
            "surface_igniter_failure",
            (
                "burner wont light",
                "clicking at the cooktop",
                "smell gas at the burner",
                "one burner clicks and never lights",
            ),
            ("ER-SB",),
            (
                _part("MOCK-RG-3030", "Surface burner igniter", 0.7, gas=True),
                _part("MOCK-RG-3031", "Burner cap", 0.3),
            ),
        ),
        Fault(
            "range",
            "temperature_sensor_failure",
            (
                "oven temperature is way off",
                "oven runs much too hot",
                "food still undercooked after a long bake",
                "display shows a sensor error",
            ),
            ("F3", "ER-TS"),
            (_part("MOCK-RG-3040", "Oven temperature sensor", 1.0),),
        ),
        Fault(
            "range",
            "control_failure",
            (
                "display is dead",
                "oven will not turn on",
                "buttons do nothing",
                "clock is blank and bake will not start",
            ),
            ("ER-RC",),
            (_part("MOCK-RG-3050", "Range control board", 1.0),),
        ),
    )


def _build_indexes(
    faults: tuple[Fault, ...],
) -> tuple[
    dict[tuple[str, str], Fault],
    dict[str, tuple[str, str]],
    dict[str, Part],
]:
    by_key: dict[tuple[str, str], Fault] = {}
    by_code: dict[str, tuple[str, str]] = {}
    by_part: dict[str, Part] = {}
    for fault in faults:
        key = (fault.appliance, fault.fault_id)
        if key in by_key:
            raise ValueError(f"duplicate fault {fault.appliance}/{fault.fault_id}")
        by_key[key] = fault
        for code in fault.error_codes:
            normalized = code.strip().upper()
            if normalized in by_code:
                raise ValueError(f"duplicate error code {code}")
            by_code[normalized] = key
        for weighted in fault.parts:
            number = weighted.part.part_number
            if number in by_part:
                raise ValueError(f"duplicate part number {number}")
            by_part[number] = weighted.part
    return by_key, by_code, by_part


def _validate(
    faults: tuple[Fault, ...],
    by_code: Mapping[str, tuple[str, str]],
) -> None:
    per_appliance: dict[str, int] = {name: 0 for name in APPLIANCES}
    for fault in faults:
        if fault.appliance not in per_appliance:
            raise ValueError(f"unknown appliance {fault.appliance}")
        per_appliance[fault.appliance] += 1
        if not 3 <= len(fault.symptoms) <= 5:
            raise ValueError(f"{fault.fault_id} needs 3 to 5 symptoms")
        if not fault.error_codes:
            raise ValueError(f"{fault.fault_id} needs at least one error code")
        if not 1 <= len(fault.parts) <= 2:
            raise ValueError(f"{fault.fault_id} needs 1 or 2 parts")
        weight_total = sum(item.weight for item in fault.parts)
        if abs(weight_total - 1.0) > 1e-9:
            raise ValueError(f"{fault.fault_id} weights sum to {weight_total}, not 1")
        for symptom in fault.symptoms:
            if not symptom.strip():
                raise ValueError(f"{fault.fault_id} has a blank symptom")
        for weighted in fault.parts:
            part = weighted.part
            if weighted.weight <= 0:
                raise ValueError(f"{part.part_number} weight must be positive")
            if not part.part_number.startswith("MOCK-"):
                raise ValueError(f"{part.part_number} must start with MOCK-")
            if not isinstance(part.sealed_system, bool) or not isinstance(part.gas, bool):
                raise ValueError(f"{part.part_number} flags must be bools")
    for name, count in per_appliance.items():
        if count != 6:
            raise ValueError(f"{name} has {count} faults, expected 6")
    if len(by_code) < 30:
        raise ValueError("error-code map is missing entries")


def _check_anchors(by_key: Mapping[tuple[str, str], Fault]) -> None:
    """Keep the brief's example faults intact."""
    defrost = by_key[("refrigerator", "defrost_failure")]
    if defrost.symptoms[:3] != (
        "fridge warm freezer fine",
        "frost on back wall",
        "fridge not cooling",
    ):
        raise ValueError("defrost_failure symptoms drifted from the anchor")
    if defrost.error_codes != ("ER-FF", "dF"):
        raise ValueError("defrost_failure codes drifted from the anchor")
    if [item.part.part_number for item in defrost.parts] != [
        "MOCK-RF-1001",
        "MOCK-RF-1002",
    ]:
        raise ValueError("defrost_failure parts drifted from the anchor")
    if [item.weight for item in defrost.parts] != [0.6, 0.4]:
        raise ValueError("defrost_failure weights drifted from the anchor")

    compressor = by_key[("refrigerator", "compressor_failure")]
    if compressor.symptoms[:2] != ("clicking no cooling", "compressor hot"):
        raise ValueError("compressor_failure symptoms drifted from the anchor")
    relay, compressor_part = compressor.parts
    if relay.part.part_number != "MOCK-RF-1010" or relay.weight != 0.7:
        raise ValueError("start relay anchor drifted")
    if (
        compressor_part.part.part_number != "MOCK-RF-1011"
        or compressor_part.weight != 0.3
        or not compressor_part.part.sealed_system
    ):
        raise ValueError("compressor anchor drifted")

    igniter = by_key[("range", "igniter_failure")]
    if igniter.symptoms[0] != "oven won't heat" or igniter.symptoms[1] != "smell gas no flame":
        raise ValueError("igniter_failure symptoms drifted from the anchor")
    if len(igniter.parts) != 1:
        raise ValueError("igniter_failure should list one part")
    igniter_part = igniter.parts[0]
    if igniter_part.part.part_number != "MOCK-RG-3001" or not igniter_part.part.gas:
        raise ValueError("oven igniter anchor drifted")
    if igniter_part.weight != 1.0:
        raise ValueError("single-part faults must carry weight 1")


FAULTS: tuple[Fault, ...] = _faults()
_BY_KEY, _BY_CODE, _BY_PART = _build_indexes(FAULTS)
_validate(FAULTS, _BY_CODE)
_check_anchors(_BY_KEY)

ERROR_CODE_TO_FAULT: Mapping[str, tuple[str, str]] = MappingProxyType(_BY_CODE)
PARTS: Mapping[str, Part] = MappingProxyType(_BY_PART)

# Brand, appliance, panel code, fault id. These are synthetic brand codes.
# The generic map stays the fallback. Whirlpool ER-FF names the same defrost
# fault as the generic code, so a Whirlpool panel prefers the brand entry.
_BRAND_CODE_ROWS: tuple[tuple[str, str, str, str], ...] = (
    ("Samsung", "refrigerator", "22E", "defrost_failure"),
    ("Samsung", "refrigerator", "83C", "compressor_failure"),
    ("Samsung", "washer", "5C", "drain_failure"),
    ("Samsung", "washer", "DC", "lid_lock_failure"),
    ("Samsung", "dryer", "HC", "thermal_fuse_open"),
    ("Samsung", "dryer", "GA", "gas_valve_failure"),
    ("Samsung", "dishwasher", "6E", "wash_pump_failure"),
    ("Samsung", "dishwasher", "OC", "drain_failure"),
    ("Samsung", "range", "E1", "igniter_failure"),
    ("Samsung", "range", "E2", "bake_element_failure"),
    ("LG", "refrigerator", "FF", "defrost_failure"),
    ("LG", "refrigerator", "CF", "compressor_failure"),
    ("LG", "washer", "OE", "drain_failure"),
    ("LG", "washer", "DE", "lid_lock_failure"),
    ("LG", "dryer", "TE", "thermal_fuse_open"),
    ("LG", "dryer", "GF", "gas_valve_failure"),
    ("LG", "dishwasher", "AE", "wash_pump_failure"),
    ("LG", "dishwasher", "LE", "drain_failure"),
    ("LG", "range", "FG", "igniter_failure"),
    ("LG", "range", "BE", "bake_element_failure"),
    ("Whirlpool", "refrigerator", "F32", "defrost_failure"),
    ("Whirlpool", "refrigerator", "F41", "compressor_failure"),
    ("Whirlpool", "refrigerator", "ER-FF", "defrost_failure"),
    ("Whirlpool", "washer", "F21", "drain_failure"),
    ("Whirlpool", "washer", "F28", "lid_lock_failure"),
    ("Whirlpool", "dryer", "F01", "thermal_fuse_open"),
    ("Whirlpool", "dryer", "F02", "gas_valve_failure"),
    ("Whirlpool", "dishwasher", "F14", "wash_pump_failure"),
    ("Whirlpool", "dishwasher", "F15", "drain_failure"),
    ("Whirlpool", "range", "F30", "igniter_failure"),
    ("Whirlpool", "range", "F31", "bake_element_failure"),
)

_BRANDS_WITH_CODES: tuple[str, ...] = ("Samsung", "LG", "Whirlpool")
MatchSource = Literal["brand", "generic"]


@dataclass(frozen=True, slots=True)
class ErrorCodeMatch:
    """A panel code tied to a fault, and which map supplied the tie."""

    fault: Fault
    code: str
    source: MatchSource
    brand: str | None


def _build_brand_index(
    rows: tuple[tuple[str, str, str, str], ...],
) -> dict[tuple[str, str], tuple[str, str]]:
    """Index brand codes by (brand, code). Brand-specific entries must be unique."""
    found: dict[tuple[str, str], tuple[str, str]] = {}
    per_appliance: dict[tuple[str, str], int] = {}
    for brand, appliance, code, fault_id in rows:
        if brand not in _BRANDS_WITH_CODES:
            raise ValueError(f"unexpected brand {brand}")
        if appliance not in APPLIANCES:
            raise ValueError(f"unknown appliance {appliance}")
        normalized = code.strip().upper()
        if not normalized:
            raise ValueError(f"{brand} {appliance} has a blank error code")
        key = (brand.casefold(), normalized)
        if key in found:
            raise ValueError(f"duplicate brand code {brand} {code}")
        fault_key = (appliance, fault_id)
        if fault_key not in _BY_KEY:
            raise ValueError(f"unknown fault {appliance}/{fault_id}")
        if _BY_KEY[fault_key].appliance != appliance:
            raise ValueError(f"{code} does not belong to {appliance}")
        found[key] = fault_key
        per_appliance[(brand, appliance)] = per_appliance.get((brand, appliance), 0) + 1
    for brand in _BRANDS_WITH_CODES:
        for appliance in APPLIANCES:
            count = per_appliance.get((brand, appliance), 0)
            if count < 2:
                raise ValueError(f"{brand} {appliance} has {count} brand codes, expected at least 2")
    return found


_BRAND_CODE_TO_FAULT = _build_brand_index(_BRAND_CODE_ROWS)
BRAND_ERROR_CODES: tuple[tuple[str, str, str, str], ...] = _BRAND_CODE_ROWS


def faults_for_appliance(appliance: str) -> tuple[Fault, ...]:
    """Return the faults for one appliance, in catalogue order."""
    found = tuple(fault for fault in FAULTS if fault.appliance == appliance)
    if not found:
        known = ", ".join(APPLIANCES)
        raise KeyError(f"unknown appliance {appliance!r}; expected one of {known}")
    return found


def fault_for_error_code(error_code: str) -> Fault | None:
    """Map a brand-agnostic error code to its fault.

    Matching ignores case and surrounding whitespace. The same code means the
    same fault on every brand. Unknown codes return None. Brand-specific codes
    are resolved by :func:`resolve_error_code`.
    """
    key = _BY_CODE.get(error_code.strip().upper())
    if key is None:
        return None
    return _BY_KEY[key]


def resolve_error_code(error_code: str, brand: str, appliance: str) -> ErrorCodeMatch | None:
    """Prefer a brand-specific code, then the generic catalogue code.

    Matching ignores case and surrounding whitespace. A brand entry is used
    only when its fault is for ``appliance``. Otherwise the generic map is
    the fallback, and only when that fault is also for ``appliance``.
    Unknown codes return None.
    """
    normalized = error_code.strip().upper()
    if not normalized:
        return None
    appliance_key = appliance.strip().lower()
    brand_key = _BRAND_CODE_TO_FAULT.get((brand.strip().casefold(), normalized))
    if brand_key is not None and brand_key[0] == appliance_key:
        canonical = next(
            name for name in _BRANDS_WITH_CODES if name.casefold() == brand.strip().casefold()
        )
        return ErrorCodeMatch(_BY_KEY[brand_key], normalized, "brand", canonical)
    generic_key = _BY_CODE.get(normalized)
    if generic_key is not None and generic_key[0] == appliance_key:
        return ErrorCodeMatch(_BY_KEY[generic_key], normalized, "generic", None)
    return None


def part_by_number(part_number: str) -> Part | None:
    """Look up a catalogue part by its MOCK- part number."""
    return _BY_PART.get(part_number)
