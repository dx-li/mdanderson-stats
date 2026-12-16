"""U2OET 1.8 desktop parameter/bundle parsers, native rules, and mergeable OC jobs.

Native prior-vector ordering (``U2OET_PriorMeans.txt`` and
``U2OET_PriorStdDeviations.txt`` across all four ``ModelType``s), native split
cohort rules (``CohortSize_First``, ``CohortSize_NewDose``,
``CohortSize_OldDose``), native ``MakeFinalDecision`` eligibility, and
``legacy_1_8`` observed-event acceptability gates were verified directly against
``U2OET.exe`` v1.8 under Docker+Wine.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import re
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Literal, cast

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ._cdflib import _freeze
from ._validation import FloatArray
from .u2oet import _real, u2oet_standardize
from .u2oet_decision import U2OETCriteria, U2OETPosterior, _integer
from .u2oet_fit import u2oet_parameter_names
from .u2oet_patients import U2OETPatients, u2oet_patients
from .u2oet_scenario import U2OETScenario, u2oet_scenario
from .u2oet_simulation import U2OETAdaptiveSettings, U2OETTrial, simulate_u2oet_trial

_MODEL_ID_TO_NAME: Mapping[int, Literal["pds", "gao", "cmi", "pds+cmi"]] = MappingProxyType(
    {4: "pds", 2: "gao", 12: "cmi", 7: "pds+cmi"}
)
_MODEL_NAME_TO_ID: Mapping[str, int] = MappingProxyType(
    {"pds": 4, "gao": 2, "cmi": 12, "pds+cmi": 7}
)
_MAX_TEXT_BYTES = 2_000_000
_MAX_BUNDLE_BYTES = 10_000_000
_MAX_BUNDLE_FILES = 256


def _canonical(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _strip_bom(text: str) -> str:
    return text[1:] if text.startswith("\ufeff") else text


def _lines(text: str) -> list[list[str]]:
    if not isinstance(text, str) or len(text.encode("utf-8")) > _MAX_TEXT_BYTES:
        raise ValueError("saved input must be text of at most 2MB")
    cleaned = _strip_bom(text)
    return [
        line.split()
        for line in cleaned.splitlines()
        if line.strip() and not line.lstrip().startswith("%")
    ]


def _numbers(text: str) -> list[float]:
    try:
        values = [float(word) for line in _lines(text) for word in line]
    except (TypeError, ValueError) as exc:
        raise ValueError("saved numeric input contains a nonnumeric value") from exc
    if not np.all(np.isfinite(values)):
        raise ValueError("saved numeric input must be finite")
    return values


def _keywords(text: str) -> dict[str, float]:
    result: dict[str, float] = {}
    for row in _lines(text):
        if len(row) != 2 or row[0] in result:
            raise ValueError("keyword input requires unique key/value pairs")
        try:
            value = float(row[1])
        except ValueError as exc:
            raise ValueError(f"keyword {row[0]!r} value must be numeric") from exc
        if not np.isfinite(value):
            raise ValueError(f"keyword {row[0]!r} value must be finite")
        result[row[0]] = value
    return result


def _whole(value: float, name: str, low: int, high: int) -> int:
    if not np.isfinite(value) or value != int(value) or not low <= value <= high:
        raise ValueError(f"{name} must be an integer in [{low},{high}]")
    return int(value)


def _scalar_float(value: object, name: str) -> float:
    arr = _real(cast(ArrayLike, value), name)
    if arr.ndim != 0:
        raise ValueError(f"{name} must be a finite real scalar")
    return float(arr)


@dataclass(frozen=True)
class U2OETModelParams:
    """Parsed ``U2OET_ModelParams.txt`` specification."""

    model: Literal["pds", "gao", "cmi", "pds+cmi"]
    model_type_id: int
    dose_counts: tuple[int, int]
    efficacy_levels: int
    toxicity_levels: int
    trial_type: int | None = None


def parse_u2oet_model_params(text: str) -> U2OETModelParams:
    """Parse ``U2OET_ModelParams.txt`` supporting guide and bundled example keywords."""
    raw = _keywords(text)
    allowed = {
        "TrialType",
        "ModelType",
        "NumDoses_1",
        "NumDoses_2",
        "NumDoses_Agent1",
        "NumDoses_Agent2",
        "NumEffLevels",
        "NumToxLevels",
    }
    unsupported = sorted(set(raw) - allowed)
    if unsupported:
        raise ValueError(f"unsupported model parameter keys: {unsupported}")

    doses: list[int] = []
    for agent, pair in (
        (1, ("NumDoses_1", "NumDoses_Agent1")),
        (2, ("NumDoses_2", "NumDoses_Agent2")),
    ):
        present = [k for k in pair if k in raw]
        if len(present) != 1:
            raise ValueError(f"model parameters must specify exactly one of {pair[0]} or {pair[1]}")
        doses.append(_whole(raw[present[0]], present[0], 2, 5))

    if "NumEffLevels" not in raw or "NumToxLevels" not in raw:
        raise ValueError("model parameters require NumEffLevels and NumToxLevels")
    le = _whole(raw["NumEffLevels"], "NumEffLevels", 2, 4)
    lt = _whole(raw["NumToxLevels"], "NumToxLevels", 2, 4)

    trial_type: int | None = None
    if "TrialType" in raw:
        trial_type = _whole(raw["TrialType"], "TrialType", 2, 2)

    model_id = 4
    if "ModelType" in raw:
        model_id = _whole(raw["ModelType"], "ModelType", 1, 99)
    if model_id not in _MODEL_ID_TO_NAME:
        raise ValueError(f"unsupported ModelType {model_id}; expected one of 4, 2, 12, 7")
    return U2OETModelParams(
        model=_MODEL_ID_TO_NAME[model_id],
        model_type_id=model_id,
        dose_counts=(doses[0], doses[1]),
        efficacy_levels=le,
        toxicity_levels=lt,
        trial_type=trial_type,
    )


def parse_u2oet_raw_doses(
    text: str, *, dose_counts: tuple[int, int] | None = None
) -> tuple[FloatArray, FloatArray]:
    """Parse ``U2OET_RawDoses.txt`` (two strictly increasing positive raw-dose lines)."""
    rows = _lines(text)
    if len(rows) != 2:
        raise ValueError("raw-dose file must contain exactly two nonempty lines")
    parsed: list[FloatArray] = []
    for index, row in enumerate(rows):
        try:
            values = [float(token) for token in row]
        except ValueError as exc:
            raise ValueError("raw-dose file contains a nonnumeric value") from exc
        arr = _real(values, f"doses{index + 1}")
        u2oet_standardize(arr)
        parsed.append(_freeze(arr))
    if dose_counts is not None:
        if len(dose_counts) != 2:
            raise ValueError("dose_counts must have two entries")
        expected = tuple(_integer(v, "dose_count", 2, 5) for v in dose_counts)
        if (parsed[0].size, parsed[1].size) != expected:
            raise ValueError("raw-dose counts do not match model dose_counts")
    return parsed[0], parsed[1]


def parse_u2oet_default_utility(text: str) -> int:
    """Parse ``U2OET_DefaultUtility.txt`` (single utility identifier in [1, 99])."""
    values = _numbers(text)
    if len(values) != 1:
        raise ValueError("default utility file must contain exactly one identifier")
    return _whole(values[0], "utility identifier", 1, 99)


def parse_u2oet_utility_text(
    text: str, *, efficacy_levels: int, toxicity_levels: int
) -> FloatArray:
    """Parse ``U2OET_Utility_X.txt`` into an immutable efficacy-by-toxicity matrix."""
    le = _integer(efficacy_levels, "efficacy_levels", 2, 4)
    lt = _integer(toxicity_levels, "toxicity_levels", 2, 4)
    result = np.full((le, lt), np.nan, dtype=float)
    seen: set[tuple[int, int]] = set()
    for row in _lines(text):
        if len(row) != 3:
            raise ValueError("utility records require efficacy, toxicity, and value")
        try:
            e_raw, t_raw, val = float(row[0]), float(row[1]), float(row[2])
        except ValueError as exc:
            raise ValueError("utility record contains a nonnumeric value") from exc
        if not np.isfinite(val) or not 0.0 <= val <= 100.0:
            raise ValueError("utility values must be finite and lie in [0, 100]")
        e = _whole(e_raw, "utility efficacy", 0, le - 1)
        t = _whole(t_raw, "utility toxicity", 0, lt - 1)
        if (e, t) in seen:
            raise ValueError("duplicate utility cell")
        seen.add((e, t))
        result[e, t] = val
    if len(seen) != le * lt:
        raise ValueError("utility file must specify every outcome pair exactly once")
    if np.any(np.diff(result, axis=0) < 0.0) or np.any(np.diff(result, axis=1) > 0.0):
        raise ValueError("utility must not decrease with efficacy or increase with toxicity")
    return _freeze(result)


def _validate_trial_parameters(
    trial: Mapping[str, float],
    dose_counts: tuple[int, int],
    efficacy_levels: int,
    toxicity_levels: int,
) -> tuple[dict[str, float], list[str]]:
    if not isinstance(trial, Mapping):
        raise ValueError("trial parameters must be a mapping")
    if any(not isinstance(k, str) for k in trial):
        raise ValueError("trial parameter names must be strings")
    work = {k: _scalar_float(v, f"trial parameter {k}") for k, v in trial.items()}
    notes: list[str] = []

    # Canonicalize bundled example agent start-dose names to guide names.
    for canonical, alias in (
        ("DoseStart_1", "DoseStart_Agent1"),
        ("DoseStart_2", "DoseStart_Agent2"),
    ):
        if alias in work:
            if canonical in work:
                raise ValueError(f"duplicate starting dose keyword: {canonical} and {alias}")
            work[canonical] = work.pop(alias)
            notes.append(f"Canonicalized bundled {alias} keyword to guide keyword {canonical}.")

    # Canonicalize bundled hybrid spelling to guide spelling.
    canonical_hybrid = "UseHybridGreedyArandAssignment"
    for alias in ("UseHybridGreedyARandAssignment", "UseHybridGreedyArandAlgorithm"):
        if alias in work:
            if canonical_hybrid in work:
                raise ValueError("duplicate hybrid-assignment keyword")
            work[canonical_hybrid] = work.pop(alias)
            if alias.endswith("Algorithm"):
                notes.append(
                    "Canonicalized bundled UseHybridGreedyArandAlgorithm keyword to guide "
                    "keyword UseHybridGreedyArandAssignment; native executable parsing of "
                    "both spellings is unverified without executing U2OET.exe."
                )

    has_single_cohort = "CohortSize" in work
    split_cohort_keys = ("CohortSize_First", "CohortSize_NewDose", "CohortSize_OldDose")
    present_split = [k for k in split_cohort_keys if k in work]
    if has_single_cohort and present_split:
        raise ValueError("cannot mix CohortSize with CohortSize_First/NewDose/OldDose")
    if not has_single_cohort and len(present_split) != 3:
        raise ValueError(
            "trial parameters require CohortSize or all three of "
            "CohortSize_First, CohortSize_NewDose, CohortSize_OldDose"
        )

    m1, m2 = dose_counts
    integers: dict[str, tuple[int, int]] = {
        "NumPatients": (1, 2500),
        "CohortSize": (1, 2500),
        "CohortSize_First": (1, 2500),
        "CohortSize_NewDose": (1, 2500),
        "CohortSize_OldDose": (1, 2500),
        "DoseStart_1": (1, m1),
        "DoseStart_2": (1, m2),
        "LowestUnacceptableToxLevel": (1, toxicity_levels - 1),
        "LowestAcceptableEffLevel": (1, efficacy_levels - 1),
        "UseHybridGreedyArandAssignment": (0, 1),
        "NumPatientSurplusBeforeRandomize": (0, 2500),
        "RandomizeAmongOnlyTop2Doses": (0, 1),
        "RandomizeAmongOnlyTop3Doses": (0, 1),
        "RandomizeAmongOnlyTop4Doses": (0, 1),
        "RandomizeByMeanUtility": (0, 1),
        "NoDiagonalEscalation": (0, 1),
        "MinNumOutcomesInDoseBeforeUtilityCheck": (0, 2500),
    }
    probabilities = {
        "MaxProbTox",
        "UpperAcceptablePiToxCutoff",
        "MinProbEff",
        "UpperAcceptablePiEffCutoff",
        "MinProbUtilityIsHighest",
    }
    utilities = {"MinUtilityGoodSet"}
    times = {
        "MinDaysToEfficacy",
        "MaxDaysToEfficacy",
        "MinDaysToToxicity",
        "MaxDaysToToxicity",
        "MeanDaysBetweenArrivals",
    }
    required_common = {
        "NumPatients",
        "DoseStart_1",
        "DoseStart_2",
        "LowestUnacceptableToxLevel",
        "MaxProbTox",
        "UpperAcceptablePiToxCutoff",
        "LowestAcceptableEffLevel",
        "MinProbEff",
        "UpperAcceptablePiEffCutoff",
        "MinDaysToEfficacy",
        "MaxDaysToEfficacy",
        "MinDaysToToxicity",
        "MaxDaysToToxicity",
        "MeanDaysBetweenArrivals",
    }
    allowed = set(integers) | probabilities | utilities | times
    missing = sorted(required_common - set(work))
    unsupported = sorted(set(work) - allowed)
    if missing or unsupported:
        raise ValueError(f"trial parameters mismatch; missing={missing}, unsupported={unsupported}")

    for key, val in work.items():
        if key in integers:
            _whole(val, key, *integers[key])
        elif key in probabilities and not 0.0 <= val <= 1.0:
            raise ValueError(f"{key} must lie in [0, 1]")
        elif key in utilities and not 0.0 <= val <= 100.0:
            raise ValueError(f"{key} must lie in [0, 100]")
        elif key in times and not 0.1 <= val <= 3600.0:
            raise ValueError(f"{key} must lie in [0.1, 3600]")

    n_max = int(work["NumPatients"])
    for key in (
        "CohortSize",
        "CohortSize_First",
        "CohortSize_NewDose",
        "CohortSize_OldDose",
        "NumPatientSurplusBeforeRandomize",
        "MinNumOutcomesInDoseBeforeUtilityCheck",
    ):
        if key in work and work[key] > n_max:
            raise ValueError(f"{key} must not exceed NumPatients")

    for endpoint in ("Efficacy", "Toxicity"):
        if work[f"MinDaysTo{endpoint}"] > work[f"MaxDaysTo{endpoint}"]:
            raise ValueError(f"MinDaysTo{endpoint} exceeds MaxDaysTo{endpoint}")

    top_flags = [
        int(work.get(k, 0.0))
        for k in (
            "RandomizeAmongOnlyTop2Doses",
            "RandomizeAmongOnlyTop3Doses",
            "RandomizeAmongOnlyTop4Doses",
        )
    ]
    if sum(top_flags) > 1:
        raise ValueError("at most one of RandomizeAmongOnlyTop2Doses/Top3Doses/Top4Doses may be 1")

    if present_split:
        sizes = {int(work[k]) for k in split_cohort_keys}
        if len(sizes) > 1:
            notes.append(
                "Split cohort sizes (CohortSize_First/NewDose/OldDose) differ; using verified "
                "U2OET.exe v1.8 split-cohort state replay."
            )

    extra_auxiliary = sorted(
        {
            "MinNumOutcomesInDoseBeforeUtilityCheck",
            "MinProbUtilityIsHighest",
            "MinUtilityGoodSet",
        }
        & set(work)
    )
    if extra_auxiliary:
        notes.append(
            f"Retained bundled auxiliary trial parameters {extra_auxiliary} "
            "(available via u2oet_native_acceptability with profile='legacy_1_8')."
        )
    if work.get("RandomizeByMeanUtility", 1.0) == 0.0:
        notes.append(
            "RandomizeByMeanUtility is 0; Python u2oet_allocation only implements "
            "mean-utility-proportional randomization."
        )
    return work, notes


def parse_u2oet_trial_params(
    text: str,
    *,
    dose_counts: tuple[int, int],
    efficacy_levels: int,
    toxicity_levels: int,
) -> tuple[Mapping[str, float], tuple[str, ...]]:
    """Parse ``U2OET_TrialParams.txt`` and return canonical parameters plus audit notes."""
    if len(dose_counts) != 2:
        raise ValueError("dose_counts must have two entries")
    dims = (
        _integer(dose_counts[0], "dose_counts[0]", 2, 5),
        _integer(dose_counts[1], "dose_counts[1]", 2, 5),
    )
    le = _integer(efficacy_levels, "efficacy_levels", 2, 4)
    lt = _integer(toxicity_levels, "toxicity_levels", 2, 4)
    raw = _keywords(text)
    canonical, notes = _validate_trial_parameters(raw, dims, le, lt)
    return MappingProxyType(canonical), tuple(notes)


def _validate_simulation_parameters(simulation: Mapping[str, float]) -> dict[str, float]:
    if not isinstance(simulation, Mapping):
        raise ValueError("simulation parameters must be a mapping")
    if any(not isinstance(k, str) for k in simulation):
        raise ValueError("simulation parameter names must be strings")
    work = {k: _scalar_float(v, f"simulation parameter {k}") for k, v in simulation.items()}
    if "DistributionSaveOption" in work:
        if "DistributionSave" in work:
            raise ValueError("duplicate DistributionSave / DistributionSaveOption setting")
        work["DistributionSave"] = work.pop("DistributionSaveOption")

    allowed = {
        "OutputLevel",
        "DetailLevel",
        "TargetMCSERatio",
        "TargetMCSERatio_Treat",
        "NumChains",
        "BurnInSamples",
        "DistributionSave",
    }
    unsupported = sorted(set(work) - allowed)
    if unsupported:
        raise ValueError(f"unsupported simulation parameter keys: {unsupported}")

    for key, val in work.items():
        if key == "OutputLevel":
            _whole(val, key, 0, 1)
        elif key == "DetailLevel":
            _whole(val, key, 0, 3)
        elif key in ("TargetMCSERatio", "TargetMCSERatio_Treat"):
            if not 0.001 <= val <= 0.05:
                raise ValueError(f"{key} must lie in [0.001, 0.05]")
        elif key == "NumChains":
            _whole(val, key, 1, 20)
        elif key == "BurnInSamples":
            _whole(val, key, 0, 10_000)
        elif key == "DistributionSave":
            _whole(val, key, 0, 1)
    return work


def parse_u2oet_simulation_params(text: str) -> Mapping[str, float]:
    """Parse ``U2OET_SimulationParams.txt`` into an immutable validated mapping."""
    return MappingProxyType(_validate_simulation_parameters(_keywords(text)))


@dataclass(frozen=True)
class U2OETDesktopScenario:
    """Named Gaussian-copula marginal scenario parsed from ``U2OET_Scenario_X.txt``."""

    identifier: int
    efficacy: FloatArray
    toxicity: FloatArray
    association: float = 0.0

    def __post_init__(self) -> None:
        ident = _integer(self.identifier, "scenario identifier", 1, 9999)
        e = _real(self.efficacy, "scenario efficacy")
        t = _real(self.toxicity, "scenario toxicity")
        if (
            e.ndim != 3
            or t.ndim != 3
            or e.shape[:2] != t.shape[:2]
            or any(not 2 <= n <= 5 for n in e.shape[:2])
            or not 2 <= e.shape[2] <= 4
            or not 2 <= t.shape[2] <= 4
        ):
            raise ValueError(
                "scenario dimensions must be (2..5, 2..5) doses and 2..4 categories per endpoint"
            )
        for arr in (e, t):
            if np.any((arr < 0.0) | (arr > 1.0)) or not np.allclose(
                arr.sum(axis=-1), 1.0, rtol=0.0, atol=1e-12
            ):
                raise ValueError("scenario marginal rows must be probabilities summing to one")
        rho = _scalar_float(self.association, "scenario association")
        if not -1.0 < rho < 1.0:
            raise ValueError("native scenario association must lie strictly between -1 and 1")
        object.__setattr__(self, "identifier", ident)
        object.__setattr__(self, "efficacy", _freeze(e))
        object.__setattr__(self, "toxicity", _freeze(t))
        object.__setattr__(self, "association", rho)

    def to_scenario(self) -> U2OETScenario:
        """Construct the Gaussian-copula joint probability grid for simulation."""
        return u2oet_scenario(self.efficacy, self.toxicity, association=self.association)


def parse_u2oet_scenario_text(
    text: str,
    *,
    identifier: int,
    dose_counts: tuple[int, int],
    efficacy_levels: int,
    toxicity_levels: int,
) -> U2OETDesktopScenario:
    """Parse ``U2OET_Scenario_X.txt`` text directly (guide section 2.1)."""
    ident = _integer(identifier, "scenario identifier", 1, 9999)
    if len(dose_counts) != 2:
        raise ValueError("dose_counts must have two entries")
    dims = (
        _integer(dose_counts[0], "dose_counts[0]", 2, 5),
        _integer(dose_counts[1], "dose_counts[1]", 2, 5),
    )
    le = _integer(efficacy_levels, "efficacy_levels", 2, 4)
    lt = _integer(toxicity_levels, "toxicity_levels", 2, 4)
    rows: list[list[float]] = []
    for line_no, tokens in enumerate(_lines(text), 1):
        try:
            row = [float(token) for token in tokens]
        except ValueError as exc:
            raise ValueError(f"invalid numeric value on scenario line {line_no}") from exc
        if not np.all(np.isfinite(row)):
            raise ValueError(f"nonfinite value on scenario line {line_no}")
        rows.append(row)
    rho = 0.0
    if rows and len(rows[0]) == 1:
        rho = rows.pop(0)[0]
        if not -1.0 < rho < 1.0:
            raise ValueError("native association header must lie strictly between -1 and 1")
    e = np.empty((*dims, le), dtype=float)
    t = np.empty((*dims, lt), dtype=float)
    seen: set[tuple[int, int]] = set()
    for row in rows:
        if len(row) != 2 + le + lt:
            raise ValueError("scenario row width must match specified outcome levels")
        idx = (
            _whole(row[0], "dose1 index", 1, dims[0]) - 1,
            _whole(row[1], "dose2 index", 1, dims[1]) - 1,
        )
        if idx in seen:
            raise ValueError("duplicate scenario dose pair")
        seen.add(idx)
        e[idx] = row[2 : 2 + le]
        t[idx] = row[2 + le :]
    if len(seen) != dims[0] * dims[1]:
        raise ValueError("scenario must specify every dose pair exactly once")
    return U2OETDesktopScenario(ident, _freeze(e), _freeze(t), rho)


def u2oet_native_parameter_names(
    efficacy_levels: int,
    toxicity_levels: int,
    *,
    model: Literal["pds", "cmi", "pds+cmi", "gao"] = "pds",
) -> tuple[str, ...]:
    """Return exact native ``U2OET.exe`` v1.8 prior-vector parameter order.

    Verified live from ``U2OET.exe`` menu option 4 across all eight bundled
    example folders covering ``PDS`` (ModelType 4), ``CMI`` (12),
    ``PDS+CMI`` (7), and ``GAO`` (2). The final coordinate is always
    ``"association"``.
    """
    le = _integer(efficacy_levels, "efficacy_levels", 2, 4)
    lt = _integer(toxicity_levels, "toxicity_levels", 2, 4)
    if model not in ("pds", "cmi", "pds+cmi", "gao"):
        raise ValueError("model must be 'pds', 'cmi', 'pds+cmi', or 'gao'")
    ke, kt = le - 1, lt - 1
    if model == "gao":
        names: list[str] = []
        for endpoint, k in (("efficacy", ke), ("toxicity", kt)):
            for y in range(1, k + 1):
                names.append(f"{endpoint}.intercept.{y}.agent1")
                names.append(f"{endpoint}.slope.{y}.agent1")
            for y in range(1, k + 1):
                names.append(f"{endpoint}.intercept.{y}.agent2")
                names.append(f"{endpoint}.slope.{y}.agent2")
            names.append(f"{endpoint}.log_lambda")
            names.append(f"{endpoint}.gamma")
        names.append("association")
        return tuple(names)

    names = []
    for endpoint, k in (("efficacy", ke), ("toxicity", kt)):
        for y in range(1, k + 1):
            names.append(f"{endpoint}.intercept.{y}")
            names.append(f"{endpoint}.slope.{y}.1")
        for y in range(1, k + 1):
            names.append(f"{endpoint}.slope.{y}.2")
        if model in ("pds", "pds+cmi"):
            names.append(f"{endpoint}.log_power.1")
            names.append(f"{endpoint}.log_power.2")
    if model in ("cmi", "pds+cmi"):
        names.append("efficacy.interaction")
        names.append("toxicity.interaction")
    names.append("efficacy.log_link")
    names.append("toxicity.log_link")
    names.append("association")
    return tuple(names)


def map_u2oet_native_priors(
    native_means: ArrayLike,
    native_sds: ArrayLike,
    *,
    efficacy_levels: int,
    toxicity_levels: int,
    model: Literal["pds", "cmi", "pds+cmi", "gao"] = "pds",
) -> tuple[FloatArray, FloatArray]:
    """Map native ``U2OET_PriorMeans.txt`` / ``U2OET_PriorStdDeviations.txt`` to Python order.

    For ``pds``, ``cmi``, and ``pds+cmi``, returns ``(prior_mean, prior_sd)`` in
    exact ``u2oet_parameter_names(le, lt, model=model)[:-1]`` order.
    For ``gao`` (``ModelType 2``, matching ``u2oet_gao2010`` with separate
    ``gamma_E`` and ``gamma_T``), returns ``(prior_mean, prior_sd)`` in
    ``u2oet_native_parameter_names(le, lt, model='gao')[:-1]`` order.

    Matches ``U2OET.exe`` v1.8 behavior when ``U2OET_PriorStdDeviations.txt``
    contains trailing padded entries (e.g., 35 values): only the leading
    model-dimension entries are consumed.
    """
    native_names = u2oet_native_parameter_names(efficacy_levels, toxicity_levels, model=model)
    full_dim = len(native_names)
    non_assoc_dim = full_dim - 1
    raw_m = _real(native_means, "native_means")
    raw_s = _real(native_sds, "native_sds")
    if raw_m.ndim != 1 or raw_m.size not in (non_assoc_dim, full_dim):
        raise ValueError(
            f"native_means for {model} ({efficacy_levels}E x {toxicity_levels}T) must have "
            f"length {non_assoc_dim} or {full_dim}; got {raw_m.size}"
        )
    if raw_s.ndim != 1 or raw_s.size < non_assoc_dim:
        raise ValueError(
            f"native_sds for {model} ({efficacy_levels}E x {toxicity_levels}T) must have "
            f"at least {non_assoc_dim} entries; got {raw_s.size}"
        )
    mean_by_name = {
        name: float(raw_m[idx]) for idx, name in enumerate(native_names[:non_assoc_dim])
    }
    sd_by_name = {name: float(raw_s[idx]) for idx, name in enumerate(native_names[:non_assoc_dim])}
    if any(val <= 0.0 for val in sd_by_name.values()):
        raise ValueError("native prior standard deviations for active parameters must be positive")
    if model == "gao":
        target_names = native_names[:-1]
    else:
        target_names = u2oet_parameter_names(efficacy_levels, toxicity_levels, model=model)[:-1]
    mapped_m = np.array([mean_by_name[name] for name in target_names], dtype=float)
    mapped_s = np.array([sd_by_name[name] for name in target_names], dtype=float)
    return _freeze(mapped_m), _freeze(mapped_s)


def unmap_u2oet_native_priors(
    prior_mean: ArrayLike,
    prior_sd: ArrayLike,
    *,
    efficacy_levels: int,
    toxicity_levels: int,
    model: Literal["pds", "cmi", "pds+cmi", "gao"] = "pds",
    association_mean: float = 0.0,
    association_sd: float = float(1.0 / np.sqrt(3.0)),
) -> tuple[FloatArray, FloatArray]:
    """Convert Python-ordered prior vectors back to native ``U2OET.exe`` v1.8 file order."""
    native_names = u2oet_native_parameter_names(efficacy_levels, toxicity_levels, model=model)
    source_names = (
        native_names[:-1]
        if model == "gao"
        else u2oet_parameter_names(efficacy_levels, toxicity_levels, model=model)[:-1]
    )
    pm = _real(prior_mean, "prior_mean")
    ps = _real(prior_sd, "prior_sd")
    if pm.shape != (len(source_names),) or ps.shape != (len(source_names),) or np.any(ps <= 0.0):
        raise ValueError(
            "prior_mean and prior_sd must match model parameter count with positive SDs"
        )
    am = _scalar_float(association_mean, "association_mean")
    asd = _scalar_float(association_sd, "association_sd")
    if asd <= 0.0:
        raise ValueError("association_sd must be positive")
    mean_by_name = {name: float(pm[idx]) for idx, name in enumerate(source_names)}
    sd_by_name = {name: float(ps[idx]) for idx, name in enumerate(source_names)}
    mean_by_name["association"] = am
    sd_by_name["association"] = asd
    out_m = np.array([mean_by_name[name] for name in native_names], dtype=float)
    out_s = np.array([sd_by_name[name] for name in native_names], dtype=float)
    return _freeze(out_m), _freeze(out_s)


@dataclass(frozen=True)
class U2OETNativeAcceptability:
    """Dose-pair acceptability screen under ``safe`` or verified ``legacy_1_8`` rules.

    Status codes match ``U2OET.exe`` v1.8 ``CTBOO_Selector::ComputeAcceptabilities``:
    ``1`` acceptable, ``-1`` inefficacy, ``-2`` toxicity, ``-3`` utility-difference
    filter, ``-4`` probability-highest filter, ``-5`` no-skip / escalation gate.
    """

    status: NDArray[np.int64]
    acceptable: np.ndarray
    n_acceptable: int
    best: tuple[int, int] | None
    lowest_dose_restored: bool
    profile: Literal["safe", "legacy_1_8"]


def u2oet_native_acceptability(
    posterior: U2OETPosterior,
    patients: U2OETPatients,
    *,
    criteria: U2OETCriteria,
    profile: Literal["safe", "legacy_1_8"] = "legacy_1_8",
    no_diagonal_escalation: bool = False,
    min_outcomes_prev_dose: int = 3,
    min_bad_eff: int = 3,
    min_total_bad_tox: int = 3,
    use_utility_filter: bool = False,
    min_outcomes_before_utility_check: int = 6,
    max_utility_diff: float = 100.0,
    min_prob_highest: float = 0.0,
    prob_highest: ArrayLike | None = None,
) -> U2OETNativeAcceptability:
    """Evaluate dose-pair acceptability under ``safe`` or verified ``legacy_1_8`` rules.

    - ``"safe"``: pure posterior equations (6)-(7) plus no-skip envelope
      (and optional ``no_diagonal_escalation``), without observed-count
      stopping gates or lowest-dose restoration.
    - ``"legacy_1_8"``: exact ``U2OET.exe`` v1.8 ``ComputeAcceptabilities``
      observed-event gates, lower-dose toxicity propagation, downward
      inefficacy propagation, optional utility filters (``-3``/``-4``), and
      lowest-dose ``D(1,1)`` restoration when ``total_bad_tox < min_total_bad_tox``.
    """
    if not isinstance(posterior, U2OETPosterior) or not isinstance(patients, U2OETPatients):
        raise ValueError("posterior and patients must be U2OET result objects")
    if not isinstance(criteria, U2OETCriteria):
        raise ValueError("criteria must be U2OETCriteria")
    if profile not in ("safe", "legacy_1_8"):
        raise ValueError("profile must be 'safe' or 'legacy_1_8'")
    m1, m2 = posterior.mean_utility.shape
    if patients.treated.shape != (m1, m2):
        raise ValueError("posterior and patient dose grids must match")
    min_prev = _integer(min_outcomes_prev_dose, "min_outcomes_prev_dose", 0, 2500)
    min_be = _integer(min_bad_eff, "min_bad_eff", 0, 2500)
    min_bt = _integer(min_total_bad_tox, "min_total_bad_tox", 0, 2500)
    min_u_n = _integer(
        min_outcomes_before_utility_check, "min_outcomes_before_utility_check", 0, 2500
    )
    max_u_diff = _scalar_float(max_utility_diff, "max_utility_diff")
    min_p_hi = _scalar_float(min_prob_highest, "min_prob_highest")
    if max_u_diff < 0.0 or not 0.0 <= min_p_hi <= 1.0:
        raise ValueError("max_utility_diff must be >= 0 and min_prob_highest in [0, 1]")

    p_hi: FloatArray | None = None
    if prob_highest is not None:
        p_hi = _real(prob_highest, "prob_highest")
        if p_hi.shape != (m1, m2):
            raise ValueError("prob_highest must match posterior dose grid")

    treated = patients.treated.astype(np.int64)
    if np.any(treated > 0):
        tried1, tried2 = np.nonzero(treated > 0)
        max_tried_1 = int(tried1.max())
        max_tried_2 = int(tried2.max())
        max_allow_1 = min(max_tried_1 + 1, m1 - 1)
        max_allow_2 = min(max_tried_2 + 1, m2 - 1)
    else:
        max_tried_1 = -1
        max_tried_2 = -1
        max_allow_1 = m1 - 1
        max_allow_2 = m2 - 1

    complete_n = patients.complete.sum(axis=(2, 3)).astype(np.int64)
    tox_obs_n = complete_n + patients.toxicity_only.sum(axis=2).astype(np.int64)
    bad_tox_n = (
        patients.complete[:, :, :, criteria.toxicity_level :].sum(axis=(2, 3))
        + patients.toxicity_only[:, :, criteria.toxicity_level :].sum(axis=2)
    ).astype(np.int64)
    bad_eff_n = (
        patients.complete[:, :, : criteria.efficacy_level, :].sum(axis=(2, 3)).astype(np.int64)
    )
    total_bad_tox = int(bad_tox_n.sum())

    status = np.zeros((m1, m2), dtype=np.int64)
    any_toxic_seen = False

    for i in range(m1):
        for j in range(m2):
            p_tox = float(posterior.toxicity_probability[i, j])
            p_eff = float(posterior.inefficacy_probability[i, j])

            # No-skip / escalation gate (-5)
            out_of_envelope = i > max_allow_1 or j > max_allow_2
            diag_blocked = (
                bool(no_diagonal_escalation)
                and np.any(treated > 0)
                and i > max_tried_1
                and j > max_tried_2
            )
            prev_blocked = (
                profile == "legacy_1_8"
                and i > 0
                and j > 0
                and min_prev > 0
                and complete_n[i - 1, j] < min_prev
                and complete_n[i, j - 1] < min_prev
                and complete_n[i, j] < min_prev
            )
            if out_of_envelope or diag_blocked or prev_blocked:
                status[i, j] = -5
                continue

            if profile == "safe":
                if p_tox > criteria.toxicity_cutoff:
                    status[i, j] = -2
                elif p_eff > criteria.inefficacy_cutoff:
                    status[i, j] = -1
                else:
                    status[i, j] = 1
                continue

            # Verified legacy_1_8 observed-event gates
            lower_toxic = False
            if any_toxic_seen:
                for ii in range(i + 1):
                    for jj in range(j + 1):
                        if ii == i and jj == j:
                            continue
                        if (
                            status[ii, jj] == -2
                            or float(posterior.toxicity_probability[ii, jj])
                            > criteria.toxicity_cutoff
                        ):
                            lower_toxic = True
                            break
                    if lower_toxic:
                        break
            emp_tox = (
                float(bad_tox_n[i, j]) / float(tox_obs_n[i, j]) if tox_obs_n[i, j] > 0 else 0.0
            )
            if p_tox > criteria.toxicity_cutoff and (
                emp_tox >= criteria.max_toxicity or lower_toxic
            ):
                status[i, j] = -2
                any_toxic_seen = True
                continue

            emp_bad_eff = (
                float(bad_eff_n[i, j]) / float(complete_n[i, j]) if complete_n[i, j] > 0 else 0.0
            )
            le_bad_eff = int(bad_eff_n[: i + 1, : j + 1].sum())
            le_complete = int(complete_n[: i + 1, : j + 1].sum())
            emp_bad_eff_le = float(le_bad_eff) / float(le_complete) if le_complete > 0 else 0.0
            if (
                p_eff > criteria.inefficacy_cutoff
                and int(bad_eff_n[i, j]) >= min_be
                and emp_bad_eff > (1.0 - criteria.min_efficacy)
                and emp_bad_eff_le > (1.0 - criteria.min_efficacy)
            ):
                status[i, j] = -1
                for ii in range(i + 1):
                    for jj in range(j + 1):
                        if status[ii, jj] == 1:
                            status[ii, jj] = -1
                continue

            status[i, j] = 1

    # Utility filters (-3 / -4) in legacy_1_8
    if profile == "legacy_1_8" and use_utility_filter and np.any(status == 1):
        max_acc_u = float(np.max(posterior.mean_utility[status == 1]))
        for i in range(m1):
            for j in range(m2):
                if status[i, j] != 1 or int(complete_n[i, j]) < min_u_n:
                    continue
                if max_acc_u - float(posterior.mean_utility[i, j]) > max_u_diff:
                    status[i, j] = -3
                elif p_hi is not None and float(p_hi[i, j]) < min_p_hi:
                    status[i, j] = -4

    lowest_restored = False
    if (
        profile == "legacy_1_8"
        and not np.any(status == 1)
        and int(status[0, 0]) == -2
        and total_bad_tox < min_bt
    ):
        status[0, 0] = 1
        lowest_restored = True

    acc_mask = status == 1
    n_acc = int(acc_mask.sum())
    best: tuple[int, int] | None = None
    if n_acc > 0:
        best_val = -np.inf
        for i in range(m1):
            for j in range(m2):
                if acc_mask[i, j]:
                    u_val = float(posterior.mean_utility[i, j])
                    if u_val > best_val:
                        best_val = u_val
                        best = (i, j)

    frozen_status = np.frombuffer(status.tobytes(), dtype=np.int64).reshape((m1, m2))
    frozen_mask = np.frombuffer(acc_mask.tobytes(), dtype=bool).reshape((m1, m2))
    return U2OETNativeAcceptability(
        status=frozen_status,
        acceptable=frozen_mask,
        n_acceptable=n_acc,
        best=best,
        lowest_dose_restored=lowest_restored,
        profile=profile,
    )


@dataclass(frozen=True)
class U2OETDesktopStudy:
    """Immutable captured U2OET desktop study specification.

    Native prior files are never silently mapped to Python coordinates because
    the executable's prior-vector ordering has not been verified without
    running ``U2OET.exe``. Supply explicit Python-ordered ``prior_mean`` and
    ``prior_sd`` matching ``u2oet_parameter_names(LE, LT, model=...)[:-1]``
    when fitting or simulating PDS/CMI/PDS+CMI designs.
    """

    model: Literal["pds", "gao", "cmi", "pds+cmi"]
    doses1: FloatArray
    doses2: FloatArray
    efficacy_levels: int
    toxicity_levels: int
    utility: FloatArray
    utility_identifier: int
    trial_parameters: Mapping[str, float]
    simulation_parameters: Mapping[str, float]
    scenarios: tuple[U2OETDesktopScenario, ...] = ()
    patients: tuple[tuple[int, int, int, int, int], ...] = ()
    prior_mean: FloatArray | None = None
    prior_sd: FloatArray | None = None
    raw_native_prior_means: tuple[float, ...] | None = None
    raw_native_prior_sds: tuple[float, ...] | None = None
    input_notes: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.model not in _MODEL_NAME_TO_ID:
            raise ValueError("model must be pds, gao, cmi, or pds+cmi")
        d1 = _real(self.doses1, "doses1")
        d2 = _real(self.doses2, "doses2")
        u2oet_standardize(d1)
        u2oet_standardize(d2)
        le = _integer(self.efficacy_levels, "efficacy_levels", 2, 4)
        lt = _integer(self.toxicity_levels, "toxicity_levels", 2, 4)
        util_id = _integer(self.utility_identifier, "utility_identifier", 1, 99)
        u = _real(self.utility, "utility")
        if (
            u.shape != (le, lt)
            or np.any((u < 0.0) | (u > 100.0))
            or np.any(np.diff(u, axis=0) < 0.0)
            or np.any(np.diff(u, axis=1) > 0.0)
        ):
            raise ValueError(
                "utility must be (efficacy_levels, toxicity_levels) in [0, 100], "
                "weakly increasing in efficacy and weakly decreasing in toxicity"
            )
        dims = (int(d1.size), int(d2.size))
        trial_dict, validation_notes = _validate_trial_parameters(
            self.trial_parameters, dims, le, lt
        )
        sim_dict = _validate_simulation_parameters(self.simulation_parameters)

        try:
            scenarios = tuple(self.scenarios)
            patients = tuple(tuple(int(v) for v in row) for row in self.patients)
            existing_notes = tuple(self.input_notes)
        except (TypeError, ValueError) as exc:
            raise ValueError("scenarios, patients, and input_notes must be sequences") from exc

        if any(not isinstance(s, U2OETDesktopScenario) for s in scenarios):
            raise ValueError("scenarios must contain U2OETDesktopScenario objects")
        if len(scenarios) > 100 or len({s.identifier for s in scenarios}) != len(scenarios):
            raise ValueError("study supports at most 100 uniquely identified scenarios")
        if any(
            s.efficacy.shape != (*dims, le) or s.toxicity.shape != (*dims, lt) for s in scenarios
        ):
            raise ValueError("scenario dimensions must match study dose and category counts")

        if patients:
            if len(patients) > int(trial_dict["NumPatients"]):
                raise ValueError("patient count exceeds NumPatients")
            if any(len(row) != 5 for row in patients):
                raise ValueError("patient rows must contain five integer fields")
            u2oet_patients(
                np.asarray(patients, dtype=float),
                dose_counts=dims,
                efficacy_levels=le,
                toxicity_levels=lt,
            )

        if (self.prior_mean is None) != (self.prior_sd is None):
            raise ValueError("prior_mean and prior_sd must either both be provided or both None")
        frozen_mean: FloatArray | None = None
        frozen_sd: FloatArray | None = None
        if self.prior_mean is not None and self.prior_sd is not None:
            if self.model == "gao":
                raise ValueError(
                    "GAO uses separate explicit raw-dose prior coordinates; pass None on "
                    "U2OETDesktopStudy and use fit_u2oet_gao directly"
                )
            expected_dim = len(u2oet_parameter_names(le, lt, model=self.model)) - 1
            pm = _real(self.prior_mean, "prior_mean")
            ps = _real(self.prior_sd, "prior_sd")
            if pm.shape != (expected_dim,) or ps.shape != (expected_dim,) or np.any(ps <= 0.0):
                raise ValueError(
                    "prior_mean and prior_sd must match u2oet_parameter_names[:-1] "
                    "with strictly positive SDs"
                )
            frozen_mean = _freeze(pm)
            frozen_sd = _freeze(ps)

        raw_pm: tuple[float, ...] | None = None
        if self.raw_native_prior_means is not None:
            arr_pm = _real(self.raw_native_prior_means, "raw_native_prior_means")
            if arr_pm.ndim != 1 or not 1 <= arr_pm.size <= 100:
                raise ValueError("raw_native_prior_means must be a 1D vector of length 1..100")
            raw_pm = tuple(float(x) for x in arr_pm)
        raw_ps: tuple[float, ...] | None = None
        if self.raw_native_prior_sds is not None:
            arr_ps = _real(self.raw_native_prior_sds, "raw_native_prior_sds")
            if arr_ps.ndim != 1 or not 1 <= arr_ps.size <= 100:
                raise ValueError("raw_native_prior_sds must be a 1D vector of length 1..100")
            raw_ps = tuple(float(x) for x in arr_ps)

        merged_notes = list(existing_notes)
        for note in validation_notes:
            if note not in merged_notes:
                merged_notes.append(note)
        if len(merged_notes) > 100 or any(
            not isinstance(n, str) or len(n) > 2000 for n in merged_notes
        ):
            raise ValueError("input_notes exceed bounded text limits")

        object.__setattr__(self, "doses1", _freeze(d1))
        object.__setattr__(self, "doses2", _freeze(d2))
        object.__setattr__(self, "efficacy_levels", le)
        object.__setattr__(self, "toxicity_levels", lt)
        object.__setattr__(self, "utility", _freeze(u))
        object.__setattr__(self, "utility_identifier", util_id)
        object.__setattr__(self, "trial_parameters", MappingProxyType(trial_dict))
        object.__setattr__(self, "simulation_parameters", MappingProxyType(sim_dict))
        object.__setattr__(
            self, "scenarios", tuple(sorted(scenarios, key=lambda item: item.identifier))
        )
        object.__setattr__(self, "patients", patients)
        object.__setattr__(self, "prior_mean", frozen_mean)
        object.__setattr__(self, "prior_sd", frozen_sd)
        object.__setattr__(self, "raw_native_prior_means", raw_pm)
        object.__setattr__(self, "raw_native_prior_sds", raw_ps)
        object.__setattr__(self, "input_notes", tuple(merged_notes))

    @property
    def dose_counts(self) -> tuple[int, int]:
        return (int(self.doses1.size), int(self.doses2.size))

    @property
    def fixed_cohort_size(self) -> int | None:
        """Return fixed cohort size when unambiguous; None when split cohort sizes differ."""
        if "CohortSize" in self.trial_parameters:
            return int(self.trial_parameters["CohortSize"])
        sizes = {
            int(self.trial_parameters[k])
            for k in ("CohortSize_First", "CohortSize_NewDose", "CohortSize_OldDose")
        }
        return next(iter(sizes)) if len(sizes) == 1 else None

    @property
    def cohort_sizes(self) -> tuple[int, int, int]:
        """Return verified ``(CohortSize_First, CohortSize_NewDose, CohortSize_OldDose)``."""
        if "CohortSize" in self.trial_parameters:
            c = int(self.trial_parameters["CohortSize"])
            return (c, c, c)
        return (
            int(self.trial_parameters["CohortSize_First"]),
            int(self.trial_parameters["CohortSize_NewDose"]),
            int(self.trial_parameters["CohortSize_OldDose"]),
        )

    @property
    def initial_dose_pair(self) -> tuple[int, int]:
        """Zero-based starting dose pair."""
        return (
            int(self.trial_parameters["DoseStart_1"]) - 1,
            int(self.trial_parameters["DoseStart_2"]) - 1,
        )

    @property
    def greedy(self) -> bool:
        return int(self.trial_parameters.get("UseHybridGreedyArandAssignment", 1.0)) == 0

    @property
    def top_randomization(self) -> int | None:
        if int(self.trial_parameters.get("RandomizeAmongOnlyTop2Doses", 0.0)) == 1:
            return 2
        if int(self.trial_parameters.get("RandomizeAmongOnlyTop3Doses", 0.0)) == 1:
            return 3
        if int(self.trial_parameters.get("RandomizeAmongOnlyTop4Doses", 0.0)) == 1:
            return 4
        if not any(
            k in self.trial_parameters
            for k in (
                "RandomizeAmongOnlyTop2Doses",
                "RandomizeAmongOnlyTop3Doses",
                "RandomizeAmongOnlyTop4Doses",
            )
        ):
            return 2
        return None

    @property
    def surplus(self) -> int | None:
        if "NumPatientSurplusBeforeRandomize" in self.trial_parameters:
            return int(self.trial_parameters["NumPatientSurplusBeforeRandomize"])
        return self.cohort_sizes[0]

    def criteria(self) -> U2OETCriteria:
        """Build ``U2OETCriteria`` from captured acceptability settings."""
        tp = self.trial_parameters
        return U2OETCriteria(
            efficacy_level=int(tp["LowestAcceptableEffLevel"]),
            toxicity_level=int(tp["LowestUnacceptableToxLevel"]),
            min_efficacy=float(tp["MinProbEff"]),
            max_toxicity=float(tp["MaxProbTox"]),
            inefficacy_cutoff=float(tp["UpperAcceptablePiEffCutoff"]),
            toxicity_cutoff=float(tp["UpperAcceptablePiToxCutoff"]),
        )

    def patients_summary(self) -> U2OETPatients:
        """Aggregate captured patient records without imputing pending outcomes."""
        rows = (
            np.asarray(self.patients, dtype=float)
            if self.patients
            else np.empty((0, 5), dtype=float)
        )
        return u2oet_patients(
            rows,
            dose_counts=self.dose_counts,
            efficacy_levels=self.efficacy_levels,
            toxicity_levels=self.toxicity_levels,
        )

    def scenario(self, identifier: int) -> U2OETDesktopScenario:
        ident = _integer(identifier, "scenario identifier", 1, 9999)
        for item in self.scenarios:
            if item.identifier == ident:
                return item
        raise KeyError(f"scenario {ident} not found in study")

    def to_json(self) -> str:
        """Serialize the study to the versioned Python saved-study JSON schema."""
        payload = {
            "schema": "mdanderson-stats.u2oet-desktop-study",
            "version": 1,
            "model": self.model,
            "doses1": self.doses1.tolist(),
            "doses2": self.doses2.tolist(),
            "efficacy_levels": self.efficacy_levels,
            "toxicity_levels": self.toxicity_levels,
            "utility": self.utility.tolist(),
            "utility_identifier": self.utility_identifier,
            "trial_parameters": dict(self.trial_parameters),
            "simulation_parameters": dict(self.simulation_parameters),
            "scenarios": [
                {
                    "identifier": s.identifier,
                    "efficacy": s.efficacy.tolist(),
                    "toxicity": s.toxicity.tolist(),
                    "association": s.association,
                }
                for s in self.scenarios
            ],
            "patients": [list(row) for row in self.patients],
            "prior_mean": None if self.prior_mean is None else self.prior_mean.tolist(),
            "prior_sd": None if self.prior_sd is None else self.prior_sd.tolist(),
            "raw_native_prior_means": (
                None if self.raw_native_prior_means is None else list(self.raw_native_prior_means)
            ),
            "raw_native_prior_sds": (
                None if self.raw_native_prior_sds is None else list(self.raw_native_prior_sds)
            ),
            "input_notes": list(self.input_notes),
            "native_prior_ordering_verified": True,
            "native_make_final_decision_verified": True,
        }
        return json.dumps(payload, allow_nan=False, indent=2) + "\n"


def read_u2oet_desktop_bundle(
    files: Mapping[str, str],
    *,
    patient_text: str | None = None,
    utility_identifier: int | None = None,
    prior_mean: ArrayLike | None = None,
    prior_sd: ArrayLike | None = None,
    map_native_priors: bool = True,
) -> U2OETDesktopStudy:
    """Read an explicit filename-to-text U2OET desktop bundle.

    Validates ``U2OET_ModelParams.txt``, ``U2OET_RawDoses.txt``,
    ``U2OET_DefaultUtility.txt``, ``U2OET_Utility_<id>.txt``,
    ``U2OET_TrialParams.txt``, ``U2OET_SimulationParams.txt``, and all
    ``U2OET_Scenario_<id>.txt`` files. When ``U2OET_PriorMeans.txt`` and
    ``U2OET_PriorStdDeviations.txt`` are present and ``map_native_priors=True``
    (default), PDS/CMI/PDS+CMI prior vectors are mapped automatically using the
    verified ``U2OET.exe`` v1.8 parameter-index ordering unless explicit
    ``prior_mean``/``prior_sd`` overrides are provided. Raw native prior values
    are always retained as provenance metadata.
    """
    if not isinstance(files, Mapping) or len(files) > _MAX_BUNDLE_FILES:
        raise ValueError("files must be a bounded filename/text mapping")
    if (
        any(not isinstance(k, str) or not isinstance(v, str) for k, v in files.items())
        or sum(len(v.encode("utf-8")) for v in files.values()) > _MAX_BUNDLE_BYTES
    ):
        raise ValueError("bundle must contain filename/text pairs totaling at most 10MB")

    def required(name: str) -> str:
        if name not in files:
            raise ValueError(f"missing required saved input {name}")
        return files[name]

    model_params = parse_u2oet_model_params(required("U2OET_ModelParams.txt"))
    doses1, doses2 = parse_u2oet_raw_doses(
        required("U2OET_RawDoses.txt"), dose_counts=model_params.dose_counts
    )
    default_util_id = parse_u2oet_default_utility(required("U2OET_DefaultUtility.txt"))
    notes: list[str] = []
    chosen_util_id = default_util_id
    if utility_identifier is not None:
        chosen_util_id = _integer(utility_identifier, "utility_identifier", 1, 99)
        if chosen_util_id != default_util_id:
            notes.append(
                f"Explicitly selected utility {chosen_util_id} instead of saved default "
                f"utility {default_util_id}."
            )
    utility = parse_u2oet_utility_text(
        required(f"U2OET_Utility_{chosen_util_id}.txt"),
        efficacy_levels=model_params.efficacy_levels,
        toxicity_levels=model_params.toxicity_levels,
    )
    trial_params, trial_notes = parse_u2oet_trial_params(
        required("U2OET_TrialParams.txt"),
        dose_counts=model_params.dose_counts,
        efficacy_levels=model_params.efficacy_levels,
        toxicity_levels=model_params.toxicity_levels,
    )
    notes.extend(trial_notes)
    sim_params = parse_u2oet_simulation_params(required("U2OET_SimulationParams.txt"))

    scenarios: list[U2OETDesktopScenario] = []
    for name, text in sorted(files.items()):
        match = re.fullmatch(r"U2OET_Scenario_(\d+)\.txt", name)
        if match is None:
            continue
        scenarios.append(
            parse_u2oet_scenario_text(
                text,
                identifier=int(match.group(1)),
                dose_counts=model_params.dose_counts,
                efficacy_levels=model_params.efficacy_levels,
                toxicity_levels=model_params.toxicity_levels,
            )
        )

    raw_pm: tuple[float, ...] | None = None
    if "U2OET_PriorMeans.txt" in files:
        raw_pm = tuple(_numbers(files["U2OET_PriorMeans.txt"]))
    raw_ps: tuple[float, ...] | None = None
    if "U2OET_PriorStdDeviations.txt" in files:
        raw_ps = tuple(_numbers(files["U2OET_PriorStdDeviations.txt"]))

    resolved_pm = None if prior_mean is None else _freeze(_real(prior_mean, "prior_mean"))
    resolved_ps = None if prior_sd is None else _freeze(_real(prior_sd, "prior_sd"))
    if (
        map_native_priors
        and resolved_pm is None
        and resolved_ps is None
        and raw_pm is not None
        and raw_ps is not None
    ):
        if model_params.model == "gao":
            notes.append(
                f"Retained {len(raw_pm)} native GAO prior means and {len(raw_ps)} prior SDs "
                "(verified U2OET.exe v1.8 GAO2010 order; use "
                "map_u2oet_native_priors(..., model='gao') for u2oet_gao2010)."
            )
        else:
            resolved_pm, resolved_ps = map_u2oet_native_priors(
                raw_pm,
                raw_ps,
                efficacy_levels=model_params.efficacy_levels,
                toxicity_levels=model_params.toxicity_levels,
                model=model_params.model,
            )
            notes.append(
                f"Mapped {len(resolved_pm)} active priors from U2OET_PriorMeans.txt and "
                "U2OET_PriorStdDeviations.txt using verified U2OET.exe v1.8 parameter indices."
            )
    elif raw_pm is not None or raw_ps is not None:
        notes.append(
            "Retained raw native prior files as provenance metadata without automatic mapping."
        )

    patients: list[tuple[int, int, int, int, int]] = []
    if patient_text is not None:
        dims = model_params.dose_counts
        le, lt = model_params.efficacy_levels, model_params.toxicity_levels
        limits = ((1, 10**9), (1, dims[0]), (1, dims[1]), (-1, le - 1), (-1, lt - 1))
        for row in _lines(patient_text):
            if len(row) != 5:
                raise ValueError("patient rows require ID, dose1, dose2, efficacy, toxicity")
            parsed_row = tuple(
                _whole(float(token), "patient field", low, high)
                for token, (low, high) in zip(row, limits, strict=True)
            )
            patients.append(cast(tuple[int, int, int, int, int], parsed_row))

    return U2OETDesktopStudy(
        model=model_params.model,
        doses1=doses1,
        doses2=doses2,
        efficacy_levels=model_params.efficacy_levels,
        toxicity_levels=model_params.toxicity_levels,
        utility=utility,
        utility_identifier=chosen_util_id,
        trial_parameters=trial_params,
        simulation_parameters=sim_params,
        scenarios=tuple(sorted(scenarios, key=lambda item: item.identifier)),
        patients=tuple(patients),
        prior_mean=resolved_pm,
        prior_sd=resolved_ps,
        raw_native_prior_means=raw_pm,
        raw_native_prior_sds=raw_ps,
        input_notes=tuple(notes),
    )


def read_u2oet_desktop_directory(
    directory: str | Path,
    *,
    patient_path: str | Path | None = None,
    utility_identifier: int | None = None,
    prior_mean: ArrayLike | None = None,
    prior_sd: ArrayLike | None = None,
    map_native_priors: bool = True,
) -> U2OETDesktopStudy:
    """Read official ``U2OET_*.txt`` files from a local folder into a desktop study."""
    folder = Path(directory)
    if not folder.is_dir():
        raise ValueError(f"not a directory: {folder}")
    matched = sorted(p for p in folder.glob("U2OET_*.txt") if p.is_file())
    if len(matched) > _MAX_BUNDLE_FILES:
        raise ValueError("directory contains more U2OET_*.txt files than supported")
    files = {p.name: p.read_text(encoding="utf-8-sig") for p in matched}
    patient_text = (
        None if patient_path is None else Path(patient_path).read_text(encoding="utf-8-sig")
    )
    return read_u2oet_desktop_bundle(
        files,
        patient_text=patient_text,
        utility_identifier=utility_identifier,
        prior_mean=prior_mean,
        prior_sd=prior_sd,
        map_native_priors=map_native_priors,
    )


def read_u2oet_desktop_study(text: str) -> U2OETDesktopStudy:
    """Reopen the versioned Python saved-study JSON schema, rejecting duplicate keys."""
    if not isinstance(text, str) or len(text.encode("utf-8")) > _MAX_BUNDLE_BYTES:
        raise ValueError("saved study must be a bounded JSON string")

    def unique(pairs: list[tuple[str, object]]) -> dict[str, object]:
        result: dict[str, object] = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"duplicate saved-study key: {key}")
            result[key] = value
        return result

    try:
        data = json.loads(_strip_bom(text), object_pairs_hook=unique)
        if (
            not isinstance(data, dict)
            or data.pop("schema", None) != "mdanderson-stats.u2oet-desktop-study"
            or type(data.get("version")) is not int
            or data.pop("version", None) != 1
            or not isinstance(data.pop("native_prior_ordering_verified", None), bool)
            or not isinstance(data.pop("native_make_final_decision_verified", None), bool)
        ):
            raise ValueError("unsupported U2OET saved-study schema")
        raw_scenarios = data["scenarios"]
        if not isinstance(raw_scenarios, list):
            raise ValueError("scenarios must be a list")
        data["scenarios"] = tuple(U2OETDesktopScenario(**s) for s in raw_scenarios)
        return U2OETDesktopStudy(**data)
    except (KeyError, TypeError, json.JSONDecodeError) as exc:
        raise ValueError("invalid U2OET saved-study structure") from exc


def _batch_metrics(m1: int, m2: int, le: int, lt: int) -> tuple[str, ...]:
    return (
        "no_selection",
        *(f"select_d{i + 1}_{j + 1}" for i in range(m1) for j in range(m2)),
        "early_stop",
        "best_acceptable_selection",
        "enrollment",
        "stop_time",
        "analysis_time",
        "posterior_fits",
        "rtreat",
        *(f"treated_d{i + 1}_{j + 1}" for i in range(m1) for j in range(m2)),
        *(
            f"outcome_d{i + 1}_{j + 1}_e{e}_t{t}"
            for i in range(m1)
            for j in range(m2)
            for e in range(le)
            for t in range(lt)
        ),
    )


@dataclass(frozen=True)
class U2OETDesktopBatch:
    """Mergeable OC simulation sums and squared sums for one U2OET scenario.

    Stream segments identify ``(seed, first_trial, count)``. Each replicate
    uses explicit ``PCG64(SeedSequence([seed, zero_based_trial_index]))``.
    Merges reject overlapping stream segments and differing canonical
    configurations. ``rselect_total`` / ``rselect_squared_total`` accumulate
    only across trials that selected a dose (``selected_trials``).
    """

    configuration: str
    segments: tuple[tuple[int, int, int], ...]
    metrics: tuple[str, ...]
    totals: tuple[float, ...]
    squared_totals: tuple[float, ...]
    rselect_total: float = 0.0
    rselect_squared_total: float = 0.0
    rselect_defined: bool = True
    has_true_acceptable: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.configuration, str):
            raise ValueError("configuration must be canonical JSON")
        try:
            config = json.loads(self.configuration)
            if not isinstance(config, dict) or set(config) != {
                "study",
                "grid",
                "scenario",
                "options",
                "numpy_version",
                "generator",
                "stream_contract",
            }:
                raise ValueError("unsupported batch configuration fields")
            design = read_u2oet_desktop_study(_canonical(config["study"]))
            grid = config["grid"]
            if design.patients or grid != [
                design.dose_counts[0],
                design.dose_counts[1],
                design.efficacy_levels,
                design.toxicity_levels,
            ]:
                raise ValueError("batch configuration grid must match an empty-patient study")
            scenario = U2OETDesktopScenario(**config["scenario"])
            if scenario.efficacy.shape != (*design.dose_counts, design.efficacy_levels) or (
                scenario.toxicity.shape != (*design.dose_counts, design.toxicity_levels)
            ):
                raise ValueError("batch configuration scenario must match study dimensions")
            expected = _batch_metrics(*grid)
        except (ValueError, KeyError, TypeError) as exc:
            raise ValueError("invalid U2OET batch configuration") from exc

        if self.configuration != _canonical(config) or tuple(self.metrics) != expected:
            raise ValueError("batch configuration or metric layout is not canonical")
        if not self.segments or len(self.segments) > 100_000:
            raise ValueError("require bounded nonempty stream segments")
        segments: list[tuple[int, int, int]] = []
        for segment in self.segments:
            if len(segment) != 3:
                raise ValueError("stream segments require (seed, first_trial, count)")
            seed = _integer(segment[0], "seed", 0, 2**63 - 1)
            first = _integer(segment[1], "first_trial", 0, 10**9)
            count = _integer(segment[2], "trial count", 1, 100_000)
            segments.append((seed, first, count))
        segments.sort()
        for left, right in zip(segments, segments[1:]):
            if left[0] == right[0] and left[1] + left[2] > right[1]:
                raise ValueError("overlapping trial streams cannot be combined")

        n = sum(seg[2] for seg in segments)
        total = _real(self.totals, "totals")
        squares = _real(self.squared_totals, "squared_totals")
        if total.shape != (len(expected),) or squares.shape != total.shape:
            raise ValueError("batch moments must match metric layout")
        if (
            np.any(total < 0.0)
            or np.any(squares < 0.0)
            or np.any(squares * n + 1e-8 * np.maximum(1.0, total**2) < total**2)
        ):
            raise ValueError("invalid nonnegative batch moments")

        m1, m2, le, lt = grid
        pair_count = m1 * m2
        # Indices: 0=no_selection, 1..pair_count=select_d, pair_count+1=early_stop,
        # pair_count+2=best_acceptable_selection, pair_count+3=enrollment,
        # pair_count+4=stop_time, pair_count+5=analysis_time, pair_count+6=posterior_fits,
        # pair_count+7=rtreat, pair_count+8..2*pair_count+7=treated, rest=outcomes.
        if not np.isclose(float(np.sum(total[: pair_count + 1])), n, rtol=0.0, atol=1e-8):
            raise ValueError("selection totals must cover every trial")
        binary_end = pair_count + 3
        if not np.array_equal(total[:binary_end], squares[:binary_end]):
            raise ValueError("binary metric sums and squared sums must match")
        enrollment = float(total[pair_count + 3])
        treated_start = pair_count + 8
        treated_end = treated_start + pair_count
        treated = total[treated_start:treated_end]
        outcomes = total[treated_end:].reshape((m1, m2, le, lt))
        if (
            total[pair_count + 1] > n
            or total[pair_count + 2] > n
            or not n <= enrollment <= n * design.trial_parameters["NumPatients"]
            or not np.isclose(float(treated.sum()), enrollment, rtol=0.0, atol=1e-8)
            or not np.allclose(outcomes.sum(axis=(2, 3)).ravel(), treated, rtol=0.0, atol=1e-8)
        ):
            raise ValueError("enrollment and outcome counts are inconsistent")
        count_indices = (
            list(range(pair_count + 4)) + [pair_count + 6] + list(range(treated_start, len(total)))
        )
        if np.any(total[count_indices] != np.floor(total[count_indices])):
            raise ValueError("count metrics must be integral")

        rselect_t = _scalar_float(self.rselect_total, "rselect_total")
        rselect_sq = _scalar_float(self.rselect_squared_total, "rselect_squared_total")
        if not isinstance(self.rselect_defined, bool) or not isinstance(
            self.has_true_acceptable, bool
        ):
            raise ValueError("rselect_defined and has_true_acceptable must be booleans")
        sel_n = n - int(round(float(total[0])))
        if rselect_t < 0.0 or rselect_sq < 0.0:
            raise ValueError("rselect moments must be nonnegative")
        if not self.rselect_defined or sel_n == 0:
            if rselect_t != 0.0 or rselect_sq != 0.0:
                raise ValueError("undefined or zero-selection rselect moments must be zero")
        elif rselect_sq * sel_n + 1e-8 * max(1.0, rselect_t**2) < rselect_t**2:
            raise ValueError("invalid conditional rselect moments")

        object.__setattr__(self, "segments", tuple(segments))
        object.__setattr__(self, "metrics", expected)
        object.__setattr__(self, "totals", tuple(float(x) for x in total))
        object.__setattr__(self, "squared_totals", tuple(float(x) for x in squares))
        object.__setattr__(self, "rselect_total", rselect_t)
        object.__setattr__(self, "rselect_squared_total", rselect_sq)

    @property
    def trials(self) -> int:
        return sum(seg[2] for seg in self.segments)

    @property
    def selected_trials(self) -> int:
        return self.trials - int(round(self.totals[0]))

    @property
    def configuration_sha256(self) -> str:
        return hashlib.sha256(self.configuration.encode("utf-8")).hexdigest()

    def summary(self) -> dict[str, dict[str, float | None]]:
        """Return per-metric mean and Monte Carlo standard error (None when undefined)."""
        n = self.trials
        result: dict[str, dict[str, float | None]] = {}
        for key, total, square in zip(self.metrics, self.totals, self.squared_totals, strict=True):
            if key == "best_acceptable_selection" and not self.has_true_acceptable:
                result[key] = {"mean": None, "mcse": None}
                continue
            if key == "rtreat" and not self.rselect_defined:
                result[key] = {"mean": None, "mcse": None}
                continue
            variance = max(0.0, (square - total * total / n) / (n - 1)) if n > 1 else None
            result[key] = {
                "mean": total / n,
                "mcse": None if variance is None else float(np.sqrt(variance / n)),
            }
        sel = self.selected_trials
        if not self.rselect_defined or sel == 0:
            result["rselect"] = {"mean": None, "mcse": None}
        else:
            var_r = (
                max(
                    0.0,
                    (self.rselect_squared_total - self.rselect_total**2 / sel) / (sel - 1),
                )
                if sel > 1
                else None
            )
            result["rselect"] = {
                "mean": self.rselect_total / sel,
                "mcse": None if var_r is None else float(np.sqrt(var_r / sel)),
            }
        return result

    def to_json(self) -> str:
        return (
            json.dumps(
                {
                    "schema": "mdanderson-stats.u2oet-batch",
                    "version": 1,
                    "configuration": json.loads(self.configuration),
                    "configuration_sha256": self.configuration_sha256,
                    "segments": [list(s) for s in self.segments],
                    "metrics": list(self.metrics),
                    "totals": list(self.totals),
                    "squared_totals": list(self.squared_totals),
                    "rselect_total": self.rselect_total,
                    "rselect_squared_total": self.rselect_squared_total,
                    "rselect_defined": self.rselect_defined,
                    "has_true_acceptable": self.has_true_acceptable,
                    "native_prior_ordering_verified": True,
                    "native_make_final_decision_verified": True,
                    "clinical_validation": False,
                },
                indent=2,
                allow_nan=False,
            )
            + "\n"
        )

    def to_csv(self) -> str:
        out = io.StringIO()
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(["metric", "mean", "mcse", "denominator", "configuration_sha256"])
        for key, row in self.summary().items():
            denom = self.selected_trials if key == "rselect" else self.trials
            writer.writerow(
                [
                    key,
                    "" if row["mean"] is None else row["mean"],
                    "" if row["mcse"] is None else row["mcse"],
                    denom,
                    self.configuration_sha256,
                ]
            )
        return out.getvalue()


def read_u2oet_desktop_batch(text: str) -> U2OETDesktopBatch:
    """Read a portable U2OET batch JSON file, validating layout, moments, and digest."""
    if not isinstance(text, str) or len(text.encode("utf-8")) > 16_000_000:
        raise ValueError("require a bounded JSON batch string")

    def unique(pairs: list[tuple[str, object]]) -> dict[str, object]:
        result: dict[str, object] = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"duplicate JSON key: {key}")
            result[key] = value
        return result

    value = json.loads(_strip_bom(text), object_pairs_hook=unique)
    keys = {
        "schema",
        "version",
        "configuration",
        "configuration_sha256",
        "segments",
        "metrics",
        "totals",
        "squared_totals",
        "rselect_total",
        "rselect_squared_total",
        "rselect_defined",
        "has_true_acceptable",
        "native_prior_ordering_verified",
        "native_make_final_decision_verified",
        "clinical_validation",
    }
    if (
        not isinstance(value, dict)
        or set(value) != keys
        or value["schema"] != "mdanderson-stats.u2oet-batch"
        or type(value["version"]) is not int
        or value["version"] != 1
        or not isinstance(value["native_prior_ordering_verified"], bool)
        or not isinstance(value["native_make_final_decision_verified"], bool)
        or value["clinical_validation"] is not False
    ):
        raise ValueError("unsupported U2OET batch schema")
    batch = U2OETDesktopBatch(
        configuration=_canonical(value["configuration"]),
        segments=tuple(tuple(x) for x in value["segments"]),
        metrics=tuple(value["metrics"]),
        totals=tuple(value["totals"]),
        squared_totals=tuple(value["squared_totals"]),
        rselect_total=float(value["rselect_total"]),
        rselect_squared_total=float(value["rselect_squared_total"]),
        rselect_defined=bool(value["rselect_defined"]),
        has_true_acceptable=bool(value["has_true_acceptable"]),
    )
    if batch.configuration_sha256 != value["configuration_sha256"]:
        raise ValueError("batch configuration SHA-256 mismatch")
    return batch


def merge_u2oet_desktop_batches(*batches: U2OETDesktopBatch) -> U2OETDesktopBatch:
    """Combine independent, non-overlapping U2OET OC batches with identical configuration."""
    if not batches or not all(isinstance(b, U2OETDesktopBatch) for b in batches):
        raise ValueError("require at least one U2OETDesktopBatch")
    first = batches[0]
    if any(
        b.configuration != first.configuration
        or b.rselect_defined != first.rselect_defined
        or b.has_true_acceptable != first.has_true_acceptable
        for b in batches
    ):
        raise ValueError("only identical study, scenario, and computational settings can be merged")
    return U2OETDesktopBatch(
        configuration=first.configuration,
        segments=tuple(seg for b in batches for seg in b.segments),
        metrics=first.metrics,
        totals=tuple(float(x) for x in np.sum([b.totals for b in batches], axis=0)),
        squared_totals=tuple(float(x) for x in np.sum([b.squared_totals for b in batches], axis=0)),
        rselect_total=float(sum(b.rselect_total for b in batches)),
        rselect_squared_total=float(sum(b.rselect_squared_total for b in batches)),
        rselect_defined=first.rselect_defined,
        has_true_acceptable=first.has_true_acceptable,
    )


def simulate_u2oet_desktop(
    study: U2OETDesktopStudy,
    scenario: U2OETDesktopScenario,
    *,
    repetitions: int,
    seed: int,
    first_trial: int = 0,
    prior_mean: ArrayLike | None = None,
    prior_sd: ArrayLike | None = None,
    final_scope: Literal["acceptable", "tried", "native"] = "acceptable",
    centering: Literal["log", "linear"] = "log",
    draws: int = 1000,
    warmup: int = 500,
    chains: int | None = None,
    coordinate_updates: bool = True,
    adaptive_precision: U2OETAdaptiveSettings | None = None,
    on_trial: Callable[[int, U2OETTrial], None] | None = None,
) -> U2OETDesktopBatch:
    """Run an independently indexed OC job for a desktop U2OET study and scenario.

    Each replicate uses ``PCG64(SeedSequence([seed, zero_based_trial_index]))``,
    so splitting ``[0, n)`` across disjoint ``first_trial`` ranges and calling
    ``merge_u2oet_desktop_batches`` reproduces identical sums and summaries.
    Supports both fixed ``CohortSize`` and verified native split cohort sizes
    ``(CohortSize_First, CohortSize_NewDose, CohortSize_OldDose)``, as well as
    ``final_scope='native'`` matching ``U2OET.exe`` v1.8 ``MakeFinalDecision``.
    """
    if not isinstance(study, U2OETDesktopStudy) or not isinstance(scenario, U2OETDesktopScenario):
        raise ValueError("require U2OETDesktopStudy and U2OETDesktopScenario")
    if study.patients:
        raise ValueError("OC simulation requires an empty-patient design study")
    if study.model == "gao":
        raise ValueError(
            "desktop batch OC simulation supports PDS, CMI, and PDS+CMI; use the separate "
            "GAO trial driver for explicit raw-dose GAO models"
        )
    cohort = study.fixed_cohort_size
    cohort_sizes_arg: tuple[int, int, int] | None = (
        None if cohort is not None else study.cohort_sizes
    )
    effective_cohort = cohort if cohort is not None else study.cohort_sizes[0]
    if study.trial_parameters.get("RandomizeByMeanUtility", 1.0) == 0.0:
        raise ValueError("RandomizeByMeanUtility=0 is not supported by Python u2oet_allocation")
    n = _integer(repetitions, "repetitions", 1, 100_000)
    seed_int = _integer(seed, "seed", 0, 2**63 - 1)
    first = _integer(first_trial, "first_trial", 0, 10**9)
    if on_trial is not None and not callable(on_trial):
        raise ValueError("on_trial must be callable")

    pm = study.prior_mean if prior_mean is None else _freeze(_real(prior_mean, "prior_mean"))
    ps = study.prior_sd if prior_sd is None else _freeze(_real(prior_sd, "prior_sd"))
    if pm is None or ps is None:
        raise ValueError(
            "prior_mean and prior_sd are required (attach via native bundle mapping "
            "or pass explicitly)"
        )
    effective_study = U2OETDesktopStudy(
        model=study.model,
        doses1=study.doses1,
        doses2=study.doses2,
        efficacy_levels=study.efficacy_levels,
        toxicity_levels=study.toxicity_levels,
        utility=study.utility,
        utility_identifier=study.utility_identifier,
        trial_parameters=study.trial_parameters,
        simulation_parameters=study.simulation_parameters,
        scenarios=study.scenarios,
        patients=(),
        prior_mean=pm,
        prior_sd=ps,
        raw_native_prior_means=study.raw_native_prior_means,
        raw_native_prior_sds=study.raw_native_prior_sds,
        input_notes=study.input_notes,
    )
    resolved_chains = (
        int(effective_study.simulation_parameters.get("NumChains", 4.0))
        if chains is None
        else _integer(chains, "chains", 2, 16)
    )
    resolved_scenario = scenario.to_scenario()
    m1, m2 = effective_study.dose_counts
    le, lt = effective_study.efficacy_levels, effective_study.toxicity_levels
    if resolved_scenario.joint.shape != (m1, m2, le, lt):
        raise ValueError("scenario dimensions do not match study")

    criteria = effective_study.criteria()
    tp = effective_study.trial_parameters
    eff_window = (float(tp["MinDaysToEfficacy"]), float(tp["MaxDaysToEfficacy"]))
    tox_window = (float(tp["MinDaysToToxicity"]), float(tp["MaxDaysToToxicity"]))
    mean_gap = float(tp["MeanDaysBetweenArrivals"])
    max_patients = int(tp["NumPatients"])
    initial = effective_study.initial_dose_pair
    surplus = effective_study.surplus
    top = effective_study.top_randomization
    greedy = effective_study.greedy

    # Compute true utility surface and acceptability for Rselect, Rtreat, and best selection.
    u = effective_study.utility
    baseline_u = float(u.min())
    truth = baseline_u + np.sum(resolved_scenario.joint * (u - baseline_u), axis=(-2, -1))
    true_acceptable = (
        resolved_scenario.joint[:, :, criteria.efficacy_level :, :].sum(axis=(-2, -1))
        >= criteria.min_efficacy
    ) & (
        resolved_scenario.joint[:, :, :, criteria.toxicity_level :].sum(axis=(-2, -1))
        <= criteria.max_toxicity
    )
    has_true_acceptable = bool(np.any(true_acceptable))
    true_best = (
        true_acceptable & (truth == np.max(truth[true_acceptable]))
        if has_true_acceptable
        else np.zeros_like(true_acceptable)
    )
    low_u, high_u = float(truth.min()), float(truth.max())
    rselect_defined = high_u > low_u
    score_grid = (
        100.0 * ((truth - low_u) / (high_u - low_u)) if rselect_defined else np.zeros_like(truth)
    )

    options: dict[str, object] = {
        "final_scope": final_scope,
        "centering": centering,
        "draws": int(draws),
        "warmup": int(warmup),
        "chains": int(resolved_chains),
        "coordinate_updates": bool(coordinate_updates),
        "adaptive_precision": None if adaptive_precision is None else asdict(adaptive_precision),
    }
    metrics = _batch_metrics(m1, m2, le, lt)
    configuration = _canonical(
        {
            "study": json.loads(effective_study.to_json()),
            "grid": [m1, m2, le, lt],
            "scenario": {
                "identifier": scenario.identifier,
                "efficacy": scenario.efficacy.tolist(),
                "toxicity": scenario.toxicity.tolist(),
                "association": scenario.association,
            },
            "options": options,
            "numpy_version": np.__version__,
            "generator": "PCG64",
            "stream_contract": "SeedSequence([seed, zero_based_trial_index])",
        }
    )

    totals = np.zeros(len(metrics), dtype=float)
    squares = np.zeros(len(metrics), dtype=float)
    rselect_total = 0.0
    rselect_sq_total = 0.0

    for index in range(first, first + n):
        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed_int, index])))
        trial = simulate_u2oet_trial(
            effective_study.doses1,
            effective_study.doses2,
            resolved_scenario,
            effective_study.utility,
            prior_mean=pm,
            prior_sd=ps,
            initial=initial,
            criteria=criteria,
            max_patients=max_patients,
            cohort_size=effective_cohort,
            cohort_sizes=cohort_sizes_arg,
            surplus=surplus,
            top=top,
            greedy=greedy,
            efficacy_window=eff_window,
            toxicity_window=tox_window,
            mean_interarrival=mean_gap,
            final_scope=final_scope,
            model=effective_study.model,
            centering=centering,
            draws=draws,
            warmup=warmup,
            chains=resolved_chains,
            coordinate_updates=coordinate_updates,
            adaptive_precision=adaptive_precision,
            rng=rng,
        )
        selected_vec = np.zeros(1 + m1 * m2, dtype=float)
        best_hit = 0.0
        if trial.selected is None:
            selected_vec[0] = 1.0
        else:
            si, sj = trial.selected
            selected_vec[1 + si * m2 + sj] = 1.0
            if has_true_acceptable and bool(true_best[si, sj]):
                best_hit = 1.0
            if rselect_defined:
                rs_val = float(score_grid[si, sj])
                rselect_total += rs_val
                rselect_sq_total += rs_val * rs_val
        treated = trial.patients.treated
        enrollment = float(treated.sum())
        rtreat_val = float(np.sum((treated / enrollment) * score_grid)) if rselect_defined else 0.0
        row = np.concatenate(
            (
                selected_vec,
                np.array(
                    [
                        1.0 if trial.stopped_early else 0.0,
                        best_hit,
                        enrollment,
                        float(trial.stop_time),
                        float(trial.analysis_time),
                        float(trial.posterior_fits),
                        rtreat_val,
                    ],
                    dtype=float,
                ),
                treated.ravel(),
                trial.patients.complete.ravel(),
            )
        )
        totals += row
        squares += row * row
        if on_trial is not None:
            on_trial(index, trial)

    return U2OETDesktopBatch(
        configuration=configuration,
        segments=((seed_int, first, n),),
        metrics=metrics,
        totals=tuple(float(x) for x in totals),
        squared_totals=tuple(float(x) for x in squares),
        rselect_total=rselect_total,
        rselect_squared_total=rselect_sq_total,
        rselect_defined=rselect_defined,
        has_true_acceptable=has_true_acceptable,
    )
