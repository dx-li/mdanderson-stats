"""Single-outcome cohort trial simulator and study reports for bCRM.

This module composes the deterministic single-outcome Goodman CRM posterior
in :mod:`mdanderson_stats.bcrm_model` with the explicit single-outcome dose
selection and stopping rules in :mod:`mdanderson_stats.bcrm_decision`.

Scope boundary:
    The original Windows ``bCRMmodel.exe`` engine also supports a bivariate
    toxicity/efficacy model with association parameter ``Psi``, two-stage
    MTD/MED transitions, extreme-dose futility stopping, and a post-trial
    four-parameter logistic summary fit. Those native internals are not
    recovered from the compiled binary and remain explicitly unsupported here.
"""

from __future__ import annotations

import json
import os
import tempfile
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from html import escape
from numbers import Real
from pathlib import Path
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ._validation import FloatArray, finite, scalar
from .bcrm_decision import BCRMDecision, bcrm_decision
from .bcrm_model import (
    BCRMCurve,
    BCRMPosterior,
    bcrm_log_probabilities,
    bcrm_probabilities,
    fit_bcrm,
)

IntArray = NDArray[np.int64]
EstimateRule = Literal["posterior_mean", "plugin_mean_slope"]
SelectionRule = Literal["below", "nearest", "above"]

_FORMAT_VERSION = 1
_MAX_TRIALS = 100_000
_MAX_SCENARIOS = 50
_MAX_JSON_BYTES = 2_097_152
_MAX_LABEL = 120

_OPEN_SCOPE_NOTES: tuple[str, ...] = (
    "Single-outcome Python simulation using deterministic one-dimensional quadrature "
    "over the bounded logistic slope prior rather than native bCRMmodel.exe MCMC.",
    "Probability estimation rule (posterior_mean vs plugin_mean_slope) is explicitly "
    "selected by the caller because the native bCRM guide does not resolve which "
    "convention bCRMmodel.exe passes to its allocator.",
    "Bivariate toxicity/efficacy modeling (association parameter Psi and averaged "
    "transformed doses), two-stage MTD/MED transitions, extreme-dose futility stopping, "
    "and post-trial four-parameter logistic fitting remain undocumented native internals "
    "and are intentionally omitted.",
)

# Precomputed composite Gauss-Legendre rule on [0, 1] (16 subintervals x 16 nodes = 256 nodes)
# paired with an embedded 8-node check on the same 16 subintervals to detect sharp posteriors.
_SUBINTERVALS = 16
_EDGES_UNIT = np.linspace(0.0, 1.0, _SUBINTERVALS + 1)
_GL16_X, _GL16_W = np.polynomial.legendre.leggauss(16)
_GL8_X, _GL8_W = np.polynomial.legendre.leggauss(8)


def _readonly_float(values: ArrayLike) -> FloatArray:
    arr = np.array(values, dtype=np.float64, copy=True)
    arr.setflags(write=False)
    return arr


def _readonly_int(values: ArrayLike) -> IntArray:
    arr = np.array(values, dtype=np.int64, copy=True)
    arr.setflags(write=False)
    return arr


def _label(value: object, name: str) -> str:
    if not isinstance(value, str) or not value or len(value) > _MAX_LABEL:
        raise ValueError(f"{name} must be a nonempty string of at most {_MAX_LABEL} characters")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in value):
        raise ValueError(f"{name} must not contain control characters")
    return value


def _strict_int(value: object, name: str, minimum: int, maximum: int) -> int:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be an integer in [{minimum}, {maximum}]")
    if isinstance(value, np.ndarray):
        if value.ndim != 0 or value.dtype.kind not in "iu":
            raise ValueError(f"{name} must be an integer in [{minimum}, {maximum}]")
        raw = int(value.item())
    elif isinstance(value, (int, np.integer)):
        raw = int(value)
    else:
        raise ValueError(f"{name} must be an integer in [{minimum}, {maximum}]")
    if not minimum <= raw <= maximum:
        raise ValueError(f"{name} must be an integer in [{minimum}, {maximum}]")
    return raw


def _strict_float(value: object, name: str) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a finite real number")
    if isinstance(value, np.ndarray):
        if value.ndim != 0 or value.dtype.kind not in "iuf":
            raise ValueError(f"{name} must be a finite real number")
        return scalar(float(value.item()), name)
    if not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite real number")
    return scalar(float(value), name)


def _probabilities_1d(value: ArrayLike, name: str, expected_len: int | None = None) -> FloatArray:
    raw = np.asarray(value)
    if raw.ndim != 1 or np.iscomplexobj(raw) or raw.dtype.kind == "b":
        raise ValueError(f"{name} must be a one-dimensional real probability vector")
    if not 1 <= raw.size <= 100:
        raise ValueError(f"{name} must contain between 1 and 100 probabilities")
    if expected_len is not None and raw.size != expected_len:
        raise ValueError(f"{name} must match the design dose count ({expected_len})")
    arr = finite(raw, name)
    if np.any((arr < 0.0) | (arr > 1.0)):
        raise ValueError(f"{name} entries must lie in [0, 1]")
    return _readonly_float(arr)


def _write_text_atomic(path: str | Path, text: str) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(destination.parent),
        prefix=f".{destination.name}.",
        suffix=".tmp",
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
        os.replace(tmp_name, destination)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    return destination


def _duplicate_safe_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, val in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = val
    return result


def _require_keys(mapping: object, expected: set[str], name: str) -> dict[str, Any]:
    if not isinstance(mapping, dict) or set(mapping) != expected:
        raise ValueError(f"{name} has missing or unexpected fields")
    return mapping


def _format_num(value: float | int) -> str:
    return format(float(value), ".6g")


def _format_pct(value: float) -> str:
    return f"{100.0 * float(value):.1f}%"


@dataclass(frozen=True, slots=True)
class BCRMDesign:
    """Validated single-outcome bCRM design specification."""

    curve: BCRMCurve
    target: float
    max_subjects: int
    cohort_size: int = 2
    min_subjects: int = 0
    stop_at_target: int = 6
    selection: SelectionRule = "below"
    start_index: int = 0
    max_increment: int = 1
    prior_bounds: tuple[float, float] = (0.0, 3.0)
    estimate_rule: EstimateRule = "posterior_mean"
    probability: float = 0.95
    dose_labels: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.curve, BCRMCurve):
            raise TypeError("curve must be a BCRMCurve")
        target = _strict_float(self.target, "target")
        if not 0.0 < target < 1.0:
            raise ValueError("target must lie strictly between zero and one")
        cohort = _strict_int(self.cohort_size, "cohort_size", 1, 10_000)
        maximum = _strict_int(self.max_subjects, "max_subjects", 1, 10_000)
        if maximum % cohort != 0:
            raise ValueError("max_subjects must be a positive multiple of cohort_size")
        minimum = _strict_int(self.min_subjects, "min_subjects", 0, maximum)
        if minimum % cohort != 0:
            raise ValueError("min_subjects must be a multiple of cohort_size in [0, max_subjects]")
        stop_count = _strict_int(self.stop_at_target, "stop_at_target", 1, 10_000)
        if self.selection not in {"below", "nearest", "above"}:
            raise ValueError("selection must be 'below', 'nearest', or 'above'")
        doses = int(self.curve.skeleton.size)
        start = _strict_int(self.start_index, "start_index", 0, doses - 1)
        increment = _strict_int(self.max_increment, "max_increment", 0, doses)
        if not isinstance(self.prior_bounds, (tuple, list)) or len(self.prior_bounds) != 2:
            raise ValueError("prior_bounds must be a (lower, upper) pair")
        lo = _strict_float(self.prior_bounds[0], "prior lower bound")
        hi = _strict_float(self.prior_bounds[1], "prior upper bound")
        if lo < 0.0 or hi <= lo or hi > 3.0:
            raise ValueError("prior_bounds must satisfy 0 <= lower < upper <= 3")
        if self.estimate_rule not in {"posterior_mean", "plugin_mean_slope"}:
            raise ValueError("estimate_rule must be 'posterior_mean' or 'plugin_mean_slope'")
        prob = _strict_float(self.probability, "probability")
        if not 0.0 < prob < 1.0:
            raise ValueError("probability must lie strictly between zero and one")
        labels: tuple[str, ...] | None = None
        if self.dose_labels is not None:
            if not isinstance(self.dose_labels, (tuple, list)) or len(self.dose_labels) != doses:
                raise ValueError(f"dose_labels must contain exactly {doses} strings")
            labels = tuple(_label(item, "dose_label") for item in self.dose_labels)
        object.__setattr__(self, "target", target)
        object.__setattr__(self, "max_subjects", maximum)
        object.__setattr__(self, "cohort_size", cohort)
        object.__setattr__(self, "min_subjects", minimum)
        object.__setattr__(self, "stop_at_target", stop_count)
        object.__setattr__(self, "start_index", start)
        object.__setattr__(self, "max_increment", increment)
        object.__setattr__(self, "prior_bounds", (lo, hi))
        object.__setattr__(self, "probability", prob)
        object.__setattr__(self, "dose_labels", labels)

    def resolved_dose_labels(self) -> tuple[str, ...]:
        if self.dose_labels is not None:
            return self.dose_labels
        return tuple(f"Dose {idx + 1}" for idx in range(int(self.curve.skeleton.size)))

    def to_dict(self) -> dict[str, Any]:
        return {
            "skeleton": [float(v) for v in self.curve.skeleton],
            "alpha": float(self.curve.alpha),
            "lower": float(self.curve.lower),
            "upper": float(self.curve.upper),
            "target": float(self.target),
            "max_subjects": int(self.max_subjects),
            "cohort_size": int(self.cohort_size),
            "min_subjects": int(self.min_subjects),
            "stop_at_target": int(self.stop_at_target),
            "selection": self.selection,
            "start_index": int(self.start_index),
            "max_increment": int(self.max_increment),
            "prior_bounds": [float(self.prior_bounds[0]), float(self.prior_bounds[1])],
            "estimate_rule": self.estimate_rule,
            "probability": float(self.probability),
            "dose_labels": None if self.dose_labels is None else list(self.dose_labels),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> BCRMDesign:
        keys = {
            "skeleton",
            "alpha",
            "lower",
            "upper",
            "target",
            "max_subjects",
            "cohort_size",
            "min_subjects",
            "stop_at_target",
            "selection",
            "start_index",
            "max_increment",
            "prior_bounds",
            "estimate_rule",
            "probability",
            "dose_labels",
        }
        data = _require_keys(payload, keys, "design")
        curve = BCRMCurve(
            data["skeleton"],
            alpha=_strict_float(data["alpha"], "alpha"),
            lower=_strict_float(data["lower"], "lower"),
            upper=_strict_float(data["upper"], "upper"),
        )
        prior_raw = data["prior_bounds"]
        if not isinstance(prior_raw, list) or len(prior_raw) != 2:
            raise ValueError("design.prior_bounds must be a two-element list")
        labels_raw = data["dose_labels"]
        dose_labels = None if labels_raw is None else tuple(labels_raw)
        return cls(
            curve=curve,
            target=data["target"],
            max_subjects=data["max_subjects"],
            cohort_size=data["cohort_size"],
            min_subjects=data["min_subjects"],
            stop_at_target=data["stop_at_target"],
            selection=data["selection"],
            start_index=data["start_index"],
            max_increment=data["max_increment"],
            prior_bounds=(
                _strict_float(prior_raw[0], "prior lower"),
                _strict_float(prior_raw[1], "prior upper"),
            ),
            estimate_rule=data["estimate_rule"],
            probability=data["probability"],
            dose_labels=dose_labels,
        )


@dataclass(frozen=True, slots=True)
class BCRMScenario:
    """One true event-probability curve for single-outcome bCRM simulation."""

    label: str
    true_probabilities: FloatArray

    def __post_init__(self) -> None:
        label = _label(self.label, "scenario label")
        probs = _probabilities_1d(self.true_probabilities, "true_probabilities")
        object.__setattr__(self, "label", label)
        object.__setattr__(self, "true_probabilities", probs)


@dataclass(frozen=True, slots=True)
class BCRMCohortRecord:
    """One completed cohort step in a single-outcome bCRM trial."""

    cohort: int
    dose_index: int
    cohort_size: int
    events: int
    cumulative_subjects: tuple[int, ...]
    cumulative_events: tuple[int, ...]
    estimated_probabilities: tuple[float, ...]
    target_index: int
    next_index: int | None
    stop: bool
    reason: str
    target_attainable: bool


@dataclass(frozen=True, slots=True)
class BCRMTrialResult:
    """Immutable outcome of one simulated single-outcome bCRM cohort trial."""

    design: BCRMDesign
    true_probabilities: FloatArray
    subjects_by_dose: IntArray
    events_by_dose: IntArray
    total_subjects: int
    total_events: int
    selected_index: int
    target_attainable: bool
    stop_reason: str
    estimated_probabilities: FloatArray
    final_posterior: BCRMPosterior
    cohorts: tuple[BCRMCohortRecord, ...]


@dataclass(frozen=True, slots=True)
class BCRMSimulationResult:
    """Immutable multi-trial operating characteristics for one scenario."""

    design: BCRMDesign
    scenario: BCRMScenario
    trials: int
    seed: int
    selection_probability: FloatArray
    selection_mcse: FloatArray
    attainable_selection_probability: FloatArray
    target_attainable_rate: float
    mean_subjects_by_dose: FloatArray
    allocation_share_by_dose: FloatArray
    mean_events_by_dose: FloatArray
    mean_total_subjects: float
    sd_total_subjects: float
    mean_total_events: float
    sd_total_events: float
    observed_event_rate: float
    pooled_event_rate: float
    mean_true_exposure: float
    sd_true_exposure: float
    stop_reason_frequency: tuple[tuple[str, float], ...]
    scenario_target_index: int
    scenario_target_attainable: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.scenario.label,
            "true_probabilities": [float(v) for v in self.scenario.true_probabilities],
            "trials": int(self.trials),
            "seed": int(self.seed),
            "selection_probability": [float(v) for v in self.selection_probability],
            "selection_mcse": [float(v) for v in self.selection_mcse],
            "attainable_selection_probability": [
                float(v) for v in self.attainable_selection_probability
            ],
            "target_attainable_rate": float(self.target_attainable_rate),
            "mean_subjects_by_dose": [float(v) for v in self.mean_subjects_by_dose],
            "allocation_share_by_dose": [float(v) for v in self.allocation_share_by_dose],
            "mean_events_by_dose": [float(v) for v in self.mean_events_by_dose],
            "mean_total_subjects": float(self.mean_total_subjects),
            "sd_total_subjects": float(self.sd_total_subjects),
            "mean_total_events": float(self.mean_total_events),
            "sd_total_events": float(self.sd_total_events),
            "observed_event_rate": float(self.observed_event_rate),
            "pooled_event_rate": float(self.pooled_event_rate),
            "mean_true_exposure": float(self.mean_true_exposure),
            "sd_true_exposure": float(self.sd_true_exposure),
            "stop_reason_frequency": [
                [str(reason), float(freq)] for reason, freq in self.stop_reason_frequency
            ],
            "scenario_target_index": int(self.scenario_target_index),
            "scenario_target_attainable": bool(self.scenario_target_attainable),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any], design: BCRMDesign) -> BCRMSimulationResult:
        keys = {
            "label",
            "true_probabilities",
            "trials",
            "seed",
            "selection_probability",
            "selection_mcse",
            "attainable_selection_probability",
            "target_attainable_rate",
            "mean_subjects_by_dose",
            "allocation_share_by_dose",
            "mean_events_by_dose",
            "mean_total_subjects",
            "sd_total_subjects",
            "mean_total_events",
            "sd_total_events",
            "observed_event_rate",
            "pooled_event_rate",
            "mean_true_exposure",
            "sd_true_exposure",
            "stop_reason_frequency",
            "scenario_target_index",
            "scenario_target_attainable",
        }
        data = _require_keys(payload, keys, "scenario result")
        doses = int(design.curve.skeleton.size)
        scenario = BCRMScenario(
            label=data["label"],
            true_probabilities=_probabilities_1d(
                data["true_probabilities"], "true_probabilities", doses
            ),
        )
        stop_raw = data["stop_reason_frequency"]
        if not isinstance(stop_raw, list) or not stop_raw:
            raise ValueError("stop_reason_frequency must be a nonempty list")
        stop_pairs: list[tuple[str, float]] = []
        for item in stop_raw:
            if not isinstance(item, list) or len(item) != 2:
                raise ValueError("stop_reason_frequency entries must be [reason, frequency]")
            stop_pairs.append(
                (_label(item[0], "stop_reason"), _strict_float(item[1], "stop_frequency"))
            )
        if not isinstance(data["scenario_target_attainable"], bool):
            raise ValueError("scenario_target_attainable must be a boolean")

        def _vec(field_name: str) -> FloatArray:
            arr = finite(np.asarray(data[field_name], dtype=np.float64), field_name)
            if arr.ndim != 1 or arr.size != doses:
                raise ValueError(f"{field_name} must have length {doses}")
            return _readonly_float(arr)

        return cls(
            design=design,
            scenario=scenario,
            trials=_strict_int(data["trials"], "trials", 1, _MAX_TRIALS),
            seed=_strict_int(data["seed"], "seed", 0, 2**63 - 1),
            selection_probability=_vec("selection_probability"),
            selection_mcse=_vec("selection_mcse"),
            attainable_selection_probability=_vec("attainable_selection_probability"),
            target_attainable_rate=_strict_float(
                data["target_attainable_rate"], "target_attainable_rate"
            ),
            mean_subjects_by_dose=_vec("mean_subjects_by_dose"),
            allocation_share_by_dose=_vec("allocation_share_by_dose"),
            mean_events_by_dose=_vec("mean_events_by_dose"),
            mean_total_subjects=_strict_float(data["mean_total_subjects"], "mean_total_subjects"),
            sd_total_subjects=_strict_float(data["sd_total_subjects"], "sd_total_subjects"),
            mean_total_events=_strict_float(data["mean_total_events"], "mean_total_events"),
            sd_total_events=_strict_float(data["sd_total_events"], "sd_total_events"),
            observed_event_rate=_strict_float(data["observed_event_rate"], "observed_event_rate"),
            pooled_event_rate=_strict_float(data["pooled_event_rate"], "pooled_event_rate"),
            mean_true_exposure=_strict_float(data["mean_true_exposure"], "mean_true_exposure"),
            sd_true_exposure=_strict_float(data["sd_true_exposure"], "sd_true_exposure"),
            stop_reason_frequency=tuple(stop_pairs),
            scenario_target_index=_strict_int(
                data["scenario_target_index"], "scenario_target_index", 0, doses - 1
            ),
            scenario_target_attainable=data["scenario_target_attainable"],
        )


@dataclass(frozen=True, slots=True)
class BCRMStudyReport:
    """Captured-input single-outcome bCRM study report with JSON and HTML export."""

    title: str
    design: BCRMDesign
    scenarios: tuple[BCRMSimulationResult, ...]
    trials: int
    seed: int
    notes: tuple[str, ...] = field(default_factory=lambda: _OPEN_SCOPE_NOTES)

    def __post_init__(self) -> None:
        title = _label(self.title, "title")
        if not isinstance(self.design, BCRMDesign):
            raise TypeError("design must be a BCRMDesign")
        if not self.scenarios or len(self.scenarios) > _MAX_SCENARIOS:
            raise ValueError(f"scenarios must contain between 1 and {_MAX_SCENARIOS} results")
        if any(not isinstance(item, BCRMSimulationResult) for item in self.scenarios):
            raise TypeError("scenarios must contain BCRMSimulationResult entries")
        trials = _strict_int(self.trials, "trials", 1, _MAX_TRIALS)
        seed = _strict_int(self.seed, "seed", 0, 2**63 - 1)
        notes = tuple(str(n) for n in self.notes)
        object.__setattr__(self, "title", title)
        object.__setattr__(self, "scenarios", tuple(self.scenarios))
        object.__setattr__(self, "trials", trials)
        object.__setattr__(self, "seed", seed)
        object.__setattr__(self, "notes", notes)

    def to_dict(self) -> dict[str, Any]:
        return {
            "format": "mdanderson-stats.bcrm-study-report",
            "format_version": _FORMAT_VERSION,
            "title": self.title,
            "trials": int(self.trials),
            "seed": int(self.seed),
            "design": self.design.to_dict(),
            "scenarios": [item.to_dict() for item in self.scenarios],
            "notes": list(self.notes),
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, allow_nan=False) + "\n"

    def save_json(self, path: str | Path) -> Path:
        return _write_text_atomic(path, self.to_json())

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> BCRMStudyReport:
        keys = {
            "format",
            "format_version",
            "title",
            "trials",
            "seed",
            "design",
            "scenarios",
            "notes",
        }
        data = _require_keys(payload, keys, "bcrm study report")
        if data["format"] != "mdanderson-stats.bcrm-study-report":
            raise ValueError("unexpected report format identifier")
        if data["format_version"] != _FORMAT_VERSION:
            raise ValueError(f"unsupported format_version: {data['format_version']}")
        design = BCRMDesign.from_dict(data["design"])
        raw_scenarios = data["scenarios"]
        if not isinstance(raw_scenarios, list) or not 1 <= len(raw_scenarios) <= _MAX_SCENARIOS:
            raise ValueError(f"scenarios must contain 1..{_MAX_SCENARIOS} entries")
        scenarios = tuple(BCRMSimulationResult.from_dict(item, design) for item in raw_scenarios)
        raw_notes = data["notes"]
        if not isinstance(raw_notes, list) or any(not isinstance(x, str) for x in raw_notes):
            raise ValueError("notes must be a list of strings")
        return cls(
            title=data["title"],
            design=design,
            scenarios=scenarios,
            trials=data["trials"],
            seed=data["seed"],
            notes=tuple(raw_notes),
        )

    def to_html(self) -> str:
        """Render a self-contained, HTML-escaped single-outcome bCRM study report."""
        design = self.design
        labels = design.resolved_dose_labels()
        settings = (
            ("Outcome mode", "Single-outcome Goodman CRM"),
            ("Target event probability", _format_num(design.target)),
            ("Selection rule", design.selection),
            ("Posterior estimate rule", design.estimate_rule),
            ("Logistic intercept (alpha)", _format_num(design.curve.alpha)),
            (
                "Asymptotes [lower, upper]",
                f"[{_format_num(design.curve.lower)}, {_format_num(design.curve.upper)}]",
            ),
            (
                "Uniform slope prior bounds",
                f"[{_format_num(design.prior_bounds[0])}, {_format_num(design.prior_bounds[1])}]",
            ),
            ("Cohort size", str(design.cohort_size)),
            ("Minimum subjects", str(design.min_subjects)),
            ("Maximum subjects", str(design.max_subjects)),
            ("Stop at target count", str(design.stop_at_target)),
            ("Starting dose", f"{design.start_index + 1} ({labels[design.start_index]})"),
            ("Max dose increment", str(design.max_increment)),
            ("Trials per scenario", str(self.trials)),
            ("Base RNG seed", str(self.seed)),
        )
        setting_rows = "".join(
            f'<tr><th scope="row">{escape(k)}</th><td>{escape(v)}</td></tr>' for k, v in settings
        )
        skeleton_rows = "".join(
            f"<tr><td>{i + 1}</td><td>{escape(labels[i])}</td>"
            f"<td>{_format_num(float(design.curve.skeleton[i]))}</td>"
            f"<td>{_format_num(float(design.curve.standardized_doses[i]))}</td></tr>"
            for i in range(int(design.curve.skeleton.size))
        )
        scenario_blocks: list[str] = []
        for res in self.scenarios:
            target_label = (
                f"Dose {res.scenario_target_index + 1} ({labels[res.scenario_target_index]})"
                if res.scenario_target_attainable
                else f"Dose {res.scenario_target_index + 1} fallback (unattainable)"
            )
            dose_rows = "".join(
                "<tr>"
                f"<td>{i + 1}</td><td>{escape(labels[i])}</td>"
                f"<td>{_format_num(float(res.scenario.true_probabilities[i]))}</td>"
                f"<td>{_format_pct(float(res.selection_probability[i]))}</td>"
                f"<td>{_format_num(float(res.selection_mcse[i]))}</td>"
                f"<td>{_format_pct(float(res.allocation_share_by_dose[i]))}</td>"
                f"<td>{_format_num(float(res.mean_subjects_by_dose[i]))}</td>"
                f"<td>{_format_num(float(res.mean_events_by_dose[i]))}</td>"
                "</tr>"
                for i in range(int(design.curve.skeleton.size))
            )
            stop_summary = ", ".join(
                f"{reason}: {_format_pct(freq)}" for reason, freq in res.stop_reason_frequency
            )
            scenario_blocks.append(
                "<section>"
                f"<h2>{escape(res.scenario.label)}</h2>"
                "<p>"
                f"True target: {escape(target_label)} | "
                f"Trials: {res.trials} (seed {res.seed}) | "
                f"Mean N: {res.mean_total_subjects:.2f} (SD {res.sd_total_subjects:.2f}) | "
                f"Mean events: {res.mean_total_events:.2f} (SD {res.sd_total_events:.2f}) | "
                f"Pooled event rate: {_format_pct(res.pooled_event_rate)} | "
                f"Observed avg rate: {_format_pct(res.observed_event_rate)} | "
                f"Avg true exposure: {_format_pct(res.mean_true_exposure)} | "
                f"Target attainable rate: {_format_pct(res.target_attainable_rate)} | "
                f"Stop reasons: {escape(stop_summary)}"
                "</p>"
                "<table><thead><tr>"
                "<th>Level</th><th>Label</th><th>True P</th>"
                "<th>Select %</th><th>Select MCSE</th><th>Alloc %</th>"
                "<th>Mean N</th><th>Mean Events</th>"
                "</tr></thead><tbody>"
                f"{dose_rows}"
                "</tbody></table></section>"
            )
        notes_html = "".join(f"<li>{escape(note)}</li>" for note in self.notes)
        return (
            "<!DOCTYPE html>\n"
            '<html lang="en"><head><meta charset="utf-8">'
            f"<title>{escape(self.title)}</title>"
            "<style>"
            "body{font-family:system-ui,sans-serif;max-width:960px;margin:2rem auto;padding:0 1rem;"
            "color:#1f2937;line-height:1.5}"
            "table{border-collapse:collapse;width:100%;margin:1rem 0}"
            "th,td{border:1px solid #d1d5db;padding:0.4rem 0.6rem;text-align:right}"
            "th:first-child,td:first-child,th:nth-child(2),td:nth-child(2){text-align:left}"
            "thead th{background:#f3f4f6}"
            "</style></head><body>"
            f"<h1>{escape(self.title)}</h1>"
            "<h2>Design Specification</h2>"
            f"<table><tbody>{setting_rows}</tbody></table>"
            "<h2>Dose Skeleton</h2>"
            "<table><thead><tr><th>Level</th><th>Label</th><th>Skeleton</th>"
            "<th>Standardized x</th></tr></thead>"
            f"<tbody>{skeleton_rows}</tbody></table>"
            f"{''.join(scenario_blocks)}"
            "<h2>Scope and Methodological Notes</h2>"
            f"<ul>{notes_html}</ul>"
            "</body></html>\n"
        )

    def save_html(self, path: str | Path) -> Path:
        return _write_text_atomic(path, self.to_html())


class _FastPosteriorEstimator:
    """Vectorized composite Gauss-Legendre posterior mean estimator with exact fallback."""

    def __init__(self, design: BCRMDesign) -> None:
        self._design = design
        self._curve = design.curve
        lo, hi = design.prior_bounds
        edges = lo + (hi - lo) * _EDGES_UNIT
        a = edges[:-1, np.newaxis]
        b = edges[1:, np.newaxis]
        self._grid16 = (0.5 * (b - a) * _GL16_X[np.newaxis, :] + 0.5 * (a + b)).ravel()
        self._w16 = (0.5 * (b - a) * _GL16_W[np.newaxis, :]).ravel()
        self._grid8 = (0.5 * (b - a) * _GL8_X[np.newaxis, :] + 0.5 * (a + b)).ravel()
        self._w8 = (0.5 * (b - a) * _GL8_W[np.newaxis, :]).ravel()

        logs16 = bcrm_log_probabilities(
            self._curve.standardized_doses,
            self._grid16,
            alpha=self._curve.alpha,
            lower=self._curve.lower,
            upper=self._curve.upper,
        )
        logs8 = bcrm_log_probabilities(
            self._curve.standardized_doses,
            self._grid8,
            alpha=self._curve.alpha,
            lower=self._curve.lower,
            upper=self._curve.upper,
        )
        self._log_no16 = logs16[:, :, 0]
        self._log_ev16 = logs16[:, :, 1]
        self._log_no8 = logs8[:, :, 0]
        self._log_ev8 = logs8[:, :, 1]
        self._probs16 = self._curve.probabilities(self._grid16)
        self._probs8 = self._curve.probabilities(self._grid8)
        self._cache: dict[tuple[tuple[int, ...], tuple[int, ...]], FloatArray] = {}

    def estimate(self, events: tuple[int, ...], subjects: tuple[int, ...]) -> FloatArray:
        key = (events, subjects)
        cached = self._cache.get(key)
        if cached is not None:
            return cached

        ev = np.asarray(events, dtype=np.float64)
        no = np.asarray(subjects, dtype=np.float64) - ev
        ll16 = self._log_ev16 @ ev + self._log_no16 @ no
        ll8 = self._log_ev8 @ ev + self._log_no8 @ no

        peak16 = float(np.max(ll16))
        peak8 = float(np.max(ll8))
        dens16 = np.exp(ll16 - peak16) * self._w16
        dens8 = np.exp(ll8 - peak8) * self._w8
        z16 = float(np.sum(dens16))
        z8 = float(np.sum(dens8))

        use_exact = not (np.isfinite(z16) and np.isfinite(z8) and z16 > 0.0 and z8 > 0.0)
        est16: FloatArray | None = None
        if not use_exact:
            if self._design.estimate_rule == "posterior_mean":
                est16 = (dens16 @ self._probs16) / z16
                est8 = (dens8 @ self._probs8) / z8
            else:
                beta16 = float(np.sum(dens16 * self._grid16) / z16)
                beta8 = float(np.sum(dens8 * self._grid8) / z8)
                est16 = bcrm_probabilities(
                    self._curve.standardized_doses,
                    np.array([beta16]),
                    alpha=self._curve.alpha,
                    lower=self._curve.lower,
                    upper=self._curve.upper,
                )[0]
                est8 = bcrm_probabilities(
                    self._curve.standardized_doses,
                    np.array([beta8]),
                    alpha=self._curve.alpha,
                    lower=self._curve.lower,
                    upper=self._curve.upper,
                )[0]
            if float(np.max(np.abs(est16 - est8))) > 1e-10:
                use_exact = True

        if use_exact or est16 is None:
            fit = fit_bcrm(
                self._curve,
                events,
                subjects,
                prior_bounds=self._design.prior_bounds,
                probability=self._design.probability,
            )
            result = (
                fit.dose_mean
                if self._design.estimate_rule == "posterior_mean"
                else fit.plugin_dose_probability
            )
        else:
            result = _readonly_float(est16)

        if len(self._cache) < 50_000:
            self._cache[key] = result
        return result


def _scenario_true_target(design: BCRMDesign, true_probabilities: FloatArray) -> tuple[int, bool]:
    if design.selection == "below":
        eligible = np.flatnonzero(true_probabilities <= design.target)
        return (int(eligible[-1]), True) if eligible.size else (0, False)
    if design.selection == "above":
        eligible = np.flatnonzero(true_probabilities >= design.target)
        return (
            (int(eligible[0]), True) if eligible.size else (int(true_probabilities.size) - 1, False)
        )
    distances = np.abs(true_probabilities - design.target)
    minimum = float(np.min(distances))
    tied = np.flatnonzero(distances <= minimum + 8.0 * np.finfo(float).eps)
    return int(tied[0]), True


def _run_trial(
    design: BCRMDesign,
    true_probabilities: FloatArray,
    rng: np.random.Generator,
    estimator: _FastPosteriorEstimator,
    *,
    record_history: bool,
) -> tuple[IntArray, IntArray, BCRMDecision, FloatArray, tuple[BCRMCohortRecord, ...]]:
    doses = int(design.curve.skeleton.size)
    subjects = [0] * doses
    events = [0] * doses
    current_dose = design.start_index
    records: list[BCRMCohortRecord] = []
    cohort_num = 0
    decision: BCRMDecision | None = None
    estimates: FloatArray | None = None

    while True:
        cohort_num += 1
        cohort_events = int(
            rng.binomial(design.cohort_size, float(true_probabilities[current_dose]))
        )
        subjects[current_dose] += design.cohort_size
        events[current_dose] += cohort_events

        estimates = estimator.estimate(tuple(events), tuple(subjects))
        decision = bcrm_decision(
            estimates,
            subjects,
            target=design.target,
            max_subjects=design.max_subjects,
            cohort_size=design.cohort_size,
            min_subjects=design.min_subjects,
            stop_at_target=design.stop_at_target,
            selection=design.selection,
            start_index=design.start_index,
            max_increment=design.max_increment,
        )
        if record_history:
            records.append(
                BCRMCohortRecord(
                    cohort=cohort_num,
                    dose_index=current_dose,
                    cohort_size=design.cohort_size,
                    events=cohort_events,
                    cumulative_subjects=tuple(subjects),
                    cumulative_events=tuple(events),
                    estimated_probabilities=tuple(float(v) for v in estimates),
                    target_index=decision.target_index,
                    next_index=decision.next_index,
                    stop=decision.stop,
                    reason=decision.reason,
                    target_attainable=decision.target_attainable,
                )
            )
        if decision.stop:
            break
        assert decision.next_index is not None
        current_dose = decision.next_index

    assert decision is not None and estimates is not None
    return (
        _readonly_int(subjects),
        _readonly_int(events),
        decision,
        estimates,
        tuple(records),
    )


def bcrm_goodman_design(
    *,
    estimate_rule: EstimateRule = "posterior_mean",
    selection: SelectionRule = "nearest",
    target: float = 0.20,
    cohort_size: int = 2,
    min_subjects: int = 18,
    max_subjects: int = 24,
    stop_at_target: int = 6,
    start_index: int = 0,
    max_increment: int = 1,
    alpha: float = 3.0,
) -> BCRMDesign:
    """Return the Goodman (1995) single-outcome design from bCRM Test Results Section 4.1."""
    curve = BCRMCurve([0.05, 0.10, 0.20, 0.35, 0.50, 0.70], alpha=alpha, lower=0.0, upper=1.0)
    return BCRMDesign(
        curve=curve,
        target=target,
        max_subjects=max_subjects,
        cohort_size=cohort_size,
        min_subjects=min_subjects,
        stop_at_target=stop_at_target,
        selection=selection,
        start_index=start_index,
        max_increment=max_increment,
        prior_bounds=(0.0, 3.0),
        estimate_rule=estimate_rule,
        dose_labels=("100 mg", "210 mg", "330 mg", "460 mg", "600 mg", "750 mg"),
    )


def bcrm_goodman_scenarios() -> tuple[BCRMScenario, ...]:
    """Return the six Goodman (1995) toxicity scenarios from bCRM Test Results Table 4-1."""
    return (
        BCRMScenario("Curve 1 (Prior)", _readonly_float([0.05, 0.10, 0.20, 0.35, 0.50, 0.70])),
        BCRMScenario("Curve 2", _readonly_float([0.05, 0.10, 0.15, 0.20, 0.25, 0.35])),
        BCRMScenario("Curve 3", _readonly_float([0.10, 0.10, 0.10, 0.10, 0.25, 0.80])),
        BCRMScenario("Curve 4", _readonly_float([0.01, 0.01, 0.05, 0.10, 0.25, 0.80])),
        BCRMScenario("Curve 5", _readonly_float([0.30, 0.40, 0.52, 0.61, 0.76, 0.87])),
        BCRMScenario("Curve 6", _readonly_float([0.05, 0.05, 0.05, 0.05, 0.10, 0.15])),
    )


def simulate_bcrm_trial(
    design: BCRMDesign,
    true_probabilities: ArrayLike,
    *,
    seed: int | None = None,
    rng: np.random.Generator | None = None,
) -> BCRMTrialResult:
    """Simulate a single-outcome bCRM cohort trial and return its complete trace."""
    if not isinstance(design, BCRMDesign):
        raise TypeError("design must be a BCRMDesign")
    if seed is not None and rng is not None:
        raise ValueError("specify at most one of seed or rng")
    if rng is not None:
        if not isinstance(rng, np.random.Generator):
            raise TypeError("rng must be a numpy.random.Generator")
        generator = rng
    else:
        resolved_seed = 0 if seed is None else _strict_int(seed, "seed", 0, 2**63 - 1)
        generator = np.random.default_rng(resolved_seed)

    truth = _probabilities_1d(
        true_probabilities, "true_probabilities", int(design.curve.skeleton.size)
    )
    estimator = _FastPosteriorEstimator(design)
    subjects, events, decision, estimates, cohorts = _run_trial(
        design, truth, generator, estimator, record_history=True
    )
    final_posterior = fit_bcrm(
        design.curve,
        events,
        subjects,
        prior_bounds=design.prior_bounds,
        probability=design.probability,
    )
    return BCRMTrialResult(
        design=design,
        true_probabilities=truth,
        subjects_by_dose=subjects,
        events_by_dose=events,
        total_subjects=int(np.sum(subjects)),
        total_events=int(np.sum(events)),
        selected_index=decision.target_index,
        target_attainable=decision.target_attainable,
        stop_reason=decision.reason,
        estimated_probabilities=estimates,
        final_posterior=final_posterior,
        cohorts=cohorts,
    )


def simulate_bcrm(
    design: BCRMDesign,
    true_probabilities: ArrayLike,
    *,
    trials: int = 1000,
    seed: int = 0,
    label: str = "Scenario",
) -> BCRMSimulationResult:
    """Simulate repeated single-outcome bCRM trials and summarize operating characteristics."""
    if not isinstance(design, BCRMDesign):
        raise TypeError("design must be a BCRMDesign")
    n_trials = _strict_int(trials, "trials", 1, _MAX_TRIALS)
    seed_val = _strict_int(seed, "seed", 0, 2**63 - 1)
    doses = int(design.curve.skeleton.size)
    scenario = BCRMScenario(
        label=_label(label, "label"),
        true_probabilities=_probabilities_1d(true_probabilities, "true_probabilities", doses),
    )
    truth = scenario.true_probabilities
    generator = np.random.default_rng(seed_val)
    estimator = _FastPosteriorEstimator(design)

    selection_counts = np.zeros(doses, dtype=np.int64)
    attainable_selection_counts = np.zeros(doses, dtype=np.int64)
    attainable_trials = 0
    total_subjects_by_dose = np.zeros(doses, dtype=np.float64)
    total_events_by_dose = np.zeros(doses, dtype=np.float64)
    allocation_shares = np.zeros(doses, dtype=np.float64)
    trial_totals = np.empty(n_trials, dtype=np.float64)
    trial_events = np.empty(n_trials, dtype=np.float64)
    trial_obs_rates = np.empty(n_trials, dtype=np.float64)
    trial_exposures = np.empty(n_trials, dtype=np.float64)
    stop_reasons: Counter[str] = Counter()

    for idx in range(n_trials):
        subjects, events, decision, _, _ = _run_trial(
            design, truth, generator, estimator, record_history=False
        )
        selection_counts[decision.target_index] += 1
        if decision.target_attainable:
            attainable_trials += 1
            attainable_selection_counts[decision.target_index] += 1
        subj_f = subjects.astype(np.float64)
        ev_f = events.astype(np.float64)
        n_total = float(np.sum(subj_f))
        e_total = float(np.sum(ev_f))
        total_subjects_by_dose += subj_f
        total_events_by_dose += ev_f
        allocation_shares += subj_f / n_total
        trial_totals[idx] = n_total
        trial_events[idx] = e_total
        trial_obs_rates[idx] = e_total / n_total
        trial_exposures[idx] = float(np.dot(subj_f, truth) / n_total)
        stop_reasons[decision.reason] += 1

    sel_prob = selection_counts / float(n_trials)
    sel_mcse = np.sqrt(sel_prob * (1.0 - sel_prob) / float(n_trials))
    att_sel_prob = attainable_selection_counts / float(n_trials)
    ddof = 1 if n_trials > 1 else 0
    scen_target, scen_attainable = _scenario_true_target(design, truth)

    return BCRMSimulationResult(
        design=design,
        scenario=scenario,
        trials=n_trials,
        seed=seed_val,
        selection_probability=_readonly_float(sel_prob),
        selection_mcse=_readonly_float(sel_mcse),
        attainable_selection_probability=_readonly_float(att_sel_prob),
        target_attainable_rate=float(attainable_trials / float(n_trials)),
        mean_subjects_by_dose=_readonly_float(total_subjects_by_dose / float(n_trials)),
        allocation_share_by_dose=_readonly_float(allocation_shares / float(n_trials)),
        mean_events_by_dose=_readonly_float(total_events_by_dose / float(n_trials)),
        mean_total_subjects=float(np.mean(trial_totals)),
        sd_total_subjects=float(np.std(trial_totals, ddof=ddof)),
        mean_total_events=float(np.mean(trial_events)),
        sd_total_events=float(np.std(trial_events, ddof=ddof)),
        observed_event_rate=float(np.mean(trial_obs_rates)),
        pooled_event_rate=float(np.sum(trial_events) / np.sum(trial_totals)),
        mean_true_exposure=float(np.mean(trial_exposures)),
        sd_true_exposure=float(np.std(trial_exposures, ddof=ddof)),
        stop_reason_frequency=tuple(
            (reason, float(count_val / float(n_trials)))
            for reason, count_val in sorted(stop_reasons.items())
        ),
        scenario_target_index=scen_target,
        scenario_target_attainable=scen_attainable,
    )


def build_bcrm_study_report(
    design: BCRMDesign,
    scenarios: Sequence[BCRMScenario],
    *,
    trials: int = 1000,
    seed: int = 0,
    title: str = "Single-outcome bCRM Operating Characteristics",
) -> BCRMStudyReport:
    """Simulate multiple scenarios under one single-outcome bCRM design and build a report."""
    if not isinstance(design, BCRMDesign):
        raise TypeError("design must be a BCRMDesign")
    if not isinstance(scenarios, Sequence) or not 1 <= len(scenarios) <= _MAX_SCENARIOS:
        raise ValueError(
            f"scenarios must contain between 1 and {_MAX_SCENARIOS} BCRMScenario items"
        )
    if any(not isinstance(item, BCRMScenario) for item in scenarios):
        raise TypeError("every scenario must be a BCRMScenario")
    n_trials = _strict_int(trials, "trials", 1, _MAX_TRIALS)
    seed_val = _strict_int(seed, "seed", 0, 2**63 - 1)
    results = tuple(
        simulate_bcrm(
            design,
            scenario.true_probabilities,
            trials=n_trials,
            seed=seed_val,
            label=scenario.label,
        )
        for scenario in scenarios
    )
    return BCRMStudyReport(
        title=title,
        design=design,
        scenarios=results,
        trials=n_trials,
        seed=seed_val,
    )


def load_bcrm_study_report(path: str | Path) -> BCRMStudyReport:
    """Load and strictly validate a saved single-outcome bCRM JSON study report."""
    file_path = Path(path)
    raw_bytes = file_path.read_bytes()
    if len(raw_bytes) > _MAX_JSON_BYTES:
        raise ValueError(f"saved study report exceeds {_MAX_JSON_BYTES} bytes")
    payload = json.loads(raw_bytes.decode("utf-8"), object_pairs_hook=_duplicate_safe_object)
    if not isinstance(payload, dict):
        raise ValueError("saved study report must be a JSON object")
    return BCRMStudyReport.from_dict(payload)


__all__ = [
    "BCRMCohortRecord",
    "BCRMDesign",
    "BCRMScenario",
    "BCRMSimulationResult",
    "BCRMStudyReport",
    "BCRMTrialResult",
    "bcrm_goodman_design",
    "bcrm_goodman_scenarios",
    "build_bcrm_study_report",
    "load_bcrm_study_report",
    "simulate_bcrm",
    "simulate_bcrm_trial",
]
