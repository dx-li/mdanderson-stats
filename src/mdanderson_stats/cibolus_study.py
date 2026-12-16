"""IA tPA presets, patient-by-patient conduct, saved study specs and reports for CiBolus.

This module wraps the core CiBolus model, elliptical-slice posterior fitter,
admissibility decision rule, and complete-outcome simulator into:

- Published IA tPA Table 1 and Table 2a presets from Thall et al. (2011),
  *Biometrics* 67:1639-1647.
- A sequential patient-by-patient conduct helper mirroring Table 4's workflow
  structure (prior utility table followed by updated posterior utilities and
  decisions after each enrolled patient).
- Versioned saved-study JSON specifications (``CiBolusStudySpec``) with strict
  round-trip validation.
- Captured-input HTML and JSON design & operating-characteristic reports
  (``CiBolusStudyReport``).

Scope boundary:
    - Posterior sampling uses serial elliptical slice sampling rather than the
      paper's mode-initialized Gibbs sampler.
    - Complete-outcome cohort conduct does not model calendar accrual or
      pending 48-hour SICH ascertainment.
    - Table 2a publishes failure toxicity only at ``c = 0.50`` (0.15); values
      at lower concentrations are not invented.
"""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass, field
from html import escape
from numbers import Real
from pathlib import Path
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ._validation import FloatArray, finite, scalar
from .cibolus import (
    CiBolusObservation,
    CiBolusPrior,
    _prediction_inputs,
    cibolus_published_prior,
)
from .cibolus_decision import CiBolusDecision, cibolus_decision
from .cibolus_fit import fit_cibolus
from .cibolus_scenarios import _joint_grid
from .cibolus_simulation import (
    CiBolusOperatingCharacteristics,
    simulate_cibolus_operating_characteristics,
)
from .cibolus_trial import _summary_max_defined

IntArray = NDArray[np.int64]

_FORMAT_VERSION = 1
_MAX_JSON_BYTES = 4_194_304
_MAX_LABEL = 160
_MAX_SCENARIOS = 30

_DEFAULT_NOTES: tuple[str, ...] = (
    "Posterior summaries use serial elliptical slice sampling (fit_cibolus), an explicit "
    "Python alternative to the paper's mode-initialized coordinate-wise Gibbs scheme.",
    "Operating characteristics assume complete interval-response and toxicity outcomes "
    "at each cohort boundary; calendar accrual and pending 48-hour toxicity ascertainment "
    "are not modeled.",
    "Safety screening uses conditional toxicity for response at time 1, distinct from "
    "marginal toxicity and failure toxicity, following Thall et al. (2011).",
    "Exact utility ties select lowest concentration then lowest bolus fraction as an "
    "explicit Python convention; no native CiBolus executable parity is claimed.",
)


def _readonly_float(values: ArrayLike) -> FloatArray:
    arr = np.array(values, dtype=np.float64, copy=True)
    arr.setflags(write=False)
    return arr


def _readonly_int(values: ArrayLike) -> IntArray:
    arr = np.array(values, dtype=np.int64, copy=True)
    arr.setflags(write=False)
    return arr


def _readonly_bool(values: ArrayLike) -> NDArray[np.bool_]:
    arr = np.array(values, dtype=bool, copy=True)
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


def _json_opt_float(value: float | None) -> float | None:
    if value is None:
        return None
    f = float(value)
    return f if np.isfinite(f) else None


def _json_matrix_opt(arr: FloatArray) -> list[list[float | None]]:
    return [[_json_opt_float(float(cell)) for cell in row] for row in arr]


def _parse_matrix_opt(raw: object, shape: tuple[int, int], name: str) -> FloatArray:
    if not isinstance(raw, list) or len(raw) != shape[0]:
        raise ValueError(f"{name} must be a {shape[0]}x{shape[1]} list")
    out = np.empty(shape, dtype=np.float64)
    for i, row in enumerate(raw):
        if not isinstance(row, list) or len(row) != shape[1]:
            raise ValueError(f"{name} must be a {shape[0]}x{shape[1]} list")
        for j, cell in enumerate(row):
            out[i, j] = np.nan if cell is None else _strict_float(cell, f"{name}[{i},{j}]")
    return _readonly_float(out)


def _fmt(value: float | int | None) -> str:
    if value is None or (isinstance(value, (float, np.floating)) and not np.isfinite(value)):
        return "—"
    return format(float(value), ".4g")


def _fmt_pct(value: float | None) -> str:
    if value is None or not np.isfinite(value):
        return "—"
    return f"{100.0 * float(value):.1f}%"


@dataclass(frozen=True, slots=True)
class CiBolusTable2aElicitation:
    """Published Table 2a elicited prior means from Thall et al. (2011) IA tPA trial.

    Array axes are ``(concentration, bolus_fraction)`` for
    ``concentrations = (0.20, 0.30, 0.40, 0.50)`` and ``bolus_fractions = (0.10, 0.20)``.
    The table prints failure toxicity only at ``c = 0.50`` (0.15 for either bolus),
    recorded explicitly in ``toxicity_failure_at_max_c`` without extrapolating
    unprinted values at lower concentrations.
    """

    concentrations: FloatArray
    bolus_fractions: FloatArray
    response_zero: FloatArray
    response_half: FloatArray
    response_one: FloatArray
    toxicity_zero: FloatArray
    toxicity_one: FloatArray
    toxicity_failure_at_max_c: float


@dataclass(frozen=True, slots=True)
class CiBolusStudySpec:
    """Versioned, immutable input specification for a CiBolus study."""

    title: str
    concentrations: FloatArray
    bolus_fractions: FloatArray
    endpoints: FloatArray
    utility: FloatArray
    prior: CiBolusPrior
    n_patients: int
    cohort_size: int
    toxicity_limit: float
    toxicity_cutoff: float
    efficacy_limit: float
    efficacy_cutoff: float
    starting: tuple[int, int] = (0, 0)
    category_labels: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        title = _label(self.title, "title")
        if not isinstance(self.prior, CiBolusPrior):
            raise TypeError("prior must be a CiBolusPrior")
        c_grid, q_grid, ep_grid, u_grid = _prediction_inputs(
            self.concentrations, self.bolus_fractions, self.endpoints, self.utility
        )
        n = _strict_int(self.n_patients, "n_patients", 1, 200)
        cohort = _strict_int(self.cohort_size, "cohort_size", 1, n)
        t_lim = _strict_float(self.toxicity_limit, "toxicity_limit")
        t_cut = _strict_float(self.toxicity_cutoff, "toxicity_cutoff")
        e_lim = _strict_float(self.efficacy_limit, "efficacy_limit")
        e_cut = _strict_float(self.efficacy_cutoff, "efficacy_cutoff")
        if any(not 0.0 <= v <= 1.0 for v in (t_lim, t_cut, e_lim, e_cut)):
            raise ValueError("limits and cutoffs must lie in [0, 1]")
        if not isinstance(self.starting, (tuple, list)) or len(self.starting) != 2:
            raise ValueError("starting must be a (concentration_index, bolus_index) pair")
        s0 = _strict_int(self.starting[0], "starting[0]", 0, int(c_grid.size) - 1)
        s1 = _strict_int(self.starting[1], "starting[1]", 0, int(q_grid.size) - 1)

        categories = int(ep_grid.size) + 2
        labels: tuple[str, ...] | None = None
        if self.category_labels is not None:
            if (
                not isinstance(self.category_labels, (tuple, list))
                or len(self.category_labels) != categories
            ):
                raise ValueError(f"category_labels must have length {categories}")
            labels = tuple(_label(lbl, "category_label") for lbl in self.category_labels)

        object.__setattr__(self, "title", title)
        object.__setattr__(self, "concentrations", _readonly_float(c_grid))
        object.__setattr__(self, "bolus_fractions", _readonly_float(q_grid))
        object.__setattr__(self, "endpoints", _readonly_float(ep_grid))
        object.__setattr__(self, "utility", _readonly_float(u_grid))
        object.__setattr__(self, "n_patients", n)
        object.__setattr__(self, "cohort_size", cohort)
        object.__setattr__(self, "toxicity_limit", t_lim)
        object.__setattr__(self, "toxicity_cutoff", t_cut)
        object.__setattr__(self, "efficacy_limit", e_lim)
        object.__setattr__(self, "efficacy_cutoff", e_cut)
        object.__setattr__(self, "starting", (s0, s1))
        object.__setattr__(self, "category_labels", labels)

    def resolved_category_labels(self) -> tuple[str, ...]:
        if self.category_labels is not None:
            return self.category_labels
        names = ["Bolus (t=0)"]
        prev = 0.0
        for ep in self.endpoints:
            names.append(f"({prev:g}, {float(ep):g}]")
            prev = float(ep)
        names.append("No response (>1)")
        return tuple(names)

    def to_dict(self) -> dict[str, Any]:
        return {
            "format": "mdanderson-stats.cibolus-study-spec",
            "format_version": _FORMAT_VERSION,
            "title": self.title,
            "concentrations": [float(v) for v in self.concentrations],
            "bolus_fractions": [float(v) for v in self.bolus_fractions],
            "endpoints": [float(v) for v in self.endpoints],
            "utility": [[float(c) for c in row] for row in self.utility],
            "prior": {
                "mean": [float(v) for v in self.prior.mean],
                "sd": [float(v) for v in self.prior.sd],
            },
            "n_patients": int(self.n_patients),
            "cohort_size": int(self.cohort_size),
            "toxicity_limit": float(self.toxicity_limit),
            "toxicity_cutoff": float(self.toxicity_cutoff),
            "efficacy_limit": float(self.efficacy_limit),
            "efficacy_cutoff": float(self.efficacy_cutoff),
            "starting": [int(self.starting[0]), int(self.starting[1])],
            "category_labels": None if self.category_labels is None else list(self.category_labels),
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, allow_nan=False) + "\n"

    def save_json(self, path: str | Path) -> Path:
        return _write_text_atomic(path, self.to_json())

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> CiBolusStudySpec:
        keys = {
            "format",
            "format_version",
            "title",
            "concentrations",
            "bolus_fractions",
            "endpoints",
            "utility",
            "prior",
            "n_patients",
            "cohort_size",
            "toxicity_limit",
            "toxicity_cutoff",
            "efficacy_limit",
            "efficacy_cutoff",
            "starting",
            "category_labels",
        }
        data = _require_keys(payload, keys, "cibolus study spec")
        if data["format"] != "mdanderson-stats.cibolus-study-spec":
            raise ValueError("unexpected CiBolus study spec format identifier")
        if data["format_version"] != _FORMAT_VERSION:
            raise ValueError(f"unsupported format_version: {data['format_version']}")
        prior_map = _require_keys(data["prior"], {"mean", "sd"}, "prior")
        prior = CiBolusPrior(prior_map["mean"], prior_map["sd"])
        start_raw = data["starting"]
        if not isinstance(start_raw, list) or len(start_raw) != 2:
            raise ValueError("starting must be a two-element list")
        labels_raw = data["category_labels"]
        return cls(
            title=data["title"],
            concentrations=data["concentrations"],
            bolus_fractions=data["bolus_fractions"],
            endpoints=data["endpoints"],
            utility=data["utility"],
            prior=prior,
            n_patients=data["n_patients"],
            cohort_size=data["cohort_size"],
            toxicity_limit=data["toxicity_limit"],
            toxicity_cutoff=data["toxicity_cutoff"],
            efficacy_limit=data["efficacy_limit"],
            efficacy_cutoff=data["efficacy_cutoff"],
            starting=(int(start_raw[0]), int(start_raw[1])),
            category_labels=None if labels_raw is None else tuple(labels_raw),
        )


def cibolus_iatpa_table1_spec(
    *,
    prior: CiBolusPrior | None = None,
    n_patients: int = 36,
    cohort_size: int = 1,
    title: str = "IA tPA Trial Design (Thall et al. 2011, Table 1)",
) -> CiBolusStudySpec:
    """Return the published IA tPA Table 1 & Section 4.1 design preset."""
    utility = [
        [100.0, 7.0],  # 0 min (bolus)
        [95.0, 6.5],  # 1-15 min
        [90.0, 6.0],  # 16-30 min
        [85.0, 5.0],  # 31-45 min
        [80.0, 4.5],  # 46-60 min
        [75.0, 4.0],  # 61-75 min
        [70.0, 2.0],  # 76-90 min
        [60.0, 1.0],  # 91-105 min
        [50.0, 0.0],  # 106-120 min
        [30.0, 0.0],  # >120 min (failure)
    ]
    labels = (
        "0 min (bolus)",
        "1-15 min",
        "16-30 min",
        "31-45 min",
        "46-60 min",
        "61-75 min",
        "76-90 min",
        "91-105 min",
        "106-120 min",
        ">120 min (no response)",
    )
    return CiBolusStudySpec(
        title=title,
        concentrations=_readonly_float([0.20, 0.30, 0.40, 0.50]),
        bolus_fractions=_readonly_float([0.10, 0.20]),
        endpoints=_readonly_float([0.125, 0.250, 0.375, 0.500, 0.625, 0.750, 0.875, 1.000]),
        utility=_readonly_float(utility),
        prior=cibolus_published_prior() if prior is None else prior,
        n_patients=n_patients,
        cohort_size=cohort_size,
        toxicity_limit=0.15,
        toxicity_cutoff=0.95,
        efficacy_limit=0.50,
        efficacy_cutoff=0.95,
        starting=(0, 0),
        category_labels=labels,
    )


def cibolus_iatpa_table2a_elicitation() -> CiBolusTable2aElicitation:
    """Return the published Table 2a elicited prior means from Thall et al. (2011)."""
    # Rows = concentrations (0.20, 0.30, 0.40, 0.50); columns = bolus_fractions (0.10, 0.20).
    return CiBolusTable2aElicitation(
        concentrations=_readonly_float([0.20, 0.30, 0.40, 0.50]),
        bolus_fractions=_readonly_float([0.10, 0.20]),
        response_zero=_readonly_float([[0.10, 0.15], [0.15, 0.20], [0.15, 0.25], [0.25, 0.30]]),
        response_half=_readonly_float([[0.25, 0.40], [0.30, 0.45], [0.45, 0.50], [0.50, 0.60]]),
        response_one=_readonly_float([[0.35, 0.50], [0.45, 0.60], [0.60, 0.70], [0.70, 0.80]]),
        toxicity_zero=_readonly_float([[0.02, 0.02], [0.03, 0.03], [0.03, 0.03], [0.03, 0.03]]),
        toxicity_one=_readonly_float([[0.04, 0.04], [0.06, 0.06], [0.08, 0.08], [0.12, 0.12]]),
        toxicity_failure_at_max_c=0.15,
    )


def cibolus_iatpa_table4_first12_observations() -> tuple[CiBolusObservation, ...]:
    """Return patients 1-12 from the hypothetical Table 4 conduct example (Thall et al. 2011)."""
    return (
        CiBolusObservation(0.20, 0.10, "interval", False, lower=0.250, upper=0.375),  # Pt 1: 45m
        CiBolusObservation(0.20, 0.10, "interval", False, lower=0.250, upper=0.375),  # Pt 2: 45m
        CiBolusObservation(0.20, 0.10, "failure", False),  # Pt 3: No
        CiBolusObservation(0.20, 0.10, "failure", False),  # Pt 4: No
        CiBolusObservation(0.20, 0.10, "failure", False),  # Pt 5: No
        CiBolusObservation(0.30, 0.10, "interval", False, lower=0.500, upper=0.625),  # Pt 6: 75m
        CiBolusObservation(0.40, 0.10, "interval", False, lower=0.625, upper=0.750),  # Pt 7: 90m
        CiBolusObservation(0.40, 0.10, "interval", False, lower=0.750, upper=0.875),  # Pt 8: 105m
        CiBolusObservation(0.40, 0.20, "bolus", False),  # Pt 9: 0m
        CiBolusObservation(0.50, 0.20, "interval", True, lower=0.625, upper=0.750),  # Pt 10: 90m
        CiBolusObservation(0.40, 0.20, "interval", False, lower=0.875, upper=1.000),  # Pt 11: 120m
        CiBolusObservation(0.40, 0.20, "failure", True),  # Pt 12: No, SICH
    )


@dataclass(frozen=True, slots=True)
class CiBolusConductStep:
    """One row of sequential patient-by-patient conduct (Table 4 workflow structure)."""

    step: int
    patients_enrolled: int
    latest_observation: CiBolusObservation | None
    treated: IntArray
    action: str
    recommended_pair: tuple[int, int] | None
    mean_utility: FloatArray
    toxicity_exceed_probability: FloatArray
    inefficacy_probability: FloatArray
    acceptable: NDArray[np.bool_]
    eligible: NDArray[np.bool_]
    reason: str
    parameter_rhat_max: float | None
    utility_rhat_max: float | None
    utility_mcse_max: float | None
    likelihood_evaluations: int
    work_units: int

    def to_dict(self) -> dict[str, Any]:
        obs_dict: dict[str, Any] | None = None
        if self.latest_observation is not None:
            obs = self.latest_observation
            obs_dict = {
                "concentration": float(obs.concentration),
                "bolus_fraction": float(obs.bolus_fraction),
                "kind": obs.kind,
                "toxicity": bool(obs.toxicity),
                "time": obs.time,
                "lower": obs.lower,
                "upper": obs.upper,
            }
        return {
            "step": int(self.step),
            "patients_enrolled": int(self.patients_enrolled),
            "latest_observation": obs_dict,
            "treated": [[int(c) for c in row] for row in self.treated],
            "action": self.action,
            "recommended_pair": (
                None
                if self.recommended_pair is None
                else [int(self.recommended_pair[0]), int(self.recommended_pair[1])]
            ),
            "mean_utility": [[float(c) for c in row] for row in self.mean_utility],
            "toxicity_exceed_probability": [
                [float(c) for c in row] for row in self.toxicity_exceed_probability
            ],
            "inefficacy_probability": [
                [float(c) for c in row] for row in self.inefficacy_probability
            ],
            "acceptable": [[bool(c) for c in row] for row in self.acceptable],
            "eligible": [[bool(c) for c in row] for row in self.eligible],
            "reason": self.reason,
            "parameter_rhat_max": _json_opt_float(self.parameter_rhat_max),
            "utility_rhat_max": _json_opt_float(self.utility_rhat_max),
            "utility_mcse_max": _json_opt_float(self.utility_mcse_max),
            "likelihood_evaluations": int(self.likelihood_evaluations),
            "work_units": int(self.work_units),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any], grid_shape: tuple[int, int]) -> CiBolusConductStep:
        keys = {
            "step",
            "patients_enrolled",
            "latest_observation",
            "treated",
            "action",
            "recommended_pair",
            "mean_utility",
            "toxicity_exceed_probability",
            "inefficacy_probability",
            "acceptable",
            "eligible",
            "reason",
            "parameter_rhat_max",
            "utility_rhat_max",
            "utility_mcse_max",
            "likelihood_evaluations",
            "work_units",
        }
        data = _require_keys(payload, keys, "conduct step")
        obs_raw = data["latest_observation"]
        obs: CiBolusObservation | None = None
        if obs_raw is not None:
            o = _require_keys(
                obs_raw,
                {"concentration", "bolus_fraction", "kind", "toxicity", "time", "lower", "upper"},
                "latest_observation",
            )
            obs = CiBolusObservation(
                concentration=o["concentration"],
                bolus_fraction=o["bolus_fraction"],
                kind=o["kind"],
                toxicity=o["toxicity"],
                time=o["time"],
                lower=o["lower"],
                upper=o["upper"],
            )
        pair_raw = data["recommended_pair"]
        pair: tuple[int, int] | None = None
        if pair_raw is not None:
            if not isinstance(pair_raw, list) or len(pair_raw) != 2:
                raise ValueError("recommended_pair must be null or a 2-element list")
            pair = (
                _strict_int(pair_raw[0], "pair[0]", 0, grid_shape[0] - 1),
                _strict_int(pair_raw[1], "pair[1]", 0, grid_shape[1] - 1),
            )
        treated = _readonly_int(data["treated"])
        mean_u = _readonly_float(data["mean_utility"])
        tox_p = _readonly_float(data["toxicity_exceed_probability"])
        ineff_p = _readonly_float(data["inefficacy_probability"])
        acc = _readonly_bool(data["acceptable"])
        elig = _readonly_bool(data["eligible"])
        for arr, name in (
            (treated, "treated"),
            (mean_u, "mean_utility"),
            (tox_p, "toxicity_exceed_probability"),
            (ineff_p, "inefficacy_probability"),
            (acc, "acceptable"),
            (elig, "eligible"),
        ):
            if arr.shape != grid_shape:
                raise ValueError(f"{name} must match grid shape {grid_shape}")
        return cls(
            step=_strict_int(data["step"], "step", 0, 1000),
            patients_enrolled=_strict_int(data["patients_enrolled"], "patients_enrolled", 0, 400),
            latest_observation=obs,
            treated=treated,
            action=_label(data["action"], "action"),
            recommended_pair=pair,
            mean_utility=mean_u,
            toxicity_exceed_probability=tox_p,
            inefficacy_probability=ineff_p,
            acceptable=acc,
            eligible=elig,
            reason=_label(data["reason"], "reason"),
            parameter_rhat_max=(
                None
                if data["parameter_rhat_max"] is None
                else _strict_float(data["parameter_rhat_max"], "parameter_rhat_max")
            ),
            utility_rhat_max=(
                None
                if data["utility_rhat_max"] is None
                else _strict_float(data["utility_rhat_max"], "utility_rhat_max")
            ),
            utility_mcse_max=(
                None
                if data["utility_mcse_max"] is None
                else _strict_float(data["utility_mcse_max"], "utility_mcse_max")
            ),
            likelihood_evaluations=_strict_int(
                data["likelihood_evaluations"], "likelihood_evaluations", 0, 100_000_000
            ),
            work_units=_strict_int(data["work_units"], "work_units", 0, 10_000_000_000),
        )


@dataclass(frozen=True, slots=True)
class CiBolusConductRecord:
    """Sequential patient-by-patient CiBolus conduct table (Table 4 structure)."""

    draws: int
    warmup: int
    chains: int
    seed: int
    steps: tuple[CiBolusConductStep, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "draws": int(self.draws),
            "warmup": int(self.warmup),
            "chains": int(self.chains),
            "seed": int(self.seed),
            "steps": [s.to_dict() for s in self.steps],
        }

    @classmethod
    def from_dict(
        cls, payload: dict[str, Any], grid_shape: tuple[int, int]
    ) -> CiBolusConductRecord:
        keys = {"draws", "warmup", "chains", "seed", "steps"}
        data = _require_keys(payload, keys, "conduct record")
        raw_steps = data["steps"]
        if not isinstance(raw_steps, list) or not raw_steps:
            raise ValueError("conduct steps must be a nonempty list")
        return cls(
            draws=_strict_int(data["draws"], "draws", 8, 100_000),
            warmup=_strict_int(data["warmup"], "warmup", 0, 100_000),
            chains=_strict_int(data["chains"], "chains", 2, 8),
            seed=_strict_int(data["seed"], "seed", 0, 2**63 - 1),
            steps=tuple(CiBolusConductStep.from_dict(s, grid_shape) for s in raw_steps),
        )


def _treated_counts(spec: CiBolusStudySpec, observations: Sequence[CiBolusObservation]) -> IntArray:
    counts = np.zeros((spec.concentrations.size, spec.bolus_fractions.size), dtype=np.int64)
    for idx, obs in enumerate(observations):
        if not isinstance(obs, CiBolusObservation):
            raise TypeError(f"observation {idx} must be a CiBolusObservation")
        c_matches = np.flatnonzero(
            np.isclose(spec.concentrations, obs.concentration, rtol=0.0, atol=1e-12)
        )
        q_matches = np.flatnonzero(
            np.isclose(spec.bolus_fractions, obs.bolus_fraction, rtol=0.0, atol=1e-12)
        )
        if c_matches.size != 1 or q_matches.size != 1:
            raise ValueError(
                f"observation {idx} regimen ({obs.concentration}, {obs.bolus_fraction}) "
                "is not on the study concentration/bolus grid"
            )
        counts[int(c_matches[0]), int(q_matches[0])] += 1
    return _readonly_int(counts)


def cibolus_next_decision(
    spec: CiBolusStudySpec,
    observations: Sequence[CiBolusObservation],
    *,
    final: bool = False,
    draws: int = 128,
    warmup: int = 64,
    chains: int = 2,
    seed: int = 0,
    max_evaluations: int = 500_000,
    max_work: int = 20_000_000,
) -> CiBolusConductStep:
    """Fit the current patient dataset and compute the next CiBolus conduct decision."""
    if not isinstance(spec, CiBolusStudySpec):
        raise TypeError("spec must be a CiBolusStudySpec")
    if not isinstance(final, bool):
        raise ValueError("final must be a boolean")
    draw_count = _strict_int(draws, "draws", 8, 100_000)
    warm = _strict_int(warmup, "warmup", 0, 100_000)
    chain_count = _strict_int(chains, "chains", 2, 8)
    seed_val = _strict_int(seed, "seed", 0, 2**63 - 1)
    obs_list = list(observations)
    counts = _treated_counts(spec, obs_list)
    rng = np.random.default_rng(seed_val)
    fit = fit_cibolus(
        obs_list,
        spec.prior,
        spec.concentrations,
        spec.bolus_fractions,
        spec.endpoints,
        utility=spec.utility,
        draws=draw_count,
        warmup=warm,
        chains=chain_count,
        rng=rng,
        max_evaluations=max_evaluations,
        max_work=max_work,
    )
    decision: CiBolusDecision = cibolus_decision(
        fit,
        counts,
        toxicity_limit=spec.toxicity_limit,
        toxicity_cutoff=spec.toxicity_cutoff,
        efficacy_limit=spec.efficacy_limit,
        efficacy_cutoff=spec.efficacy_cutoff,
        starting=spec.starting,
        final=final,
    )
    mcse_raw = float(np.nanmax(fit.utility_summary.batch_mean_mcse))
    return CiBolusConductStep(
        step=len(obs_list),
        patients_enrolled=len(obs_list),
        latest_observation=obs_list[-1] if obs_list else None,
        treated=counts,
        action=decision.action,
        recommended_pair=decision.pair,
        mean_utility=_readonly_float(decision.mean_utility),
        toxicity_exceed_probability=_readonly_float(decision.toxicity_probability),
        inefficacy_probability=_readonly_float(decision.inefficacy_probability),
        acceptable=_readonly_bool(decision.acceptable),
        eligible=_readonly_bool(decision.eligible),
        reason=decision.reason,
        parameter_rhat_max=_summary_max_defined(fit.parameter_summary, "split_rhat"),
        utility_rhat_max=_summary_max_defined(fit.utility_summary, "split_rhat"),
        utility_mcse_max=mcse_raw if np.isfinite(mcse_raw) else None,
        likelihood_evaluations=fit.likelihood_evaluations,
        work_units=fit.work_units,
    )


def cibolus_conduct_sequence(
    spec: CiBolusStudySpec,
    observations: Sequence[CiBolusObservation],
    *,
    draws: int = 128,
    warmup: int = 64,
    chains: int = 2,
    seed: int = 0,
    include_prior: bool = True,
    final_at_end: bool = False,
    step_indices: Sequence[int] | None = None,
    max_evaluations_per_step: int = 500_000,
    max_work_per_step: int = 20_000_000,
) -> CiBolusConductRecord:
    """Replay sequential patient-by-patient CiBolus decisions (Table 4 workflow structure).

    By default evaluates after every patient from 0 (prior, if ``include_prior=True``)
    through ``len(observations)``. Pass ``step_indices`` (e.g., ``[0, 1, ..., 12, 18, 24]``)
    to summarize selected milestones while conditioning on the full prefix up to each step.
    """
    if not isinstance(spec, CiBolusStudySpec):
        raise TypeError("spec must be a CiBolusStudySpec")
    obs_list = list(observations)
    _treated_counts(spec, obs_list)  # validate all observations up front
    draw_count = _strict_int(draws, "draws", 8, 100_000)
    warm = _strict_int(warmup, "warmup", 0, 100_000)
    chain_count = _strict_int(chains, "chains", 2, 8)
    seed_val = _strict_int(seed, "seed", 0, 2**63 - 1)

    if step_indices is None:
        start = 0 if include_prior else 1
        milestones = list(range(start, len(obs_list) + 1))
    else:
        milestones = [_strict_int(idx, "step_index", 0, len(obs_list)) for idx in step_indices]
        if not milestones or milestones != sorted(set(milestones)):
            raise ValueError("step_indices must be strictly increasing indices within observations")

    child_seeds = np.random.SeedSequence(seed_val).spawn(len(milestones))
    steps: list[CiBolusConductStep] = []
    for pos, k in enumerate(milestones):
        step_seed = int(child_seeds[pos].generate_state(1, dtype=np.uint32)[0])
        is_final = bool(final_at_end and k == len(obs_list) and k > 0)
        steps.append(
            cibolus_next_decision(
                spec,
                obs_list[:k],
                final=is_final,
                draws=draw_count,
                warmup=warm,
                chains=chain_count,
                seed=step_seed,
                max_evaluations=max_evaluations_per_step,
                max_work=max_work_per_step,
            )
        )
    return CiBolusConductRecord(
        draws=draw_count,
        warmup=warm,
        chains=chain_count,
        seed=seed_val,
        steps=tuple(steps),
    )


@dataclass(frozen=True, slots=True)
class CiBolusReportScenario:
    """One simulation truth scenario for a CiBolus study report."""

    label: str
    truth_log_parameters: FloatArray | None = None
    truth_joint_probabilities: FloatArray | None = None

    def __post_init__(self) -> None:
        label = _label(self.label, "scenario label")
        if (self.truth_log_parameters is None) == (self.truth_joint_probabilities is None):
            raise ValueError(
                "supply exactly one of truth_log_parameters or truth_joint_probabilities"
            )
        lp = None
        jp = None
        if self.truth_log_parameters is not None:
            arr = finite(self.truth_log_parameters, "truth_log_parameters")
            if arr.shape != (11,):
                raise ValueError("truth_log_parameters must have length 11")
            lp = _readonly_float(arr)
        else:
            assert self.truth_joint_probabilities is not None
            arr = finite(self.truth_joint_probabilities, "truth_joint_probabilities")
            if arr.ndim != 4 or arr.shape[-1] != 2:
                raise ValueError("truth_joint_probabilities must be 4-D with final axis size 2")
            jp = _readonly_float(arr)
        object.__setattr__(self, "label", label)
        object.__setattr__(self, "truth_log_parameters", lp)
        object.__setattr__(self, "truth_joint_probabilities", jp)


@dataclass(frozen=True, slots=True)
class CiBolusScenarioOCSummary:
    """Immutable captured OC summary for one scenario in a CiBolus study report."""

    label: str
    truth_kind: Literal["log_parameters", "joint_probabilities"]
    trials: int
    draws: int
    warmup: int
    chains: int
    seed: int
    selection_probability: FloatArray
    selection_mcse: FloatArray
    no_selection_probability: float
    no_selection_mcse: float
    early_stop_probability: float
    early_stop_mcse: float
    mean_enrollment: float
    enrollment_mcse: float
    mean_allocation: FloatArray
    allocation_mcse: FloatArray
    toxicity_probability: FloatArray
    response_probability: FloatArray
    stop_reasons: tuple[str, ...]
    stop_reason_probability: FloatArray
    parameter_rhat_max: float | None
    utility_rhat_max: float | None
    utility_mcse_max: float | None
    diagnostic_undefined_steps: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "truth_kind": self.truth_kind,
            "trials": int(self.trials),
            "draws": int(self.draws),
            "warmup": int(self.warmup),
            "chains": int(self.chains),
            "seed": int(self.seed),
            "selection_probability": _json_matrix_opt(self.selection_probability),
            "selection_mcse": _json_matrix_opt(self.selection_mcse),
            "no_selection_probability": float(self.no_selection_probability),
            "no_selection_mcse": float(self.no_selection_mcse),
            "early_stop_probability": float(self.early_stop_probability),
            "early_stop_mcse": float(self.early_stop_mcse),
            "mean_enrollment": float(self.mean_enrollment),
            "enrollment_mcse": _json_opt_float(self.enrollment_mcse),
            "mean_allocation": _json_matrix_opt(self.mean_allocation),
            "allocation_mcse": _json_matrix_opt(self.allocation_mcse),
            "toxicity_probability": _json_matrix_opt(self.toxicity_probability),
            "response_probability": _json_matrix_opt(self.response_probability),
            "stop_reasons": list(self.stop_reasons),
            "stop_reason_probability": [float(v) for v in self.stop_reason_probability],
            "parameter_rhat_max": _json_opt_float(self.parameter_rhat_max),
            "utility_rhat_max": _json_opt_float(self.utility_rhat_max),
            "utility_mcse_max": _json_opt_float(self.utility_mcse_max),
            "diagnostic_undefined_steps": int(self.diagnostic_undefined_steps),
        }

    @classmethod
    def from_dict(
        cls, payload: dict[str, Any], grid_shape: tuple[int, int]
    ) -> CiBolusScenarioOCSummary:
        keys = {
            "label",
            "truth_kind",
            "trials",
            "draws",
            "warmup",
            "chains",
            "seed",
            "selection_probability",
            "selection_mcse",
            "no_selection_probability",
            "no_selection_mcse",
            "early_stop_probability",
            "early_stop_mcse",
            "mean_enrollment",
            "enrollment_mcse",
            "mean_allocation",
            "allocation_mcse",
            "toxicity_probability",
            "response_probability",
            "stop_reasons",
            "stop_reason_probability",
            "parameter_rhat_max",
            "utility_rhat_max",
            "utility_mcse_max",
            "diagnostic_undefined_steps",
        }
        data = _require_keys(payload, keys, "cibolus scenario summary")
        if data["truth_kind"] not in {"log_parameters", "joint_probabilities"}:
            raise ValueError("truth_kind must be 'log_parameters' or 'joint_probabilities'")
        sr = data["stop_reasons"]
        srp = data["stop_reason_probability"]
        if not isinstance(sr, list) or not isinstance(srp, list) or len(sr) != len(srp):
            raise ValueError("stop_reasons and stop_reason_probability must match in length")
        return cls(
            label=_label(data["label"], "label"),
            truth_kind=data["truth_kind"],
            trials=_strict_int(data["trials"], "trials", 1, 10_000),
            draws=_strict_int(data["draws"], "draws", 8, 100_000),
            warmup=_strict_int(data["warmup"], "warmup", 0, 100_000),
            chains=_strict_int(data["chains"], "chains", 2, 8),
            seed=_strict_int(data["seed"], "seed", 0, 2**63 - 1),
            selection_probability=_parse_matrix_opt(
                data["selection_probability"], grid_shape, "selection_probability"
            ),
            selection_mcse=_parse_matrix_opt(data["selection_mcse"], grid_shape, "selection_mcse"),
            no_selection_probability=_strict_float(
                data["no_selection_probability"], "no_selection_probability"
            ),
            no_selection_mcse=_strict_float(data["no_selection_mcse"], "no_selection_mcse"),
            early_stop_probability=_strict_float(
                data["early_stop_probability"], "early_stop_probability"
            ),
            early_stop_mcse=_strict_float(data["early_stop_mcse"], "early_stop_mcse"),
            mean_enrollment=_strict_float(data["mean_enrollment"], "mean_enrollment"),
            enrollment_mcse=(
                float("nan")
                if data["enrollment_mcse"] is None
                else _strict_float(data["enrollment_mcse"], "enrollment_mcse")
            ),
            mean_allocation=_parse_matrix_opt(
                data["mean_allocation"], grid_shape, "mean_allocation"
            ),
            allocation_mcse=_parse_matrix_opt(
                data["allocation_mcse"], grid_shape, "allocation_mcse"
            ),
            toxicity_probability=_parse_matrix_opt(
                data["toxicity_probability"], grid_shape, "toxicity_probability"
            ),
            response_probability=_parse_matrix_opt(
                data["response_probability"], grid_shape, "response_probability"
            ),
            stop_reasons=tuple(_label(s, "stop_reason") for s in sr),
            stop_reason_probability=_readonly_float(srp),
            parameter_rhat_max=(
                None
                if data["parameter_rhat_max"] is None
                else _strict_float(data["parameter_rhat_max"], "parameter_rhat_max")
            ),
            utility_rhat_max=(
                None
                if data["utility_rhat_max"] is None
                else _strict_float(data["utility_rhat_max"], "utility_rhat_max")
            ),
            utility_mcse_max=(
                None
                if data["utility_mcse_max"] is None
                else _strict_float(data["utility_mcse_max"], "utility_mcse_max")
            ),
            diagnostic_undefined_steps=_strict_int(
                data["diagnostic_undefined_steps"], "diagnostic_undefined_steps", 0, 10_000_000
            ),
        )


@dataclass(frozen=True, slots=True)
class CiBolusStudyReport:
    """Captured-input CiBolus design, OC, and optional conduct report."""

    spec: CiBolusStudySpec
    scenarios: tuple[CiBolusScenarioOCSummary, ...] = ()
    conduct: CiBolusConductRecord | None = None
    notes: tuple[str, ...] = field(default_factory=lambda: _DEFAULT_NOTES)

    def __post_init__(self) -> None:
        if not isinstance(self.spec, CiBolusStudySpec):
            raise TypeError("spec must be a CiBolusStudySpec")
        if len(self.scenarios) > _MAX_SCENARIOS:
            raise ValueError(f"scenarios may contain at most {_MAX_SCENARIOS} entries")
        object.__setattr__(self, "scenarios", tuple(self.scenarios))
        object.__setattr__(self, "notes", tuple(str(n) for n in self.notes))

    def to_dict(self) -> dict[str, Any]:
        return {
            "format": "mdanderson-stats.cibolus-study-report",
            "format_version": _FORMAT_VERSION,
            "spec": self.spec.to_dict(),
            "scenarios": [s.to_dict() for s in self.scenarios],
            "conduct": None if self.conduct is None else self.conduct.to_dict(),
            "notes": list(self.notes),
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, allow_nan=False) + "\n"

    def save_json(self, path: str | Path) -> Path:
        return _write_text_atomic(path, self.to_json())

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> CiBolusStudyReport:
        keys = {"format", "format_version", "spec", "scenarios", "conduct", "notes"}
        data = _require_keys(payload, keys, "cibolus study report")
        if data["format"] != "mdanderson-stats.cibolus-study-report":
            raise ValueError("unexpected CiBolus study report format identifier")
        if data["format_version"] != _FORMAT_VERSION:
            raise ValueError(f"unsupported format_version: {data['format_version']}")
        spec = CiBolusStudySpec.from_dict(data["spec"])
        grid_shape = (int(spec.concentrations.size), int(spec.bolus_fractions.size))
        raw_scenarios = data["scenarios"]
        if not isinstance(raw_scenarios, list) or len(raw_scenarios) > _MAX_SCENARIOS:
            raise ValueError(f"scenarios must be a list of at most {_MAX_SCENARIOS} entries")
        scenarios = tuple(CiBolusScenarioOCSummary.from_dict(s, grid_shape) for s in raw_scenarios)
        conduct_raw = data["conduct"]
        conduct = (
            None if conduct_raw is None else CiBolusConductRecord.from_dict(conduct_raw, grid_shape)
        )
        raw_notes = data["notes"]
        if not isinstance(raw_notes, list) or any(not isinstance(n, str) for n in raw_notes):
            raise ValueError("notes must be a list of strings")
        return cls(spec=spec, scenarios=scenarios, conduct=conduct, notes=tuple(raw_notes))

    def to_html(self) -> str:
        """Render an escaped self-contained CiBolus design, OC, and conduct report."""
        spec = self.spec
        c_vals = spec.concentrations
        q_vals = spec.bolus_fractions
        cat_labels = spec.resolved_category_labels()

        design_rows = "".join(
            f'<tr><th scope="row">{escape(k)}</th><td>{escape(v)}</td></tr>'
            for k, v in (
                ("Concentrations (c)", ", ".join(_fmt(float(x)) for x in c_vals)),
                ("Bolus fractions (q)", ", ".join(_fmt(float(x)) for x in q_vals)),
                ("Maximum sample size (N)", str(spec.n_patients)),
                ("Cohort size", str(spec.cohort_size)),
                (
                    "Starting pair (c, q)",
                    f"({_fmt(float(c_vals[spec.starting[0]]))}, "
                    f"{_fmt(float(q_vals[spec.starting[1]]))})",
                ),
                (
                    "Toxicity limit / cutoff",
                    f"{_fmt(spec.toxicity_limit)} / {_fmt(spec.toxicity_cutoff)}",
                ),
                (
                    "Efficacy limit / cutoff",
                    f"{_fmt(spec.efficacy_limit)} / {_fmt(spec.efficacy_cutoff)}",
                ),
            )
        )
        util_rows = "".join(
            f"<tr><td>{escape(cat_labels[i])}</td>"
            f"<td>{_fmt(float(spec.utility[i, 0]))}</td>"
            f"<td>{_fmt(float(spec.utility[i, 1]))}</td></tr>"
            for i in range(spec.utility.shape[0])
        )

        scenario_sections: list[str] = []
        for sc in self.scenarios:
            rows_list: list[str] = []
            for ci, c in enumerate(c_vals):
                for qi, q in enumerate(q_vals):
                    rows_list.append(
                        "<tr>"
                        f"<td>({_fmt(float(c))}, {_fmt(float(q))})</td>"
                        f"<td>{_fmt_pct(float(sc.selection_probability[ci, qi]))}</td>"
                        f"<td>{_fmt(float(sc.selection_mcse[ci, qi]))}</td>"
                        f"<td>{_fmt(float(sc.mean_allocation[ci, qi]))}</td>"
                        f"<td>{_fmt_pct(float(sc.response_probability[ci, qi]))}</td>"
                        f"<td>{_fmt_pct(float(sc.toxicity_probability[ci, qi]))}</td>"
                        "</tr>"
                    )
            scenario_sections.append(
                "<section>"
                f"<h3>{escape(sc.label)}</h3>"
                "<p>"
                f"Trials: {sc.trials} (seed {sc.seed}, "
                f"{sc.chains}x{sc.draws} warmup {sc.warmup}) | "
                f"No selection: {_fmt_pct(sc.no_selection_probability)} | "
                f"Early stop: {_fmt_pct(sc.early_stop_probability)} | "
                f"Mean N: {sc.mean_enrollment:.2f} | "
                f"Max param R-hat: {_fmt(sc.parameter_rhat_max)} | "
                f"Max utility MCSE: {_fmt(sc.utility_mcse_max)}"
                "</p>"
                "<table><thead><tr>"
                "<th>Regimen (c, q)</th><th>Select %</th><th>Select MCSE</th>"
                "<th>Mean N</th><th>Obs Resp %</th><th>Obs Tox %</th>"
                "</tr></thead><tbody>"
                f"{''.join(rows_list)}"
                "</tbody></table></section>"
            )

        conduct_html = ""
        if self.conduct is not None:
            pair_headers = "".join(
                f"<th>({_fmt(float(c))}, {_fmt(float(q))})</th>"
                for qi, q in enumerate(q_vals)
                for ci, c in enumerate(c_vals)
            )
            conduct_rows: list[str] = []
            for st in self.conduct.steps:
                if st.latest_observation is None:
                    obs_desc = "(Prior)"
                else:
                    o = st.latest_observation
                    obs_desc = (
                        f"c={_fmt(o.concentration)}, q={_fmt(o.bolus_fraction)}, "
                        f"{o.kind}, tox={'Yes' if o.toxicity else 'No'}"
                    )
                rec_str = (
                    "None"
                    if st.recommended_pair is None
                    else f"({_fmt(float(c_vals[st.recommended_pair[0]]))}, "
                    f"{_fmt(float(q_vals[st.recommended_pair[1]]))})"
                )
                util_cells = "".join(
                    f"<td>{_fmt(float(st.mean_utility[ci, qi]))}</td>"
                    for qi in range(q_vals.size)
                    for ci in range(c_vals.size)
                )
                conduct_rows.append(
                    f"<tr><td>{st.patients_enrolled}</td><td>{escape(obs_desc)}</td>"
                    f"<td>{escape(st.action)} {escape(rec_str)}</td>{util_cells}</tr>"
                )
            conduct_html = (
                "<h2>Sequential Conduct Trace (Table 4 Structure)</h2>"
                "<table><thead><tr>"
                f"<th>Patients</th><th>Latest Observation</th><th>Decision</th>{pair_headers}"
                f"</tr></thead><tbody>{''.join(conduct_rows)}</tbody></table>"
            )

        oc_html = (
            f"<h2>Operating Characteristics</h2>{''.join(scenario_sections)}"
            if scenario_sections
            else ""
        )
        notes_html = "".join(f"<li>{escape(n)}</li>" for n in self.notes)
        return (
            "<!DOCTYPE html>\n"
            '<html lang="en"><head><meta charset="utf-8">'
            f"<title>{escape(spec.title)}</title>"
            "<style>"
            "body{font-family:system-ui,sans-serif;max-width:1080px;margin:2rem auto;"
            "padding:0 1rem;color:#1f2937;line-height:1.5}"
            "table{border-collapse:collapse;width:100%;margin:1rem 0}"
            "th,td{border:1px solid #d1d5db;padding:0.35rem 0.5rem;text-align:right}"
            "th:first-child,td:first-child{text-align:left}"
            "thead th{background:#f3f4f6}"
            "</style></head><body>"
            f"<h1>{escape(spec.title)}</h1>"
            "<h2>Design Specification</h2>"
            f"<table><tbody>{design_rows}</tbody></table>"
            "<h2>Elicited Utilities</h2>"
            "<table><thead><tr><th>Response Category</th><th>No Toxicity</th><th>Toxicity</th>"
            f"</tr></thead><tbody>{util_rows}</tbody></table>"
            f"{oc_html}"
            f"{conduct_html}"
            "<h2>Scope and Methodological Notes</h2>"
            f"<ul>{notes_html}</ul>"
            "</body></html>\n"
        )

    def save_html(self, path: str | Path) -> Path:
        return _write_text_atomic(path, self.to_html())


def summarize_cibolus_oc(
    label: str,
    oc: CiBolusOperatingCharacteristics,
    *,
    truth_kind: Literal["log_parameters", "joint_probabilities"],
    draws: int,
    warmup: int,
    chains: int,
    seed: int,
) -> CiBolusScenarioOCSummary:
    """Pack a CiBolusOperatingCharacteristics object into a serializable report summary."""
    return CiBolusScenarioOCSummary(
        label=_label(label, "label"),
        truth_kind=truth_kind,
        trials=oc.trials,
        draws=_strict_int(draws, "draws", 8, 100_000),
        warmup=_strict_int(warmup, "warmup", 0, 100_000),
        chains=_strict_int(chains, "chains", 2, 8),
        seed=_strict_int(seed, "seed", 0, 2**63 - 1),
        selection_probability=_readonly_float(oc.selection_probability),
        selection_mcse=_readonly_float(oc.selection_mcse),
        no_selection_probability=oc.no_selection_probability,
        no_selection_mcse=oc.no_selection_mcse,
        early_stop_probability=oc.early_stop_probability,
        early_stop_mcse=oc.early_stop_mcse,
        mean_enrollment=oc.mean_enrollment,
        enrollment_mcse=oc.enrollment_mcse,
        mean_allocation=_readonly_float(oc.mean_allocation),
        allocation_mcse=_readonly_float(oc.allocation_mcse),
        toxicity_probability=_readonly_float(oc.toxicity_probability),
        response_probability=_readonly_float(oc.response_probability),
        stop_reasons=oc.stop_reasons,
        stop_reason_probability=_readonly_float(oc.stop_reason_probability),
        parameter_rhat_max=oc.parameter_rhat_max,
        utility_rhat_max=oc.utility_rhat_max,
        utility_mcse_max=oc.utility_mcse_max,
        diagnostic_undefined_steps=oc.diagnostic_undefined_steps,
    )


def build_cibolus_study_report(
    spec: CiBolusStudySpec,
    scenarios: Sequence[CiBolusReportScenario] = (),
    *,
    trials: int = 10,
    draws: int = 32,
    warmup: int = 32,
    chains: int = 2,
    seed: int = 0,
    conduct: CiBolusConductRecord | None = None,
    max_total_evaluations: int = 500_000,
    max_total_work: int = 20_000_000,
) -> CiBolusStudyReport:
    """Simulate supplied CiBolus scenarios under ``spec`` and assemble a saved-ready report."""
    if not isinstance(spec, CiBolusStudySpec):
        raise TypeError("spec must be a CiBolusStudySpec")
    if len(scenarios) > _MAX_SCENARIOS:
        raise ValueError(f"scenarios may contain at most {_MAX_SCENARIOS} entries")
    seed_val = _strict_int(seed, "seed", 0, 2**63 - 1)
    summaries: list[CiBolusScenarioOCSummary] = []

    if scenarios:
        n_trials = _strict_int(trials, "trials", 1, 10_000)
        draw_count = _strict_int(draws, "draws", 8, 100_000)
        warm = _strict_int(warmup, "warmup", 0, 100_000)
        chain_count = _strict_int(chains, "chains", 2, 8)
        expected_joint_shape = (
            int(spec.concentrations.size),
            int(spec.bolus_fractions.size),
            int(spec.endpoints.size) + 2,
            2,
        )
        for scenario in scenarios:
            if not isinstance(scenario, CiBolusReportScenario):
                raise TypeError("every scenario must be a CiBolusReportScenario")
            if scenario.truth_joint_probabilities is not None:
                _joint_grid(scenario.truth_joint_probabilities, expected_joint_shape)
                truth_kind: Literal["log_parameters", "joint_probabilities"] = "joint_probabilities"
            else:
                truth_kind = "log_parameters"
            oc = simulate_cibolus_operating_characteristics(
                scenario.truth_log_parameters,
                spec.prior,
                spec.concentrations,
                spec.bolus_fractions,
                spec.endpoints,
                utility=spec.utility,
                n_patients=spec.n_patients,
                cohort_size=spec.cohort_size,
                toxicity_limit=spec.toxicity_limit,
                toxicity_cutoff=spec.toxicity_cutoff,
                efficacy_limit=spec.efficacy_limit,
                efficacy_cutoff=spec.efficacy_cutoff,
                trials=n_trials,
                starting=spec.starting,
                draws=draw_count,
                warmup=warm,
                chains=chain_count,
                rng=np.random.default_rng(seed_val),
                truth_joint_probabilities=scenario.truth_joint_probabilities,
                max_total_evaluations=max_total_evaluations,
                max_total_work=max_total_work,
            )
            summaries.append(
                summarize_cibolus_oc(
                    scenario.label,
                    oc,
                    truth_kind=truth_kind,
                    draws=draw_count,
                    warmup=warm,
                    chains=chain_count,
                    seed=seed_val,
                )
            )
    return CiBolusStudyReport(spec=spec, scenarios=tuple(summaries), conduct=conduct)


def load_cibolus_study_spec(path: str | Path) -> CiBolusStudySpec:
    """Load and strictly validate a saved CiBolus JSON study specification."""
    raw_bytes = Path(path).read_bytes()
    if len(raw_bytes) > _MAX_JSON_BYTES:
        raise ValueError(f"saved CiBolus study spec exceeds {_MAX_JSON_BYTES} bytes")
    payload = json.loads(raw_bytes.decode("utf-8"), object_pairs_hook=_duplicate_safe_object)
    if not isinstance(payload, dict):
        raise ValueError("saved CiBolus study spec must be a JSON object")
    return CiBolusStudySpec.from_dict(payload)


def load_cibolus_study_report(path: str | Path) -> CiBolusStudyReport:
    """Load and strictly validate a saved CiBolus JSON study report."""
    raw_bytes = Path(path).read_bytes()
    if len(raw_bytes) > _MAX_JSON_BYTES:
        raise ValueError(f"saved CiBolus study report exceeds {_MAX_JSON_BYTES} bytes")
    payload = json.loads(raw_bytes.decode("utf-8"), object_pairs_hook=_duplicate_safe_object)
    if not isinstance(payload, dict):
        raise ValueError("saved CiBolus study report must be a JSON object")
    return CiBolusStudyReport.from_dict(payload)


__all__ = [
    "CiBolusConductRecord",
    "CiBolusConductStep",
    "CiBolusReportScenario",
    "CiBolusScenarioOCSummary",
    "CiBolusStudyReport",
    "CiBolusStudySpec",
    "CiBolusTable2aElicitation",
    "build_cibolus_study_report",
    "cibolus_conduct_sequence",
    "cibolus_iatpa_table1_spec",
    "cibolus_iatpa_table2a_elicitation",
    "cibolus_iatpa_table4_first12_observations",
    "cibolus_next_decision",
    "load_cibolus_study_report",
    "load_cibolus_study_spec",
    "summarize_cibolus_oc",
]
