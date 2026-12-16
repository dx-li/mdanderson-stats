"""Source-backed BMA-CRM skeleton generation, nonequivalence, calibration, and JASA conduct.

Implements:
- Lee & Cheung (2009) indifference-interval skeleton generation (``dfcrm::getprior``)
  for the empiric (power) and logistic CRM working models.
- Pan & Yuan (2017) collinearity-based skeleton nonequivalence measure ``Q`` and
  two-stage calibration (ranking candidate skeleton sets by ``Q``, then comparing
  the top-ranked sets by bounded Monte Carlo trial simulation across representative
  dose-toxicity scenarios).
- Yin & Yuan (2009 JASA) / Pan & Yuan (2017, Section 2.1) complete-outcome
  one-level escalation/de-escalation conduct decisions.
- JSON and HTML calibration report serialization and JSON reload.
"""

from __future__ import annotations

import itertools
import json
from collections.abc import Sequence
from dataclasses import dataclass
from html import escape
from math import exp, expm1, isfinite, log, sqrt
from pathlib import Path
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.special import gammaln
from scipy.stats import norm

from ._cdflib import _freeze
from ._validation import FloatArray, scalar
from .bmacrm import (
    _LOG_2PI,
    _MAX_DOSES,
    _MAX_MODELS,
    BMACRMPosterior,
    _raw_numeric,
    _scalar_value,
    fit_bmacrm,
)
from .bmacrm_decision import _dose_index, _nearest_dose

_MAX_SCENARIOS = 50
_MAX_HALFWIDTHS = 50
_MAX_CANDIDATES = 100_000
_MAX_TOP_N = 100
_MAX_PATIENTS = 200
_MAX_COHORT_SIZE = 10
_MAX_TRIALS = 5_000
_MAX_TRIAL_SIMULATIONS = 200_000
_MAX_CACHE_ENTRIES = 200_000
_MAX_REPORT_BYTES = 5_000_000
_SCHEMA_VERSION = "bmacrm-calibration-v1"

_GL_NODES, _GL_WEIGHTS = np.polynomial.legendre.leggauss(40)
_FAST_BASE_CUTS = (-20.0, -10.0, -4.0, 0.0, 4.0, 10.0, 20.0)
_FAST_BASE_PTS = np.array(_FAST_BASE_CUTS, dtype=np.float64)
_FAST_BASE_MIDS = 0.5 * (_FAST_BASE_PTS[:-1, None] + _FAST_BASE_PTS[1:, None])
_FAST_BASE_HALFS = 0.5 * (_FAST_BASE_PTS[1:, None] - _FAST_BASE_PTS[:-1, None])
_FAST_BASE_XS = (_FAST_BASE_MIDS + _FAST_BASE_HALFS * _GL_NODES[None, :]).ravel()
_FAST_BASE_WS = (_FAST_BASE_HALFS * _GL_WEIGHTS[None, :]).ravel()


def _freeze_int(values: NDArray[np.int64]) -> NDArray[np.int64]:
    contiguous = np.ascontiguousarray(values, dtype=np.int64)
    return np.frombuffer(contiguous.tobytes(), dtype=np.int64).reshape(contiguous.shape)


def _int_in_range(value: object, name: str, low: int, high: int) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer in [{low},{high}]")
    result = int(value)
    if not low <= result <= high:
        raise ValueError(f"{name} must be an integer in [{low},{high}]")
    return result


@dataclass(frozen=True)
class BMACRMSkeletonNonequivalence:
    """Pan & Yuan (2017) collinearity-based nonequivalence summary for K skeletons."""

    skeletons: FloatArray
    log_skeletons: FloatArray
    r_squared: FloatArray
    mean_r_squared: float
    nonequivalence: float
    include_intercept: bool
    saturated: bool


@dataclass(frozen=True)
class BMACRMJASADecision:
    """Complete-outcome decision under the Yin & Yuan (2009 JASA) one-level rule."""

    action: Literal["start", "treat", "stop", "select_mtd"]
    dose: int | None
    unconstrained_dose: int | None
    step_limited: bool
    direction: Literal["start", "escalate", "stay", "deescalate", "stop", "select_mtd"]
    safety_probability: float
    explanation: str


@dataclass(frozen=True)
class BMACRMCalibrationCandidate:
    """One ranked and simulated K-skeleton candidate set."""

    rank: int
    halfwidths: FloatArray
    prior_mtds: NDArray[np.int64]
    skeletons: FloatArray
    r_squared: FloatArray
    mean_r_squared: float
    nonequivalence: float
    scenario_pcs: FloatArray
    scenario_pcs_mcse: FloatArray
    scenario_early_stop: FloatArray
    scenario_mean_patients_mtd: FloatArray
    scenario_mean_toxicities: FloatArray
    average_pcs: float
    average_pcs_mcse: float
    minimax_pcs: float
    minimax_scenario: int

    def to_dict(self) -> dict[str, Any]:
        """Serialize candidate summaries to JSON-compatible primitives."""
        return {
            "rank": self.rank,
            "halfwidths": [float(v) for v in self.halfwidths],
            "prior_mtds": [int(v) for v in self.prior_mtds],
            "skeletons": [[float(x) for x in row] for row in self.skeletons],
            "r_squared": [float(v) for v in self.r_squared],
            "mean_r_squared": float(self.mean_r_squared),
            "nonequivalence": float(self.nonequivalence),
            "scenario_pcs": [float(v) for v in self.scenario_pcs],
            "scenario_pcs_mcse": [float(v) for v in self.scenario_pcs_mcse],
            "scenario_early_stop": [float(v) for v in self.scenario_early_stop],
            "scenario_mean_patients_mtd": [float(v) for v in self.scenario_mean_patients_mtd],
            "scenario_mean_toxicities": [float(v) for v in self.scenario_mean_toxicities],
            "average_pcs": float(self.average_pcs),
            "average_pcs_mcse": float(self.average_pcs_mcse),
            "minimax_pcs": float(self.minimax_pcs),
            "minimax_scenario": int(self.minimax_scenario),
        }


@dataclass(frozen=True)
class BMACRMCalibrationResult:
    """Immutable result of Pan & Yuan (2017) BMA-CRM skeleton calibration."""

    target: float
    n_doses: int
    n_skeletons: int
    halfwidth_grid: FloatArray
    prior_mtds: NDArray[np.int64]
    scenarios: FloatArray
    true_mtds: NDArray[np.int64]
    candidate_mode: Literal["distinct_combinations", "distinct_permutations", "cartesian"]
    include_intercept: bool
    criterion: Literal["average_pcs", "minimax_pcs"]
    conduct_policy: Literal["jasa", "crm_suite"]
    aggregation: Literal["bma", "bms", "occam"]
    occam_threshold: float | None
    prior_sd: float
    safety_cutoff: float
    cohorts: int
    cohort_size: int
    starting_dose: int
    trials: int
    total_candidates: int
    evaluated_candidates: tuple[BMACRMCalibrationCandidate, ...]
    recommended_index: int
    recommended: BMACRMCalibrationCandidate
    max_nonequivalence: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize the calibration study and ranked candidates to a dictionary."""
        return {
            "schema_version": _SCHEMA_VERSION,
            "target": float(self.target),
            "n_doses": int(self.n_doses),
            "n_skeletons": int(self.n_skeletons),
            "halfwidth_grid": [float(v) for v in self.halfwidth_grid],
            "prior_mtds": [int(v) for v in self.prior_mtds],
            "scenarios": [[float(x) for x in row] for row in self.scenarios],
            "true_mtds": [int(v) for v in self.true_mtds],
            "candidate_mode": self.candidate_mode,
            "include_intercept": bool(self.include_intercept),
            "criterion": self.criterion,
            "conduct_policy": self.conduct_policy,
            "aggregation": self.aggregation,
            "occam_threshold": None
            if self.occam_threshold is None
            else float(self.occam_threshold),
            "prior_sd": float(self.prior_sd),
            "safety_cutoff": float(self.safety_cutoff),
            "cohorts": int(self.cohorts),
            "cohort_size": int(self.cohort_size),
            "starting_dose": int(self.starting_dose),
            "trials": int(self.trials),
            "total_candidates": int(self.total_candidates),
            "evaluated_candidates": [cand.to_dict() for cand in self.evaluated_candidates],
            "recommended_index": int(self.recommended_index),
            "max_nonequivalence": float(self.max_nonequivalence),
        }

    def to_json(self, *, indent: int = 2) -> str:
        """Render the calibration result as UTF-8 JSON."""
        return json.dumps(self.to_dict(), indent=indent, allow_nan=False)

    def to_html(self) -> str:
        """Render a self-contained HTML calibration report."""
        rec = self.recommended
        settings_rows = [
            ("Target DLT probability", f"{self.target:.4g}"),
            ("Doses / Skeletons", f"{self.n_doses} / {self.n_skeletons}"),
            (
                "Candidate mode",
                f"{self.candidate_mode} ({self.total_candidates} total, "
                f"{len(self.evaluated_candidates)} simulated)",
            ),
            (
                "Q regression convention",
                "OLS with intercept (Weisberg 2005)"
                if self.include_intercept
                else "Zero-intercept OLS (log p' = c log p)",
            ),
            ("Selection criterion", self.criterion),
            ("Conduct policy", self.conduct_policy),
            (
                "Aggregation",
                self.aggregation
                if self.occam_threshold is None
                else f"{self.aggregation} (threshold={self.occam_threshold:.4g})",
            ),
            ("Prior SD / Safety cutoff", f"{self.prior_sd:.6g} / {self.safety_cutoff:.4g}"),
            (
                "Trial design",
                f"{self.cohorts} cohorts x {self.cohort_size} "
                f"(start dose index {self.starting_dose}), {self.trials} trials/scenario",
            ),
        ]
        settings_html = "".join(
            f"<tr><th>{escape(k)}</th><td>{escape(v)}</td></tr>" for k, v in settings_rows
        )

        rec_skel_rows = []
        for idx in range(self.n_skeletons):
            vals = "".join(f"<td>{p:.4f}</td>" for p in rec.skeletons[idx])
            rec_skel_rows.append(
                f"<tr><td>{idx + 1}</td><td>{rec.halfwidths[idx]:.4g}</td>"
                f"<td>{int(rec.prior_mtds[idx])}</td>{vals}</tr>"
            )
        dose_headers = "".join(f"<th>d{j}</th>" for j in range(self.n_doses))

        scen_rows = []
        for s_idx in range(self.scenarios.shape[0]):
            probs = ", ".join(f"{p:.2f}" for p in self.scenarios[s_idx])
            scen_rows.append(
                "<tr>"
                f"<td>{s_idx + 1}</td>"
                f"<td>{int(self.true_mtds[s_idx])}</td>"
                f"<td>{escape(probs)}</td>"
                f"<td>{100.0 * rec.scenario_pcs[s_idx]:.1f}% "
                f"&plusmn; {100.0 * rec.scenario_pcs_mcse[s_idx]:.1f}%</td>"
                f"<td>{100.0 * rec.scenario_early_stop[s_idx]:.1f}%</td>"
                f"<td>{rec.scenario_mean_patients_mtd[s_idx]:.2f}</td>"
                f"<td>{rec.scenario_mean_toxicities[s_idx]:.2f}</td>"
                "</tr>"
            )

        cand_rows = []
        for idx, cand in enumerate(self.evaluated_candidates):
            marker = " *" if idx == self.recommended_index else ""
            deltas = ", ".join(f"{d:.3g}" for d in cand.halfwidths)
            cand_rows.append(
                "<tr>"
                f"<td>{cand.rank}{marker}</td>"
                f"<td>({escape(deltas)})</td>"
                f"<td>{cand.nonequivalence:.6f}</td>"
                f"<td>{100.0 * cand.average_pcs:.2f}% "
                f"&plusmn; {100.0 * cand.average_pcs_mcse:.2f}%</td>"
                f"<td>{100.0 * cand.minimax_pcs:.2f}% (S{cand.minimax_scenario + 1})</td>"
                "</tr>"
            )

        return (
            '<!DOCTYPE html><html><head><meta charset="utf-8">'
            "<title>BMA-CRM Skeleton Calibration Report</title>"
            "<style>body{font:15px/1.45 sans-serif;max-width:1100px;margin:2em auto;padding:0 1em}"
            "table{border-collapse:collapse;margin:1em 0;width:100%}"
            "th,td{border:1px solid #bbb;padding:.4em .6em;text-align:left}"
            "th{background:#f4f4f4}</style></head><body>"
            "<h1>BMA-CRM Skeleton Calibration Report</h1>"
            "<h2>Design Settings</h2>"
            f"<table><tbody>{settings_html}</tbody></table>"
            "<h2>Recommended Skeleton Set</h2>"
            f"<p><strong>Q-rank:</strong> {rec.rank} | "
            f"<strong>Q:</strong> {rec.nonequivalence:.6f} | "
            f"<strong>Average PCS:</strong> {100.0 * rec.average_pcs:.2f}% "
            f"&plusmn; {100.0 * rec.average_pcs_mcse:.2f}% | "
            f"<strong>Minimax PCS:</strong> {100.0 * rec.minimax_pcs:.2f}% "
            f"(Scenario {rec.minimax_scenario + 1})</p>"
            "<table><thead><tr><th>Skeleton</th><th>Half-width</th><th>Prior MTD (0-based)</th>"
            f"{dose_headers}</tr></thead><tbody>{''.join(rec_skel_rows)}</tbody></table>"
            "<h2>Recommended Operating Characteristics by Scenario</h2>"
            "<table><thead><tr><th>Scenario</th><th>True MTD</th><th>True DLT Rates</th>"
            "<th>PCS (&plusmn; MCSE)</th><th>Early Stop</th><th>Mean Pts at MTD</th>"
            "<th>Mean DLTs</th></tr></thead>"
            f"<tbody>{''.join(scen_rows)}</tbody></table>"
            "<h2>Evaluated Top-Q Candidates (* = Recommended)</h2>"
            "<table><thead><tr><th>Q-Rank</th><th>Half-widths</th><th>Q</th>"
            "<th>Average PCS (&plusmn; MCSE)</th><th>Minimax PCS</th></tr></thead>"
            f"<tbody>{''.join(cand_rows)}</tbody></table>"
            "</body></html>"
        )


def crm_indifference_skeleton(
    halfwidth: float,
    target: float,
    prior_mtd: int,
    n_doses: int,
    *,
    model: Literal["empiric", "logistic"] = "empiric",
    intercept: float = 3.0,
) -> FloatArray:
    """Generate a CRM skeleton via Lee & Cheung's (2009) indifference-interval recursion.

    Matches ``dfcrm::getprior(halfwidth, target, nu = prior_mtd + 1, nlevel = n_doses,
    model = model, intcpt = intercept)`` using zero-based ``prior_mtd``.
    """
    dose_count = _int_in_range(n_doses, "n_doses", 1, _MAX_DOSES)
    mtd_index = _int_in_range(prior_mtd, "prior_mtd", 0, dose_count - 1)
    phi = _scalar_value(target, "target")
    delta = _scalar_value(halfwidth, "halfwidth")
    a0 = _scalar_value(intercept, "intercept")
    if not 0.0 < phi < 1.0:
        raise ValueError("target must lie strictly between 0 and 1")
    if not 0.0 < delta < min(phi, 1.0 - phi):
        raise ValueError("halfwidth must satisfy 0 < halfwidth < min(target, 1 - target)")
    if model not in {"empiric", "logistic"}:
        raise ValueError("model must be 'empiric' or 'logistic'")

    if model == "empiric":
        log_hi = log(phi + delta)
        log_lo = log(phi - delta)
        dosescaled = np.empty(dose_count, dtype=float)
        dosescaled[mtd_index] = phi
        for k in range(mtd_index, 0, -1):
            b_k = log(log_hi / log(dosescaled[k]))
            next_val = exp(log_lo / exp(b_k))
            if not (0.0 < next_val < 1.0):
                raise ArithmeticError("indifference-interval skeleton underflowed or hit boundary")
            dosescaled[k - 1] = next_val
        for k in range(mtd_index, dose_count - 1):
            b_next = log(log_lo / log(dosescaled[k]))
            next_val = exp(log_hi / exp(b_next))
            if not (0.0 < next_val < 1.0):
                raise ArithmeticError("indifference-interval skeleton underflowed or hit boundary")
            dosescaled[k + 1] = next_val
        skeleton = dosescaled
    else:
        logit_hi = log((phi + delta) / (1.0 - phi - delta)) - a0
        logit_lo = log((phi - delta) / (1.0 - phi + delta)) - a0
        logit_target = log(phi / (1.0 - phi)) - a0
        if logit_hi >= 0.0 or logit_target >= 0.0 or logit_lo >= 0.0:
            raise ValueError(
                "intercept must exceed logit(target + halfwidth) so scaled doses remain negative"
            )
        dosescaled = np.empty(dose_count, dtype=float)
        dosescaled[mtd_index] = logit_target
        for k in range(mtd_index, 0, -1):
            b_k = log(logit_hi / dosescaled[k])
            dosescaled[k - 1] = logit_lo / exp(b_k)
        for k in range(mtd_index, dose_count - 1):
            b_next = log(logit_lo / dosescaled[k])
            dosescaled[k + 1] = logit_hi / exp(b_next)
        with np.errstate(over="ignore"):
            skeleton = 1.0 / (1.0 + np.exp(-a0 - dosescaled))

    if (
        np.any(~np.isfinite(skeleton))
        or np.any((skeleton <= 0.0) | (skeleton >= 1.0))
        or (dose_count > 1 and np.any(np.diff(skeleton) <= 0.0))
    ):
        raise ArithmeticError(
            "indifference-interval skeleton underflowed or rounded to a boundary probability"
        )
    return _freeze(skeleton)


def bmacrm_skeleton_nonequivalence(
    skeletons: ArrayLike,
    *,
    include_intercept: bool = True,
) -> BMACRMSkeletonNonequivalence:
    """Compute Pan & Yuan's (2017) collinearity-based nonequivalence measure Q.

    Transforms each skeleton ``p_k`` to ``q_k = log(p_k)``, regresses each ``q_k`` on
    the remaining ``K - 1`` log-skeletons to obtain ``R_k^2``, and returns
    ``Q = 1 - mean(R_k^2)``.

    ``include_intercept=True`` (default) uses ordinary least squares with an intercept,
    matching Weisberg (2005, pp. 214--216) cited in Eq. (5) of Pan & Yuan (2017) and R's
    ``summary(lm(q[, k] ~ q[, -k]))$r.squared``. ``include_intercept=False`` uses
    through-the-origin OLS and uncentered ``R^2 = 1 - RSS / sum(q_k^2)``, matching the
    proportionality equation ``log(p'_j) = c * log(p_j)`` and R's
    ``summary(lm(q[, k] ~ q[, -k] - 1))$r.squared``.
    """
    if not isinstance(include_intercept, bool):
        raise ValueError("include_intercept must be boolean")
    raw = _raw_numeric(skeletons, "skeletons", _MAX_DOSES * _MAX_DOSES)
    if raw.ndim != 2:
        raise ValueError("skeletons must be a two-dimensional array of shape (K, J)")
    model_count, dose_count = raw.shape
    if not 2 <= model_count <= _MAX_DOSES or not 2 <= dose_count <= _MAX_DOSES:
        raise ValueError("skeletons must contain 2..20 models and 2..20 doses")
    if np.any((raw <= 0.0) | (raw >= 1.0)) or np.any(np.diff(raw, axis=1) < 0.0):
        raise ValueError("each skeleton must be nondecreasing in (0,1)")

    q = np.log(raw)
    saturated = dose_count <= model_count if include_intercept else dose_count < model_count
    r_squared = np.empty(model_count, dtype=float)
    ones = np.ones(dose_count, dtype=float)
    for k in range(model_count):
        y = q[k]
        x_other = np.delete(q, k, axis=0).T
        if include_intercept:
            design = np.column_stack((ones, x_other))
            centered = y - float(np.mean(y))
            tss = float(np.dot(centered, centered))
            if tss == 0.0:
                r_squared[k] = 1.0
                continue
        else:
            design = x_other
            tss = float(np.dot(y, y))
        coef, *_ = np.linalg.lstsq(design, y, rcond=None)
        residual = y - design @ coef
        rss = float(np.dot(residual, residual))
        r_squared[k] = float(np.clip(1.0 - rss / tss, 0.0, 1.0))

    mean_r2 = float(np.mean(r_squared))
    q_value = float(np.clip(1.0 - mean_r2, 0.0, 1.0))
    return BMACRMSkeletonNonequivalence(
        _freeze(raw),
        _freeze(q),
        _freeze(r_squared),
        mean_r2,
        q_value,
        include_intercept,
        saturated,
    )


def bmacrm_jasa_decision(
    posterior: BMACRMPosterior,
    *,
    current_dose: int | None = None,
    starting_dose: int = 0,
    safety_cutoff: float = 0.9,
    final: bool = False,
    allow_untried_final: bool = True,
) -> BMACRMJASADecision:
    """Apply the Yin & Yuan (2009 JASA) / Pan & Yuan (2017, Sec. 2.1) one-level rule.

    Before any outcomes are observed, starts at ``starting_dose`` (zero-based).
    After outcomes accrue, terminates for safety when lowest-dose overdose probability
    exceeds ``safety_cutoff`` (unless ``safety_cutoff == 1``). For interim cohorts,
    finds ``j* = argmin_j |posterior_mean[j] - target|`` (lower dose wins ties within
    floating-point roundoff) and moves at most one level from ``current_dose`` toward
    ``j*``. For ``final=True``, selects the nearest eligible dose to ``target`` (all
    doses when ``allow_untried_final=True``, matching Section 2.1 of Pan & Yuan 2017;
    only tried doses when ``allow_untried_final=False``).
    """
    if not isinstance(posterior, BMACRMPosterior):
        raise TypeError("posterior must be a BMACRMPosterior")
    if not isinstance(final, (bool, np.bool_)):
        raise ValueError("final must be boolean")
    if not isinstance(allow_untried_final, (bool, np.bool_)):
        raise ValueError("allow_untried_final must be boolean")
    final_flag = bool(final)
    allow_untried = bool(allow_untried_final)

    means = np.asarray(posterior.dose_mean, dtype=float)
    overdose = np.asarray(posterior.overdose_probability, dtype=float)
    events = np.asarray(posterior.events, dtype=float)
    subjects = np.asarray(posterior.subjects, dtype=float)
    dose_count = means.size
    if (
        means.ndim != 1
        or overdose.shape != means.shape
        or events.shape != means.shape
        or subjects.shape != means.shape
        or dose_count == 0
    ):
        raise ValueError("posterior has inconsistent dose summaries")
    if (
        np.any(~np.isfinite(means))
        or np.any((means < 0.0) | (means > 1.0))
        or np.any(~np.isfinite(overdose))
        or np.any((overdose < 0.0) | (overdose > 1.0))
        or np.any(~np.isfinite(events))
        or np.any(~np.isfinite(subjects))
        or np.any(events < 0.0)
        or np.any(subjects < events)
        or np.any(events != np.floor(events))
        or np.any(subjects != np.floor(subjects))
    ):
        raise ValueError("posterior dose summaries/counts are invalid")
    if not np.isfinite(posterior.target) or not 0.0 < posterior.target < 1.0:
        raise ValueError("posterior target must lie strictly between 0 and 1")

    start = _dose_index(starting_dose, "starting_dose", dose_count)
    cutoff = _scalar_value(safety_cutoff, "safety_cutoff")
    if not 0.0 <= cutoff <= 1.0:
        raise ValueError("safety_cutoff must be a finite scalar in [0,1]")

    total_observed = float(np.sum(subjects))
    safety_prob = float(overdose[0])
    unconstrained = _nearest_dose(means, posterior.target, np.arange(dose_count))
    if total_observed == 0.0:
        if final_flag:
            raise ValueError("cannot select a final MTD without observed subjects")
        return BMACRMJASADecision(
            "start",
            start,
            unconstrained,
            False,
            "start",
            safety_prob,
            "Start at the configured dose before complete outcomes are observed.",
        )

    current: int | None = None
    if current_dose is not None:
        current = _dose_index(current_dose, "current_dose", dose_count)
    if not final_flag:
        if current is None:
            raise ValueError("current_dose is required for a noninitial nonfinal decision")
        if subjects[current] < 1.0:
            raise ValueError("current_dose must have at least one observed subject")

    if cutoff < 1.0 and safety_prob > cutoff:
        return BMACRMJASADecision(
            "stop",
            None,
            unconstrained,
            False,
            "stop",
            safety_prob,
            "Stop because posterior lowest-dose overdose probability exceeds safety_cutoff.",
        )

    if final_flag:
        eligible = np.arange(dose_count) if allow_untried else np.flatnonzero(subjects > 0.0)
        selected = _nearest_dose(means, posterior.target, eligible)
        return BMACRMJASADecision(
            "select_mtd",
            selected,
            unconstrained,
            False,
            "select_mtd",
            safety_prob,
            (
                "Select the dose with posterior mean closest to target."
                if allow_untried
                else "Select the tried dose with posterior mean closest to target."
            ),
        )

    assert current is not None
    if unconstrained > current:
        dose = current + 1
        step_limited = unconstrained > dose
        direction: Literal["escalate", "stay", "deescalate"] = "escalate"
        explanation = "Escalate by one dose level toward the closest posterior mean-to-target dose."
    elif unconstrained < current:
        dose = current - 1
        step_limited = unconstrained < dose
        direction = "deescalate"
        explanation = (
            "De-escalate by one dose level toward the closest posterior mean-to-target dose."
        )
    else:
        dose = current
        step_limited = False
        direction = "stay"
        explanation = "Stay at the current dose level closest to target."
    return BMACRMJASADecision(
        "treat",
        dose,
        unconstrained,
        step_limited,
        direction,
        safety_prob,
        explanation,
    )


def _fast_model_summary(
    skeleton: FloatArray,
    log_neglog: FloatArray,
    events: FloatArray,
    subjects: FloatArray,
    target: float,
    prior_sd: float,
) -> tuple[float, FloatArray, float]:
    """Compute (log_evidence_kernel, dose_mean, lowest_dose_overdose) for one skeleton.

    Uses Newton's method for the unique log-concave posterior mode and vectorized
    composite 40-point Gauss-Legendre quadrature over [-20, 20] posterior standard
    deviations split at the dose-0 overdose threshold. Falls back to exact adaptive
    quadrature (``fit_bmacrm``) if Newton fails to converge or tail mass at the
    truncation boundary is non-negligible.
    """
    thr0 = float(log(-log(target)) - log_neglog[0])
    if np.all(subjects == 0.0):
        # Prior-only fit: reuse exact adaptive quadrature for dose means once per skeleton.
        exact = fit_bmacrm(skeleton, events, subjects, target=target, prior_sd=prior_sd)
        return (
            0.0,
            np.asarray(exact.model_dose_mean[0], dtype=float),
            float(norm.cdf(thr0 / prior_sd)),
        )

    inv_var = 1.0 / (prior_sd * prior_sd)
    toxic = events > 0.0
    nontoxic = subjects > events
    n_non = subjects - events
    has_toxic = bool(np.any(toxic))
    has_nontoxic = bool(np.any(nontoxic))
    events_toxic = events[toxic]
    n_non_nontoxic = n_non[nontoxic]
    tox_pairs = (
        tuple(zip(log_neglog[toxic].tolist(), events_toxic.tolist(), strict=True))
        if has_toxic
        else ()
    )
    nt_pairs = (
        tuple(zip(log_neglog[nontoxic].tolist(), n_non_nontoxic.tolist(), strict=True))
        if has_nontoxic
        else ()
    )
    alpha = 0.0
    converged = False
    hess = -inv_var
    for _ in range(40):
        tox_sum = 0.0
        for lnl, ev_val in tox_pairs:
            lt = lnl + alpha
            if lt > 700.0:
                tox_sum = float("inf")
                break
            tox_sum += ev_val * exp(lt)
        nt_slope = 0.0
        nt_hess = 0.0
        for lnl, nn_val in nt_pairs:
            lt = lnl + alpha
            if lt <= 700.0:
                t_val = exp(lt)
                if t_val < 1e-5:
                    r_val = 1.0 + t_val * (-0.5 + t_val / 12.0)
                    c_val = t_val * (-0.5 + t_val / 6.0)
                    nt_slope += nn_val * r_val
                    nt_hess += nn_val * c_val
                elif t_val < 50.0:
                    r_val = t_val / expm1(t_val)
                    nt_slope += nn_val * r_val
                    nt_hess += nn_val * (r_val * (1.0 - t_val - r_val))
        slope = -tox_sum + nt_slope - alpha * inv_var
        hess = -tox_sum + nt_hess - inv_var
        if not isfinite(slope) or not isfinite(hess) or hess >= 0.0:
            break
        step = -slope / hess
        clamped = -5.0 if step < -5.0 else 5.0 if step > 5.0 else step
        alpha += clamped
        if abs(step) < 1e-11 and abs(slope) < 1e-10:
            converged = True
            break

    if converged and isfinite(hess) and hess < 0.0:
        mode = alpha
        scale = 1.0 / sqrt(-hess)
        if isfinite(scale) and scale > 0.0:
            s_thr0 = (thr0 - mode) / scale
            if _FAST_BASE_CUTS[0] < s_thr0 < _FAST_BASE_CUTS[-1]:
                idx = int(np.searchsorted(_FAST_BASE_PTS, s_thr0))
                if idx < _FAST_BASE_PTS.size and _FAST_BASE_PTS[idx] == s_thr0:
                    xs, ws = _FAST_BASE_XS, _FAST_BASE_WS
                else:
                    pts = np.insert(_FAST_BASE_PTS, idx, s_thr0)
                    lefts = pts[:-1, None]
                    rights = pts[1:, None]
                    mids = 0.5 * (lefts + rights)
                    halfs = 0.5 * (rights - lefts)
                    xs = (mids + halfs * _GL_NODES[None, :]).ravel()
                    ws = (halfs * _GL_WEIGHTS[None, :]).ravel()
            else:
                xs, ws = _FAST_BASE_XS, _FAST_BASE_WS
            alphas = mode + scale * xs
            log_t = log_neglog[None, :] + alphas[:, None]
            t_grid = np.exp(np.minimum(log_t, 700.0))
            over = log_t > 700.0
            if np.any(over):
                t_grid[over] = np.inf
            ll = np.zeros(alphas.size, dtype=float)
            if has_toxic:
                with np.errstate(over="ignore", invalid="ignore"):
                    ll -= t_grid[:, toxic] @ events_toxic
            if has_nontoxic:
                t_nt = t_grid[:, nontoxic]
                lt_nt = log_t[:, nontoxic]
                small_nt = t_nt < 1e-5
                log_fail_nt = np.zeros_like(t_nt)
                if np.any(small_nt):
                    ts = t_nt[small_nt]
                    log_fail_nt[small_nt] = lt_nt[small_nt] + np.log1p(ts * (-0.5 + ts / 6.0))
                mid_nt = (~small_nt) & (~np.isinf(t_nt))
                if np.any(mid_nt):
                    log_fail_nt[mid_nt] = np.log(-np.expm1(-t_nt[mid_nt]))
                ll += log_fail_nt @ n_non_nontoxic
            lp = ll - 0.5 * (alphas / prior_sd) ** 2 - log(prior_sd) - 0.5 * _LOG_2PI
            shift = float(np.max(lp))
            edge_weight = max(
                exp(max(float(lp[0]) - shift, -745.0)),
                exp(max(float(lp[-1]) - shift, -745.0)),
            )
            if isfinite(shift) and edge_weight < 1e-12:
                weights = ws * np.exp(np.maximum(lp - shift, -745.0))
                mass = float(np.sum(weights))
                if isfinite(mass) and mass > 0.0:
                    pi_vals = np.exp(-t_grid)
                    dose_mean = np.clip((weights @ pi_vals) / mass, 0.0, 1.0)
                    log_ev = shift + log(scale) + log(mass)
                    if s_thr0 <= _FAST_BASE_CUTS[0]:
                        od0 = 0.0
                    elif s_thr0 >= _FAST_BASE_CUTS[-1]:
                        od0 = 1.0
                    else:
                        od0 = float(np.clip(np.sum(weights[xs <= s_thr0]) / mass, 0.0, 1.0))
                    return float(log_ev), dose_mean, od0

    exact = fit_bmacrm(skeleton, events, subjects, target=target, prior_sd=prior_sd)
    log_binom = float(
        np.sum(gammaln(subjects + 1.0) - gammaln(events + 1.0) - gammaln(n_non + 1.0))
    )
    return (
        float(exact.model_log_evidence[0] - log_binom),
        np.asarray(exact.model_dose_mean[0], dtype=float),
        float(exact.model_overdose_probability[0, 0]),
    )


def _aggregate_weights(
    log_evidence: FloatArray,
    log_relative_prior: FloatArray,
    aggregation: Literal["bma", "bms", "occam"],
    occam_threshold: float | None,
) -> FloatArray:
    log_mass = log_relative_prior + log_evidence
    if aggregation == "bma":
        m = float(np.max(log_mass))
        weights = np.exp(log_mass - m)
        return weights / float(np.sum(weights))
    if aggregation == "bms":
        weights = np.zeros(log_mass.size, dtype=float)
        weights[int(np.argmax(log_mass))] = 1.0
        return weights
    assert occam_threshold is not None
    maximum = float(np.max(log_mass))
    if occam_threshold == 0.0:
        included = np.isfinite(log_relative_prior)
    else:
        included = log_mass - maximum > log(occam_threshold)
    selected = np.where(included, log_mass, -np.inf)
    m = float(np.max(selected))
    weights = np.exp(selected - m)
    return weights / float(np.sum(weights))


def _decide_next_or_final(
    dose_mean: FloatArray,
    safety_prob: float,
    events: NDArray[np.int64],
    subjects: NDArray[np.int64],
    *,
    current_dose: int,
    starting_dose: int,
    target: float,
    safety_cutoff: float,
    conduct_policy: Literal["jasa", "crm_suite"],
    final: bool,
) -> int | None:
    """Fast equivalent of bmacrm_jasa_decision / bmacrm_decision for complete cohorts."""
    if safety_cutoff < 1.0 and safety_prob > safety_cutoff:
        return None
    dose_count = dose_mean.size
    all_doses = np.arange(dose_count)
    if conduct_policy == "jasa":
        unconstrained = _nearest_dose(dose_mean, target, all_doses)
        if final:
            return unconstrained
        if unconstrained > current_dose:
            return current_dose + 1
        if unconstrained < current_dose:
            return current_dose - 1
        return current_dose

    tried = subjects > 0
    tried[:starting_dose] = True
    untried = np.flatnonzero(~tried)
    no_skip_limit = int(untried[0]) if untried.size else dose_count - 1
    no_skip = _nearest_dose(dose_mean, target, np.arange(no_skip_limit + 1))
    if final:
        dose = no_skip
        if subjects[dose] < 3:
            lower_with_three = np.flatnonzero(subjects[:dose] >= 3)
            if lower_with_three.size:
                dose = int(lower_with_three[-1])
        return dose

    dose = no_skip
    if dose > current_dose:
        obs_rate = np.divide(
            events, subjects, out=np.zeros(dose_count, dtype=float), where=subjects > 0
        )
        excessive = np.flatnonzero(
            (all_doses >= current_dose) & (all_doses < dose) & (subjects > 0) & (obs_rate > target)
        )
        if excessive.size:
            dose = int(excessive[0])
    return dose


def _simulate_candidate(
    skeletons: FloatArray,
    scenarios: FloatArray,
    true_mtds: NDArray[np.int64],
    scenario_seeds: Sequence[int],
    *,
    target: float,
    prior_sd: float,
    log_relative_prior: FloatArray,
    aggregation: Literal["bma", "bms", "occam"],
    occam_threshold: float | None,
    safety_cutoff: float,
    conduct_policy: Literal["jasa", "crm_suite"],
    cohorts: int,
    cohort_size: int,
    starting_dose: int,
    trials: int,
    cache: dict[tuple[bytes, bytes, bytes], tuple[float, FloatArray, float]],
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray, FloatArray]:
    model_count, dose_count = skeletons.shape
    scenario_count = scenarios.shape[0]
    skel_keys = [skeletons[k].tobytes() for k in range(model_count)]
    log_neglogs = [np.log(-np.log(skeletons[k])) for k in range(model_count)]

    pcs = np.empty(scenario_count, dtype=float)
    pcs_mcse = np.empty(scenario_count, dtype=float)
    early_stop = np.empty(scenario_count, dtype=float)
    mean_pts_mtd = np.empty(scenario_count, dtype=float)
    mean_tox = np.empty(scenario_count, dtype=float)

    log_ev = np.empty(model_count, dtype=float)
    model_means = np.empty((model_count, dose_count), dtype=float)
    model_od0 = np.empty(model_count, dtype=float)

    for s_idx in range(scenario_count):
        true_p = scenarios[s_idx]
        mtd = int(true_mtds[s_idx])
        scen_rng = np.random.default_rng(scenario_seeds[s_idx])
        hits = 0
        stops = 0
        pts_mtd_sum = 0
        tox_sum = 0

        for _ in range(trials):
            events = np.zeros(dose_count, dtype=np.int64)
            subjects = np.zeros(dose_count, dtype=np.int64)
            current = starting_dose
            stopped = False
            selected: int | None = None

            for cohort in range(cohorts):
                new_dlts = int(scen_rng.binomial(cohort_size, float(true_p[current])))
                events[current] += new_dlts
                subjects[current] += cohort_size

                ev_bytes = events.tobytes()
                sb_bytes = subjects.tobytes()
                ev_float: FloatArray | None = None
                sb_float: FloatArray | None = None
                for k in range(model_count):
                    cache_key = (skel_keys[k], ev_bytes, sb_bytes)
                    cached = cache.get(cache_key)
                    if cached is None:
                        if ev_float is None or sb_float is None:
                            ev_float = events.astype(float)
                            sb_float = subjects.astype(float)
                        cached = _fast_model_summary(
                            skeletons[k],
                            log_neglogs[k],
                            ev_float,
                            sb_float,
                            target,
                            prior_sd,
                        )
                        if len(cache) < _MAX_CACHE_ENTRIES:
                            cache[cache_key] = cached
                    log_ev[k], model_means[k], model_od0[k] = cached

                weights = _aggregate_weights(
                    log_ev, log_relative_prior, aggregation, occam_threshold
                )
                dose_mean = weights @ model_means
                safety_prob = float(weights @ model_od0)
                is_final = cohort == cohorts - 1
                next_dose = _decide_next_or_final(
                    dose_mean,
                    safety_prob,
                    events,
                    subjects,
                    current_dose=current,
                    starting_dose=starting_dose,
                    target=target,
                    safety_cutoff=safety_cutoff,
                    conduct_policy=conduct_policy,
                    final=is_final,
                )
                if next_dose is None:
                    stopped = True
                    break
                if is_final:
                    selected = next_dose
                else:
                    current = next_dose

            if stopped:
                stops += 1
            elif selected == mtd:
                hits += 1
            pts_mtd_sum += int(subjects[mtd])
            tox_sum += int(np.sum(events))

        rate = hits / trials
        pcs[s_idx] = rate
        pcs_mcse[s_idx] = sqrt(rate * (1.0 - rate) / trials)
        early_stop[s_idx] = stops / trials
        mean_pts_mtd[s_idx] = pts_mtd_sum / trials
        mean_tox[s_idx] = tox_sum / trials

    return pcs, pcs_mcse, early_stop, mean_pts_mtd, mean_tox


def calibrate_bmacrm_skeletons(
    scenarios: ArrayLike,
    *,
    target: float,
    n_skeletons: int = 3,
    halfwidths: ArrayLike | None = None,
    prior_mtds: Sequence[int] | None = None,
    candidate_mode: Literal[
        "distinct_combinations", "distinct_permutations", "cartesian"
    ] = "distinct_combinations",
    include_intercept: bool = True,
    top_n: int = 20,
    criterion: Literal["average_pcs", "minimax_pcs"] = "average_pcs",
    conduct_policy: Literal["jasa", "crm_suite"] = "jasa",
    aggregation: Literal["bma", "bms", "occam"] = "bma",
    occam_threshold: float | None = None,
    model_prior: ArrayLike | None = None,
    prior_sd: float = sqrt(2.0),
    safety_cutoff: float = 0.9,
    cohorts: int = 10,
    cohort_size: int = 3,
    starting_dose: int = 0,
    trials: int = 100,
    true_mtds: Sequence[int] | None = None,
    rng: int | np.random.Generator | None = None,
    max_trial_simulations: int = _MAX_TRIAL_SIMULATIONS,
) -> BMACRMCalibrationResult:
    """Calibrate BMA-CRM skeletons using Pan & Yuan's (2017) two-stage procedure.

    Stage 1 generates candidate skeletons via Lee & Cheung's indifference-interval
    recursion (``crm_indifference_skeleton``), forms candidate ``K``-skeleton sets,
    and ranks them by Pan & Yuan's nonequivalence measure ``Q`` (largest first).
    Stage 2 simulates complete-outcome trials across ``scenarios`` for the top
    ``top_n`` sets using common random numbers per scenario and selects the set
    maximizing ``average_pcs`` (optimal) or ``minimax_pcs`` (minimax).

    ``candidate_mode="distinct_combinations"`` (default) restricts candidates to
    strictly increasing distinct half-width combinations ``C(S, K)``, avoiding
    exact ``K!`` permutation ties and duplicate half-widths that are mathematically
    equivalent by Theorem 3 yet artificially inflate ``Q``. Pass
    ``"distinct_permutations"`` or ``"cartesian"`` for full ordered pools.
    """
    scen_array = _raw_numeric(scenarios, "scenarios", _MAX_SCENARIOS * _MAX_DOSES)
    if scen_array.ndim != 2:
        raise ValueError("scenarios must be a 2D array of shape (n_scenarios, n_doses)")
    scenario_count, dose_count = scen_array.shape
    if not 1 <= scenario_count <= _MAX_SCENARIOS or not 2 <= dose_count <= _MAX_DOSES:
        raise ValueError("scenarios must contain 1..50 scenarios and 2..20 doses")
    if np.any((scen_array < 0.0) | (scen_array > 1.0)):
        raise ValueError("scenario toxicity probabilities must lie in [0,1]")

    phi = _scalar_value(target, "target")
    if not 0.0 < phi < 1.0:
        raise ValueError("target must lie strictly between 0 and 1")
    model_count = _int_in_range(n_skeletons, "n_skeletons", 2, _MAX_MODELS)

    if candidate_mode not in {"distinct_combinations", "distinct_permutations", "cartesian"}:
        raise ValueError(
            "candidate_mode must be 'distinct_combinations', "
            "'distinct_permutations', or 'cartesian'"
        )
    if not isinstance(include_intercept, bool):
        raise ValueError("include_intercept must be boolean")
    if criterion not in {"average_pcs", "minimax_pcs"}:
        raise ValueError("criterion must be 'average_pcs' or 'minimax_pcs'")
    if conduct_policy not in {"jasa", "crm_suite"}:
        raise ValueError("conduct_policy must be 'jasa' or 'crm_suite'")
    if aggregation not in {"bma", "bms", "occam"}:
        raise ValueError("aggregation must be 'bma', 'bms', or 'occam'")
    threshold_value: float | None = None
    if aggregation == "occam":
        if occam_threshold is None:
            raise ValueError("occam_threshold is required for aggregation='occam'")
        threshold_value = _scalar_value(occam_threshold, "occam_threshold")
        if not 0.0 <= threshold_value < 1.0:
            raise ValueError("occam_threshold must lie in [0,1)")
    elif occam_threshold is not None:
        raise ValueError("occam_threshold applies only to aggregation='occam'")

    sd_value = _scalar_value(prior_sd, "prior_sd")
    if not 1e-3 <= sd_value <= 10.0:
        raise ValueError("prior_sd must lie in [1e-3,10]")
    cutoff = _scalar_value(safety_cutoff, "safety_cutoff")
    if not 0.0 <= cutoff <= 1.0:
        raise ValueError("safety_cutoff must lie in [0,1]")
    cohort_count = _int_in_range(cohorts, "cohorts", 1, _MAX_PATIENTS)
    size = _int_in_range(cohort_size, "cohort_size", 1, _MAX_COHORT_SIZE)
    if cohort_count * size > _MAX_PATIENTS:
        raise ValueError("cohorts * cohort_size must not exceed 200 patients")
    start_dose = _int_in_range(starting_dose, "starting_dose", 0, dose_count - 1)
    trial_count = _int_in_range(trials, "trials", 1, _MAX_TRIALS)
    top_count = _int_in_range(top_n, "top_n", 1, _MAX_TOP_N)
    sim_limit = _int_in_range(
        max_trial_simulations, "max_trial_simulations", 1, _MAX_TRIAL_SIMULATIONS
    )

    if model_prior is None:
        log_relative_prior = np.zeros(model_count, dtype=float)
    else:
        raw_prior = _raw_numeric(model_prior, "model_prior", _MAX_MODELS)
        if raw_prior.ndim != 1 or raw_prior.shape != (model_count,) or np.any(raw_prior < 0.0):
            raise ValueError("model_prior must be a nonnegative weight per skeleton")
        if not np.any(raw_prior > 0.0):
            raise ValueError("model_prior weights must have positive sum")
        log_relative_prior = np.log(
            raw_prior, where=raw_prior > 0.0, out=np.full_like(raw_prior, -np.inf)
        )

    if halfwidths is None:
        if min(phi, 1.0 - phi) <= 0.15:
            raise ValueError(
                "default Pan & Yuan halfwidths [0.02..0.15] require 0.15 < target < 0.85; "
                "supply explicit halfwidths strictly inside (0, min(target, 1 - target))"
            )
        delta_grid = np.array([round(0.02 + 0.01 * i, 4) for i in range(14)], dtype=float)
    else:
        raw_hw = _raw_numeric(halfwidths, "halfwidths", _MAX_HALFWIDTHS)
        if raw_hw.ndim != 1 or raw_hw.size == 0:
            raise ValueError("halfwidths must be a non-empty one-dimensional array")
        if np.any((raw_hw <= 0.0) | (raw_hw >= min(phi, 1.0 - phi))):
            raise ValueError("each halfwidth must satisfy 0 < halfwidth < min(target, 1 - target)")
        delta_grid = np.unique(raw_hw)
        if delta_grid.size != raw_hw.size:
            raise ValueError("halfwidths must not contain duplicates")

    if candidate_mode in {"distinct_combinations", "distinct_permutations"} and (
        delta_grid.size < model_count
    ):
        raise ValueError(
            f"candidate_mode={candidate_mode!r} requires at least {model_count} distinct halfwidths"
        )

    if prior_mtds is None:
        # Pan & Yuan (2017) Section 2.4: nu_k = [(k / K) * J] (1-based) -> 0-based.
        mtd_tuple = tuple(
            max(0, min(dose_count - 1, round((k + 1) * dose_count / model_count) - 1))
            for k in range(model_count)
        )
    else:
        if len(prior_mtds) != model_count:
            raise ValueError("prior_mtds must have one zero-based index per skeleton")
        mtd_tuple = tuple(
            _int_in_range(val, f"prior_mtds[{k}]", 0, dose_count - 1)
            for k, val in enumerate(prior_mtds)
        )
    mtd_array = np.array(mtd_tuple, dtype=np.int64)

    if true_mtds is None:
        all_doses = np.arange(dose_count)
        true_mtd_array = np.array(
            [_nearest_dose(scen_array[s], phi, all_doses) for s in range(scenario_count)],
            dtype=np.int64,
        )
    else:
        if len(true_mtds) != scenario_count:
            raise ValueError("true_mtds must have one zero-based index per scenario")
        true_mtd_array = np.array(
            [
                _int_in_range(val, f"true_mtds[{s}]", 0, dose_count - 1)
                for s, val in enumerate(true_mtds)
            ],
            dtype=np.int64,
        )

    # Precompute pools: pool[k][i] is the skeleton for pool k using delta_grid[i].
    pools = [
        [
            crm_indifference_skeleton(float(delta), phi, int(mtd_tuple[k]), dose_count)
            for delta in delta_grid
        ]
        for k in range(model_count)
    ]

    grid_indices = range(delta_grid.size)
    if candidate_mode == "distinct_combinations":
        index_tuples = list(itertools.combinations(grid_indices, model_count))
    elif candidate_mode == "distinct_permutations":
        index_tuples = list(itertools.permutations(grid_indices, model_count))
    else:
        index_tuples = list(itertools.product(grid_indices, repeat=model_count))

    total_candidates = len(index_tuples)
    if total_candidates == 0 or total_candidates > _MAX_CANDIDATES:
        raise ValueError(
            f"candidate set count {total_candidates} exceeds limit {_MAX_CANDIDATES}; "
            "reduce halfwidths or use candidate_mode='distinct_combinations'"
        )

    ranked_raw: list[tuple[float, tuple[int, ...], FloatArray, BMACRMSkeletonNonequivalence]] = []
    for idx_tuple in index_tuples:
        skels = np.stack([pools[k][idx_tuple[k]] for k in range(model_count)], axis=0)
        neq = bmacrm_skeleton_nonequivalence(skels, include_intercept=include_intercept)
        ranked_raw.append((neq.nonequivalence, idx_tuple, skels, neq))

    # Deterministic descending sort by Q, breaking ties by lexicographic index tuple.
    ranked_raw.sort(key=lambda item: (-item[0], item[1]))
    max_q = ranked_raw[0][0]
    selected_raw = ranked_raw[: min(top_count, total_candidates)]

    total_trial_sims = len(selected_raw) * scenario_count * trial_count
    if total_trial_sims > sim_limit:
        raise ValueError(
            f"planned trial simulations ({total_trial_sims}) exceed "
            f"max_trial_simulations ({sim_limit})"
        )

    if rng is None:
        master_rng = np.random.default_rng()
    elif isinstance(rng, np.random.Generator):
        master_rng = rng
    elif isinstance(rng, (int, np.integer)) and not isinstance(rng, (bool, np.bool_)):
        if int(rng) < 0:
            raise ValueError("rng seed must be nonnegative")
        master_rng = np.random.default_rng(int(rng))
    else:
        raise TypeError("rng must be None, a nonnegative int seed, or a numpy.random.Generator")

    # Fixed per-scenario seeds provide common random numbers across candidates.
    scenario_seeds = [
        int(v) for v in master_rng.integers(0, 2**63 - 1, size=(scenario_count,)).tolist()
    ]

    shared_cache: dict[tuple[bytes, bytes, bytes], tuple[float, FloatArray, float]] = {}
    evaluated: list[BMACRMCalibrationCandidate] = []
    for rank, (_, idx_tuple, skels, neq) in enumerate(selected_raw, start=1):
        pcs, pcs_mcse, early_stop, mean_pts_mtd, mean_tox = _simulate_candidate(
            skels,
            scen_array,
            true_mtd_array,
            scenario_seeds,
            target=phi,
            prior_sd=sd_value,
            log_relative_prior=log_relative_prior,
            aggregation=aggregation,
            occam_threshold=threshold_value,
            safety_cutoff=cutoff,
            conduct_policy=conduct_policy,
            cohorts=cohort_count,
            cohort_size=size,
            starting_dose=start_dose,
            trials=trial_count,
            cache=shared_cache,
        )
        avg_pcs = float(np.mean(pcs))
        avg_pcs_mcse = float(sqrt(float(np.sum(pcs_mcse * pcs_mcse))) / scenario_count)
        min_scen = int(np.argmin(pcs))
        min_pcs = float(pcs[min_scen])
        evaluated.append(
            BMACRMCalibrationCandidate(
                rank=rank,
                halfwidths=_freeze(np.array([delta_grid[i] for i in idx_tuple], dtype=float)),
                prior_mtds=_freeze_int(mtd_array),
                skeletons=_freeze(skels),
                r_squared=neq.r_squared,
                mean_r_squared=neq.mean_r_squared,
                nonequivalence=neq.nonequivalence,
                scenario_pcs=_freeze(pcs),
                scenario_pcs_mcse=_freeze(pcs_mcse),
                scenario_early_stop=_freeze(early_stop),
                scenario_mean_patients_mtd=_freeze(mean_pts_mtd),
                scenario_mean_toxicities=_freeze(mean_tox),
                average_pcs=avg_pcs,
                average_pcs_mcse=avg_pcs_mcse,
                minimax_pcs=min_pcs,
                minimax_scenario=min_scen,
            )
        )

    if criterion == "average_pcs":
        best_index = max(
            range(len(evaluated)),
            key=lambda i: (evaluated[i].average_pcs, evaluated[i].nonequivalence, -i),
        )
    else:
        best_index = max(
            range(len(evaluated)),
            key=lambda i: (
                evaluated[i].minimax_pcs,
                evaluated[i].average_pcs,
                evaluated[i].nonequivalence,
                -i,
            ),
        )

    evaluated_tuple = tuple(evaluated)
    return BMACRMCalibrationResult(
        target=phi,
        n_doses=dose_count,
        n_skeletons=model_count,
        halfwidth_grid=_freeze(delta_grid),
        prior_mtds=_freeze_int(mtd_array),
        scenarios=_freeze(scen_array),
        true_mtds=_freeze_int(true_mtd_array),
        candidate_mode=candidate_mode,
        include_intercept=include_intercept,
        criterion=criterion,
        conduct_policy=conduct_policy,
        aggregation=aggregation,
        occam_threshold=threshold_value,
        prior_sd=sd_value,
        safety_cutoff=cutoff,
        cohorts=cohort_count,
        cohort_size=size,
        starting_dose=start_dose,
        trials=trial_count,
        total_candidates=total_candidates,
        evaluated_candidates=evaluated_tuple,
        recommended_index=best_index,
        recommended=evaluated_tuple[best_index],
        max_nonequivalence=max_q,
    )


def save_bmacrm_calibration_report(
    result: BMACRMCalibrationResult,
    path: str | Path,
    *,
    report_format: Literal["json", "html"] | None = None,
) -> Path:
    """Write a BMA-CRM calibration result as a JSON or HTML report."""
    if not isinstance(result, BMACRMCalibrationResult):
        raise TypeError("result must be a BMACRMCalibrationResult")
    destination = Path(path)
    fmt = report_format
    if fmt is None:
        suffix = destination.suffix.lower()
        if suffix == ".json":
            fmt = "json"
        elif suffix in {".html", ".htm"}:
            fmt = "html"
        else:
            raise ValueError(
                "report_format must be 'json' or 'html' when path suffix is not .json/.html"
            )
    if fmt not in {"json", "html"}:
        raise ValueError("report_format must be 'json' or 'html'")
    payload = result.to_json() if fmt == "json" else result.to_html()
    destination.write_text(payload, encoding="utf-8")
    return destination


def load_bmacrm_calibration_json(payload: str | Path) -> BMACRMCalibrationResult:
    """Load an immutable ``BMACRMCalibrationResult`` from JSON text or a file path."""
    if isinstance(payload, Path):
        raw_bytes = payload.read_bytes()
        if len(raw_bytes) > _MAX_REPORT_BYTES:
            raise ValueError("calibration JSON report exceeds size limit")
        text = raw_bytes.decode("utf-8")
    elif isinstance(payload, str):
        if len(payload.encode("utf-8")) > _MAX_REPORT_BYTES:
            raise ValueError("calibration JSON report exceeds size limit")
        text = payload
    else:
        raise TypeError("payload must be a JSON string or pathlib.Path")

    try:
        data = json.loads(text)
    except json.JSONDecodeError as error:
        raise ValueError("invalid calibration JSON payload") from error
    if not isinstance(data, dict) or data.get("schema_version") != _SCHEMA_VERSION:
        raise ValueError(f"expected calibration JSON with schema_version={_SCHEMA_VERSION!r}")

    target = scalar(data["target"], "target")
    n_doses = _int_in_range(data["n_doses"], "n_doses", 2, _MAX_DOSES)
    n_skeletons = _int_in_range(data["n_skeletons"], "n_skeletons", 2, _MAX_MODELS)
    halfwidth_grid = _freeze(
        _raw_numeric(data["halfwidth_grid"], "halfwidth_grid", _MAX_HALFWIDTHS)
    )
    prior_mtds = _freeze_int(np.asarray(data["prior_mtds"], dtype=np.int64))
    scenarios = _freeze(_raw_numeric(data["scenarios"], "scenarios", _MAX_SCENARIOS * _MAX_DOSES))
    true_mtds = _freeze_int(np.asarray(data["true_mtds"], dtype=np.int64))

    candidate_mode = data["candidate_mode"]
    if candidate_mode not in {"distinct_combinations", "distinct_permutations", "cartesian"}:
        raise ValueError("invalid candidate_mode in calibration JSON")
    include_intercept = data["include_intercept"]
    if not isinstance(include_intercept, bool):
        raise ValueError("invalid include_intercept in calibration JSON")
    criterion = data["criterion"]
    if criterion not in {"average_pcs", "minimax_pcs"}:
        raise ValueError("invalid criterion in calibration JSON")
    conduct_policy = data["conduct_policy"]
    if conduct_policy not in {"jasa", "crm_suite"}:
        raise ValueError("invalid conduct_policy in calibration JSON")
    aggregation = data["aggregation"]
    if aggregation not in {"bma", "bms", "occam"}:
        raise ValueError("invalid aggregation in calibration JSON")
    occam_raw = data["occam_threshold"]
    occam_threshold = None if occam_raw is None else scalar(occam_raw, "occam_threshold")

    raw_candidates = data["evaluated_candidates"]
    if not isinstance(raw_candidates, list) or not raw_candidates:
        raise ValueError("calibration JSON must contain evaluated_candidates")
    candidates: list[BMACRMCalibrationCandidate] = []
    for item in raw_candidates:
        if not isinstance(item, dict):
            raise ValueError("invalid candidate entry in calibration JSON")
        candidates.append(
            BMACRMCalibrationCandidate(
                rank=_int_in_range(item["rank"], "rank", 1, _MAX_CANDIDATES),
                halfwidths=_freeze(_raw_numeric(item["halfwidths"], "halfwidths", _MAX_MODELS)),
                prior_mtds=_freeze_int(np.asarray(item["prior_mtds"], dtype=np.int64)),
                skeletons=_freeze(
                    _raw_numeric(item["skeletons"], "skeletons", _MAX_MODELS * _MAX_DOSES)
                ),
                r_squared=_freeze(_raw_numeric(item["r_squared"], "r_squared", _MAX_MODELS)),
                mean_r_squared=scalar(item["mean_r_squared"], "mean_r_squared"),
                nonequivalence=scalar(item["nonequivalence"], "nonequivalence"),
                scenario_pcs=_freeze(
                    _raw_numeric(item["scenario_pcs"], "scenario_pcs", _MAX_SCENARIOS)
                ),
                scenario_pcs_mcse=_freeze(
                    _raw_numeric(item["scenario_pcs_mcse"], "scenario_pcs_mcse", _MAX_SCENARIOS)
                ),
                scenario_early_stop=_freeze(
                    _raw_numeric(item["scenario_early_stop"], "scenario_early_stop", _MAX_SCENARIOS)
                ),
                scenario_mean_patients_mtd=_freeze(
                    _raw_numeric(
                        item["scenario_mean_patients_mtd"],
                        "scenario_mean_patients_mtd",
                        _MAX_SCENARIOS,
                    )
                ),
                scenario_mean_toxicities=_freeze(
                    _raw_numeric(
                        item["scenario_mean_toxicities"],
                        "scenario_mean_toxicities",
                        _MAX_SCENARIOS,
                    )
                ),
                average_pcs=scalar(item["average_pcs"], "average_pcs"),
                average_pcs_mcse=scalar(item["average_pcs_mcse"], "average_pcs_mcse"),
                minimax_pcs=scalar(item["minimax_pcs"], "minimax_pcs"),
                minimax_scenario=_int_in_range(
                    item["minimax_scenario"], "minimax_scenario", 0, _MAX_SCENARIOS - 1
                ),
            )
        )

    evaluated_tuple = tuple(candidates)
    recommended_index = _int_in_range(
        data["recommended_index"], "recommended_index", 0, len(evaluated_tuple) - 1
    )
    return BMACRMCalibrationResult(
        target=target,
        n_doses=n_doses,
        n_skeletons=n_skeletons,
        halfwidth_grid=halfwidth_grid,
        prior_mtds=prior_mtds,
        scenarios=scenarios,
        true_mtds=true_mtds,
        candidate_mode=candidate_mode,
        include_intercept=include_intercept,
        criterion=criterion,
        conduct_policy=conduct_policy,
        aggregation=aggregation,
        occam_threshold=occam_threshold,
        prior_sd=scalar(data["prior_sd"], "prior_sd"),
        safety_cutoff=scalar(data["safety_cutoff"], "safety_cutoff"),
        cohorts=_int_in_range(data["cohorts"], "cohorts", 1, _MAX_PATIENTS),
        cohort_size=_int_in_range(data["cohort_size"], "cohort_size", 1, _MAX_COHORT_SIZE),
        starting_dose=_int_in_range(data["starting_dose"], "starting_dose", 0, n_doses - 1),
        trials=_int_in_range(data["trials"], "trials", 1, _MAX_TRIALS),
        total_candidates=_int_in_range(
            data["total_candidates"], "total_candidates", len(evaluated_tuple), _MAX_CANDIDATES
        ),
        evaluated_candidates=evaluated_tuple,
        recommended_index=recommended_index,
        recommended=evaluated_tuple[recommended_index],
        max_nonequivalence=scalar(data["max_nonequivalence"], "max_nonequivalence"),
    )
