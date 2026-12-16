"""Captured-input BFMonitor studies, CSV boundary tables, and HTML protocol reports.

Supports single-arm phase II binary sequential monitoring using one-sided iMOM
priors calibrated via Morita (2008) ESS (Zhou, Lin, & Lee, 2021; PMC9308506) or
configured with an explicit shape ``k``.

One-sided final-decision audit
------------------------------
BFMonitor offers three monitoring purposes:

- ``"superiority_only"``: stop for superiority if ``BF10 >= gamma_e`` (or ``>``
  when ``strict_thresholds=True``). As documented in BFMonitor Guide V2.0.0.0
  Figure 4, trials crossing the superiority boundary claim efficacy
  (``Pr(claim efficacy) = oc.superiority``); trials reaching ``max_subjects``
  without crossing do not claim efficacy (``oc.inconclusive``).
- ``"futility_only"``: stop for futility if ``BF01 >= gamma_f`` (or ``>``).
  Two final-decision reporting conventions exist and are kept explicit via
  ``final_decision_policy``:
  - ``"three_outcome"`` (default): trials completing ``max_subjects`` without
    stopping for futility are reported as ``inconclusive`` (not stopped for
    futility), with ``Pr(superiority) = 0`` because no superiority threshold
    was tested.
  - ``"complement_efficacy"``: following Zhou et al. (2021) Section 6, trials
    completing ``max_subjects`` without triggering futility stopping are
    reported as claiming efficacy by complement
    (``Pr(final efficacy claim) = 1 - Pr(futility) = oc.inconclusive``), while
    still preserving the underlying three-outcome probabilities.
- ``"both"``: monitor both superiority and futility, always reporting all three
  outcomes (``superiority``, ``futility``, ``inconclusive``), matching Zhou
  et al. (2021) Tables 2 and 3.

Provenance
----------
Saved JSON, CSV, and HTML outputs follow documented Python schemas and do not
claim byte-level parity with native Shiny Word/Excel/PDF templates or native
R random-number streams.
"""

from __future__ import annotations

import csv
import io
import json
import os
import re
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from html import escape
from pathlib import Path
from typing import Literal, cast

import numpy as np

from ._validation import scalar
from .bayes_factor_binary import (
    BayesFactorBinaryDesign,
    BayesFactorBinaryOC,
    BayesFactorBinarySimulation,
    bayes_factor_binary_design,
)
from .bayesian_monitoring import _integer
from .bfmonitor_calibration import (
    IMOMMoritaESS,
    IMOMShapeCalibration,
    RoundingPolicy,
    calibrate_imom_shape,
    imom_morita_ess,
)
from .imom_prior import IMOMBinaryPrior

MonitoringPurpose = Literal["superiority_only", "futility_only", "both"]
FinalDecisionPolicy = Literal["three_outcome", "complement_efficacy"]

_PURPOSES = ("superiority_only", "futility_only", "both")
_FINAL_POLICIES = ("three_outcome", "complement_efficacy")
_ROUNDING_POLICIES = ("none", "nearest_0.01", "nearest_0.05")
_MAX_SCENARIOS = 20
_STUDY_SCHEMA = "mdanderson-stats.bfmonitor-study"
_REPORT_SCHEMA = "mdanderson-stats.bfmonitor-report"
_SCHEMA_VERSION = 1
_QUANTILES = (0.1, 0.25, 0.5, 0.75, 0.9)
_EMBEDDED_STUDY_PATTERN = re.compile(
    r'<script\s+id="bfmonitor-study"\s+type="application/json">(.*?)</script>',
    re.DOTALL,
)


def _label(value: str, name: str, maximum: int) -> str:
    if not isinstance(value, str) or not value or len(value) > maximum:
        raise ValueError(f"{name} must be a nonempty string of at most {maximum} characters")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in value):
        raise ValueError(f"{name} must not contain control characters")
    return value


def _number(value: float) -> str:
    return format(float(value), ".17g")


def _safe_exp(log_value: float) -> float | None:
    if log_value > 709.0:
        return None
    val = float(np.exp(log_value))
    return val if np.isfinite(val) else None


def _write_text_atomic(path: str | Path, content: str) -> Path:
    destination = Path(path)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=destination.parent,
            prefix=f".{destination.name}.",
            suffix=".tmp",
            delete=False,
        ) as stream:
            temporary_path = Path(stream.name)
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_path, destination)
        temporary_path = None
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
    return destination


def _validate_scenarios(scenarios: Sequence[float]) -> tuple[float, ...]:
    if isinstance(scenarios, (str, bytes)):
        raise ValueError("scenarios must be a sequence of response rates in [0, 1]")
    items = tuple(scalar(v, "scenario") for v in scenarios)
    if len(items) > _MAX_SCENARIOS:
        raise ValueError(f"scenarios may contain at most {_MAX_SCENARIOS} response rates")
    if any(not 0.0 <= p <= 1.0 for p in items):
        raise ValueError("scenario response rates must lie in [0, 1]")
    return items


@dataclass(frozen=True)
class BFMonitorStudy:
    """Captured, immutable input specification for a BFMonitor binary design and report.

    Supply exactly one of ``target_ess`` (calibrated via Morita 2008 ESS) or
    ``imom_shape`` (explicit iMOM shape ``k`` with ``nu = 2*k``).
    """

    max_subjects: int
    null_rate: float = 0.2
    alternative_mode: float = 0.4
    purpose: MonitoringPurpose = "superiority_only"
    superiority_bf_cutoff: float | None = None
    futility_bf_cutoff: float | None = None
    min_subjects: int = 10
    cohort_size: int = 5
    target_ess: float | None = None
    imom_shape: float | None = None
    reference_ess: float = 1e-4
    shape_rounding: RoundingPolicy = "none"
    strict_thresholds: bool = False
    final_decision_policy: FinalDecisionPolicy = "three_outcome"
    scenarios: tuple[float, ...] = ()
    n_trials: int = 1000
    seed: int = 1
    title: str = "BFMonitor Phase II Binary Monitoring Protocol"

    def __post_init__(self) -> None:
        max_n = _integer(self.max_subjects, "max_subjects")
        min_n = _integer(self.min_subjects, "min_subjects")
        cohort = _integer(self.cohort_size, "cohort_size")
        if (
            not 1 <= max_n <= 400
            or not 1 <= min_n <= max_n
            or not 1 <= cohort <= max_n
            or max_n % cohort
            or (min_n > cohort and min_n % cohort)
        ):
            raise ValueError(
                "require max_subjects in 1..400, 1<=min_subjects<=max_subjects, "
                "whole cohorts and min_subjects aligned to cohort_size"
            )
        p0 = scalar(self.null_rate, "null_rate")
        mode = scalar(self.alternative_mode, "alternative_mode")
        if not 0.0 < p0 < mode < 1.0:
            raise ValueError("require 0 < null_rate < alternative_mode < 1")

        if self.purpose not in _PURPOSES:
            raise ValueError(f"purpose must be one of {_PURPOSES}")
        if self.final_decision_policy not in _FINAL_POLICIES:
            raise ValueError(f"final_decision_policy must be one of {_FINAL_POLICIES}")
        if self.final_decision_policy == "complement_efficacy" and self.purpose != "futility_only":
            raise ValueError(
                "final_decision_policy='complement_efficacy' is only valid when "
                "purpose='futility_only'"
            )

        sup_bf: float | None = None
        fut_bf: float | None = None
        if self.purpose == "superiority_only":
            if self.superiority_bf_cutoff is None or self.futility_bf_cutoff is not None:
                raise ValueError(
                    "superiority_only requires superiority_bf_cutoff and futility_bf_cutoff=None"
                )
            sup_bf = scalar(self.superiority_bf_cutoff, "superiority_bf_cutoff")
            if sup_bf <= 0.0:
                raise ValueError("superiority_bf_cutoff must be positive")
        elif self.purpose == "futility_only":
            if self.futility_bf_cutoff is None or self.superiority_bf_cutoff is not None:
                raise ValueError(
                    "futility_only requires futility_bf_cutoff and superiority_bf_cutoff=None"
                )
            fut_bf = scalar(self.futility_bf_cutoff, "futility_bf_cutoff")
            if fut_bf <= 0.0:
                raise ValueError("futility_bf_cutoff must be positive")
        else:
            if self.superiority_bf_cutoff is None or self.futility_bf_cutoff is None:
                raise ValueError(
                    "purpose='both' requires both superiority_bf_cutoff and futility_bf_cutoff"
                )
            sup_bf = scalar(self.superiority_bf_cutoff, "superiority_bf_cutoff")
            fut_bf = scalar(self.futility_bf_cutoff, "futility_bf_cutoff")
            if sup_bf <= 0.0 or fut_bf <= 0.0:
                raise ValueError("Bayes factor cutoffs must be positive")
            if sup_bf * fut_bf <= 1.0:
                raise ValueError(
                    "require superiority_bf_cutoff * futility_bf_cutoff > 1 so stopping regions "
                    "do not overlap"
                )

        if (self.target_ess is None) == (self.imom_shape is None):
            raise ValueError("specify exactly one of target_ess or imom_shape")

        ref_ess = scalar(self.reference_ess, "reference_ess")
        if not 0.0 < ref_ess <= 1.0:
            raise ValueError("reference_ess must lie in (0, 1]")

        if self.shape_rounding not in _ROUNDING_POLICIES:
            raise ValueError(f"shape_rounding must be one of {_ROUNDING_POLICIES}")

        target_ess_val: float | None = None
        shape_val: float | None = None
        if self.target_ess is not None:
            target_ess_val = scalar(self.target_ess, "target_ess")
            if target_ess_val <= 0.0:
                raise ValueError("target_ess must be positive")
        else:
            assert self.imom_shape is not None
            shape_val = scalar(self.imom_shape, "imom_shape")
            if not 0.1 <= shape_val <= 100.0:
                raise ValueError("imom_shape must lie in [0.1, 100.0]")
            if self.shape_rounding != "none":
                raise ValueError(
                    "shape_rounding must be 'none' when imom_shape is supplied explicitly"
                )

        if not isinstance(self.strict_thresholds, bool):
            raise ValueError("strict_thresholds must be boolean")

        scenarios_tuple = _validate_scenarios(self.scenarios)
        trials = _integer(self.n_trials, "n_trials")
        seed_val = _integer(self.seed, "seed")
        if not 1 <= trials <= 100_000:
            raise ValueError("n_trials must be in 1..100000")
        if not 0 <= seed_val <= 4_000_000_000:
            raise ValueError("seed must be in 0..4000000000")
        title_str = _label(self.title, "title", 160)

        updates: dict[str, object] = {
            "max_subjects": max_n,
            "null_rate": p0,
            "alternative_mode": mode,
            "superiority_bf_cutoff": sup_bf,
            "futility_bf_cutoff": fut_bf,
            "min_subjects": min_n,
            "cohort_size": cohort,
            "target_ess": target_ess_val,
            "imom_shape": shape_val,
            "reference_ess": ref_ess,
            "scenarios": scenarios_tuple,
            "n_trials": trials,
            "seed": seed_val,
            "title": title_str,
        }
        for name, value in updates.items():
            object.__setattr__(self, name, value)

    def calibrate(self) -> IMOMShapeCalibration | None:
        """Calibrate iMOM shape from ``target_ess``, or return ``None`` if shape is explicit."""
        if self.target_ess is None:
            return None
        return calibrate_imom_shape(
            self.null_rate,
            self.alternative_mode,
            self.target_ess,
            reference_ess=self.reference_ess,
            rounding=self.shape_rounding,
        )

    def design(self) -> BayesFactorBinaryDesign:
        """Build the exact ``BayesFactorBinaryDesign`` for this study."""
        calibration = self.calibrate()
        shape = calibration.shape if calibration is not None else float(self.imom_shape or 1.0)
        inferiority_cutoff = (
            0.0 if self.futility_bf_cutoff is None else 1.0 / (1.0 + self.futility_bf_cutoff)
        )
        superiority_cutoff = (
            1.0
            if self.superiority_bf_cutoff is None
            else self.superiority_bf_cutoff / (1.0 + self.superiority_bf_cutoff)
        )
        return bayes_factor_binary_design(
            self.max_subjects,
            null_rate=self.null_rate,
            alternative_mode=self.alternative_mode,
            inferiority_cutoff=inferiority_cutoff,
            superiority_cutoff=superiority_cutoff,
            min_subjects=self.min_subjects,
            cohort_size=self.cohort_size,
            imom_shape=shape,
            strict_thresholds=self.strict_thresholds,
        )

    def prior_ess(self) -> IMOMMoritaESS:
        """Evaluate Morita (2008) ESS for this study's resolved iMOM prior."""
        calibration = self.calibrate()
        prior = (
            calibration.prior
            if calibration is not None
            else IMOMBinaryPrior(self.null_rate, self.alternative_mode, float(self.imom_shape or 1))
        )
        return imom_morita_ess(prior, reference_ess=self.reference_ess)

    def run(self) -> BFMonitorReport:
        """Calibrate (if configured), compute boundaries, exact OC, and simulation report."""
        calibration = self.calibrate()
        shape = calibration.shape if calibration is not None else float(self.imom_shape or 1.0)
        inferiority_cutoff = (
            0.0 if self.futility_bf_cutoff is None else 1.0 / (1.0 + self.futility_bf_cutoff)
        )
        superiority_cutoff = (
            1.0
            if self.superiority_bf_cutoff is None
            else self.superiority_bf_cutoff / (1.0 + self.superiority_bf_cutoff)
        )
        design = bayes_factor_binary_design(
            self.max_subjects,
            null_rate=self.null_rate,
            alternative_mode=self.alternative_mode,
            inferiority_cutoff=inferiority_cutoff,
            superiority_cutoff=superiority_cutoff,
            min_subjects=self.min_subjects,
            cohort_size=self.cohort_size,
            imom_shape=shape,
            strict_thresholds=self.strict_thresholds,
        )
        ess_info = imom_morita_ess(design.prior, reference_ess=self.reference_ess)
        boundaries = _build_boundary_rows(design, self.purpose)

        exact: BayesFactorBinaryOC | None = None
        simulation: BayesFactorBinarySimulation | None = None
        summaries: list[BFMonitorScenarioSummary] = []

        if self.scenarios:
            rates = np.array(self.scenarios, dtype=np.float64)
            exact = design.operating_characteristics(rates)
            simulation = design.simulate(rates, n_trials=self.n_trials, rng=self.seed)
            exact_quantiles = np.stack(
                [exact.sample_size_quantile(q) for q in _QUANTILES],
                axis=-1,
            )
            q_indices = np.ceil(np.array(_QUANTILES) * self.n_trials).astype(int) - 1
            for i, rate in enumerate(self.scenarios):
                ex_sup = float(exact.superiority[i])
                ex_fut = float(exact.inferiority[i])
                ex_inc = float(exact.inconclusive[i])
                ex_final_eff = (
                    ex_inc
                    if self.purpose == "futility_only"
                    and self.final_decision_policy == "complement_efficacy"
                    else ex_sup
                )

                sim_probs = simulation.decision_probability[i]
                sim_mcse = simulation.monte_carlo_se[i]
                sim_fut = float(sim_probs[0])
                sim_sup = float(sim_probs[1])
                sim_inc = float(sim_probs[2])
                sim_fut_se = float(sim_mcse[0])
                sim_sup_se = float(sim_mcse[1])
                sim_inc_se = float(sim_mcse[2])
                if (
                    self.purpose == "futility_only"
                    and self.final_decision_policy == "complement_efficacy"
                ):
                    sim_final_eff = sim_inc
                    sim_final_eff_se = sim_inc_se
                else:
                    sim_final_eff = sim_sup
                    sim_final_eff_se = sim_sup_se

                sorted_n = np.sort(simulation.sample_size[i])
                sim_q = tuple(int(sorted_n[idx]) for idx in q_indices)
                ex_q = tuple(int(exact_quantiles[i, j]) for j in range(5))
                summaries.append(
                    BFMonitorScenarioSummary(
                        true_rate=float(rate),
                        exact_superiority=ex_sup,
                        exact_futility=ex_fut,
                        exact_inconclusive=ex_inc,
                        exact_final_efficacy_claim=ex_final_eff,
                        exact_expected_sample_size=float(exact.expected_sample_size[i]),
                        exact_sample_size_sd=float(exact.sample_size_sd[i]),
                        exact_sample_size_quantiles=cast(tuple[int, int, int, int, int], ex_q),
                        simulated_superiority=sim_sup,
                        simulated_superiority_mcse=sim_sup_se,
                        simulated_futility=sim_fut,
                        simulated_futility_mcse=sim_fut_se,
                        simulated_inconclusive=sim_inc,
                        simulated_inconclusive_mcse=sim_inc_se,
                        simulated_final_efficacy_claim=sim_final_eff,
                        simulated_final_efficacy_claim_mcse=sim_final_eff_se,
                        simulated_expected_sample_size=float(simulation.expected_sample_size[i]),
                        simulated_sample_size_quantiles=cast(tuple[int, int, int, int, int], sim_q),
                    )
                )

        return BFMonitorReport(
            study=self,
            design=design,
            calibration=calibration,
            prior_ess=ess_info,
            boundaries=boundaries,
            exact=exact,
            simulation=simulation,
            scenario_summaries=tuple(summaries),
        )

    def to_dict(self) -> dict[str, object]:
        """Return a versioned, JSON-serializable dictionary of captured inputs."""
        return {
            "schema": _STUDY_SCHEMA,
            "version": _SCHEMA_VERSION,
            "max_subjects": self.max_subjects,
            "null_rate": self.null_rate,
            "alternative_mode": self.alternative_mode,
            "purpose": self.purpose,
            "superiority_bf_cutoff": self.superiority_bf_cutoff,
            "futility_bf_cutoff": self.futility_bf_cutoff,
            "min_subjects": self.min_subjects,
            "cohort_size": self.cohort_size,
            "target_ess": self.target_ess,
            "imom_shape": self.imom_shape,
            "reference_ess": self.reference_ess,
            "shape_rounding": self.shape_rounding,
            "strict_thresholds": self.strict_thresholds,
            "final_decision_policy": self.final_decision_policy,
            "scenarios": list(self.scenarios),
            "n_trials": self.n_trials,
            "seed": self.seed,
            "title": self.title,
        }

    def to_json(self) -> str:
        """Serialize captured study inputs as strict UTF-8 JSON (no NaN/Infinity)."""
        return json.dumps(self.to_dict(), indent=2, allow_nan=False) + "\n"

    def write_json(self, path: str | Path) -> Path:
        """Atomically write captured study inputs as UTF-8 JSON."""
        return _write_text_atomic(path, self.to_json())


@dataclass(frozen=True)
class BFMonitorBoundaryRow:
    """Inclusive stopping boundary row at one interim or final look."""

    patients: int
    futility_max_responses: int | None
    superiority_min_responses: int | None
    continue_range: str
    futility_log_bf01_at_boundary: float | None
    futility_bf01_at_boundary: float | None
    superiority_log_bf10_at_boundary: float | None
    superiority_bf10_at_boundary: float | None


@dataclass(frozen=True)
class BFMonitorScenarioSummary:
    """Exact and Monte Carlo operating characteristics for one true response rate."""

    true_rate: float
    exact_superiority: float
    exact_futility: float
    exact_inconclusive: float
    exact_final_efficacy_claim: float
    exact_expected_sample_size: float
    exact_sample_size_sd: float
    exact_sample_size_quantiles: tuple[int, int, int, int, int]
    simulated_superiority: float
    simulated_superiority_mcse: float
    simulated_futility: float
    simulated_futility_mcse: float
    simulated_inconclusive: float
    simulated_inconclusive_mcse: float
    simulated_final_efficacy_claim: float
    simulated_final_efficacy_claim_mcse: float
    simulated_expected_sample_size: float
    simulated_sample_size_quantiles: tuple[int, int, int, int, int]


def _build_boundary_rows(
    design: BayesFactorBinaryDesign, purpose: MonitoringPurpose
) -> tuple[BFMonitorBoundaryRow, ...]:
    rows: list[BFMonitorBoundaryRow] = []
    for n_raw, lo_raw, hi_raw in zip(
        design.looks, design.inferiority_max, design.superiority_min, strict=True
    ):
        n = int(n_raw)
        lo = int(lo_raw)
        hi = int(hi_raw)
        fut_max = lo if (purpose != "superiority_only" and lo >= 0) else None
        sup_min = hi if (purpose != "futility_only" and hi <= n) else None

        low_cont = 0 if fut_max is None else fut_max + 1
        high_cont = n if sup_min is None else sup_min - 1
        continue_text = "none" if low_cont > high_cont else f"{low_cont}-{high_cont}"

        fut_log_bf01 = float(-design.log_bayes_factor[n, fut_max]) if fut_max is not None else None
        fut_bf01 = _safe_exp(fut_log_bf01) if fut_log_bf01 is not None else None
        sup_log_bf10 = float(design.log_bayes_factor[n, sup_min]) if sup_min is not None else None
        sup_bf10 = _safe_exp(sup_log_bf10) if sup_log_bf10 is not None else None

        rows.append(
            BFMonitorBoundaryRow(
                patients=n,
                futility_max_responses=fut_max,
                superiority_min_responses=sup_min,
                continue_range=continue_text,
                futility_log_bf01_at_boundary=fut_log_bf01,
                futility_bf01_at_boundary=fut_bf01,
                superiority_log_bf10_at_boundary=sup_log_bf10,
                superiority_bf10_at_boundary=sup_bf10,
            )
        )
    return tuple(rows)


def _html_table(caption: str, headers: Sequence[str], rows: Sequence[Sequence[object]]) -> str:
    head = "".join(f'<th scope="col">{escape(str(h))}</th>' for h in headers)
    body = "\n".join(
        "<tr>" + "".join(f"<td>{escape(str(cell))}</td>" for cell in row) + "</tr>" for row in rows
    )
    return (
        f"<table><caption>{escape(caption)}</caption>"
        f"<thead><tr>{head}</tr></thead><tbody>\n{body}\n</tbody></table>"
    )


@dataclass(frozen=True)
class BFMonitorReport:
    """Immutable BFMonitor protocol, boundary, and operating-characteristic report."""

    study: BFMonitorStudy
    design: BayesFactorBinaryDesign
    calibration: IMOMShapeCalibration | None
    prior_ess: IMOMMoritaESS
    boundaries: tuple[BFMonitorBoundaryRow, ...]
    exact: BayesFactorBinaryOC | None
    simulation: BayesFactorBinarySimulation | None
    scenario_summaries: tuple[BFMonitorScenarioSummary, ...]

    def to_dict(self) -> dict[str, object]:
        """Return a versioned, JSON-serializable report snapshot with captured inputs."""
        prior = self.design.prior
        calibration_dict: dict[str, object] | None = None
        if self.calibration is not None:
            calibration_dict = {
                "target_ess": self.calibration.target_ess,
                "reference_ess": self.calibration.reference_ess,
                "rounding": self.calibration.rounding,
                "exact_shape": self.calibration.exact_shape,
                "exact_ess": self.calibration.exact_ess,
                "shape": self.calibration.shape,
                "nu": self.calibration.nu,
                "tau": self.calibration.tau,
                "achieved_ess": self.calibration.ess,
                "prior_mean": self.calibration.prior_mean,
            }
        return {
            "schema": _REPORT_SCHEMA,
            "version": _SCHEMA_VERSION,
            "input_study": self.study.to_dict(),
            "prior": {
                "null_rate": prior.null_rate,
                "mode": prior.mode,
                "shape": prior.shape,
                "k": prior.shape,
                "nu": 2.0 * prior.shape,
                "tau": prior.tau,
                "prior_mean": self.prior_ess.prior_mean,
                "reference_ess": self.prior_ess.reference_ess,
                "morita_ess": self.prior_ess.ess,
                "nearest_integer_ess": self.prior_ess.nearest_integer_ess,
                "prior_information": self.prior_ess.prior_information,
                "reference_information": self.prior_ess.reference_information,
                "fisher_information": self.prior_ess.fisher_information,
            },
            "calibration": calibration_dict,
            "boundaries": [
                {
                    "patients": row.patients,
                    "futility_max_responses": row.futility_max_responses,
                    "superiority_min_responses": row.superiority_min_responses,
                    "continue_range": row.continue_range,
                    "futility_log_bf01_at_boundary": row.futility_log_bf01_at_boundary,
                    "futility_bf01_at_boundary": row.futility_bf01_at_boundary,
                    "superiority_log_bf10_at_boundary": row.superiority_log_bf10_at_boundary,
                    "superiority_bf10_at_boundary": row.superiority_bf10_at_boundary,
                }
                for row in self.boundaries
            ],
            "scenario_summaries": [
                {
                    "true_rate": row.true_rate,
                    "exact_superiority": row.exact_superiority,
                    "exact_futility": row.exact_futility,
                    "exact_inconclusive": row.exact_inconclusive,
                    "exact_final_efficacy_claim": row.exact_final_efficacy_claim,
                    "exact_expected_sample_size": row.exact_expected_sample_size,
                    "exact_sample_size_sd": row.exact_sample_size_sd,
                    "exact_sample_size_quantiles": list(row.exact_sample_size_quantiles),
                    "simulated_superiority": row.simulated_superiority,
                    "simulated_superiority_mcse": row.simulated_superiority_mcse,
                    "simulated_futility": row.simulated_futility,
                    "simulated_futility_mcse": row.simulated_futility_mcse,
                    "simulated_inconclusive": row.simulated_inconclusive,
                    "simulated_inconclusive_mcse": row.simulated_inconclusive_mcse,
                    "simulated_final_efficacy_claim": row.simulated_final_efficacy_claim,
                    "simulated_final_efficacy_claim_mcse": row.simulated_final_efficacy_claim_mcse,
                    "simulated_expected_sample_size": row.simulated_expected_sample_size,
                    "simulated_sample_size_quantiles": list(row.simulated_sample_size_quantiles),
                }
                for row in self.scenario_summaries
            ],
            "provenance": {
                "implementation": "mdanderson-stats independent Python implementation",
                "morita_ess_source": (
                    "Zhou, Lin, & Lee (2021) Section 3.4 (PMC9308506); "
                    "Morita, Thall, & Mueller (2008)"
                ),
                "live_app_v2_0_1_0_k_rounding_unverified": True,
                "native_rng_or_report_byte_identity": False,
                "clinical_validation": False,
            },
        }

    def to_json(self) -> str:
        """Serialize the full report (with captured inputs) as strict UTF-8 JSON."""
        return json.dumps(self.to_dict(), indent=2, allow_nan=False) + "\n"

    def write_json(self, path: str | Path) -> Path:
        """Atomically write the full report JSON to disk."""
        return _write_text_atomic(path, self.to_json())

    def boundary_csv(self) -> str:
        """Render the stopping boundary table as RFC-4180 CSV (LF line endings)."""
        stream = io.StringIO()
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(
            [
                "patients",
                "futility_max_responses",
                "continue_responses",
                "superiority_min_responses",
                "futility_bf01_at_boundary",
                "superiority_bf10_at_boundary",
            ]
        )
        for row in self.boundaries:
            writer.writerow(
                [
                    row.patients,
                    "" if row.futility_max_responses is None else row.futility_max_responses,
                    row.continue_range,
                    "" if row.superiority_min_responses is None else row.superiority_min_responses,
                    ""
                    if row.futility_bf01_at_boundary is None
                    else _number(row.futility_bf01_at_boundary),
                    ""
                    if row.superiority_bf10_at_boundary is None
                    else _number(row.superiority_bf10_at_boundary),
                ]
            )
        return stream.getvalue()

    def write_boundary_csv(self, path: str | Path) -> Path:
        """Atomically write the stopping boundary CSV table to disk."""
        return _write_text_atomic(path, self.boundary_csv())

    def to_html(self) -> str:
        """Render a self-contained HTML protocol, boundary, and simulation report."""
        study = self.study
        design = self.design
        prior = design.prior
        cmp_symbol = ">" if study.strict_thresholds else ">="

        rule_descriptions: list[str] = []
        if study.superiority_bf_cutoff is not None:
            rule_descriptions.append(
                f"stop for superiority if BF10 {cmp_symbol} {_number(study.superiority_bf_cutoff)}"
            )
        if study.futility_bf_cutoff is not None:
            rule_descriptions.append(
                f"stop for futility if BF01 {cmp_symbol} {_number(study.futility_bf_cutoff)}"
            )
        rule_text = "; ".join(rule_descriptions)

        if study.purpose == "superiority_only":
            final_policy_text = (
                "Superiority-only monitoring: trials crossing the superiority boundary at any "
                "interim or final look claim efficacy; trials reaching maximum enrollment without "
                "crossing do not claim efficacy (reported as inconclusive / no efficacy claim, "
                "matching BFMonitor Guide V2.0.0.0 Figure 4)."
            )
        elif study.purpose == "futility_only":
            if study.final_decision_policy == "complement_efficacy":
                final_policy_text = (
                    "Futility-only monitoring with complement_efficacy policy (Zhou et al. 2021 "
                    "Section 6): trials crossing the futility boundary stop for futility; trials "
                    "completing maximum enrollment without triggering futility are reported as "
                    "claiming efficacy by complement (1 - P(futility)), alongside the underlying "
                    "three-outcome breakdown."
                )
            else:
                final_policy_text = (
                    "Futility-only monitoring with three_outcome policy: trials crossing the "
                    "futility boundary stop for futility; trials completing maximum enrollment "
                    "without stopping for futility are reported as inconclusive (not stopped for "
                    "futility), with P(superiority) = 0 because no superiority BF10 threshold "
                    "was tested."
                )
        else:
            final_policy_text = (
                "Joint superiority and futility monitoring: trials may stop early or at maximum "
                "enrollment for superiority or futility; unresolved trials at maximum enrollment "
                "are reported as inconclusive (matching Zhou et al. 2021 Tables 2 and 3)."
            )

        settings_rows: list[tuple[str, str]] = [
            ("Implementation", "mdanderson-stats independent Python implementation"),
            ("Monitoring purpose", study.purpose),
            ("Final-decision policy", study.final_decision_policy),
            ("Null hypothesis (H0: p = p0)", _number(study.null_rate)),
            ("Alternative prior mode (H1: p > p0)", _number(study.alternative_mode)),
            (
                "Prior specification",
                (
                    f"Calibrated from target Morita ESS = {_number(study.target_ess)} "
                    f"(reference_ess = {_number(study.reference_ess)}, "
                    f"rounding = {study.shape_rounding})"
                    if study.target_ess is not None
                    else (
                        f"Explicit shape k = {_number(prior.shape)} "
                        f"(reference_ess = {_number(study.reference_ess)})"
                    )
                ),
            ),
            (
                "Resolved iMOM prior",
                f"k = {_number(prior.shape)}, nu = {_number(2.0 * prior.shape)}, "
                f"tau = {_number(prior.tau)} (normalized on ({_number(prior.null_rate)}, 1))",
            ),
            ("Prior mean E_pi[p]", _number(self.prior_ess.prior_mean)),
            ("Achieved Morita ESS (continuous)", _number(self.prior_ess.ess)),
            ("Achieved Morita ESS (nearest integer)", str(self.prior_ess.nearest_integer_ess)),
        ]
        if self.calibration is not None:
            settings_rows.append(
                (
                    "Unrounded calibrated shape k*",
                    f"{_number(self.calibration.exact_shape)} "
                    f"(ESS = {_number(self.calibration.exact_ess)})",
                )
            )
        settings_rows.extend(
            [
                ("Stopping rule", rule_text),
                ("Minimum patients (first look)", str(study.min_subjects)),
                ("Cohort size", str(study.cohort_size)),
                ("Maximum patients", str(study.max_subjects)),
                ("Analysis sample sizes", ", ".join(str(int(n)) for n in design.looks)),
                ("Simulation trials per scenario", str(study.n_trials)),
                ("Simulation seed (NumPy PCG64)", str(study.seed)),
            ]
        )

        boundary_table_rows: list[list[object]] = []
        for row in self.boundaries:
            fut_cell = (
                "disabled"
                if study.purpose == "superiority_only"
                else (
                    "none"
                    if row.futility_max_responses is None
                    else f"0-{row.futility_max_responses}"
                )
            )
            sup_cell = (
                "disabled"
                if study.purpose == "futility_only"
                else (
                    "none"
                    if row.superiority_min_responses is None
                    else f"{row.superiority_min_responses}-{row.patients}"
                )
            )
            fut_bf_cell = (
                ""
                if row.futility_bf01_at_boundary is None
                else format(row.futility_bf01_at_boundary, ".6g")
            )
            sup_bf_cell = (
                ""
                if row.superiority_bf10_at_boundary is None
                else format(row.superiority_bf10_at_boundary, ".6g")
            )
            boundary_table_rows.append(
                [row.patients, fut_cell, row.continue_range, sup_cell, fut_bf_cell, sup_bf_cell]
            )

        sections = [
            "<!doctype html>",
            '<html lang="en"><head><meta charset="utf-8">',
            f"<title>{escape(study.title)}</title>",
            "<style>"
            "body{font:16px/1.5 system-ui,sans-serif;max-width:1150px;margin:2em auto;"
            "padding:0 1em;color:#202124}"
            "table{border-collapse:collapse;margin:1em 0 2em;width:100%}"
            "th,td{border:1px solid #b8bec5;padding:.45em .65em;text-align:left}"
            "thead th{background:#f1f3f4}"
            "caption{text-align:left;font-weight:700;margin-bottom:.5em}"
            ".note{background:#f8f9fa;border-left:4px solid #5f6368;padding:.75em 1em;margin:1em 0}"
            "</style></head><body>",
            f"<h1>{escape(study.title)}</h1>",
            "<section><h2>Protocol design summary</h2>",
            f"<p>Single-arm phase II binary outcome trial testing point null "
            f"H0: p = {_number(study.null_rate)} against one-sided alternative "
            f"H1: p &gt; {_number(study.null_rate)} under a normalized inverse-moment (iMOM) "
            f"prior on ({_number(study.null_rate)}, 1) with mode {_number(study.alternative_mode)} "
            f"(k = {_number(prior.shape)}, nu = {_number(2.0 * prior.shape)}, "
            f"tau = {_number(prior.tau)}, prior mean = {_number(self.prior_ess.prior_mean)}, "
            f"Morita ESS = {_number(self.prior_ess.ess)} using Beta reference pseudo-count "
            f"{_number(study.reference_ess)}). Up to {study.max_subjects} patients are monitored "
            f"starting at {study.min_subjects} patients and every {study.cohort_size} additional "
            f"patients thereafter: {escape(rule_text)}.</p>",
            f"<p>{escape(final_policy_text)}</p>",
            _html_table(
                "Captured design and calibration parameters", ["Parameter", "Value"], settings_rows
            ),
            "</section>",
            "<section><h2>Stopping boundaries</h2>",
            _html_table(
                "Inclusive response-count stopping boundaries by enrolled sample size",
                [
                    "Patients",
                    "Stop for futility",
                    "Continue / final inconclusive",
                    "Stop for superiority",
                    "Boundary BF01",
                    "Boundary BF10",
                ],
                boundary_table_rows,
            ),
            "</section>",
        ]

        if self.scenario_summaries:
            eff_col = (
                "P(final efficacy claim; complement)"
                if study.purpose == "futility_only"
                and study.final_decision_policy == "complement_efficacy"
                else "P(claim efficacy)"
            )
            exact_headers = [
                "Scenario",
                "True rate",
                eff_col,
                "P(superiority)",
                "P(futility)",
                "P(inconclusive)",
                "Mean N (SD)",
                "N quantiles (10%, 25%, 50%, 75%, 90%)",
            ]
            exact_rows = [
                [
                    idx,
                    _number(s.true_rate),
                    _number(s.exact_final_efficacy_claim),
                    _number(s.exact_superiority),
                    _number(s.exact_futility),
                    _number(s.exact_inconclusive),
                    f"{_number(s.exact_expected_sample_size)} ({_number(s.exact_sample_size_sd)})",
                    ", ".join(str(q) for q in s.exact_sample_size_quantiles),
                ]
                for idx, s in enumerate(self.scenario_summaries, start=1)
            ]
            sim_headers = [
                "Scenario",
                "True rate",
                f"{eff_col} (MCSE)",
                "P(superiority) (MCSE)",
                "P(futility) (MCSE)",
                "P(inconclusive) (MCSE)",
                "Mean N",
                "N quantiles (10%, 25%, 50%, 75%, 90%)",
            ]
            sim_rows = [
                [
                    idx,
                    _number(s.true_rate),
                    f"{_number(s.simulated_final_efficacy_claim)} "
                    f"({_number(s.simulated_final_efficacy_claim_mcse)})",
                    f"{_number(s.simulated_superiority)} ({_number(s.simulated_superiority_mcse)})",
                    f"{_number(s.simulated_futility)} ({_number(s.simulated_futility_mcse)})",
                    f"{_number(s.simulated_inconclusive)} "
                    f"({_number(s.simulated_inconclusive_mcse)})",
                    _number(s.simulated_expected_sample_size),
                    ", ".join(str(q) for q in s.simulated_sample_size_quantiles),
                ]
                for idx, s in enumerate(self.scenario_summaries, start=1)
            ]
            sections.extend(
                [
                    "<section><h2>Operating characteristics</h2>",
                    _html_table("Exact operating characteristics", exact_headers, exact_rows),
                    _html_table(
                        f"Monte Carlo operating characteristics ({study.n_trials} trials/scenario, "
                        f"seed {study.seed})",
                        sim_headers,
                        sim_rows,
                    ),
                    "</section>",
                ]
            )

        captured_json = study.to_json().strip().replace("<", "\\u003c")
        sections.extend(
            [
                '<div class="note"><p><strong>Provenance and scope.</strong> '
                "Morita (2008) ESS calibration follows Zhou, Lin, &amp; Lee (2021) Section 3.4 "
                "(PMC9308506; reference Beta pseudo-count 1e-4). With 0.01 rounding, this "
                "reproduces both Zhou et al. Table 1 benchmarks (ESS=5 -&gt; k=1.24, nu=2.48, "
                "tau=0.0526; ESS=20 -&gt; k=2.04, nu=4.08, tau=0.0445). The live BFMonitor Shiny "
                "app (V2.0.1.0) displays k=1.25 at ESS=5 via an unverified native convention kept "
                "separate here. Simulation uses NumPy PCG64 and does not reproduce native R random "
                "streams; this HTML document is a documented Python protocol snapshot, not a "
                "claim of native Shiny Word/Excel/PDF template byte parity or clinical validation."
                "</p></div>",
                f'<script id="bfmonitor-study" type="application/json">{captured_json}</script>',
                "</body></html>\n",
            ]
        )
        return "\n".join(sections)

    def write_html(self, path: str | Path) -> Path:
        """Atomically write the self-contained HTML protocol report to disk."""
        return _write_text_atomic(path, self.to_html())


def bfmonitor_report(study: BFMonitorStudy) -> BFMonitorReport:
    """Run a ``BFMonitorStudy`` and return its immutable ``BFMonitorReport``."""
    if not isinstance(study, BFMonitorStudy):
        raise ValueError("study must be a BFMonitorStudy")
    return study.run()


def _parse_study_dict(payload: object) -> BFMonitorStudy:
    if not isinstance(payload, dict):
        raise ValueError("BFMonitor JSON payload must be an object")
    schema = payload.get("schema")
    version = payload.get("version")
    if schema == _REPORT_SCHEMA:
        if version != _SCHEMA_VERSION:
            raise ValueError(f"unsupported BFMonitor report schema version: {version!r}")
        payload = payload.get("input_study")
        if not isinstance(payload, dict):
            raise ValueError("BFMonitor report JSON is missing input_study object")
        schema = payload.get("schema")
        version = payload.get("version")

    if schema != _STUDY_SCHEMA or version != _SCHEMA_VERSION:
        raise ValueError(
            f"expected schema={_STUDY_SCHEMA!r} version={_SCHEMA_VERSION}, "
            f"got schema={schema!r} version={version!r}"
        )

    expected_keys = {
        "schema",
        "version",
        "max_subjects",
        "null_rate",
        "alternative_mode",
        "purpose",
        "superiority_bf_cutoff",
        "futility_bf_cutoff",
        "min_subjects",
        "cohort_size",
        "target_ess",
        "imom_shape",
        "reference_ess",
        "shape_rounding",
        "strict_thresholds",
        "final_decision_policy",
        "scenarios",
        "n_trials",
        "seed",
        "title",
    }
    actual_keys = set(payload.keys())
    if actual_keys != expected_keys:
        missing = sorted(expected_keys - actual_keys)
        extra = sorted(actual_keys - expected_keys)
        raise ValueError(f"invalid BFMonitor study keys; missing={missing}, extra={extra}")

    raw_scenarios = payload["scenarios"]
    if not isinstance(raw_scenarios, list):
        raise ValueError("scenarios must be a JSON array")

    return BFMonitorStudy(
        max_subjects=payload["max_subjects"],
        null_rate=payload["null_rate"],
        alternative_mode=payload["alternative_mode"],
        purpose=payload["purpose"],
        superiority_bf_cutoff=payload["superiority_bf_cutoff"],
        futility_bf_cutoff=payload["futility_bf_cutoff"],
        min_subjects=payload["min_subjects"],
        cohort_size=payload["cohort_size"],
        target_ess=payload["target_ess"],
        imom_shape=payload["imom_shape"],
        reference_ess=payload["reference_ess"],
        shape_rounding=payload["shape_rounding"],
        strict_thresholds=payload["strict_thresholds"],
        final_decision_policy=payload["final_decision_policy"],
        scenarios=tuple(raw_scenarios),
        n_trials=payload["n_trials"],
        seed=payload["seed"],
        title=payload["title"],
    )


def read_bfmonitor_study(text: str) -> BFMonitorStudy:
    """Parse a saved ``BFMonitorStudy`` (or ``BFMonitorReport``) JSON string."""
    if not isinstance(text, str):
        raise ValueError("text must be a JSON string")
    try:
        payload = json.loads(
            text,
            parse_constant=lambda token: (_ for _ in ()).throw(
                ValueError(f"non-finite JSON constant not allowed: {token}")
            ),
        )
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid BFMonitor JSON: {exc}") from exc
    return _parse_study_dict(payload)


def load_bfmonitor_study(path: str | Path) -> BFMonitorStudy:
    """Load a saved ``BFMonitorStudy`` (or ``BFMonitorReport``) JSON file from disk."""
    return read_bfmonitor_study(Path(path).read_text(encoding="utf-8"))


def read_bfmonitor_study_from_html(html_text: str) -> BFMonitorStudy:
    """Recover the captured ``BFMonitorStudy`` embedded inside a saved HTML report."""
    if not isinstance(html_text, str):
        raise ValueError("html_text must be a string")
    match = _EMBEDDED_STUDY_PATTERN.search(html_text)
    if match is None:
        raise ValueError("HTML does not contain an embedded bfmonitor-study JSON block")
    return read_bfmonitor_study(match.group(1))
