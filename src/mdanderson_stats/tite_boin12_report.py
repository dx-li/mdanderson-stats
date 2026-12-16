"""Captured-input saved JSON and HTML reports for TITE-BOIN12 AL and BDA workflows."""

from __future__ import annotations

import json
import math
import os
import tempfile
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from html import escape
from pathlib import Path
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike

from ._validation import FloatArray, finite, scalar
from .boin import BOINDesign, _owned
from .boin12 import BOIN12Design
from .tite_boin12_bda import _prior as _bda_prior
from .tite_boin12_simulation import (
    _MAX_BDA_FIT_WORK,
    _MAX_BDA_RETAINED_VALUES,
    _MAX_TRIALS,
    _MAX_WORK,
    simulate_tite_boin12,
)

_MAX_SCENARIOS = 20
_MAX_DOSES = 100
_MAX_PLANNED_PATIENTS = 200
_MAX_TRIAL_DOSE_CELLS = 1_000_000
_MAX_AGGREGATE_PATIENT_REPS = 2_000_000
_MAX_AGGREGATE_WORK = 200_000_000
_MAX_REPORT_CHARS = 4_000_000


def _label(value: object, name: str, limit: int = 120) -> str:
    if not isinstance(value, str) or not value.strip() or len(value) > limit:
        raise ValueError(f"{name} must be a nonempty string of at most {limit} characters")
    if any(ord(char) < 32 or ord(char) == 127 for char in value):
        raise ValueError(f"{name} must not contain control characters")
    return value


def _integer(value: object, name: str, lower: int, upper: int) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer in [{lower},{upper}]")
    result = int(value)
    if not lower <= result <= upper:
        raise ValueError(f"{name} must be an integer in [{lower},{upper}]")
    return result


def _json_number(value: float) -> float | None:
    numeric = float(value)
    return numeric if math.isfinite(numeric) else None


def _write_atomic(path: str | Path, content: str) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            dir=destination.parent,
            prefix=f".{destination.name}.",
            suffix=".tmp",
            delete=False,
        ) as stream:
            temporary = stream.name
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, destination)
    except BaseException:
        if temporary is not None:
            try:
                os.unlink(temporary)
            except FileNotFoundError:
                pass
        raise
    return destination


def _scenario_grid(value: ArrayLike) -> tuple[tuple[float, ...], ...]:
    if isinstance(value, np.ndarray):
        if value.ndim != 2 or value.shape[1:] != (4,) or not 1 <= value.shape[0] <= _MAX_DOSES:
            raise ValueError("joint_probability must have shape (1..100 doses, 4 outcomes)")
        if value.dtype.kind not in "fiu":
            raise ValueError("joint_probability must contain real probabilities")
    elif isinstance(value, (list, tuple)):
        if not 1 <= len(value) <= _MAX_DOSES or any(
            not isinstance(row, (tuple, list, np.ndarray))
            or len(row) != 4
            or any(
                isinstance(item, (tuple, list, np.ndarray, bool, np.bool_, complex)) for item in row
            )
            for row in value
        ):
            raise ValueError("joint_probability must have shape (1..100 doses, 4 outcomes)")
    else:
        raise ValueError("joint_probability must be a bounded two-dimensional probability table")
    grid = finite(value, "joint_probability")
    if grid.ndim != 2 or grid.shape[1] != 4 or np.any(grid < 0.0):
        raise ValueError("joint_probability must be nonnegative with four outcome columns")
    totals = grid.sum(axis=1)
    if np.any(np.abs(totals - 1.0) > 1e-12):
        raise ValueError("each joint_probability row must sum to one")
    normalized = grid / totals[:, None]
    return tuple(tuple(float(x) for x in row) for row in normalized)


def _capture_design(design: BOIN12Design) -> BOIN12Design:
    if not isinstance(design, BOIN12Design):
        raise ValueError("design must be a BOIN12Design")
    for name in ("toxicity_limit", "efficacy_limit", "toxicity_cutoff", "efficacy_cutoff"):
        value = getattr(design, name)
        if isinstance(value, (bool, np.bool_)):
            raise ValueError(f"design.{name} must be a finite real scalar")
        scalar(value, f"design.{name}")
    if not 0.05 <= design.toxicity_limit <= 0.6 or not 0 < design.efficacy_limit < 1:
        raise ValueError("design limits are outside their supported ranges")
    if not 0 < design.toxicity_cutoff < 1 or not 0 < design.efficacy_cutoff < 1:
        raise ValueError("design cutoffs must lie in (0,1)")
    if (
        isinstance(design.exploration_patients, (bool, np.bool_))
        or not isinstance(design.exploration_patients, (int, np.integer))
        or design.exploration_patients < 0
    ):
        raise ValueError("design.exploration_patients must be a nonnegative integer")
    if (
        isinstance(design.stay_patients, (bool, np.bool_))
        or not isinstance(design.stay_patients, (int, np.integer))
        or design.stay_patients < 0
    ):
        raise ValueError("design.stay_patients must be a nonnegative integer")
    if design.early_stop_patients is not None and (
        isinstance(design.early_stop_patients, (bool, np.bool_))
        or not isinstance(design.early_stop_patients, (int, np.integer))
        or design.early_stop_patients <= 0
    ):
        raise ValueError("design.early_stop_patients must be a positive integer or None")
    if len(design.utilities) != 4 or any(
        isinstance(value, (bool, np.bool_)) for value in design.utilities
    ):
        raise ValueError("design.utilities must contain four real utility scores")
    for index, value in enumerate(design.utilities):
        scalar(value, f"design.utilities[{index}]")
    snapshot = BOIN12Design(
        toxicity_limit=design.toxicity_limit,
        efficacy_limit=design.efficacy_limit,
        utilities=(
            float(design.utilities[0]),
            float(design.utilities[1]),
            float(design.utilities[2]),
            float(design.utilities[3]),
        ),
        toxicity_cutoff=scalar(design.toxicity_cutoff, "design.toxicity_cutoff"),
        efficacy_cutoff=scalar(design.efficacy_cutoff, "design.efficacy_cutoff"),
        exploration_patients=design.exploration_patients,
        stay_patients=design.stay_patients,
        early_stop_patients=design.early_stop_patients,
    )
    if not isinstance(design._boin, BOINDesign):
        raise ValueError("design contains inconsistent BOIN movement boundaries")
    for name in ("target", "escalation_boundary", "deescalation_boundary"):
        actual = float(getattr(design._boin, name))
        expected = float(getattr(snapshot._boin, name))
        if not np.isfinite(actual) or abs(actual - expected) > 64 * np.finfo(float).eps * abs(
            expected
        ):
            raise ValueError("design contains inconsistent BOIN movement boundaries")
    return snapshot


@dataclass(frozen=True, slots=True)
class TITEBOIN12ReportScenario:
    """Immutable dose-by-joint-outcome truth for one TITE-BOIN12 scenario.

    Outcome columns follow BOIN12 order: ``(noT/E, noT/noE, T/E, T/noE)``.
    """

    label: str
    joint_probability: ArrayLike
    _grid: tuple[tuple[float, ...], ...] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        label = _label(self.label, "scenario label")
        grid = _scenario_grid(self.joint_probability)
        object.__setattr__(self, "label", label)
        object.__setattr__(self, "joint_probability", _owned(grid))
        object.__setattr__(self, "_grid", grid)


@dataclass(frozen=True, slots=True)
class TITEBOIN12ScenarioSummary:
    """Compact immutable operating-characteristic summary for one scenario."""

    label: str
    scenario_seed: int
    joint_probability: tuple[tuple[float, ...], ...]
    true_toxicity: tuple[float, ...]
    true_efficacy: tuple[float, ...]
    expected_utility: tuple[float, ...]
    selection_probability: tuple[float, ...]
    selection_mcse: tuple[float, ...]
    mean_patients: tuple[float, ...]
    patients_mcse: tuple[float, ...]
    mean_toxicities: tuple[float, ...]
    toxicities_mcse: tuple[float, ...]
    mean_efficacies: tuple[float, ...]
    efficacies_mcse: tuple[float, ...]
    mean_duration: float
    duration_mcse: float
    mean_accrual_stop_time: float
    accrual_stop_time_mcse: float
    early_stop_probability: float
    early_stop_mcse: float
    stop_reason_frequency: tuple[tuple[str, float], ...]


@dataclass(frozen=True, slots=True)
class TITEBOIN12Report:
    """Captured TITE-BOIN12 AL/BDA design inputs and compact simulation summaries."""

    title: str
    design: BOIN12Design
    scenarios: tuple[TITEBOIN12ScenarioSummary, ...]
    method: Literal["al", "bda"]
    accrual_rate: float
    toxicity_window: float
    efficacy_window: float
    time_unit: str
    cohorts: int
    cohort_size: int
    trials: int
    start_dose: int
    arrival: Literal["fixed", "exponential"]
    event_time_policy: Literal["uniform"]
    decision_lag: float
    max_pending_toxicity: float
    max_pending_efficacy: float
    run_in_3plus3: bool
    prior_concentrations: FloatArray | None
    draws: int | None
    warmup: int | None
    chains: int | None
    bda_max_work: int
    max_work: int
    seed: int
    rng_convention: str
    inputs_json: str

    def to_json(self) -> str:
        """Render captured inputs and compact scenario summaries as strict JSON."""
        payload = {
            "format_version": 1,
            "title": self.title,
            "inputs": json.loads(self.inputs_json),
            "scenarios": [
                {
                    "label": sc.label,
                    "scenario_seed": sc.scenario_seed,
                    "joint_probability": [list(row) for row in sc.joint_probability],
                    "true_toxicity": list(sc.true_toxicity),
                    "true_efficacy": list(sc.true_efficacy),
                    "expected_utility": list(sc.expected_utility),
                    "selection_probability": list(sc.selection_probability),
                    "selection_mcse": [_json_number(x) for x in sc.selection_mcse],
                    "mean_patients": list(sc.mean_patients),
                    "patients_mcse": [_json_number(x) for x in sc.patients_mcse],
                    "mean_toxicities": list(sc.mean_toxicities),
                    "toxicities_mcse": [_json_number(x) for x in sc.toxicities_mcse],
                    "mean_efficacies": list(sc.mean_efficacies),
                    "efficacies_mcse": [_json_number(x) for x in sc.efficacies_mcse],
                    "mean_duration": sc.mean_duration,
                    "duration_mcse": _json_number(sc.duration_mcse),
                    "mean_accrual_stop_time": sc.mean_accrual_stop_time,
                    "accrual_stop_time_mcse": _json_number(sc.accrual_stop_time_mcse),
                    "early_stop_probability": sc.early_stop_probability,
                    "early_stop_mcse": _json_number(sc.early_stop_mcse),
                    "stop_reason_frequency": dict(sc.stop_reason_frequency),
                }
                for sc in self.scenarios
            ],
        }
        return json.dumps(payload, allow_nan=False, indent=2) + "\n"

    def write_json(self, path: str | Path) -> Path:
        """Atomically write this report as UTF-8 JSON."""
        return _write_atomic(path, self.to_json())

    def to_html(self, *, digits: int = 6) -> str:
        """Render a self-contained escaped HTML report for AL or BDA TITE-BOIN12."""
        if isinstance(digits, bool) or not isinstance(digits, int) or not 1 <= digits <= 17:
            raise ValueError("digits must be an integer from 1 to 17")

        def fmt(value: float | int | None) -> str:
            if value is None:
                return "—"
            if isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_)):
                return str(int(value))
            numeric = float(value)
            if math.isnan(numeric) or math.isinf(numeric):
                return "—"
            return format(numeric, f".{digits}g")

        d = self.design
        settings: list[tuple[str, str]] = [
            ("Estimation method", self.method.upper()),
            ("Toxicity / BOIN target", fmt(d.toxicity_limit)),
            ("Efficacy futility limit", fmt(d.efficacy_limit)),
            (
                "Outcome utilities (noT/E, noT/noE, T/E, T/noE)",
                ", ".join(fmt(x) for x in d.utilities),
            ),
            (
                "Toxicity / efficacy admissibility cutoffs",
                f"{fmt(d.toxicity_cutoff)} / {fmt(d.efficacy_cutoff)}",
            ),
            (
                "Exploration / stay / early-stop patients",
                f"{d.exploration_patients} / {d.stay_patients} / {fmt(d.early_stop_patients)}",
            ),
            (
                "BOIN escalation / de-escalation boundaries",
                f"{d._boin.escalation_boundary!r} / {d._boin.deescalation_boundary!r}",
            ),
            (
                "Toxicity / efficacy assessment windows",
                f"{fmt(self.toxicity_window)} / {fmt(self.efficacy_window)} {self.time_unit}",
            ),
            ("Accrual rate", f"{fmt(self.accrual_rate)} patients per {self.time_unit}"),
            ("Arrival / event-time policy", f"{self.arrival} / {self.event_time_policy}"),
            ("Decision lag", f"{fmt(self.decision_lag)} {self.time_unit}"),
            (
                "Max pending toxicity / efficacy fraction",
                f"{fmt(self.max_pending_toxicity)} / {fmt(self.max_pending_efficacy)}",
            ),
            ("Optional 3+3 de-escalation override", str(self.run_in_3plus3)),
            (
                "Cohorts × cohort size (max planned)",
                f"{self.cohorts} × {self.cohort_size} ({self.cohorts * self.cohort_size})",
            ),
            ("Starting dose (one-based)", str(self.start_dose)),
            ("Trials per scenario / root seed", f"{self.trials} / {self.seed}"),
            ("RNG convention", self.rng_convention),
        ]
        if self.method == "bda":
            settings.extend(
                [
                    (
                        "BDA chains / warmup / draws",
                        f"{self.chains} / {self.warmup} / {self.draws}",
                    ),
                    ("BDA per-fit work limit", str(self.bda_max_work)),
                    (
                        "BDA prior concentrations",
                        "captured in JSON" if self.prior_concentrations is not None else "—",
                    ),
                ]
            )
        settings_html = "".join(
            f"<tr><th>{escape(name)}</th><td>{escape(val)}</td></tr>" for name, val in settings
        )

        sections: list[str] = []
        for sc in self.scenarios:
            truth_rows = "".join(
                f"<tr><td>{i}</td>"
                f"<td>{fmt(row[0])}</td><td>{fmt(row[1])}</td>"
                f"<td>{fmt(row[2])}</td><td>{fmt(row[3])}</td>"
                f"<td>{fmt(sc.true_toxicity[i - 1])}</td><td>{fmt(sc.true_efficacy[i - 1])}</td>"
                f"<td>{fmt(sc.expected_utility[i - 1])}</td>"
                f"<td>{fmt(sc.mean_patients[i - 1])} (±{fmt(sc.patients_mcse[i - 1])})</td>"
                f"<td>{fmt(sc.mean_toxicities[i - 1])} (±{fmt(sc.toxicities_mcse[i - 1])})</td>"
                f"<td>{fmt(sc.mean_efficacies[i - 1])} "
                f"(±{fmt(sc.efficacies_mcse[i - 1])})</td></tr>"
                for i, row in enumerate(sc.joint_probability, start=1)
            )
            sel_rows = "".join(
                f"<tr><td>{'No selection' if i == 0 else f'Dose {i}'}</td>"
                f"<td>{fmt(sc.selection_probability[i])}</td>"
                f"<td>{fmt(sc.selection_mcse[i])}</td></tr>"
                for i in range(len(sc.selection_probability))
            )
            stop_rows = "".join(
                f"<tr><td>{escape(reason)}</td><td>{fmt(freq)}</td></tr>"
                for reason, freq in sc.stop_reason_frequency
            )
            sections.append(
                f"<section><h2>{escape(sc.label)}</h2>"
                f"<p>Scenario seed: {sc.scenario_seed}. "
                f"Mean final duration: {fmt(sc.mean_duration)} "
                f"(±{fmt(sc.duration_mcse)}) {escape(self.time_unit)}; "
                f"mean accrual stop: {fmt(sc.mean_accrual_stop_time)} "
                f"(±{fmt(sc.accrual_stop_time_mcse)}) {escape(self.time_unit)}; "
                f"early stop probability: {fmt(sc.early_stop_probability)} "
                f"(±{fmt(sc.early_stop_mcse)}).</p>"
                "<table><caption>Joint truth, margins, and mean outcomes</caption>"
                "<thead><tr><th>Dose</th><th>P(noT,E)</th><th>P(noT,noE)</th>"
                "<th>P(T,E)</th><th>P(T,noE)</th><th>True toxicity</th><th>True efficacy</th>"
                "<th>Expected utility</th><th>Mean patients (MCSE)</th>"
                "<th>Mean DLTs (MCSE)</th><th>Mean efficacies (MCSE)</th></tr></thead>"
                f"<tbody>{truth_rows}</tbody></table>"
                "<table><caption>Final OBD selection probabilities</caption>"
                "<thead><tr><th>Selection</th><th>OBD probability</th>"
                "<th>OBD MCSE</th></tr></thead>"
                f"<tbody>{sel_rows}</tbody></table>"
                "<table><caption>Stopping reasons</caption><thead><tr><th>Reason</th>"
                f"<th>Frequency</th></tr></thead><tbody>{stop_rows}</tbody></table></section>"
            )

        content = (
            '<!doctype html><html lang="en"><head><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width,initial-scale=1">'
            f"<title>{escape(self.title)}</title>"
            "<style>body{font:16px system-ui,sans-serif;max-width:1100px;margin:2em auto;"
            "padding:0 1em;color:#202124}table{border-collapse:collapse;width:100%;"
            "margin:1em 0 2em}th,td{border:1px solid #bbc;padding:.45em;text-align:left}"
            "section{border-top:2px solid #ddd;margin-top:2em}</style></head><body>"
            f"<h1>{escape(self.title)}</h1>"
            "<p>Captured-input Python TITE-BOIN12 simulation report using explicit calendar "
            "and conditional-uniform event timing. Unverified Supplement S2/S7 derivations, "
            "categorical endpoints, native Shiny report templates, and native RNG/calendar "
            "parity are not claimed.</p>"
            f"<table><caption>Design and simulation settings</caption><tbody>{settings_html}"
            f"</tbody></table>{''.join(sections)}"
            "<p>Selection index zero denotes no selected OBD. Mean counts and durations use "
            "trial-level standard errors (— when trials=1).</p>"
            "</body></html>\n"
        )
        if len(content) > _MAX_REPORT_CHARS:
            raise ValueError("HTML report exceeds the four-million-character limit")
        return content

    def write_html(self, path: str | Path, *, digits: int = 6) -> Path:
        """Atomically write this report as UTF-8 HTML."""
        return _write_atomic(path, self.to_html(digits=digits))


def _scenario_seeds(seed: int, count_scenarios: int) -> list[int]:
    children = np.random.SeedSequence(seed).spawn(count_scenarios)
    return [int(child.generate_state(1, dtype=np.uint64)[0]) for child in children]


def tite_boin12_report(
    design: BOIN12Design,
    scenarios: Sequence[TITEBOIN12ReportScenario],
    *,
    accrual_rate: float,
    toxicity_window: float,
    efficacy_window: float,
    time_unit: str = "days",
    cohorts: int = 6,
    cohort_size: int = 3,
    trials: int = 100,
    start_dose: int = 1,
    arrival: Literal["fixed", "exponential"] = "fixed",
    event_time_policy: Literal["uniform"] = "uniform",
    decision_lag: float = 0.0,
    method: Literal["al", "bda"] = "al",
    prior_concentrations: ArrayLike | None = None,
    draws: int | None = None,
    warmup: int | None = None,
    chains: int | None = None,
    bda_max_work: int = _MAX_BDA_FIT_WORK,
    max_pending_toxicity: float = 0.5,
    max_pending_efficacy: float = 0.5,
    run_in_3plus3: bool = False,
    seed: int,
    max_work: int = _MAX_WORK,
    title: str = "TITE-BOIN12 protocol report",
) -> TITEBOIN12Report:
    """Validate inputs, run AL or BDA TITE-BOIN12 scenarios serially, and capture report."""
    report_title = _label(title, "title", limit=256)
    unit_label = _label(time_unit, "time_unit", limit=120)
    snapshot = _capture_design(design)
    if not isinstance(scenarios, (list, tuple)) or not 1 <= len(scenarios) <= _MAX_SCENARIOS:
        raise ValueError(f"scenarios must contain 1..{_MAX_SCENARIOS} entries")
    captured: list[TITEBOIN12ReportScenario] = []
    for scenario in scenarios:
        if not isinstance(scenario, TITEBOIN12ReportScenario):
            raise ValueError("each scenario must be a TITEBOIN12ReportScenario")
        captured.append(TITEBOIN12ReportScenario(scenario.label, scenario.joint_probability))
    labels = [sc.label for sc in captured]
    if len(set(labels)) != len(labels):
        raise ValueError("scenario labels must be unique")
    dose_count = len(captured[0]._grid)
    if any(len(sc._grid) != dose_count for sc in captured):
        raise ValueError("all scenarios must have the same dose count")

    if arrival not in ("fixed", "exponential"):
        raise ValueError("arrival must be 'fixed' or 'exponential'")
    if event_time_policy != "uniform":
        raise ValueError("event_time_policy currently supports only 'uniform'")
    if method not in ("al", "bda"):
        raise ValueError("method must be 'al' or 'bda'")
    rate = scalar(accrual_rate, "accrual_rate")
    tox_window = scalar(toxicity_window, "toxicity_window")
    eff_window = scalar(efficacy_window, "efficacy_window")
    lag = scalar(decision_lag, "decision_lag")
    if rate <= 0.0 or not math.isfinite(1.0 / rate) or 1.0 / rate <= 0.0:
        raise ValueError("accrual_rate must be positive with a finite mean interarrival time")
    if tox_window <= 0.0 or eff_window <= 0.0:
        raise ValueError("assessment windows must be finite and positive")
    if lag < 0.0:
        raise ValueError("decision_lag must be finite and nonnegative")
    pending_tox = scalar(max_pending_toxicity, "max_pending_toxicity")
    pending_eff = scalar(max_pending_efficacy, "max_pending_efficacy")
    if not 0.0 <= pending_tox <= 1.0 or not 0.0 <= pending_eff <= 1.0:
        raise ValueError("pending thresholds must be finite values in [0,1]")
    if not isinstance(run_in_3plus3, (bool, np.bool_)):
        raise ValueError("run_in_3plus3 must be a boolean")
    use_runin = bool(run_in_3plus3)
    if use_runin and snapshot.toxicity_limit != 0.25:
        raise ValueError("the 3+3 run-in is available only when toxicity_limit is 0.25")

    n_cohorts = _integer(cohorts, "cohorts", 1, _MAX_PLANNED_PATIENTS)
    size = _integer(cohort_size, "cohort_size", 1, _MAX_PLANNED_PATIENTS)
    repetitions = _integer(trials, "trials", 1, _MAX_TRIALS)
    start = _integer(start_dose, "start_dose", 1, dose_count)
    seed_value = _integer(seed, "seed", 0, 2**64 - 1)
    work_limit = _integer(max_work, "max_work", 1, _MAX_WORK)
    planned = n_cohorts * size
    if planned > _MAX_PLANNED_PATIENTS:
        raise ValueError(
            f"report design may plan at most {_MAX_PLANNED_PATIENTS} patients per trial"
        )
    if repetitions * dose_count > _MAX_TRIAL_DOSE_CELLS:
        raise ValueError("each scenario may use at most 1000000 trial-dose cells")
    if repetitions * planned * len(captured) > _MAX_AGGREGATE_PATIENT_REPS:
        raise ValueError("report may include at most 2000000 planned patient-replications")

    prior_arr: FloatArray | None = None
    draws_n: int | None = None
    warmup_n: int | None = None
    chains_n: int | None = None
    bda_limit = _integer(bda_max_work, "bda_max_work", 1, _MAX_BDA_FIT_WORK)
    fit_work = 0
    if method == "bda":
        if prior_concentrations is None or draws is None or warmup is None or chains is None:
            raise ValueError(
                "BDA requires an explicit prior_concentrations, draws, warmup, and chains"
            )
        prior_arr = _owned(_bda_prior(prior_concentrations, dose_count))
        draws_n = _integer(draws, "draws", 20, 1_000_000)
        warmup_n = _integer(warmup, "warmup", 0, 1_000_000)
        chains_n = _integer(chains, "chains", 2, 1_000_000)
        fit_work = chains_n * (warmup_n + draws_n + 1) * (planned + dose_count)
        if fit_work > bda_limit:
            raise ValueError(
                f"per-fit BDA work estimate {fit_work} exceeds bda_max_work={bda_limit}"
            )
        fit_values = chains_n * draws_n * dose_count * 40
        if fit_values > _MAX_BDA_RETAINED_VALUES:
            raise ValueError(
                f"BDA fit requires {fit_values} retained/scratch values; "
                f"limit is {_MAX_BDA_RETAINED_VALUES}"
            )
    elif (
        prior_concentrations is not None
        or draws is not None
        or warmup is not None
        or chains is not None
    ):
        raise ValueError("BDA prior and sampler settings are only used with method='bda'")

    look_bound = 2 * planned + n_cohorts
    per_trial_work = (
        2 * look_bound * planned
        + (max(0, n_cohorts - 1) * fit_work if method == "bda" else 0)
        + planned * dose_count * 4
    )
    per_scenario_work = repetitions * per_trial_work
    if per_scenario_work > work_limit:
        raise ValueError(
            f"per-scenario work estimate {per_scenario_work} exceeds max_work={work_limit}"
        )
    if per_scenario_work * len(captured) > _MAX_AGGREGATE_WORK:
        raise ValueError(f"aggregate report work exceeds {_MAX_AGGREGATE_WORK}")

    per_scenario_seeds = _scenario_seeds(seed_value, len(captured))
    rng_note = (
        "One 64-bit integer seed derived from SeedSequence.spawn per scenario in request order; "
        "each simulate_tite_boin12 call derives independent arrival, outcome/timing and sampler "
        "streams from its recorded scenario seed."
    )
    inputs_payload: dict[str, Any] = {
        "title": report_title,
        "method": method,
        "design": {
            "toxicity_limit": snapshot.toxicity_limit,
            "efficacy_limit": snapshot.efficacy_limit,
            "utilities": list(snapshot.utilities),
            "toxicity_cutoff": snapshot.toxicity_cutoff,
            "efficacy_cutoff": snapshot.efficacy_cutoff,
            "exploration_patients": snapshot.exploration_patients,
            "stay_patients": snapshot.stay_patients,
            "early_stop_patients": snapshot.early_stop_patients,
        },
        "accrual_rate": rate,
        "toxicity_window": tox_window,
        "efficacy_window": eff_window,
        "time_unit": unit_label,
        "cohorts": n_cohorts,
        "cohort_size": size,
        "trials": repetitions,
        "start_dose": start,
        "arrival": arrival,
        "event_time_policy": event_time_policy,
        "decision_lag": lag,
        "max_pending_toxicity": pending_tox,
        "max_pending_efficacy": pending_eff,
        "run_in_3plus3": use_runin,
        "prior_concentrations": None if prior_arr is None else prior_arr.tolist(),
        "draws": draws_n,
        "warmup": warmup_n,
        "chains": chains_n,
        "bda_max_work": bda_limit,
        "max_work": work_limit,
        "seed": seed_value,
        "scenario_seeds": per_scenario_seeds,
        "scenarios": [
            {"label": sc.label, "joint_probability": [list(row) for row in sc._grid]}
            for sc in captured
        ],
    }
    inputs_json = json.dumps(inputs_payload, allow_nan=False, indent=2)

    utilities_arr = np.asarray(snapshot.utilities, dtype=np.float64)
    summaries: list[TITEBOIN12ScenarioSummary] = []
    for scenario, sc_seed in zip(captured, per_scenario_seeds, strict=True):
        grid = np.asarray(scenario._grid, dtype=np.float64)
        sim = simulate_tite_boin12(
            snapshot,
            grid,
            rate,
            toxicity_window=tox_window,
            efficacy_window=eff_window,
            cohorts=n_cohorts,
            cohort_size=size,
            trials=repetitions,
            start_dose=start,
            arrival=arrival,
            event_time_policy=event_time_policy,
            decision_lag=lag,
            method=method,
            prior_concentrations=prior_arr,
            draws=draws_n,
            warmup=warmup_n,
            chains=chains_n,
            bda_max_work=bda_limit,
            max_pending_toxicity=pending_tox,
            max_pending_efficacy=pending_eff,
            run_in_3plus3=use_runin,
            seed=sc_seed,
            max_work=work_limit,
        )
        reasons = Counter(sim.stop_reason)
        summaries.append(
            TITEBOIN12ScenarioSummary(
                label=scenario.label,
                scenario_seed=sc_seed,
                joint_probability=scenario._grid,
                true_toxicity=tuple(float(row[2] + row[3]) for row in scenario._grid),
                true_efficacy=tuple(float(row[0] + row[2]) for row in scenario._grid),
                expected_utility=tuple(float(np.dot(row, utilities_arr)) for row in scenario._grid),
                selection_probability=tuple(float(x) for x in sim.selection_probability),
                selection_mcse=tuple(float(x) for x in sim.selection_mcse),
                mean_patients=tuple(float(x) for x in sim.mean_patients),
                patients_mcse=tuple(float(x) for x in sim.patients_mcse),
                mean_toxicities=tuple(float(x) for x in sim.mean_toxicities),
                toxicities_mcse=tuple(float(x) for x in sim.toxicities_mcse),
                mean_efficacies=tuple(float(x) for x in sim.mean_efficacies),
                efficacies_mcse=tuple(float(x) for x in sim.efficacies_mcse),
                mean_duration=sim.mean_duration,
                duration_mcse=sim.duration_mcse,
                mean_accrual_stop_time=sim.mean_accrual_stop_time,
                accrual_stop_time_mcse=sim.accrual_stop_time_mcse,
                early_stop_probability=sim.early_stop_probability,
                early_stop_mcse=sim.early_stop_mcse,
                stop_reason_frequency=tuple(
                    (reason, reasons[reason] / repetitions) for reason in sorted(reasons)
                ),
            )
        )
        del sim

    return TITEBOIN12Report(
        title=report_title,
        design=snapshot,
        scenarios=tuple(summaries),
        method=method,
        accrual_rate=rate,
        toxicity_window=tox_window,
        efficacy_window=eff_window,
        time_unit=unit_label,
        cohorts=n_cohorts,
        cohort_size=size,
        trials=repetitions,
        start_dose=start,
        arrival=arrival,
        event_time_policy=event_time_policy,
        decision_lag=lag,
        max_pending_toxicity=pending_tox,
        max_pending_efficacy=pending_eff,
        run_in_3plus3=use_runin,
        prior_concentrations=prior_arr,
        draws=draws_n,
        warmup=warmup_n,
        chains=chains_n,
        bda_max_work=bda_limit,
        max_work=work_limit,
        seed=seed_value,
        rng_convention=rng_note,
        inputs_json=inputs_json,
    )
