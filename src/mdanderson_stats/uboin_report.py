"""Captured-input saved JSON and HTML protocol + Appendix utility reports for U-BOIN."""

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
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.special import betaincc

from ._validation import FloatArray, finite
from .boin import _owned
from .uboin_conduct import UBOINDesign
from .uboin_simulation import simulate_uboin

_MAX_SCENARIOS = 20
_MAX_DOSES = 100
_MAX_STAGE1_TABLE_N = 100
_MAX_AGGREGATE_PATIENT_REPS = 1_000_000
_MAX_AGGREGATE_CELL_REPS = 1_000_000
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


def _joint_grid(value: ArrayLike) -> tuple[tuple[tuple[float, ...], ...], ...]:
    arr = finite(value, "joint_probabilities")
    if arr.ndim != 3:
        raise ValueError("joint_probabilities must have shape (D, E, T)")
    d, e, t = arr.shape
    if not 1 <= d <= _MAX_DOSES or e not in (2, 3) or t not in (2, 3):
        raise ValueError("joint_probabilities must have shape (1..100, 2..3, 2..3)")
    if np.any((arr < 0.0) | (arr > 1.0)):
        raise ValueError("joint_probabilities entries must lie in [0,1]")
    sums = arr.sum(axis=(1, 2))
    if not np.all(np.isclose(sums, 1.0, rtol=0.0, atol=1e-12)):
        raise ValueError("each dose joint probability table must sum to one within 1e-12")
    normalized = arr / sums[:, None, None]
    return tuple(tuple(tuple(float(v) for v in row) for row in dose_mat) for dose_mat in normalized)


def _capture_design(requested: UBOINDesign) -> UBOINDesign:
    if not isinstance(requested, UBOINDesign):
        raise TypeError("design must be a UBOINDesign")
    return UBOINDesign(
        prior=np.array(requested.prior, copy=True),
        utilities=np.array(requested.utilities, copy=True),
        candidate_scope=requested.candidate_scope,
        toxicity_limit=requested.toxicity_limit,
        efficacy_limit=requested.efficacy_limit,
        delta=requested.delta,
        safety_cutoff=requested.safety_cutoff,
        efficacy_cutoff=requested.efficacy_cutoff,
        s1=requested.s1,
        s2=requested.s2,
        max_patients=requested.max_patients,
        starting_dose=requested.starting_dose,
        method=requested.method,
        run_in_3plus3=requested.run_in_3plus3,
        dlt_level=requested.dlt_level,
        response_level=requested.response_level,
    )


@dataclass(frozen=True, slots=True)
class UBOINStage1BoundaryRow:
    """One patient-count row of Stage-I BOIN + uniform-Beta(1,1) safety rules."""

    patients: int
    escalate_max: int
    deescalate_min: int
    eliminate_min: int | None


@dataclass(frozen=True, slots=True)
class UBOINReportScenario:
    """Immutable joint categorical probability truth for one U-BOIN scenario."""

    label: str
    joint_probabilities: ArrayLike
    _grid: tuple[tuple[tuple[float, ...], ...], ...] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        label = _label(self.label, "scenario label")
        grid = _joint_grid(self.joint_probabilities)
        object.__setattr__(self, "label", label)
        object.__setattr__(self, "joint_probabilities", _owned(grid))
        object.__setattr__(self, "_grid", grid)


@dataclass(frozen=True, slots=True)
class UBOINScenarioSummary:
    """Compact immutable operating-characteristic summary for one scenario."""

    label: str
    scenario_seed: int
    joint_probabilities: tuple[tuple[tuple[float, ...], ...], ...]
    true_toxicity: tuple[float, ...]
    true_response: tuple[float, ...]
    expected_utility: tuple[float, ...]
    selection_probability: tuple[float, ...]
    selection_mcse: tuple[float, ...]
    mean_patients: tuple[float, ...]
    mean_toxicities: tuple[float, ...]
    mean_responses: tuple[float, ...]
    early_stop_probability: float
    early_stop_mcse: float
    stop_reason_frequency: tuple[tuple[str, float], ...]
    titration_end_reason_frequency: tuple[tuple[str, float], ...]


@dataclass(frozen=True, slots=True)
class UBOINReport:
    """Saved U-BOIN protocol inputs, Stage-I boundaries, Appendix utility table and OC."""

    title: str
    design: UBOINDesign
    stage1_boundaries: tuple[UBOINStage1BoundaryRow, ...]
    scenarios: tuple[UBOINScenarioSummary, ...]
    cohort_size: int
    trials: int
    accelerated_titration: bool
    titration_cap: int | None
    grade2_toxicity_level: int | None
    seed: int
    rng_convention: str
    inputs_json: str

    def to_json(self) -> str:
        """Render complete captured inputs, Stage-I boundaries, utility table and OC as JSON."""
        d = self.design
        utilities = np.asarray(d.utilities, dtype=np.float64)
        prior = np.asarray(d.prior, dtype=np.float64)
        payload = {
            "format_version": 1,
            "title": self.title,
            "inputs": json.loads(self.inputs_json),
            "stage1": {
                "boin_target": d.toxicity_limit - d.delta,
                "escalation_boundary": d._boin.escalation_boundary,
                "deescalation_boundary": d._boin.deescalation_boundary,
                "overdose_limit": d.toxicity_limit,
                "overdose_cutoff": 0.95,
                "boundaries": [
                    {
                        "patients": row.patients,
                        "escalate_max": row.escalate_max,
                        "deescalate_min": row.deescalate_min,
                        "eliminate_min": row.eliminate_min,
                    }
                    for row in self.stage1_boundaries
                ],
            },
            "appendix_utility_table": {
                "efficacy_categories": int(utilities.shape[0]),
                "toxicity_categories": int(utilities.shape[1]),
                "response_level": d.response_level,
                "dlt_level": d.dlt_level,
                "utilities": utilities.tolist(),
                "prior": prior.tolist(),
            },
            "scenarios": [
                {
                    "label": sc.label,
                    "scenario_seed": sc.scenario_seed,
                    "joint_probabilities": [
                        [list(row) for row in dose_mat] for dose_mat in sc.joint_probabilities
                    ],
                    "true_toxicity": list(sc.true_toxicity),
                    "true_response": list(sc.true_response),
                    "expected_utility": list(sc.expected_utility),
                    "selection_probability": list(sc.selection_probability),
                    "selection_mcse": list(sc.selection_mcse),
                    "mean_patients": list(sc.mean_patients),
                    "mean_toxicities": list(sc.mean_toxicities),
                    "mean_responses": list(sc.mean_responses),
                    "early_stop_probability": sc.early_stop_probability,
                    "early_stop_mcse": sc.early_stop_mcse,
                    "stop_reason_frequency": dict(sc.stop_reason_frequency),
                    "titration_end_reason_frequency": dict(sc.titration_end_reason_frequency),
                }
                for sc in self.scenarios
            ],
        }
        return json.dumps(payload, allow_nan=False, indent=2) + "\n"

    def write_json(self, path: str | Path) -> Path:
        """Atomically write the full structured JSON report as UTF-8."""
        return _write_atomic(path, self.to_json())

    def to_html(self, *, digits: int = 6) -> str:
        """Render a self-contained escaped HTML protocol, Appendix utility table and OC report."""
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
        utilities: FloatArray = np.asarray(d.utilities, dtype=np.float64)
        e_dim, t_dim = utilities.shape
        settings = (
            ("Toxicity limit (phi_T)", fmt(d.toxicity_limit)),
            ("Efficacy limit (phi_E)", fmt(d.efficacy_limit)),
            ("Stage-I BOIN offset (delta)", fmt(d.delta)),
            ("Stage-I BOIN target (phi_T - delta)", fmt(d.toxicity_limit - d.delta)),
            (
                "Stage-I BOIN escalation / de-escalation boundaries",
                f"{d._boin.escalation_boundary!r} / {d._boin.deescalation_boundary!r}",
            ),
            (
                "Stage-II safety / efficacy cutoffs",
                f"{fmt(d.safety_cutoff)} / {fmt(d.efficacy_cutoff)}",
            ),
            ("Stage transition (s1) / per-dose cap (s2)", f"{d.s1} / {d.s2}"),
            ("Maximum patients", str(d.max_patients)),
            ("Cohort size / starting dose", f"{self.cohort_size} / {d.starting_dose}"),
            ("Candidate scope / Stage-II allocation method", f"{d.candidate_scope} / {d.method}"),
            ("Stage-I 3+3 run-in", str(d.run_in_3plus3)),
            ("Accelerated titration", str(self.accelerated_titration)),
            (
                "Titration cap / grade-2 toxicity level",
                f"{fmt(self.titration_cap)} / {fmt(self.grade2_toxicity_level)}",
            ),
            (
                "Response level / DLT level (zero-based split)",
                f"{d.response_level} / {d.dlt_level}",
            ),
            ("Trials per scenario / root seed", f"{self.trials} / {self.seed}"),
            ("RNG convention", self.rng_convention),
        )
        settings_html = "".join(
            f"<tr><th>{escape(name)}</th><td>{escape(val)}</td></tr>" for name, val in settings
        )

        # Stage-I boundary table
        s1_rows = "".join(
            f"<tr><td>{row.patients}</td><td>{row.escalate_max}</td>"
            f"<td>{row.deescalate_min}</td><td>{fmt(row.eliminate_min)}</td></tr>"
            for row in self.stage1_boundaries
        )

        # Appendix utility table
        tox_headers = "".join(
            f"<th>Tox {t_idx}{' (DLT)' if t_idx >= d.dlt_level else ''}</th>"
            for t_idx in range(t_dim)
        )
        util_rows = "".join(
            f"<tr><th>Eff {e_idx}{' (Resp)' if e_idx >= d.response_level else ''}</th>"
            + "".join(f"<td>{fmt(float(utilities[e_idx, t_idx]))}</td>" for t_idx in range(t_dim))
            + "</tr>"
            for e_idx in range(e_dim)
        )

        scenario_sections: list[str] = []
        for sc in self.scenarios:
            dose_rows = "".join(
                f"<tr><td>Dose {idx}</td><td>{fmt(sc.true_toxicity[idx - 1])}</td>"
                f"<td>{fmt(sc.true_response[idx - 1])}</td>"
                f"<td>{fmt(sc.expected_utility[idx - 1])}</td>"
                f"<td>{fmt(sc.selection_probability[idx])}</td>"
                f"<td>{fmt(sc.selection_mcse[idx])}</td>"
                f"<td>{fmt(sc.mean_patients[idx - 1])}</td>"
                f"<td>{fmt(sc.mean_toxicities[idx - 1])}</td>"
                f"<td>{fmt(sc.mean_responses[idx - 1])}</td></tr>"
                for idx in range(1, len(sc.true_toxicity) + 1)
            )
            stop_rows = "".join(
                f"<tr><td>{escape(reason)}</td><td>{fmt(freq)}</td></tr>"
                for reason, freq in sc.stop_reason_frequency
            )
            titration_rows = "".join(
                f"<tr><td>{escape(reason)}</td><td>{fmt(freq)}</td></tr>"
                for reason, freq in sc.titration_end_reason_frequency
            )
            scenario_sections.append(
                f"<section><h2>{escape(sc.label)}</h2>"
                f"<p>Scenario seed: {sc.scenario_seed}. "
                f"No OBD selected: {fmt(sc.selection_probability[0])} "
                f"(MCSE {fmt(sc.selection_mcse[0])}). "
                f"Early stopping (&lt;max_patients): {fmt(sc.early_stop_probability)} "
                f"(MCSE {fmt(sc.early_stop_mcse)}).</p>"
                "<table><caption>Dose operating characteristics</caption>"
                "<thead><tr><th>Dose</th><th>True DLT</th><th>True response</th>"
                "<th>Expected utility</th><th>OBD prob</th><th>OBD MCSE</th>"
                "<th>Mean patients</th><th>Mean DLTs</th><th>Mean responses</th></tr></thead>"
                f"<tbody>{dose_rows}</tbody></table>"
                "<table><caption>Stopping reasons</caption><thead><tr><th>Reason</th>"
                f"<th>Frequency</th></tr></thead><tbody>{stop_rows}</tbody></table>"
                "<table><caption>Titration end reasons</caption><thead><tr><th>Reason</th>"
                f"<th>Frequency</th></tr></thead><tbody>{titration_rows}</tbody></table>"
                "</section>"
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
            "<p>Captured-input Python U-BOIN protocol, Stage-I decision boundaries, "
            "Appendix utility table, and simulated operating characteristics. "
            "Native web-app Word/HTML templates, categorical app controls marked under "
            "development, and native RNG streams remain separate and unverified.</p>"
            f"<table><caption>Design and simulation settings</caption><tbody>{settings_html}"
            "</tbody></table>"
            "<h2>Stage-I decision boundaries</h2>"
            "<p>Escalation and de-escalation follow BOIN at target phi_T - delta. "
            "Safety elimination uses Beta(1,1) Pr(p_T &gt; phi_T | y, n) &gt; 0.95 "
            "for n &ge; 3.</p>"
            "<table><thead><tr><th>Patients (n)</th><th>Escalate (&le; y)</th>"
            "<th>De-escalate (&ge; y)</th><th>Eliminate (&ge; y)</th></tr></thead>"
            f"<tbody>{s1_rows}</tbody></table>"
            "<h2>Appendix: Utility table (0–100)</h2>"
            f"<table><thead><tr><th>Efficacy \\ Toxicity</th>{tox_headers}</tr></thead>"
            f"<tbody>{util_rows}</tbody></table>"
            f"{''.join(scenario_sections)}"
            "</body></html>\n"
        )
        if len(content) > _MAX_REPORT_CHARS:
            raise ValueError("HTML report exceeds the four-million-character limit")
        return content

    def write_html(self, path: str | Path, *, digits: int = 6) -> Path:
        """Atomically write this report as UTF-8 HTML."""
        return _write_atomic(path, self.to_html(digits=digits))


def _stage1_boundaries(design: UBOINDesign, max_n: int) -> tuple[UBOINStage1BoundaryRow, ...]:
    boin_table = design._boin.boundary_table(max_n)
    rows: list[UBOINStage1BoundaryRow] = []
    for n_val, esc, deesc in zip(
        boin_table.patients, boin_table.escalate_max, boin_table.deescalate_min, strict=True
    ):
        n_int = int(n_val)
        elim: int | None = None
        if n_int >= 3:
            ys = np.arange(n_int + 1, dtype=np.float64)
            overdose = betaincc(ys + 1.0, n_int - ys + 1.0, design.toxicity_limit)
            hits = np.flatnonzero(overdose > 0.95)
            if hits.size:
                elim = int(hits[0])
        rows.append(UBOINStage1BoundaryRow(n_int, int(esc), int(deesc), elim))
    return tuple(rows)


def _scenario_seeds(seed: int, count_scenarios: int) -> list[int]:
    children = np.random.SeedSequence(seed).spawn(count_scenarios)
    return [int(child.generate_state(1, dtype=np.uint64)[0]) for child in children]


def uboin_report(
    design: UBOINDesign,
    scenarios: Sequence[UBOINReportScenario],
    *,
    cohort_size: int = 3,
    trials: int = 1000,
    seed: int = 142,
    accelerated_titration: bool = False,
    titration_cap: int | None = None,
    grade2_toxicity_level: int | None = None,
    stage1_table_max_patients: int | None = None,
    title: str = "U-BOIN protocol report",
) -> UBOINReport:
    """Validate inputs, run U-BOIN scenario simulations serially, and capture report."""
    report_title = _label(title, "title", limit=256)
    snapshot = _capture_design(design)
    if not isinstance(scenarios, (list, tuple)) or not 1 <= len(scenarios) <= _MAX_SCENARIOS:
        raise ValueError(f"scenarios must contain 1..{_MAX_SCENARIOS} entries")
    captured: list[UBOINReportScenario] = []
    for scenario in scenarios:
        if not isinstance(scenario, UBOINReportScenario):
            raise ValueError("each scenario must be a UBOINReportScenario")
        captured.append(UBOINReportScenario(scenario.label, scenario.joint_probabilities))
    labels = [sc.label for sc in captured]
    if len(set(labels)) != len(labels):
        raise ValueError("scenario labels must be unique")
    prior_arr = np.asarray(snapshot.prior, dtype=np.float64)
    first_shape = np.asarray(captured[0]._grid).shape
    d_count, e_count, t_count = first_shape
    if (e_count, t_count) != prior_arr.shape[-2:]:
        raise ValueError("scenario category dimensions must match design prior and utilities")
    if prior_arr.ndim == 3 and prior_arr.shape[0] != d_count:
        raise ValueError("design per-dose prior must match scenario dose count")
    if any(np.asarray(sc._grid).shape != first_shape for sc in captured):
        raise ValueError("all scenarios must have the same (D, E, T) shape")

    cohort = _integer(cohort_size, "cohort_size", 1, 100)
    repetitions = _integer(trials, "trials", 1, 100_000)
    seed_value = _integer(seed, "seed", 0, 2**64 - 1)
    if not isinstance(accelerated_titration, (bool, np.bool_)):
        raise ValueError("accelerated_titration must be boolean")
    use_titration = bool(accelerated_titration)
    cap_val = (
        None
        if titration_cap is None
        else _integer(titration_cap, "titration_cap", snapshot.starting_dose, d_count)
    )
    grade2_val = (
        None
        if grade2_toxicity_level is None
        else _integer(grade2_toxicity_level, "grade2_toxicity_level", 2, t_count)
    )
    if not use_titration and (cap_val is not None or grade2_val is not None):
        raise ValueError(
            "titration_cap and grade2_toxicity_level require accelerated_titration=True"
        )
    if use_titration and cohort > 1 and snapshot.starting_dose < d_count:
        if grade2_val is None:
            raise ValueError("accelerated_titration requires an explicit grade2_toxicity_level")
        if grade2_val - 1 >= snapshot.dlt_level:
            raise ValueError("grade2_toxicity_level must identify a category below the DLT split")

    # Preflight single-scenario simulator limits and aggregate report limits before RNG.
    if repetitions * snapshot.max_patients > 100_000:
        raise ValueError("trials * max_patients must be at most 100,000 per scenario")
    if repetitions * d_count * e_count * t_count > 100_000:
        raise ValueError("trials * D * E * T must be at most 100,000 per scenario")
    if repetitions * snapshot.max_patients * d_count > 1_000_000:
        raise ValueError("trials * max_patients * D must be at most 1,000,000 per scenario")
    if len(captured) * repetitions * snapshot.max_patients > _MAX_AGGREGATE_PATIENT_REPS:
        raise ValueError("aggregate simulated patient replications exceed 1,000,000")
    if len(captured) * repetitions * d_count * e_count * t_count > _MAX_AGGREGATE_CELL_REPS:
        raise ValueError("aggregate retained joint cells exceed 1,000,000")

    table_max_n = (
        min(snapshot.s1, _MAX_STAGE1_TABLE_N)
        if stage1_table_max_patients is None
        else _integer(
            stage1_table_max_patients, "stage1_table_max_patients", 1, _MAX_STAGE1_TABLE_N
        )
    )
    # Validate zero-data start before any simulation runs.
    snapshot.decision(
        np.zeros((d_count, e_count, t_count), dtype=np.int64),
        current_dose=snapshot.starting_dose,
        stage=1,
    )
    stage1_rows = _stage1_boundaries(snapshot, table_max_n)
    per_scenario_seeds = _scenario_seeds(seed_value, len(captured))
    rng_note = (
        "One 64-bit integer seed derived from SeedSequence.spawn per scenario in request order; "
        "each simulation runs serially with its recorded seed."
    )
    inputs_payload: dict[str, Any] = {
        "title": report_title,
        "design": {
            "prior": np.asarray(snapshot.prior, dtype=np.float64).tolist(),
            "utilities": np.asarray(snapshot.utilities, dtype=np.float64).tolist(),
            "candidate_scope": snapshot.candidate_scope,
            "toxicity_limit": snapshot.toxicity_limit,
            "efficacy_limit": snapshot.efficacy_limit,
            "delta": snapshot.delta,
            "safety_cutoff": snapshot.safety_cutoff,
            "efficacy_cutoff": snapshot.efficacy_cutoff,
            "s1": snapshot.s1,
            "s2": snapshot.s2,
            "max_patients": snapshot.max_patients,
            "starting_dose": snapshot.starting_dose,
            "method": snapshot.method,
            "run_in_3plus3": snapshot.run_in_3plus3,
            "dlt_level": snapshot.dlt_level,
            "response_level": snapshot.response_level,
        },
        "cohort_size": cohort,
        "trials": repetitions,
        "accelerated_titration": use_titration,
        "titration_cap": cap_val,
        "grade2_toxicity_level": grade2_val,
        "stage1_table_max_patients": table_max_n,
        "seed": seed_value,
        "scenario_seeds": per_scenario_seeds,
        "scenarios": [
            {
                "label": sc.label,
                "joint_probabilities": [[list(row) for row in dose_mat] for dose_mat in sc._grid],
            }
            for sc in captured
        ],
    }
    inputs_json = json.dumps(inputs_payload, allow_nan=False, indent=2)

    utilities_arr = np.asarray(snapshot.utilities, dtype=np.float64)
    summaries: list[UBOINScenarioSummary] = []
    for scenario, sc_seed in zip(captured, per_scenario_seeds, strict=True):
        prob_arr = np.asarray(scenario._grid, dtype=np.float64)
        sim = simulate_uboin(
            snapshot,
            prob_arr,
            cohort_size=cohort,
            trials=repetitions,
            seed=sc_seed,
            accelerated_titration=use_titration,
            titration_cap=cap_val,
            grade2_toxicity_level=grade2_val,
        )
        true_tox = tuple(float(prob_arr[j, :, snapshot.dlt_level :].sum()) for j in range(d_count))
        true_resp = tuple(
            float(prob_arr[j, snapshot.response_level :, :].sum()) for j in range(d_count)
        )
        exp_util = tuple(float(np.sum(prob_arr[j] * utilities_arr)) for j in range(d_count))
        stop_counts = Counter(str(r) for r in sim.stop_reason)
        titr_reasons: NDArray[np.str_] = (
            sim.titration_end_reason
            if sim.titration_end_reason is not None
            else np.full(repetitions, "not_requested", dtype="U32")
        )
        titr_counts = Counter(str(r) for r in titr_reasons)
        summaries.append(
            UBOINScenarioSummary(
                label=scenario.label,
                scenario_seed=sc_seed,
                joint_probabilities=scenario._grid,
                true_toxicity=true_tox,
                true_response=true_resp,
                expected_utility=exp_util,
                selection_probability=tuple(float(x) for x in sim.selection_probability),
                selection_mcse=tuple(float(x) for x in sim.selection_mcse),
                mean_patients=tuple(float(x) for x in sim.mean_patients),
                mean_toxicities=tuple(float(x) for x in sim.mean_toxicities),
                mean_responses=tuple(float(x) for x in sim.mean_responses),
                early_stop_probability=sim.early_stop_probability,
                early_stop_mcse=sim.early_stop_mcse,
                stop_reason_frequency=tuple(
                    (reason, stop_counts[reason] / repetitions) for reason in sorted(stop_counts)
                ),
                titration_end_reason_frequency=tuple(
                    (reason, titr_counts[reason] / repetitions) for reason in sorted(titr_counts)
                ),
            )
        )
        del sim

    return UBOINReport(
        title=report_title,
        design=snapshot,
        stage1_boundaries=stage1_rows,
        scenarios=tuple(summaries),
        cohort_size=cohort,
        trials=repetitions,
        accelerated_titration=use_titration,
        titration_cap=cap_val,
        grade2_toxicity_level=grade2_val,
        seed=seed_value,
        rng_convention=rng_note,
        inputs_json=inputs_json,
    )
