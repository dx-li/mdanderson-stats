"""Captured-input protocol/OC reports and enumerated desirability tables for BOINComb."""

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
from numpy.typing import ArrayLike, NDArray
from scipy.special import betaincc
from scipy.stats import rankdata

from ._validation import FloatArray, count, finite
from .boin import _owned
from .boin_combination import BOINCombDesign, _interval_probability
from .boin_combination_simulation import simulate_boin_combination
from .boin_waterfall_simulation import simulate_boin_waterfall
from .boin_waterfall_trial import _budgets, _initial_space

_MAX_SCENARIOS = 20
_MAX_GRID_SIDE = 100
_MAX_DESIRABILITY_N = 200
_MAX_DESIRABILITY_ROWS = 100_000
_MAX_TRIAL_DOSE_CELLS = 1_000_000
_MAX_PATIENT_REPLICATES = 2_000_000
_MAX_REPORT_CHARS = 4_000_000


def _frozen_int(values: ArrayLike) -> NDArray[np.int64]:
    result = np.array(values, dtype=np.int64, copy=True)
    result.setflags(write=False)
    return result


def _frozen_bool(values: ArrayLike) -> NDArray[np.bool_]:
    result = np.array(values, dtype=np.bool_, copy=True)
    result.setflags(write=False)
    return result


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


def _truth_matrix(value: ArrayLike) -> tuple[tuple[float, ...], ...]:
    if isinstance(value, np.ndarray):
        if (
            value.ndim != 2
            or not all(2 <= dim <= _MAX_GRID_SIDE for dim in value.shape)
            or value.shape[0] > value.shape[1]
            or value.dtype.kind not in "iuf"
        ):
            raise ValueError(
                "true_toxicity must be a 2..100 rows-by-columns real matrix with rows <= columns"
            )
    elif isinstance(value, (list, tuple)):
        if not 2 <= len(value) <= _MAX_GRID_SIDE:
            raise ValueError(
                "true_toxicity must be a 2..100 rows-by-columns real matrix with rows <= columns"
            )
        widths: list[int] = []
        for row in value:
            if not isinstance(row, (list, tuple, np.ndarray)):
                raise ValueError("true_toxicity must be a two-dimensional matrix")
            if isinstance(row, np.ndarray):
                if row.ndim != 1 or row.dtype.kind not in "iuf":
                    raise ValueError("true_toxicity rows must be real vectors")
                widths.append(int(row.size))
            else:
                if any(
                    isinstance(item, (list, tuple, np.ndarray, bool, np.bool_, complex))
                    for item in row
                ):
                    raise ValueError("true_toxicity must contain real scalar probabilities")
                widths.append(len(row))
        if len(set(widths)) != 1 or not (len(value) <= widths[0] <= _MAX_GRID_SIDE):
            raise ValueError("true_toxicity must be rectangular with 2 <= rows <= columns <= 100")
    else:
        raise ValueError("true_toxicity must be a bounded two-dimensional probability matrix")
    matrix = finite(value, "true_toxicity")
    if (
        matrix.ndim != 2
        or not all(2 <= dim <= _MAX_GRID_SIDE for dim in matrix.shape)
        or matrix.shape[0] > matrix.shape[1]
        or np.any((matrix < 0.0) | (matrix > 1.0))
    ):
        raise ValueError(
            "true_toxicity must be a 2..100 matrix (rows <= columns) with entries in [0,1]"
        )
    return tuple(tuple(float(entry) for entry in row) for row in matrix)


def _capture_design(requested: BOINCombDesign) -> BOINCombDesign:
    if not isinstance(requested, BOINCombDesign):
        raise ValueError("design must be a BOINCombDesign")
    captured = BOINCombDesign(
        target=requested.target,
        safe_probability=requested.safe_probability,
        toxic_probability=requested.toxic_probability,
        elimination_probability=requested.elimination_probability,
        extra_safe=requested.extra_safe,
        safety_offset=requested.safety_offset,
        early_stop_patients=requested.early_stop_patients,
        three_plus_three_run_in=requested.three_plus_three_run_in,
    )
    tolerance = 64 * np.finfo(float).eps
    for name in ("escalation_boundary", "deescalation_boundary"):
        actual = float(getattr(requested, name))
        expected = float(getattr(captured, name))
        if not math.isfinite(actual) or abs(actual - expected) > tolerance * max(
            1.0, abs(expected)
        ):
            raise ValueError(f"design {name} is inconsistent with its probability alternatives")
    return captured


@dataclass(frozen=True, slots=True)
class BOINCombDesirabilityTable:
    """Enumerated ``(n, y)`` posterior interval desirability table for BOINComb.

    ``interval_probability`` is the pure posterior mass
    ``Pr(lambda_e < p <= lambda_d | Beta(y + 0.5, n - y + 0.5))`` without the
    conduct sample-size tie-breaker. ``rank`` assigns global average ranks
    (``1`` = lowest, higher = more desirable) over all non-eliminated rows in
    the enumerated table using pure ``interval_probability``; eliminated rows
    receive ``NaN``.

    ``conduct_tie_adjusted_score`` separately records the BOIN conduct rule's
    ``interval_probability + 0.0005 * n`` tie-breaking score (``-inf`` when
    eliminated) so callers can inspect the tie-breaker without conflating it
    with pure posterior interval mass.
    """

    patients: NDArray[np.int64]
    toxicities: NDArray[np.int64]
    interval_probability: FloatArray
    overdose_probability: FloatArray
    eliminated: NDArray[np.bool_]
    rank: FloatArray
    conduct_tie_adjusted_score: FloatArray
    target: float
    escalation_boundary: float
    deescalation_boundary: float
    elimination_probability: float


def boin_combination_desirability_table(
    design: BOINCombDesign,
    sample_sizes: ArrayLike,
) -> BOINCombDesirabilityTable:
    """Enumerate ``(n, y)`` desirability ranks under ``Beta(y + 0.5, n - y + 0.5)``.

    Safety elimination applies the standard cell-level ``Beta(1, 1)`` overdose
    rule ``n >= 3`` and ``Pr(p > target | y, n) > elimination_probability``;
    ``extra_safe`` applies only to the lowest combination ``(1, 1)`` during
    conduct and is not folded into this cell-generic table.
    """
    snapshot = _capture_design(design)
    raw_sizes = count(sample_sizes, "sample_sizes")
    if raw_sizes.ndim != 1 or raw_sizes.size == 0:
        raise ValueError("sample_sizes must be a nonempty one-dimensional sequence of integers")
    sizes = [int(value) for value in raw_sizes]
    if any(size > _MAX_DESIRABILITY_N for size in sizes):
        raise ValueError(f"sample_sizes entries must lie in [0,{_MAX_DESIRABILITY_N}]")
    if len(set(sizes)) != len(sizes):
        raise ValueError("sample_sizes must not contain duplicate values")
    row_count = sum(size + 1 for size in sizes)
    if row_count > _MAX_DESIRABILITY_ROWS:
        raise ValueError(
            f"desirability enumeration requires {row_count} rows; limit is {_MAX_DESIRABILITY_ROWS}"
        )
    patients_list: list[int] = []
    toxicities_list: list[int] = []
    for size in sizes:
        for y in range(size + 1):
            patients_list.append(size)
            toxicities_list.append(y)
    n_arr = np.asarray(patients_list, dtype=np.int64)
    y_arr = np.asarray(toxicities_list, dtype=np.int64)
    interval = np.empty(row_count, dtype=np.float64)
    lower = snapshot.escalation_boundary
    upper = snapshot.deescalation_boundary
    for idx in range(row_count):
        interval[idx] = _interval_probability(
            float(y_arr[idx]) + 0.5,
            float(n_arr[idx] - y_arr[idx]) + 0.5,
            lower,
            upper,
        )
    overdose = np.asarray(
        betaincc(y_arr + 1.0, n_arr - y_arr + 1.0, snapshot.target), dtype=np.float64
    )
    eliminated = (n_arr >= 3) & (overdose > snapshot.elimination_probability)
    ranks = np.full(row_count, np.nan, dtype=np.float64)
    admissible = np.flatnonzero(~eliminated)
    if admissible.size:
        ranks[admissible] = rankdata(interval[admissible], method="average")
    conduct_score = np.where(eliminated, -np.inf, interval + 0.0005 * n_arr)
    return BOINCombDesirabilityTable(
        patients=_frozen_int(n_arr),
        toxicities=_frozen_int(y_arr),
        interval_probability=_owned(interval),
        overdose_probability=_owned(overdose),
        eliminated=_frozen_bool(eliminated),
        rank=_owned(ranks),
        conduct_tie_adjusted_score=_owned(conduct_score),
        target=snapshot.target,
        escalation_boundary=lower,
        deescalation_boundary=upper,
        elimination_probability=snapshot.elimination_probability,
    )


@dataclass(frozen=True, slots=True)
class BOINCombReportScenario:
    """Immutable dose-matrix DLT truth for one combination report scenario."""

    label: str
    true_toxicity: ArrayLike
    _grid: tuple[tuple[float, ...], ...] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        label = _label(self.label, "scenario label")
        grid = _truth_matrix(self.true_toxicity)
        object.__setattr__(self, "label", label)
        object.__setattr__(self, "true_toxicity", _owned(grid))
        object.__setattr__(self, "_grid", grid)


@dataclass(frozen=True, slots=True)
class BOINCombScenarioSummary:
    """Compact immutable operating-characteristic summary for one scenario."""

    label: str
    scenario_seed: int
    true_toxicity: tuple[tuple[float, ...], ...]
    mean_patients: tuple[tuple[float, ...], ...]
    mean_toxicities: tuple[tuple[float, ...], ...]
    stop_reason_frequency: tuple[tuple[str, float], ...]
    titration_end_reason_frequency: tuple[tuple[str, float], ...]
    selection_probability: tuple[tuple[float, ...], ...] | None = None
    selection_mcse: tuple[tuple[float, ...], ...] | None = None
    no_selection_probability: float | None = None
    no_selection_mcse: float | None = None
    waterfall_selection_probability: tuple[tuple[float, ...], ...] | None = None
    waterfall_selection_mcse: tuple[tuple[float, ...], ...] | None = None
    waterfall_no_selection_probability: tuple[float, ...] | None = None
    waterfall_no_selection_mcse: tuple[float, ...] | None = None
    mean_total_patients: float | None = None
    mean_total_toxicities: float | None = None
    mean_titration_moderate_toxicities: tuple[tuple[float, ...], ...] | None = None


@dataclass(frozen=True, slots=True)
class BOINCombReport:
    """Captured BOINComb inputs, optional desirability table, and compact OC."""

    title: str
    mode: Literal["single", "waterfall"]
    design: BOINCombDesign
    scenarios: tuple[BOINCombScenarioSummary, ...]
    cohorts: int | None
    cohort_budgets: tuple[int, ...] | None
    cohort_size: int
    trials: int
    start_dose: tuple[int, int] | int
    titration: bool
    titration_cap: int | None
    moderate_toxicity: tuple[tuple[float, ...], ...] | None
    waterfall_early_stop_patients: int | None
    bound_mtd: bool
    seed: int
    rng_convention: str
    desirability_table: BOINCombDesirabilityTable | None
    inputs_json: str

    def to_json(self) -> str:
        """Render complete captured inputs, tables, and summaries as strict JSON."""
        design = self.design
        max_n = (
            self.cohorts * self.cohort_size
            if self.cohorts is not None
            else sum(self.cohort_budgets or ()) * self.cohort_size
        )
        table = design.boundary_table(max(1, min(max_n, 150)))
        desirability_payload: list[dict[str, Any]] | None = None
        if self.desirability_table is not None:
            dt = self.desirability_table
            desirability_payload = [
                {
                    "patients": int(dt.patients[i]),
                    "toxicities": int(dt.toxicities[i]),
                    "interval_probability": float(dt.interval_probability[i]),
                    "overdose_probability": float(dt.overdose_probability[i]),
                    "eliminated": bool(dt.eliminated[i]),
                    "rank": _json_number(float(dt.rank[i])),
                    "conduct_tie_adjusted_score": _json_number(
                        float(dt.conduct_tie_adjusted_score[i])
                    ),
                }
                for i in range(dt.patients.size)
            ]
        scenario_payloads: list[dict[str, Any]] = []
        for sc in self.scenarios:
            entry: dict[str, Any] = {
                "label": sc.label,
                "scenario_seed": sc.scenario_seed,
                "true_toxicity": [list(row) for row in sc.true_toxicity],
                "mean_patients": [list(row) for row in sc.mean_patients],
                "mean_toxicities": [list(row) for row in sc.mean_toxicities],
                "stop_reason_frequency": dict(sc.stop_reason_frequency),
                "titration_end_reason_frequency": dict(sc.titration_end_reason_frequency),
            }
            if self.mode == "single":
                assert sc.selection_probability is not None and sc.selection_mcse is not None
                entry["selection_probability"] = [list(row) for row in sc.selection_probability]
                entry["selection_mcse"] = [list(row) for row in sc.selection_mcse]
                entry["no_selection_probability"] = sc.no_selection_probability
                entry["no_selection_mcse"] = sc.no_selection_mcse
                if sc.mean_titration_moderate_toxicities is not None:
                    entry["mean_titration_moderate_toxicities"] = [
                        list(row) for row in sc.mean_titration_moderate_toxicities
                    ]
            else:
                assert (
                    sc.waterfall_selection_probability is not None
                    and sc.waterfall_selection_mcse is not None
                    and sc.waterfall_no_selection_probability is not None
                    and sc.waterfall_no_selection_mcse is not None
                )
                entry["waterfall_selection_probability"] = [
                    list(row) for row in sc.waterfall_selection_probability
                ]
                entry["waterfall_selection_mcse"] = [
                    list(row) for row in sc.waterfall_selection_mcse
                ]
                entry["waterfall_no_selection_probability"] = list(
                    sc.waterfall_no_selection_probability
                )
                entry["waterfall_no_selection_mcse"] = list(sc.waterfall_no_selection_mcse)
                entry["mean_total_patients"] = sc.mean_total_patients
                entry["mean_total_toxicities"] = sc.mean_total_toxicities
            scenario_payloads.append(entry)
        payload = {
            "format_version": 1,
            "title": self.title,
            "mode": self.mode,
            "inputs": json.loads(self.inputs_json),
            "boundaries": {
                "escalation_boundary": design.escalation_boundary,
                "deescalation_boundary": design.deescalation_boundary,
                "patients": [int(x) for x in table.patients],
                "escalate_max": [int(x) for x in table.escalate_max],
                "deescalate_min": [int(x) for x in table.deescalate_min],
                "eliminate_min": [None if x is None else int(x) for x in table.eliminate_min],
            },
            "desirability_table": desirability_payload,
            "scenarios": scenario_payloads,
        }
        return json.dumps(payload, allow_nan=False, indent=2) + "\n"

    def write_json(self, path: str | Path) -> Path:
        """Atomically write the full structured JSON report as UTF-8."""
        return _write_atomic(path, self.to_json())

    def to_html(self, *, digits: int = 6) -> str:
        """Render a bounded, escaped, self-contained HTML protocol and OC report."""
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

        def matrix_table(
            caption: str,
            matrix: Sequence[Sequence[float]],
            se_matrix: Sequence[Sequence[float]] | None = None,
        ) -> str:
            cols = len(matrix[0])
            header = (
                "<tr><th>Drug A \\ Drug B</th>"
                + "".join(f"<th>B{j}</th>" for j in range(1, cols + 1))
                + "</tr>"
            )
            body_rows: list[str] = []
            for i, row in enumerate(matrix, start=1):
                cells: list[str] = []
                for j, val in enumerate(row):
                    if se_matrix is None:
                        cells.append(f"<td>{fmt(val)}</td>")
                    else:
                        cells.append(f"<td>{fmt(val)} (±{fmt(se_matrix[i - 1][j])})</td>")
                body_rows.append(f"<tr><th>A{i}</th>{''.join(cells)}</tr>")
            return (
                f"<table><caption>{escape(caption)}</caption>"
                f"<thead>{header}</thead><tbody>{''.join(body_rows)}</tbody></table>"
            )

        d = self.design
        settings: list[tuple[str, str]] = [
            ("Workflow mode", self.mode),
            ("Target DLT probability", fmt(d.target)),
            (
                "Safe / toxic alternatives",
                f"{fmt(d.safe_probability)} / {fmt(d.toxic_probability)}",
            ),
            (
                "BOIN escalation / de-escalation boundaries",
                f"{d.escalation_boundary!r} / {d.deescalation_boundary!r}",
            ),
            ("Elimination cutoff (Beta(1,1))", fmt(d.elimination_probability)),
            ("Extra-safe lowest-dose rule / offset", f"{d.extra_safe} / {fmt(d.safety_offset)}"),
            ("3+3 design run-in (target=0.25)", str(d.three_plus_three_run_in)),
            ("Design early-stop patients", fmt(d.early_stop_patients)),
            ("Cohort size", str(self.cohort_size)),
            (
                "Cohorts / subtrial budgets",
                str(self.cohorts)
                if self.cohorts is not None
                else ", ".join(str(b) for b in (self.cohort_budgets or ())),
            ),
            ("Starting dose", str(self.start_dose)),
            ("Accelerated titration", str(self.titration)),
            ("Titration escalation cap", fmt(self.titration_cap)),
            ("Bound selected MTD", str(self.bound_mtd)),
            ("Trials per scenario", str(self.trials)),
            ("Root seed", str(self.seed)),
            ("RNG convention", self.rng_convention),
        ]
        if self.mode == "waterfall":
            settings.append(
                ("Waterfall early-stop patients", fmt(self.waterfall_early_stop_patients))
            )
        settings_rows = "".join(
            f"<tr><th>{escape(label)}</th><td>{escape(val)}</td></tr>" for label, val in settings
        )

        desirability_html = ""
        if self.desirability_table is not None:
            dt = self.desirability_table
            d_rows = "".join(
                f"<tr><td>{int(dt.patients[i])}</td><td>{int(dt.toxicities[i])}</td>"
                f"<td>{fmt(float(dt.interval_probability[i]))}</td>"
                f"<td>{fmt(float(dt.overdose_probability[i]))}</td>"
                f"<td>{'Yes' if dt.eliminated[i] else 'No'}</td>"
                f"<td>{fmt(float(dt.rank[i]))}</td>"
                f"<td>{fmt(float(dt.conduct_tie_adjusted_score[i]))}</td></tr>"
                for i in range(dt.patients.size)
            )
            desirability_html = (
                "<h2>Enumerated desirability-rank table</h2>"
                "<p>Ranks use pure posterior interval mass Pr(lambda_e &lt; p &le; lambda_d | "
                "Beta(y + 0.5, n - y + 0.5)) across all non-eliminated (n, y) rows (1 = lowest). "
                "The conduct tie-breaking score (+0.0005*n) is shown separately.</p>"
                "<table><thead><tr><th>n</th><th>y</th><th>Interval mass</th>"
                "<th>Overdose prob</th><th>Eliminated</th><th>Pure rank</th>"
                "<th>Conduct score (+0.0005*n)</th></tr></thead>"
                f"<tbody>{d_rows}</tbody></table>"
            )

        scenario_sections: list[str] = []
        for sc in self.scenarios:
            parts = [
                f"<section><h2>{escape(sc.label)}</h2>",
                f"<p>Scenario seed: {sc.scenario_seed}</p>",
                matrix_table("True DLT probabilities", sc.true_toxicity),
            ]
            if self.mode == "single":
                assert sc.selection_probability is not None and sc.selection_mcse is not None
                dose_sel = [row[1:] for row in sc.selection_probability[1:]]
                dose_se = [row[1:] for row in sc.selection_mcse[1:]]
                parts.append(
                    matrix_table("Single-MTD selection probability (MCSE)", dose_sel, dose_se)
                )
                parts.append(
                    f"<p>No MTD selected: {fmt(sc.no_selection_probability)} "
                    f"(MCSE {fmt(sc.no_selection_mcse)}).</p>"
                )
            else:
                assert (
                    sc.waterfall_selection_probability is not None
                    and sc.waterfall_selection_mcse is not None
                    and sc.waterfall_no_selection_probability is not None
                    and sc.waterfall_no_selection_mcse is not None
                )
                parts.append(
                    matrix_table(
                        "Waterfall row-contour selection probability (MCSE)",
                        sc.waterfall_selection_probability,
                        sc.waterfall_selection_mcse,
                    )
                )
                no_sel_rows = "".join(
                    f"<tr><td>Row A{i}</td><td>{fmt(prob)}</td><td>{fmt(se)}</td></tr>"
                    for i, (prob, se) in enumerate(
                        zip(
                            sc.waterfall_no_selection_probability,
                            sc.waterfall_no_selection_mcse,
                            strict=True,
                        ),
                        start=1,
                    )
                )
                parts.append(
                    "<table><caption>Row no-selection probability</caption>"
                    "<thead><tr><th>Row</th><th>Probability</th><th>MCSE</th></tr></thead>"
                    f"<tbody>{no_sel_rows}</tbody></table>"
                )
                parts.append(
                    f"<p>Mean total patients: {fmt(sc.mean_total_patients)}; "
                    f"mean total DLTs: {fmt(sc.mean_total_toxicities)}.</p>"
                )
            parts.append(matrix_table("Mean patients treated", sc.mean_patients))
            parts.append(matrix_table("Mean observed DLTs", sc.mean_toxicities))
            stop_rows = "".join(
                f"<tr><td>{escape(reason)}</td><td>{fmt(freq)}</td></tr>"
                for reason, freq in sc.stop_reason_frequency
            )
            parts.append(
                "<table><caption>Stopping reasons</caption><thead><tr><th>Reason</th>"
                f"<th>Frequency</th></tr></thead><tbody>{stop_rows}</tbody></table>"
            )
            titration_rows = "".join(
                f"<tr><td>{escape(reason)}</td><td>{fmt(freq)}</td></tr>"
                for reason, freq in sc.titration_end_reason_frequency
            )
            parts.append(
                "<table><caption>Titration end reasons</caption><thead><tr><th>Reason</th>"
                f"<th>Frequency</th></tr></thead><tbody>{titration_rows}</tbody></table>"
            )
            parts.append("</section>")
            scenario_sections.append("".join(parts))

        content = (
            '<!doctype html><html lang="en"><head><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width,initial-scale=1">'
            f"<title>{escape(self.title)}</title>"
            "<style>body{font:16px system-ui,sans-serif;max-width:1100px;margin:2em auto;"
            "padding:0 1em;color:#202124}table{border-collapse:collapse;width:100%;"
            "margin:1em 0 2em}th,td{border:1px solid #bbc;padding:.45em;text-align:left}"
            "section{border-top:2px solid #ddd;margin-top:2em}</style></head><body>"
            f"<h1>{escape(self.title)}</h1>"
            "<p>Captured-input Python protocol and operating-characteristic report for BOIN "
            "drug-combination designs (including V2.6.4.0 accelerated titration caps, "
            "moderate-toxicity titration stopping, 3+3 run-in at target 0.25, and bounded MTD "
            "selection for single-MTD mode). Native Shiny document/RNG parity and waterfall "
            "titration caps/moderate-toxicity stopping remain separate.</p>"
            f"<table><caption>Design and simulation settings</caption><tbody>{settings_rows}"
            f"</tbody></table>{desirability_html}{''.join(scenario_sections)}"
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


def boin_combination_report(
    design: BOINCombDesign,
    scenarios: Sequence[BOINCombReportScenario],
    *,
    mode: Literal["single", "waterfall"] = "single",
    cohorts: int = 20,
    cohort_budgets: ArrayLike | None = None,
    cohort_size: int = 3,
    trials: int = 1000,
    start_dose: Sequence[int] | int | None = None,
    titration: bool = False,
    titration_cap: int | None = None,
    moderate_toxicity: ArrayLike | None = None,
    waterfall_early_stop_patients: int = 12,
    bound_mtd: bool = False,
    desirability_sample_sizes: ArrayLike | None = (0, 3, 6, 9),
    seed: int = 128,
    title: str = "BOIN combination protocol report",
) -> BOINCombReport:
    """Preflight inputs, run BOINComb single-MTD or waterfall OC, and capture report."""
    report_title = _label(title, "title", limit=256)
    snapshot = _capture_design(design)
    if mode not in ("single", "waterfall"):
        raise ValueError("mode must be 'single' or 'waterfall'")
    if not isinstance(scenarios, (list, tuple)) or not 1 <= len(scenarios) <= _MAX_SCENARIOS:
        raise ValueError(f"scenarios must contain 1..{_MAX_SCENARIOS} entries")
    captured: list[BOINCombReportScenario] = []
    for scenario in scenarios:
        if not isinstance(scenario, BOINCombReportScenario):
            raise ValueError("each scenario must be a BOINCombReportScenario")
        captured.append(BOINCombReportScenario(scenario.label, scenario.true_toxicity))
    labels = [sc.label for sc in captured]
    if len(set(labels)) != len(labels):
        raise ValueError("scenario labels must be unique")
    rows = len(captured[0]._grid)
    cols = len(captured[0]._grid[0])
    if any(len(sc._grid) != rows or len(sc._grid[0]) != cols for sc in captured):
        raise ValueError("all scenarios must have the same dose-matrix shape")
    size = _integer(cohort_size, "cohort_size", 1, 200)
    repetitions = _integer(trials, "trials", 1, 100_000)
    seed_value = _integer(seed, "seed", 0, 2**64 - 1)
    if not isinstance(titration, (bool, np.bool_)):
        raise ValueError("titration must be boolean")
    use_titration = bool(titration)
    if snapshot.three_plus_three_run_in and use_titration:
        raise ValueError("titration and three_plus_three_run_in cannot both be enabled")
    if not use_titration and (titration_cap is not None or moderate_toxicity is not None):
        raise ValueError("titration options require titration=True")
    if not isinstance(bound_mtd, (bool, np.bool_)):
        raise ValueError("bound_mtd must be boolean")
    bound = bool(bound_mtd)

    resolved_cohorts: int | None
    resolved_budgets: tuple[int, ...] | None
    resolved_start: tuple[int, int] | int
    resolved_wf_early: int | None
    resolved_cap: int | None = None
    resolved_moderate: tuple[tuple[float, ...], ...] | None = None
    if titration_cap is not None:
        resolved_cap = _integer(titration_cap, "titration_cap", 1, 1000)
    if moderate_toxicity is not None:
        resolved_moderate = _truth_matrix(moderate_toxicity)
        if len(resolved_moderate) != rows or len(resolved_moderate[0]) != cols:
            raise ValueError("moderate_toxicity must match scenario dose-matrix shape")
        mod_arr = np.asarray(resolved_moderate, dtype=np.float64)
        for sc in captured:
            if np.any(mod_arr + np.asarray(sc._grid, dtype=np.float64) > 1.0):
                raise ValueError(
                    "moderate_toxicity must be mutually exclusive with DLT in every scenario"
                )
    if mode == "single":
        if cohort_budgets is not None:
            raise ValueError("cohort_budgets is only used when mode='waterfall'")
        resolved_cohorts = _integer(cohorts, "cohorts", 1, 500)
        resolved_budgets = None
        resolved_wf_early = None
        if start_dose is None:
            resolved_start = (1, 1)
        elif isinstance(start_dose, (list, tuple, np.ndarray)):
            arr = list(start_dose)
            if len(arr) != 2:
                raise ValueError("start_dose for single mode must be a (row, col) pair")
            resolved_start = (
                _integer(arr[0], "start_dose[0]", 1, rows),
                _integer(arr[1], "start_dose[1]", 1, cols),
            )
        else:
            raise ValueError("start_dose for single mode must be a (row, col) pair")
        max_esc = rows - resolved_start[0] + cols - resolved_start[1]
        extra = (
            (min(resolved_cap, max_esc) if resolved_cap is not None else max_esc)
            if (use_titration and size > 1)
            else 0
        )
        planned_patients = resolved_cohorts * size + extra
        if planned_patients > 1000:
            raise ValueError("planned enrollment plus titration must not exceed 1000 patients")
    else:
        if resolved_cap is not None or resolved_moderate is not None:
            raise ValueError(
                "titration_cap and moderate_toxicity are currently only supported for mode='single'"
            )
        if cohort_budgets is None:
            raise ValueError("cohort_budgets is required when mode='waterfall'")
        budgets_tuple, maximum = _budgets(cohort_budgets, rows, size)
        resolved_cohorts = None
        resolved_budgets = budgets_tuple
        resolved_wf_early = _integer(
            waterfall_early_stop_patients, "waterfall_early_stop_patients", 1, 1000
        )
        staircase_len = len(_initial_space(rows, cols))
        resolved_start = (
            1 if start_dose is None else _integer(start_dose, "start_dose", 1, staircase_len)
        )
        extra = (staircase_len - 1) if (use_titration and size > 1) else 0
        planned_patients = maximum + extra
        if planned_patients > 1000:
            raise ValueError("planned enrollment plus titration must not exceed 1000 patients")

    dose_cells = rows * cols
    if repetitions * dose_cells > _MAX_TRIAL_DOSE_CELLS:
        raise ValueError("each scenario may use at most 1000000 trial-dose cells")
    if repetitions * planned_patients * len(captured) > _MAX_PATIENT_REPLICATES:
        raise ValueError("aggregate simulated patient replications exceed 2000000")

    desirability = (
        None
        if desirability_sample_sizes is None
        else boin_combination_desirability_table(snapshot, desirability_sample_sizes)
    )

    per_scenario_seeds = _scenario_seeds(seed_value, len(captured))
    rng_note = (
        "One 64-bit integer seed derived from SeedSequence.spawn per scenario in request order; "
        "each simulation runs serially with its recorded seed."
    )
    inputs_payload: dict[str, Any] = {
        "title": report_title,
        "mode": mode,
        "design": {
            "target": snapshot.target,
            "safe_probability": snapshot.safe_probability,
            "toxic_probability": snapshot.toxic_probability,
            "elimination_probability": snapshot.elimination_probability,
            "extra_safe": snapshot.extra_safe,
            "safety_offset": snapshot.safety_offset,
            "early_stop_patients": snapshot.early_stop_patients,
            "three_plus_three_run_in": snapshot.three_plus_three_run_in,
        },
        "cohorts": resolved_cohorts,
        "cohort_budgets": None if resolved_budgets is None else list(resolved_budgets),
        "cohort_size": size,
        "trials": repetitions,
        "start_dose": list(resolved_start) if isinstance(resolved_start, tuple) else resolved_start,
        "titration": use_titration,
        "titration_cap": resolved_cap,
        "moderate_toxicity": (
            None if resolved_moderate is None else [list(row) for row in resolved_moderate]
        ),
        "waterfall_early_stop_patients": resolved_wf_early,
        "bound_mtd": bound,
        "desirability_sample_sizes": (
            None
            if desirability_sample_sizes is None
            else [int(x) for x in count(desirability_sample_sizes, "desirability_sample_sizes")]
        ),
        "seed": seed_value,
        "scenario_seeds": per_scenario_seeds,
        "scenarios": [
            {"label": sc.label, "true_toxicity": [list(row) for row in sc._grid]} for sc in captured
        ],
    }
    inputs_json = json.dumps(inputs_payload, allow_nan=False, indent=2)

    summaries: list[BOINCombScenarioSummary] = []
    for scenario, sc_seed in zip(captured, per_scenario_seeds, strict=True):
        grid = np.asarray(scenario._grid, dtype=np.float64)
        if mode == "single":
            assert resolved_cohorts is not None and isinstance(resolved_start, tuple)
            sim = simulate_boin_combination(
                snapshot,
                grid,
                cohorts=resolved_cohorts,
                cohort_size=size,
                trials=repetitions,
                start_dose=resolved_start,
                titration=use_titration,
                titration_cap=resolved_cap,
                moderate_toxicity=(
                    None
                    if resolved_moderate is None
                    else np.asarray(resolved_moderate, dtype=np.float64)
                ),
                bound_mtd=bound,
                rng=sc_seed,
            )
            stop_counts = Counter(sim.stop_reason)
            titration_counts = Counter(sim.titration_end_reason)
            mean_mod = (
                tuple(
                    tuple(float(x) for x in row)
                    for row in sim.titration_moderate_toxicities.mean(axis=0)
                )
                if resolved_moderate is not None
                else None
            )
            summaries.append(
                BOINCombScenarioSummary(
                    label=scenario.label,
                    scenario_seed=sc_seed,
                    true_toxicity=scenario._grid,
                    mean_patients=tuple(tuple(float(x) for x in row) for row in sim.mean_patients),
                    mean_toxicities=tuple(
                        tuple(float(x) for x in row) for row in sim.mean_toxicities
                    ),
                    stop_reason_frequency=tuple(
                        (reason, stop_counts[reason] / repetitions)
                        for reason in sorted(stop_counts)
                    ),
                    titration_end_reason_frequency=tuple(
                        (reason, titration_counts[reason] / repetitions)
                        for reason in sorted(titration_counts)
                    ),
                    selection_probability=tuple(
                        tuple(float(x) for x in row) for row in sim.selection_probability
                    ),
                    selection_mcse=tuple(
                        tuple(float(x) for x in row) for row in sim.selection_mcse
                    ),
                    no_selection_probability=float(sim.selection_probability[0, 0]),
                    no_selection_mcse=float(sim.selection_mcse[0, 0]),
                    mean_titration_moderate_toxicities=mean_mod,
                )
            )
            del sim
        else:
            assert (
                resolved_budgets is not None
                and isinstance(resolved_start, int)
                and resolved_wf_early is not None
            )
            wf = simulate_boin_waterfall(
                snapshot,
                grid,
                resolved_budgets,
                cohort_size=size,
                trials=repetitions,
                start_dose=resolved_start,
                early_stop_patients=resolved_wf_early,
                bound_mtd=bound,
                titration=use_titration,
                rng=sc_seed,
            )
            stop_counts = Counter(wf.stop_reason)
            titration_counts = Counter(wf.titration_end_reason)
            summaries.append(
                BOINCombScenarioSummary(
                    label=scenario.label,
                    scenario_seed=sc_seed,
                    true_toxicity=scenario._grid,
                    mean_patients=tuple(tuple(float(x) for x in row) for row in wf.mean_patients),
                    mean_toxicities=tuple(
                        tuple(float(x) for x in row) for row in wf.mean_toxicities
                    ),
                    stop_reason_frequency=tuple(
                        (reason, stop_counts[reason] / repetitions)
                        for reason in sorted(stop_counts)
                    ),
                    titration_end_reason_frequency=tuple(
                        (reason, titration_counts[reason] / repetitions)
                        for reason in sorted(titration_counts)
                    ),
                    waterfall_selection_probability=tuple(
                        tuple(float(x) for x in row) for row in wf.selection_probability
                    ),
                    waterfall_selection_mcse=tuple(
                        tuple(float(x) for x in row) for row in wf.selection_mcse
                    ),
                    waterfall_no_selection_probability=tuple(
                        float(x) for x in wf.no_selection_probability
                    ),
                    waterfall_no_selection_mcse=tuple(float(x) for x in wf.no_selection_mcse),
                    mean_total_patients=float(np.mean(wf.total_patients)),
                    mean_total_toxicities=float(np.mean(wf.total_toxicities)),
                )
            )
            del wf

    return BOINCombReport(
        title=report_title,
        mode=mode,
        design=snapshot,
        scenarios=tuple(summaries),
        cohorts=resolved_cohorts,
        cohort_budgets=resolved_budgets,
        cohort_size=size,
        trials=repetitions,
        start_dose=resolved_start,
        titration=use_titration,
        titration_cap=resolved_cap,
        moderate_toxicity=resolved_moderate,
        waterfall_early_stop_patients=resolved_wf_early,
        bound_mtd=bound,
        seed=seed_value,
        rng_convention=rng_note,
        desirability_table=desirability,
        inputs_json=inputs_json,
    )
