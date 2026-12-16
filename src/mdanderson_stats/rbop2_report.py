"""Captured-input, replayable JSON and HTML reports for two-arm BOP2 (rBOP2) designs.

Covers both single-binary (efficacy, toxicity) and paired-endpoint
(co-primary efficacy, efficacy-toxicity) rBOP2 workflows, including calibrated
``(lambda, gamma)`` cutoffs, compact stopping-boundary tables, paired-endpoint
combination rules, and exact or Monte Carlo operating characteristics.
"""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from html import escape
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from .rbop2_binary import Rbop2BinaryDesign, Rbop2BinaryOperatingCharacteristics
from .rbop2_paired import (
    CalibrationMethod,
    PairedEndpoint,
    Rbop2PairedCalibration,
    Rbop2PairedDesign,
    Rbop2PairedExactOC,
    Rbop2PairedSimulationOC,
    calibrate_rbop2_paired,
)
from .rbop2_parametric import (
    GridPreset,
    MonitoringMode,
    Rbop2BinaryParametricCalibration,
    Rbop2BoundaryRow,
    calibrate_rbop2_binary_parametric,
    rbop2_compact_boundary_table,
)

_MAX_INPUT_BYTES = 4 * 1024 * 1024
_MAX_SCENARIOS = 20

_BINARY_DESIGN_KEYS = {
    "looks",
    "calibration_prior",
    "analysis_prior",
    "endpoint",
    "monitoring",
    "margin",
    "control_rate",
    "alternative_experimental_rate",
    "null_experimental_rate",
    "alpha",
    "grid_preset",
    "lam_grid",
    "gamma_grid",
    "absolute_tolerance",
    "max_work",
}

_PAIRED_DESIGN_KEYS = {
    "looks",
    "calibration_prior",
    "analysis_prior",
    "endpoint",
    "monitoring",
    "margins",
    "control_probs",
    "null_experimental_probs",
    "alternative_experimental_probs",
    "alpha",
    "method",
    "calibration_repetitions",
    "calibration_seed",
    "simulation_repetitions",
    "simulation_seed",
    "grid_preset",
    "lam_grid",
    "gamma_grid",
    "absolute_tolerance",
    "max_work",
}


def _validate_text(value: str, name: str, *, max_len: int = 256) -> str:
    if (
        not isinstance(value, str)
        or not 1 <= len(value) <= max_len
        or any(ord(ch) < 32 or ord(ch) == 127 for ch in value)
    ):
        raise ValueError(
            f"{name} must be a nonempty string of at most {max_len} printable characters"
        )
    return value


def _plain(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def _write_atomic(path: str | Path, text: str) -> Path:
    destination = Path(path)
    temporary: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=destination.parent, delete=False
        ) as handle:
            temporary = handle.name
            handle.write(text)
        os.replace(temporary, destination)
    finally:
        if temporary is not None and os.path.exists(temporary):
            os.unlink(temporary)
    return destination


def _fmt(value: float | int | None, digits: int = 6) -> str:
    if value is None:
        return "Never"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    val = float(value)
    return "unavailable" if not np.isfinite(val) else f"{val:.{digits}g}"


def _fmt_mcse(mean: float, mcse: float) -> str:
    err = f"{mcse:.4g}" if np.isfinite(mcse) else "unavailable"
    return f"{mean:.6g} (MCSE {err})"


def _control_range(row: Rbop2BoundaryRow) -> str:
    if row.control_events_min == row.control_events_max:
        return str(row.control_events_min)
    return f"{row.control_events_min}~{row.control_events_max}"


def _render_boundary_table(
    heading: str,
    rows: tuple[Rbop2BoundaryRow, ...],
    *,
    is_toxicity: bool,
    show_superiority: bool,
) -> str:
    fut_col = (
        "Stop for toxicity if x_E - x_C >=" if is_toxicity else "Stop for futility if x_E - x_C <="
    )
    sup_col = (
        "Stop for superiority if x_E - x_C <="
        if is_toxicity
        else "Stop for superiority if x_E - x_C >="
    )
    headers = [
        "Look",
        "Control n",
        "Experimental n",
        "Control events",
        fut_col,
    ]
    if show_superiority:
        headers.append(sup_col)
    body = []
    for row in rows:
        cells = [
            str(row.look),
            str(row.n_control),
            str(row.n_experimental),
            _control_range(row),
            _fmt(row.futility_diff_cutoff),
        ]
        if show_superiority:
            cells.append(_fmt(row.superiority_diff_cutoff))
        body.append("<tr>" + "".join(f"<td>{escape(cell)}</td>" for cell in cells) + "</tr>")
    return (
        f"<h3>{escape(heading)}</h3>"
        "<table><thead><tr>"
        + "".join(f"<th>{escape(col)}</th>" for col in headers)
        + "</tr></thead><tbody>"
        + "".join(body)
        + "</tbody></table>"
    )


def _render_binary_oc(
    scenarios: list[dict[str, Any]],
    oc: Rbop2BinaryOperatingCharacteristics,
    *,
    monitoring: str,
) -> str:
    headers = [
        "Scenario",
        "Control rate",
        "Experimental rate",
        "Early futility (%)",
    ]
    if monitoring == "superiority_and_futility":
        headers.extend(["Early superiority (%)", "Total early stop (%)"])
    headers.extend(["Claim promising (%)", "Expected total N"])
    rows = []
    for idx, scen in enumerate(scenarios):
        early_fut = (
            float(oc.stop_futility[idx, :-1].sum()) if oc.stop_futility.shape[1] > 1 else 0.0
        )
        early_sup = (
            float(oc.stop_superiority[idx, :-1].sum()) if oc.stop_superiority.shape[1] > 1 else 0.0
        )
        cells = [
            str(scen["label"]),
            _fmt(scen["control_rate"]),
            _fmt(scen["experimental_rate"]),
            _fmt(early_fut * 100.0),
        ]
        if monitoring == "superiority_and_futility":
            cells.extend([_fmt(early_sup * 100.0), _fmt((early_fut + early_sup) * 100.0)])
        cells.extend(
            [
                _fmt(float(oc.overall_positive[idx]) * 100.0),
                _fmt(float(oc.expected_total_sample_size[idx])),
            ]
        )
        rows.append("<tr>" + "".join(f"<td>{escape(cell)}</td>" for cell in cells) + "</tr>")
    return (
        "<h2>Exact operating characteristics</h2>"
        "<table><thead><tr>"
        + "".join(f"<th>{escape(col)}</th>" for col in headers)
        + "</tr></thead><tbody>"
        + "".join(rows)
        + "</tbody></table>"
    )


def _render_paired_oc(
    scenarios: list[dict[str, Any]],
    oc: Rbop2PairedExactOC | Rbop2PairedSimulationOC,
    *,
    monitoring: str,
) -> str:
    if isinstance(oc, Rbop2PairedSimulationOC):
        title = (
            f"Monte Carlo operating characteristics ({oc.repetitions} repetitions, seed={oc.seed})"
        )
        note = (
            "<p>MCSE values quantify Monte Carlo simulation error, "
            "not clinical confidence intervals.</p>"
        )
    else:
        title = "Exact operating characteristics"
        note = "<p>Computed by deterministic exact multinomial dynamic programming.</p>"
    headers = [
        "Scenario",
        "Control [11,10,01,00]",
        "Experimental [11,10,01,00]",
        "Early futility",
    ]
    if monitoring == "superiority_and_futility":
        headers.extend(["Early superiority", "Total early stop"])
    headers.extend(["Claim promising", "Expected total N"])
    rows = []
    for idx, scen in enumerate(scenarios):
        pc_str = ", ".join(_fmt(x, 4) for x in scen["control_probs"])
        pe_str = ", ".join(_fmt(x, 4) for x in scen["experimental_probs"])
        if isinstance(oc, Rbop2PairedSimulationOC):
            ef_s = _fmt_mcse(float(oc.early_futility[idx]), float(oc.early_futility_mcse[idx]))
            es_s = _fmt_mcse(
                float(oc.early_superiority[idx]), float(oc.early_superiority_mcse[idx])
            )
            et_s = _fmt_mcse(float(oc.early_stopping[idx]), float(oc.early_stopping_mcse[idx]))
            pos_s = _fmt_mcse(float(oc.overall_positive[idx]), float(oc.overall_positive_mcse[idx]))
            en_s = _fmt_mcse(
                float(oc.expected_total_sample_size[idx]),
                float(oc.expected_total_sample_size_mcse[idx]),
            )
        else:
            ef_s = _fmt(float(oc.early_futility[idx]))
            es_s = _fmt(float(oc.early_superiority[idx]))
            et_s = _fmt(float(oc.early_stopping[idx]))
            pos_s = _fmt(float(oc.overall_positive[idx]))
            en_s = _fmt(float(oc.expected_total_sample_size[idx]))
        cells = [str(scen["label"]), pc_str, pe_str, ef_s]
        if monitoring == "superiority_and_futility":
            cells.extend([es_s, et_s])
        cells.extend([pos_s, en_s])
        rows.append("<tr>" + "".join(f"<td>{escape(cell)}</td>" for cell in cells) + "</tr>")
    return (
        f"<h2>{escape(title)}</h2>"
        + note
        + "<table><thead><tr>"
        + "".join(f"<th>{escape(col)}</th>" for col in headers)
        + "</tr></thead><tbody>"
        + "".join(rows)
        + "</tbody></table>"
    )


@dataclass(frozen=True)
class Rbop2Report:
    """Captured-input protocol and operating-characteristic report for two-arm BOP2."""

    title: str
    kind: str
    endpoint: str
    monitoring: str
    inputs_json: str
    calibration: Rbop2BinaryParametricCalibration | Rbop2PairedCalibration
    design: Rbop2BinaryDesign | Rbop2PairedDesign | None
    boundary_tables: tuple[tuple[str, tuple[Rbop2BoundaryRow, ...]], ...]
    operating_characteristics: (
        Rbop2BinaryOperatingCharacteristics | Rbop2PairedExactOC | Rbop2PairedSimulationOC | None
    )

    def to_html(self) -> str:
        """Render a self-contained HTML protocol and simulation report."""
        payload = json.loads(self.inputs_json)
        design_cfg = payload["design"]
        scenarios = payload["scenarios"]
        cal = self.calibration

        summary_items = [
            f"Endpoint: {self.endpoint}",
            f"Monitoring rule: {self.monitoring}",
            f"Nominal one-sided type-I error alpha: {_fmt(cal.alpha)}",
            f"Arm looks [experimental, control]: {design_cfg['looks']}",
            f"Max posterior quadrature error: {_fmt(cal.max_posterior_probability_error)}",
        ]
        if cal.selected_lam is not None and cal.selected_gamma is not None:
            assert cal.selected_cutoffs is not None
            summary_items.append(
                f"Calibrated parameters: lambda = {_fmt(cal.selected_lam)}, "
                f"gamma = {_fmt(cal.selected_gamma)}"
            )
            summary_items.append(
                "Lower cutoffs P_L(n_l): "
                + ", ".join(_fmt(float(x)) for x in cal.selected_cutoffs.lower_cutoffs)
            )
            summary_items.append(
                "Upper cutoffs P_U(n_l): "
                + ", ".join(_fmt(float(x)) for x in cal.selected_cutoffs.upper_cutoffs)
            )
        else:
            summary_items.append(
                "Calibration status: no candidate in the search grid met the "
                "type-I error constraint."
            )

        summary_html = (
            "<ul>" + "".join(f"<li>{escape(item)}</li>" for item in summary_items) + "</ul>"
        )

        rule_html = (
            "<h2>Decision rules</h2>"
            "<p>Futility/toxicity threshold: P_L(n_l) = lambda * (n_l / N)^gamma. "
            "Superiority threshold (when enabled): "
            "P_U(n_l) = 2 * Phi(Z_{(1+lambda)/2} / sqrt(n_l / N)) - 1.</p>"
        )
        if self.endpoint == "co_primary_efficacy":
            rule_html += (
                "<p>Co-primary / multiple efficacy combination rule: at interim looks, stop for "
                "superiority if either endpoint crosses P_U, stop for futility only if both "
                "endpoints cross P_L; at the final look, claim promising if either endpoint "
                "meets lambda.</p>"
            )
        elif self.endpoint == "efficacy_toxicity":
            rule_html += (
                "<p>Efficacy &amp; toxicity combination rule: toxicity has no early superiority "
                "stopping. At interim looks, stop for futility/toxicity if either endpoint "
                "crosses P_L; stop for superiority (when enabled) only if efficacy crosses P_U "
                "and toxicity does not cross P_L. At the final look, claim promising only if "
                "both efficacy and toxicity meet lambda.</p>"
            )

        boundaries_html = ""
        if self.boundary_tables:
            parts = ["<h2>Stopping boundaries</h2>"]
            for idx, (heading, rows) in enumerate(self.boundary_tables):
                is_tox = self.endpoint == "toxicity" or (
                    self.endpoint == "efficacy_toxicity" and idx == 1
                )
                show_sup = self.monitoring == "superiority_and_futility" and not (
                    self.endpoint == "efficacy_toxicity" and idx == 1
                )
                parts.append(
                    _render_boundary_table(
                        heading, rows, is_toxicity=is_tox, show_superiority=show_sup
                    )
                )
            boundaries_html = "".join(parts)

        oc_html = ""
        if self.operating_characteristics is not None:
            if isinstance(self.operating_characteristics, Rbop2BinaryOperatingCharacteristics):
                oc_html = _render_binary_oc(
                    scenarios, self.operating_characteristics, monitoring=self.monitoring
                )
            else:
                oc_html = _render_paired_oc(
                    scenarios, self.operating_characteristics, monitoring=self.monitoring
                )

        return (
            '<!doctype html><html lang="en"><meta charset="utf-8">'
            f"<title>{escape(self.title)}</title><body><h1>{escape(self.title)}</h1>"
            "<p>Two-arm Bayesian Optimal Phase II (rBOP2) design report. "
            "Reference: Zhao, Yang, Lee, Wang, and Yuan (2022), Statistics in "
            "Biopharmaceutical Research 14:423-432.</p>"
            "<h2>Design summary</h2>"
            + summary_html
            + rule_html
            + boundaries_html
            + oc_html
            + "<h2>Complete captured inputs</h2><pre>"
            + escape(self.inputs_json)
            + "</pre></body></html>"
        )

    def write_html(self, path: str | Path) -> Path:
        """Atomically write a self-contained HTML report; parent directory must exist."""
        return _write_atomic(path, self.to_html())

    def write_inputs(self, path: str | Path) -> Path:
        """Atomically write canonical JSON inputs suitable for ``replay_rbop2_report``."""
        return _write_atomic(path, self.inputs_json + "\n")


def rbop2_binary_report(
    looks: ArrayLike,
    *,
    calibration_prior: ArrayLike,
    endpoint: str,
    control_rate: float,
    alternative_experimental_rate: float,
    margin: float = 0.0,
    null_experimental_rate: float | None = None,
    alpha: float = 0.1,
    monitoring: MonitoringMode = "superiority_and_futility",
    analysis_prior: ArrayLike | None = None,
    scenarios: Sequence[tuple[str, float, float]] | None = None,
    lam_grid: ArrayLike | None = None,
    gamma_grid: ArrayLike | None = None,
    grid_preset: GridPreset = "shiny",
    absolute_tolerance: float = 1e-9,
    max_work: int = 1_000_000_000,
    title: str = "Two-arm BOP2 binary design report",
) -> Rbop2Report:
    """Calibrate a binary rBOP2 design, evaluate scenarios, and capture replayable inputs.

    ``scenarios`` is an optional sequence of ``(label, experimental_rate, control_rate)``
    tuples; if omitted, the calibrated null and alternative scenarios are evaluated.
    """
    clean_title = _validate_text(title, "title")
    cal = calibrate_rbop2_binary_parametric(
        looks,
        calibration_prior=calibration_prior,
        endpoint=endpoint,
        control_rate=control_rate,
        alternative_experimental_rate=alternative_experimental_rate,
        margin=margin,
        null_experimental_rate=null_experimental_rate,
        alpha=alpha,
        monitoring=monitoring,
        analysis_prior=analysis_prior,
        lam_grid=lam_grid,
        gamma_grid=gamma_grid,
        grid_preset=grid_preset,
        absolute_tolerance=absolute_tolerance,
        max_work=max_work,
    )
    scenario_list: list[dict[str, Any]]
    if scenarios is None:
        scenario_list = [
            {
                "label": "Null",
                "experimental_rate": float(cal.null_rates[0]),
                "control_rate": float(cal.null_rates[1]),
            },
            {
                "label": "Alternative",
                "experimental_rate": float(cal.alternative_rates[0]),
                "control_rate": float(cal.alternative_rates[1]),
            },
        ]
    else:
        if not 1 <= len(scenarios) <= _MAX_SCENARIOS:
            raise ValueError(f"scenarios must contain 1..{_MAX_SCENARIOS} entries")
        scenario_list = []
        for label, pe, pc in scenarios:
            clean_label = _validate_text(label, "scenario label", max_len=100)
            pe_f, pc_f = float(pe), float(pc)
            if not (0.0 <= pe_f <= 1.0 and 0.0 <= pc_f <= 1.0):
                raise ValueError("scenario rates must lie in [0, 1]")
            scenario_list.append(
                {"label": clean_label, "experimental_rate": pe_f, "control_rate": pc_f}
            )

    boundary_tables: tuple[tuple[str, tuple[Rbop2BoundaryRow, ...]], ...] = ()
    oc: Rbop2BinaryOperatingCharacteristics | None = None
    if cal.selected_design is not None:
        compact = rbop2_compact_boundary_table(cal.selected_design, monitoring=cal.monitoring)
        heading = (
            "Table 1: Toxicity stopping boundaries"
            if cal.endpoint == "toxicity"
            else "Table 1: Efficacy stopping boundaries"
        )
        boundary_tables = ((heading, compact),)
        oc = cal.selected_design.operating_characteristics(
            [item["experimental_rate"] for item in scenario_list],
            [item["control_rate"] for item in scenario_list],
        )

    payload = {
        "format_version": 1,
        "kind": "binary",
        "title": clean_title,
        "design": {
            "looks": _plain(cal.looks),
            "calibration_prior": _plain(cal.calibration_prior),
            "analysis_prior": _plain(cal.analysis_prior),
            "endpoint": cal.endpoint,
            "monitoring": cal.monitoring,
            "margin": float(cal.margin),
            "control_rate": float(cal.alternative_rates[1]),
            "alternative_experimental_rate": float(cal.alternative_rates[0]),
            "null_experimental_rate": float(cal.null_rates[0]),
            "alpha": float(cal.alpha),
            "grid_preset": str(grid_preset).lower(),
            "lam_grid": None if lam_grid is None else _plain(cal.lam_grid),
            "gamma_grid": None if gamma_grid is None else _plain(cal.gamma_grid),
            "absolute_tolerance": float(absolute_tolerance),
            "max_work": int(max_work),
        },
        "scenarios": scenario_list,
    }
    encoded = json.dumps(payload, allow_nan=False, indent=2)
    return Rbop2Report(
        title=clean_title,
        kind="binary",
        endpoint=cal.endpoint,
        monitoring=cal.monitoring,
        inputs_json=encoded,
        calibration=cal,
        design=cal.selected_design,
        boundary_tables=boundary_tables,
        operating_characteristics=oc,
    )


def rbop2_paired_report(
    looks: ArrayLike,
    *,
    calibration_prior: ArrayLike,
    endpoint: PairedEndpoint,
    control_probs: ArrayLike,
    alternative_experimental_probs: ArrayLike,
    margins: tuple[float, float] = (0.0, 0.0),
    null_experimental_probs: ArrayLike | None = None,
    alpha: float = 0.1,
    monitoring: MonitoringMode = "superiority_and_futility",
    analysis_prior: ArrayLike | None = None,
    method: CalibrationMethod = "monte_carlo",
    calibration_repetitions: int = 10_000,
    calibration_seed: int = 1024,
    simulation_repetitions: int | None = None,
    simulation_seed: int | None = None,
    scenarios: Sequence[tuple[str, ArrayLike, ArrayLike]] | None = None,
    lam_grid: ArrayLike | None = None,
    gamma_grid: ArrayLike | None = None,
    grid_preset: GridPreset = "shiny",
    absolute_tolerance: float = 1e-9,
    max_work: int = 200_000_000,
    title: str = "Two-arm BOP2 paired-endpoint design report",
) -> Rbop2Report:
    """Calibrate a paired-endpoint rBOP2 design, evaluate scenarios, and capture inputs.

    ``scenarios`` is an optional sequence of
    ``(label, experimental_probs_4, control_probs_4)`` tuples.
    """
    clean_title = _validate_text(title, "title")
    cal = calibrate_rbop2_paired(
        looks,
        calibration_prior=calibration_prior,
        endpoint=endpoint,
        control_probs=control_probs,
        alternative_experimental_probs=alternative_experimental_probs,
        margins=margins,
        null_experimental_probs=null_experimental_probs,
        alpha=alpha,
        monitoring=monitoring,
        analysis_prior=analysis_prior,
        method=method,
        repetitions=calibration_repetitions,
        seed=calibration_seed,
        lam_grid=lam_grid,
        gamma_grid=gamma_grid,
        grid_preset=grid_preset,
        absolute_tolerance=absolute_tolerance,
        max_work=max_work,
    )
    scenario_list: list[dict[str, Any]]
    if scenarios is None:
        scenario_list = [
            {
                "label": "Null",
                "experimental_probs": _plain(cal.null_experimental_probs),
                "control_probs": _plain(cal.control_probs),
            },
            {
                "label": "Alternative",
                "experimental_probs": _plain(cal.alternative_experimental_probs),
                "control_probs": _plain(cal.control_probs),
            },
        ]
    else:
        if not 1 <= len(scenarios) <= _MAX_SCENARIOS:
            raise ValueError(f"scenarios must contain 1..{_MAX_SCENARIOS} entries")
        scenario_list = []
        for label, pe_raw, pc_raw in scenarios:
            clean_label = _validate_text(label, "scenario label", max_len=100)
            pe_arr = np.asarray(pe_raw, dtype=np.float64)
            pc_arr = np.asarray(pc_raw, dtype=np.float64)
            if pe_arr.shape != (4,) or pc_arr.shape != (4,):
                raise ValueError("paired scenario probability vectors must have length 4")
            scenario_list.append(
                {
                    "label": clean_label,
                    "experimental_probs": _plain(pe_arr),
                    "control_probs": _plain(pc_arr),
                }
            )

    sim_reps = (
        None
        if cal.method == "exact"
        else int(
            calibration_repetitions if simulation_repetitions is None else simulation_repetitions
        )
    )
    sim_seed = (
        None
        if cal.method == "exact"
        else int(calibration_seed if simulation_seed is None else simulation_seed)
    )

    boundary_tables: tuple[tuple[str, tuple[Rbop2BoundaryRow, ...]], ...] = ()
    oc: Rbop2PairedExactOC | Rbop2PairedSimulationOC | None = None
    if cal.selected_design is not None:
        bt = cal.selected_design.boundary_table()
        if cal.endpoint == "co_primary_efficacy":
            h1 = "Table 1: Efficacy 1 stopping boundaries"
            h2 = "Table 2: Efficacy 2 stopping boundaries"
        else:
            h1 = "Table 1: Efficacy stopping boundaries"
            h2 = "Table 2: Toxicity stopping boundaries"
        boundary_tables = ((h1, bt.endpoint1_compact), (h2, bt.endpoint2_compact))
        pe_batch = [item["experimental_probs"] for item in scenario_list]
        pc_batch = [item["control_probs"] for item in scenario_list]
        if cal.method == "exact":
            oc = cal.selected_design.exact_operating_characteristics(
                pe_batch, pc_batch, max_work=max_work
            )
        else:
            assert sim_reps is not None and sim_seed is not None
            oc = cal.selected_design.simulate_operating_characteristics(
                pe_batch, pc_batch, repetitions=sim_reps, seed=sim_seed, max_work=max_work
            )

    payload = {
        "format_version": 1,
        "kind": "paired",
        "title": clean_title,
        "design": {
            "looks": _plain(cal.looks),
            "calibration_prior": _plain(cal.calibration_prior),
            "analysis_prior": _plain(cal.analysis_prior),
            "endpoint": cal.endpoint,
            "monitoring": cal.monitoring,
            "margins": [float(cal.margins[0]), float(cal.margins[1])],
            "control_probs": _plain(cal.control_probs),
            "null_experimental_probs": _plain(cal.null_experimental_probs),
            "alternative_experimental_probs": _plain(cal.alternative_experimental_probs),
            "alpha": float(cal.alpha),
            "method": cal.method,
            "calibration_repetitions": cal.repetitions,
            "calibration_seed": cal.seed,
            "simulation_repetitions": sim_reps,
            "simulation_seed": sim_seed,
            "grid_preset": str(grid_preset).lower(),
            "lam_grid": None if lam_grid is None else _plain(cal.lam_grid),
            "gamma_grid": None if gamma_grid is None else _plain(cal.gamma_grid),
            "absolute_tolerance": float(absolute_tolerance),
            "max_work": int(max_work),
        },
        "scenarios": scenario_list,
    }
    encoded = json.dumps(payload, allow_nan=False, indent=2)
    return Rbop2Report(
        title=clean_title,
        kind="paired",
        endpoint=cal.endpoint,
        monitoring=cal.monitoring,
        inputs_json=encoded,
        calibration=cal,
        design=cal.selected_design,
        boundary_tables=boundary_tables,
        operating_characteristics=oc,
    )


def replay_rbop2_report(inputs_json: str) -> Rbop2Report:
    """Strictly validate captured rBOP2 JSON inputs and replay the report deterministically."""
    if (
        not isinstance(inputs_json, str)
        or len(inputs_json) > _MAX_INPUT_BYTES
        or len(inputs_json.encode("utf-8")) > _MAX_INPUT_BYTES
    ):
        raise ValueError("report inputs must be a JSON string of at most 4 MiB")

    def unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"duplicate JSON key: {key}")
            result[key] = value
        return result

    def reject_constant(value: str) -> Any:
        raise ValueError(f"nonfinite JSON constant: {value}")

    try:
        payload = json.loads(inputs_json, object_pairs_hook=unique, parse_constant=reject_constant)
    except (json.JSONDecodeError, RecursionError) as exc:
        raise ValueError("invalid rBOP2 report JSON") from exc

    if (
        not isinstance(payload, dict)
        or set(payload) != {"format_version", "kind", "title", "design", "scenarios"}
        or type(payload["format_version"]) is not int
        or payload["format_version"] != 1
    ):
        raise ValueError("unsupported rBOP2 report input schema")

    kind = payload["kind"]
    design = payload["design"]
    scenarios = payload["scenarios"]
    if not isinstance(design, dict) or not isinstance(scenarios, list) or not scenarios:
        raise ValueError("invalid design or scenarios block")

    if kind == "binary":
        if set(design) != _BINARY_DESIGN_KEYS:
            raise ValueError("incomplete or unknown binary design fields")
        scen_tuples: list[tuple[str, float, float]] = []
        for item in scenarios:
            if not isinstance(item, dict) or set(item) != {
                "label",
                "experimental_rate",
                "control_rate",
            }:
                raise ValueError("invalid binary scenario entry")
            scen_tuples.append((item["label"], item["experimental_rate"], item["control_rate"]))
        return rbop2_binary_report(
            design["looks"],
            calibration_prior=design["calibration_prior"],
            analysis_prior=design["analysis_prior"],
            endpoint=design["endpoint"],
            monitoring=design["monitoring"],
            margin=design["margin"],
            control_rate=design["control_rate"],
            alternative_experimental_rate=design["alternative_experimental_rate"],
            null_experimental_rate=design["null_experimental_rate"],
            alpha=design["alpha"],
            scenarios=scen_tuples,
            lam_grid=design["lam_grid"],
            gamma_grid=design["gamma_grid"],
            grid_preset=design["grid_preset"],
            absolute_tolerance=design["absolute_tolerance"],
            max_work=design["max_work"],
            title=payload["title"],
        )

    if kind == "paired":
        if set(design) != _PAIRED_DESIGN_KEYS:
            raise ValueError("incomplete or unknown paired design fields")
        margins_raw = design["margins"]
        if not isinstance(margins_raw, list) or len(margins_raw) != 2:
            raise ValueError("margins must be a 2-element list")
        paired_scens: list[tuple[str, ArrayLike, ArrayLike]] = []
        for item in scenarios:
            if not isinstance(item, dict) or set(item) != {
                "label",
                "experimental_probs",
                "control_probs",
            }:
                raise ValueError("invalid paired scenario entry")
            paired_scens.append((item["label"], item["experimental_probs"], item["control_probs"]))
        cal_reps = (
            10_000
            if design["calibration_repetitions"] is None
            else design["calibration_repetitions"]
        )
        cal_seed = 1024 if design["calibration_seed"] is None else design["calibration_seed"]
        return rbop2_paired_report(
            design["looks"],
            calibration_prior=design["calibration_prior"],
            analysis_prior=design["analysis_prior"],
            endpoint=design["endpoint"],
            monitoring=design["monitoring"],
            margins=(float(margins_raw[0]), float(margins_raw[1])),
            control_probs=design["control_probs"],
            null_experimental_probs=design["null_experimental_probs"],
            alternative_experimental_probs=design["alternative_experimental_probs"],
            alpha=design["alpha"],
            method=design["method"],
            calibration_repetitions=cal_reps,
            calibration_seed=cal_seed,
            simulation_repetitions=design["simulation_repetitions"],
            simulation_seed=design["simulation_seed"],
            scenarios=paired_scens,
            lam_grid=design["lam_grid"],
            gamma_grid=design["gamma_grid"],
            grid_preset=design["grid_preset"],
            absolute_tolerance=design["absolute_tolerance"],
            max_work=design["max_work"],
            title=payload["title"],
        )

    raise ValueError(f"unsupported rBOP2 report kind: {kind!r}")
