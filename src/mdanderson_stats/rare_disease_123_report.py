"""Captured-input JSON and HTML protocol/scenario reports for 1+2+3 (1+a+b)."""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass
from html import escape
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from ._validation import finite
from .bayesian_monitoring import _integer
from .merit_simulation import _correlation, _rates
from .rare_disease_123 import RareDisease123Design
from .rare_disease_123_simulation import simulate_rare_disease_123

_FORMAT_VERSION = 1
_MAX_JSON_BYTES = 4 * 1024 * 1024
_MAX_SCENARIOS = 40
_MAX_TRIALS = 100_000


def _label(value: object, name: str) -> str:
    if not isinstance(value, str) or not 1 <= len(value) <= 160:
        raise ValueError(f"{name} must be a nonempty string of at most 160 characters")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in value):
        raise ValueError(f"{name} must not contain control characters")
    return value


def _write_atomic(path: str | Path, content: str) -> Path:
    destination = Path(path)
    temporary: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=destination.parent, delete=False
        ) as handle:
            temporary = handle.name
            handle.write(content)
        os.replace(temporary, destination)
    finally:
        if temporary is not None and os.path.exists(temporary):
            os.unlink(temporary)
    return destination


@dataclass(frozen=True)
class RareDisease123ReportScenario:
    """Immutable operating-characteristic scenario for a 1+2+3 protocol report."""

    label: str
    toxicity_rates: tuple[float, ...]
    efficacy_rates: tuple[float, ...]
    correlation: float = 0.1
    start_dose: int = 1

    def __init__(
        self,
        label: str,
        toxicity_rates: ArrayLike,
        efficacy_rates: ArrayLike,
        *,
        correlation: float = 0.1,
        start_dose: int = 1,
    ) -> None:
        clean_label = _label(label, "label")
        tox = finite(toxicity_rates, "toxicity_rates")
        if tox.ndim != 1 or not 2 <= tox.size <= 20:
            raise ValueError("toxicity_rates must contain 2..20 dose probabilities")
        doses = int(tox.size)
        tox_checked = _rates(tox, doses, "toxicity_rates")
        eff_checked = _rates(efficacy_rates, doses, "efficacy_rates")
        rho = _correlation(correlation)
        start = _integer(start_dose, "start_dose")
        if not 1 <= start <= doses:
            raise ValueError("start_dose must identify a dose")
        object.__setattr__(self, "label", clean_label)
        object.__setattr__(self, "toxicity_rates", tuple(float(x) for x in tox_checked))
        object.__setattr__(self, "efficacy_rates", tuple(float(x) for x in eff_checked))
        object.__setattr__(self, "correlation", float(rho))
        object.__setattr__(self, "start_dose", int(start))


@dataclass(frozen=True)
class RareDisease123ScenarioSummary:
    """Compact operating-characteristic summary for one 1+a+b scenario."""

    label: str
    toxicity_rates: tuple[float, ...]
    efficacy_rates: tuple[float, ...]
    correlation: float
    start_dose: int
    selection_probability: tuple[float, ...]
    selection_mcse: tuple[float, ...]
    mean_patients: tuple[float, ...]
    mean_toxicities: tuple[float, ...]
    mean_responses: tuple[float, ...]


@dataclass(frozen=True)
class RareDisease123Report:
    """Captured-input protocol and scenario report for 1+2+3 / 1+a+b designs."""

    title: str
    design: RareDisease123Design
    scenarios: tuple[RareDisease123ScenarioSummary, ...]
    trials: int
    seed: int
    inputs_json: str

    def to_json(self) -> str:
        """Return versioned, replayable JSON capturing all inputs and summaries."""
        return self.inputs_json

    def to_html(self) -> str:
        """Render a self-contained escaped HTML protocol and OC report."""
        d = self.design
        le, ld = d.toxicity_boundaries
        sizes = d.cumulative_cohort_sizes[1:]
        min_resp = d.efficacy_admissibility_min_responses(sizes)
        adm_rows = "".join(
            f"<tr><td>{int(n)}</td><td>{int(r)}</td></tr>"
            for n, r in zip(sizes, min_resp, strict=True)
        )
        settings = (
            ("Cohort schedule (1+a+b)", f"1+{d.second_cohort_size}+{d.third_cohort_size}"),
            ("Cumulative cohort counts", ", ".join(str(x) for x in d.cumulative_cohort_sizes)),
            ("Efficacy Beta prior", f"Beta({d.efficacy_prior[0]:g}, {d.efficacy_prior[1]:g})"),
            ("Target toxicity (phi_T)", f"{d.target_toxicity:g}"),
            ("BOIN boundaries (lambda_e, lambda_d)", f"{le:.4f}, {ld:.4f}"),
            ("Minimum efficacy (phi_E)", f"{d.minimum_efficacy:g}"),
            ("Efficacy admissibility cutoff (c_E)", f"{d.efficacy_cutoff:g}"),
            ("Escalation cutoff (c_es)", f"{d.escalation_cutoff:g}"),
            ("Admissibility minimum patients", str(d.admissibility_min_patients)),
            ("Trials per scenario", str(self.trials)),
            ("NumPy seed", str(self.seed)),
        )
        settings_html = "".join(
            f"<tr><th>{escape(k)}</th><td>{escape(v)}</td></tr>" for k, v in settings
        )
        scenario_sections: list[str] = []
        for sc in self.scenarios:
            rows = "".join(
                f"<tr><td>Dose {j}</td><td>{sc.toxicity_rates[j - 1]:.4g}</td>"
                f"<td>{sc.efficacy_rates[j - 1]:.4g}</td>"
                f"<td>{sc.selection_probability[j]:.4f} (MCSE {sc.selection_mcse[j]:.4f})</td>"
                f"<td>{sc.mean_patients[j - 1]:.3f}</td>"
                f"<td>{sc.mean_toxicities[j - 1]:.3f}</td>"
                f"<td>{sc.mean_responses[j - 1]:.3f}</td></tr>"
                for j in range(1, len(sc.toxicity_rates) + 1)
            )
            scenario_sections.append(
                f"<section><h2>{escape(sc.label)}</h2>"
                f"<p>Latent correlation: {sc.correlation:g}; starting dose: {sc.start_dose}; "
                f"No OBD selected: {sc.selection_probability[0]:.4f} "
                f"(MCSE {sc.selection_mcse[0]:.4f}).</p>"
                "<table><thead><tr><th>Dose</th><th>True toxicity</th><th>True efficacy</th>"
                "<th>OBD selection</th><th>Mean patients</th><th>Mean DLTs</th>"
                "<th>Mean responses</th></tr></thead>"
                f"<tbody>{rows}</tbody></table></section>"
            )
        return (
            '<!doctype html><html lang="en"><head><meta charset="utf-8">'
            f"<title>{escape(self.title)}</title></head><body>"
            f"<h1>{escape(self.title)}</h1>"
            "<p>Complete-cohort 1+a+b rare-disease dose-finding protocol report "
            "(zero within-cohort staggering; live V1.1.0.0 verified rules).</p>"
            f"<table><caption>Design parameters</caption><tbody>{settings_html}</tbody></table>"
            "<table><caption>Efficacy admissibility minimum responses</caption>"
            "<thead><tr><th>Evaluated patients (n)</th><th>Minimum responses</th></tr></thead>"
            f"<tbody>{adm_rows}</tbody></table>"
            + "".join(scenario_sections)
            + f"<h2>Captured inputs</h2><pre>{escape(self.inputs_json)}</pre>"
            + "</body></html>\n"
        )

    def write_json(self, path: str | Path) -> Path:
        """Atomically save versioned replayable JSON inputs."""
        return _write_atomic(path, self.inputs_json + "\n")

    def write_html(self, path: str | Path) -> Path:
        """Atomically save a self-contained HTML protocol report."""
        return _write_atomic(path, self.to_html())


def rare_disease_123_report(
    design: RareDisease123Design,
    scenarios: tuple[RareDisease123ReportScenario, ...] | list[RareDisease123ReportScenario],
    *,
    trials: int = 1_000,
    seed: int,
    title: str = "1+2+3 protocol report",
) -> RareDisease123Report:
    """Run validated 1+a+b scenarios serially and capture portable JSON/HTML outputs."""
    if not isinstance(design, RareDisease123Design):
        raise TypeError("design must be a RareDisease123Design")
    clean_title = _label(title, "title")
    if not isinstance(scenarios, (tuple, list)) or not 1 <= len(scenarios) <= _MAX_SCENARIOS:
        raise ValueError(f"scenarios must contain 1..{_MAX_SCENARIOS} report scenarios")
    captured: list[RareDisease123ReportScenario] = []
    for item in scenarios:
        if not isinstance(item, RareDisease123ReportScenario):
            raise TypeError("each scenario must be a RareDisease123ReportScenario")
        captured.append(item)
    labels = [sc.label for sc in captured]
    if len(set(labels)) != len(labels):
        raise ValueError("scenario labels must be unique")
    reps = _integer(trials, "trials")
    if not 1 <= reps <= _MAX_TRIALS:
        raise ValueError(f"trials must be in [1, {_MAX_TRIALS}]")
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)):
        raise ValueError("seed must be an integer in [0, 2**64 - 1]")
    seed_val = int(seed)
    if not 0 <= seed_val < 2**64:
        raise ValueError("seed must be an integer in [0, 2**64 - 1]")

    generator = np.random.default_rng(seed_val)
    summaries: list[RareDisease123ScenarioSummary] = []
    for sc in captured:
        sim = simulate_rare_disease_123(
            design,
            sc.toxicity_rates,
            sc.efficacy_rates,
            trials=reps,
            correlation=sc.correlation,
            start_dose=sc.start_dose,
            rng=generator,
        )
        summaries.append(
            RareDisease123ScenarioSummary(
                label=sc.label,
                toxicity_rates=sc.toxicity_rates,
                efficacy_rates=sc.efficacy_rates,
                correlation=sc.correlation,
                start_dose=sc.start_dose,
                selection_probability=tuple(float(x) for x in sim.selection_probability),
                selection_mcse=tuple(float(x) for x in sim.selection_mcse),
                mean_patients=tuple(float(x) for x in sim.mean_patients),
                mean_toxicities=tuple(float(x) for x in sim.mean_toxicities),
                mean_responses=tuple(float(x) for x in sim.mean_responses),
            )
        )

    payload = {
        "format_version": _FORMAT_VERSION,
        "title": clean_title,
        "design": {
            "efficacy_prior": list(design.efficacy_prior),
            "target_toxicity": design.target_toxicity,
            "minimum_efficacy": design.minimum_efficacy,
            "efficacy_cutoff": design.efficacy_cutoff,
            "escalation_cutoff": design.escalation_cutoff,
            "second_cohort_size": design.second_cohort_size,
            "third_cohort_size": design.third_cohort_size,
            "admissibility_min_patients": design.admissibility_min_patients,
        },
        "trials": reps,
        "seed": seed_val,
        "scenarios": [
            {
                "label": sc.label,
                "toxicity_rates": list(sc.toxicity_rates),
                "efficacy_rates": list(sc.efficacy_rates),
                "correlation": sc.correlation,
                "start_dose": sc.start_dose,
            }
            for sc in captured
        ],
    }
    encoded = json.dumps(payload, allow_nan=False, indent=2)
    return RareDisease123Report(
        title=clean_title,
        design=design,
        scenarios=tuple(summaries),
        trials=reps,
        seed=seed_val,
        inputs_json=encoded,
    )


def load_rare_disease_123_report(inputs_json: str) -> RareDisease123Report:
    """Validate versioned JSON inputs and replay the exact 1+2+3 protocol report."""
    if (
        not isinstance(inputs_json, str)
        or len(inputs_json) > _MAX_JSON_BYTES
        or len(inputs_json.encode("utf-8")) > _MAX_JSON_BYTES
    ):
        raise ValueError("report inputs must be a JSON string of at most 4 MiB")

    def unique_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, v in pairs:
            if k in out:
                raise ValueError(f"duplicate JSON key: {k}")
            out[k] = v
        return out

    def reject_constant(token: str) -> Any:
        raise ValueError(f"nonfinite JSON constant: {token}")

    try:
        raw = json.loads(
            inputs_json, object_pairs_hook=unique_pairs, parse_constant=reject_constant
        )
    except (json.JSONDecodeError, RecursionError) as exc:
        raise ValueError("invalid 1+2+3 report JSON") from exc

    expected_top = {"format_version", "title", "design", "trials", "seed", "scenarios"}
    if (
        not isinstance(raw, dict)
        or set(raw) != expected_top
        or type(raw["format_version"]) is not int
        or raw["format_version"] != _FORMAT_VERSION
    ):
        raise ValueError("unsupported 1+2+3 report input schema")

    raw_design = raw["design"]
    expected_design = {
        "efficacy_prior",
        "target_toxicity",
        "minimum_efficacy",
        "efficacy_cutoff",
        "escalation_cutoff",
        "second_cohort_size",
        "third_cohort_size",
        "admissibility_min_patients",
    }
    if not isinstance(raw_design, dict) or set(raw_design) != expected_design:
        raise ValueError("incomplete or unknown 1+2+3 design fields")
    prior = raw_design["efficacy_prior"]
    if not isinstance(prior, list) or len(prior) != 2:
        raise ValueError("efficacy_prior must be a two-element list")
    design = RareDisease123Design(
        efficacy_prior=(prior[0], prior[1]),
        target_toxicity=raw_design["target_toxicity"],
        minimum_efficacy=raw_design["minimum_efficacy"],
        efficacy_cutoff=raw_design["efficacy_cutoff"],
        escalation_cutoff=raw_design["escalation_cutoff"],
        second_cohort_size=raw_design["second_cohort_size"],
        third_cohort_size=raw_design["third_cohort_size"],
        admissibility_min_patients=raw_design["admissibility_min_patients"],
    )

    raw_scenarios = raw["scenarios"]
    if not isinstance(raw_scenarios, list) or not raw_scenarios:
        raise ValueError("scenarios must be a nonempty list")
    expected_sc = {"label", "toxicity_rates", "efficacy_rates", "correlation", "start_dose"}
    scenarios: list[RareDisease123ReportScenario] = []
    for sc in raw_scenarios:
        if not isinstance(sc, dict) or set(sc) != expected_sc:
            raise ValueError("incomplete or unknown 1+2+3 scenario fields")
        scenarios.append(
            RareDisease123ReportScenario(
                sc["label"],
                sc["toxicity_rates"],
                sc["efficacy_rates"],
                correlation=sc["correlation"],
                start_dose=sc["start_dose"],
            )
        )
    return rare_disease_123_report(
        design,
        scenarios,
        trials=raw["trials"],
        seed=raw["seed"],
        title=raw["title"],
    )
