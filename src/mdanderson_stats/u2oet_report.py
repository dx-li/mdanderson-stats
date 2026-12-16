"""U2OET section 4.3 posterior histogram export and captured-input study reports.

Implements the 100-bin posterior histogram format (``PiE_PiT_U_Dx_Pn.txt``)
documented in User's Guide section 4.3 and self-contained JSON/HTML study
reports. Native prior-vector ordering (``U2OET_PriorMeans.txt`` /
``U2OET_PriorStdDeviations.txt``), native ``MakeFinalDecision`` eligibility,
split cohort rules, and section 4.3 histogram binning were verified directly
against ``U2OET.exe`` v1.8 under Docker+Wine.
"""

from __future__ import annotations

import html
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .u2oet import _real
from .u2oet_decision import U2OETAllocation, U2OETCriteria, U2OETPosterior, _integer
from .u2oet_desktop_study import U2OETDesktopBatch, U2OETDesktopStudy
from .u2oet_patients import U2OETPatientDecision
from .u2oet_summary import U2OETOperatingCharacteristics

_MAX_REPORT_JSON_BYTES = 16_000_000

_UNVERIFIED_NATIVE_CONTRACTS = {
    "native_prior_vector_ordering_verified": True,
    "native_prior_vector_ordering_note": (
        "Native U2OET_PriorMeans.txt and U2OET_PriorStdDeviations.txt coordinate "
        "ordering was verified live via U2OET.exe v1.8 option 4 across all four "
        "ModelTypes (PDS, CMI, PDS+CMI, GAO) and mapped via map_u2oet_native_priors."
    ),
    "native_make_final_decision_verified": True,
    "native_make_final_decision_note": (
        "Native MakeFinalDecision eligibility (no-skip envelope over tried doses "
        "without restricting to treated > 0) and full final follow-up were verified "
        "against U2OET.exe v1.8; available via final_scope='native'."
    ),
    "native_histogram_rounding_verified": True,
    "native_histogram_rounding_note": (
        "Section 4.3 Python histograms use guide lower-edge bins [0,1),...,[99,100] "
        "with exact configured outcome counts; live U2OET.exe v1.8 rounds to nearest "
        "integer clamped to 0..99 and zero-pads efficacy/toxicity columns to 4 levels."
    ),
    "native_rng_or_report_byte_identity": False,
    "clinical_validation": False,
}


def _frozen_int64(array: np.ndarray) -> NDArray[np.int64]:
    raw = np.asarray(array, dtype=np.int64)
    return np.frombuffer(raw.tobytes(), dtype=np.int64).reshape(raw.shape)


def _finite_or_none(value: object) -> object:
    if isinstance(value, np.ndarray):
        if value.ndim == 0:
            return _finite_or_none(value.item())
        return [_finite_or_none(item) for item in value]
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        f = float(value)
        return f if np.isfinite(f) else None
    return value


def _fmt(value: float | int | None, digits: int = 4) -> str:
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if not np.isfinite(value):
        return "—"
    return f"{value:.{digits}f}"


@dataclass(frozen=True)
class U2OETPosteriorHistograms:
    """Section 4.3 100-bin posterior histograms for every dose pair.

    ``counts`` is an immutable integer array with shape
    ``(m1, m2, 100, len(quantities))``. Dose-pair file index ``x`` in
    ``PiE_PiT_U_Dx_Pn.txt`` is 1-based row-major: ``x = i * m2 + j + 1``.
    ``PEff`` and ``PTox`` bin draw-level acceptable-efficacy and
    unacceptable-toxicity probabilities rather than summing category columns.
    """

    dose_counts: tuple[int, int]
    efficacy_levels: int
    toxicity_levels: int
    patient_count: int
    draws: int
    criteria: U2OETCriteria
    quantities: tuple[str, ...]
    counts: NDArray[np.int64]

    def dose_pair_index(self, dose1: int, dose2: int) -> int:
        """Return the 1-based row-major dose-pair index ``x`` (guide section 4.3)."""
        i = _integer(dose1, "dose1", 0, self.dose_counts[0] - 1)
        j = _integer(dose2, "dose2", 0, self.dose_counts[1] - 1)
        return i * self.dose_counts[1] + j + 1

    def filename(self, dose1: int, dose2: int) -> str:
        """Return ``PiE_PiT_U_Dx_Pn.txt`` for zero-based ``(dose1, dose2)``."""
        x = self.dose_pair_index(dose1, dose2)
        return f"PiE_PiT_U_D{x}_P{self.patient_count}.txt"

    def to_text(self, dose1: int, dose2: int, *, include_header: bool = False) -> str:
        """Render 100-line space-separated section 4.3 text for one dose pair."""
        i = _integer(dose1, "dose1", 0, self.dose_counts[0] - 1)
        j = _integer(dose2, "dose2", 0, self.dose_counts[1] - 1)
        if not isinstance(include_header, bool):
            raise ValueError("include_header must be a boolean")
        lines: list[str] = []
        if include_header:
            lines.append(" ".join(["Bin", *self.quantities]))
        grid = self.counts[i, j]
        for bin_lower in range(100):
            row = " ".join(str(int(v)) for v in grid[bin_lower])
            lines.append(f"{bin_lower} {row}")
        return "\n".join(lines) + "\n"

    def to_files(self, *, include_header: bool = False) -> dict[str, str]:
        """Return ``{filename: text}`` for every dose pair in row-major order."""
        m1, m2 = self.dose_counts
        return {
            self.filename(i, j): self.to_text(i, j, include_header=include_header)
            for i in range(m1)
            for j in range(m2)
        }

    def write_files(
        self, directory: str | Path, *, include_header: bool = False
    ) -> tuple[Path, ...]:
        """Write all ``PiE_PiT_U_Dx_Pn.txt`` files into ``directory``."""
        target = Path(directory)
        target.mkdir(parents=True, exist_ok=True)
        written: list[Path] = []
        for name, content in self.to_files(include_header=include_header).items():
            path = target / name
            path.write_text(content, encoding="utf-8")
            written.append(path)
        return tuple(written)


def u2oet_posterior_histograms(
    joint_draws: ArrayLike,
    utility: ArrayLike,
    *,
    criteria: U2OETCriteria = U2OETCriteria(),
    patient_count: int = 0,
) -> U2OETPosteriorHistograms:
    """Build exact guide section 4.3 100-bin posterior histograms.

    Accepts ``joint_draws`` with shape ``(draws, m1, m2, le, lt)`` or
    ``(chains, draws, m1, m2, le, lt)`` (such as ``U2OETFit.joint``).
    Probabilities are expressed as percentages on ``[0, 100]`` alongside
    utilities in ``[0, 100]``. Bin ``k`` (``0..98``) counts values in
    ``[k, k + 1)`` and bin ``99`` counts values in ``[99, 100]``.
    ``PEff`` and ``PTox`` bin draw-level acceptable-efficacy and
    unacceptable-toxicity probabilities before binning, matching guide section 4.3.
    """
    p = _real(joint_draws, "joint_draws")
    if p.ndim == 6:
        if p.shape[0] < 1 or p.shape[1] < 1:
            raise ValueError("joint_draws must contain at least one chain and draw")
        p = p.reshape((-1, *p.shape[2:]))
    if (
        p.ndim != 5
        or p.shape[0] < 1
        or p.size > 20_000_000
        or any(not 2 <= n <= 5 for n in p.shape[1:3])
        or any(not 2 <= n <= 4 for n in p.shape[3:])
        or np.any((p < 0.0) | (p > 1.0))
    ):
        raise ValueError(
            "require posterior draws on (2..5, 2..5) doses and 2..4 categories; at most 20M cells"
        )
    if not np.all(np.abs(p.sum(axis=(-2, -1)) - 1.0) <= 1e-12):
        raise ValueError("each posterior draw and dose pair must have unit joint probability")
    if not isinstance(criteria, U2OETCriteria):
        raise ValueError("criteria must be U2OETCriteria")
    draws, m1, m2, le, lt = p.shape
    if criteria.efficacy_level >= le or criteria.toxicity_level >= lt:
        raise ValueError("criteria thresholds must lie below outcome category counts")
    u = _real(utility, "utility")
    if u.shape != (le, lt) or np.any((u < 0.0) | (u > 100.0)):
        raise ValueError("utility must have shape (efficacy_levels, toxicity_levels) in [0, 100]")
    n_patients = _integer(patient_count, "patient_count", 0, 2500)

    efficacy = p.sum(axis=-1)  # (draws, m1, m2, le)
    toxicity = p.sum(axis=-2)  # (draws, m1, m2, lt)
    util_draws = np.einsum("nabij,ij->nab", p, u)  # (draws, m1, m2)
    peff_draws = efficacy[..., criteria.efficacy_level :].sum(axis=-1)  # (draws, m1, m2)
    ptox_draws = toxicity[..., criteria.toxicity_level :].sum(axis=-1)  # (draws, m1, m2)

    values = np.concatenate(
        (
            100.0 * efficacy,
            100.0 * toxicity,
            util_draws[..., None],
            100.0 * peff_draws[..., None],
            100.0 * ptox_draws[..., None],
        ),
        axis=-1,
    )
    if np.any(~np.isfinite(values)) or np.any((values < -1e-9) | (values > 100.0 + 1e-9)):
        raise ArithmeticError("posterior histogram quantities leave [0, 100]")
    bins = np.minimum(99, np.floor(np.clip(values, 0.0, 100.0))).astype(np.int64)

    quantities = (
        *(f"PE{k}" for k in range(le)),
        *(f"PT{k}" for k in range(lt)),
        "PUtil",
        "PEff",
        "PTox",
    )
    counts = np.zeros((m1, m2, 100, len(quantities)), dtype=np.int64)
    for i in range(m1):
        for j in range(m2):
            for q in range(len(quantities)):
                counts[i, j, :, q] = np.bincount(bins[:, i, j, q], minlength=100)
    return U2OETPosteriorHistograms(
        dose_counts=(m1, m2),
        efficacy_levels=le,
        toxicity_levels=lt,
        patient_count=n_patients,
        draws=draws,
        criteria=criteria,
        quantities=quantities,
        counts=_frozen_int64(counts),
    )


def _validate_report_inputs(
    study: U2OETDesktopStudy,
    *,
    posterior: U2OETPosterior | None,
    decision: U2OETPatientDecision | U2OETAllocation | None,
    batch: U2OETDesktopBatch | None,
    operating_characteristics: U2OETOperatingCharacteristics | None,
    histograms: U2OETPosteriorHistograms | None,
    title: str,
) -> None:
    if not isinstance(study, U2OETDesktopStudy):
        raise ValueError("study must be a U2OETDesktopStudy")
    if not isinstance(title, str) or not title.strip() or len(title) > 200:
        raise ValueError("title must be a nonempty string of at most 200 characters")
    dims = study.dose_counts
    if posterior is not None:
        if not isinstance(posterior, U2OETPosterior):
            raise ValueError("posterior must be a U2OETPosterior")
        if posterior.mean_utility.shape != dims:
            raise ValueError("posterior dose grid does not match study")
    if decision is not None:
        if not isinstance(decision, (U2OETPatientDecision, U2OETAllocation)):
            raise ValueError("decision must be U2OETPatientDecision or U2OETAllocation")
        if decision.probabilities.shape != dims:
            raise ValueError("decision dose grid does not match study")
    if batch is not None:
        if not isinstance(batch, U2OETDesktopBatch):
            raise ValueError("batch must be a U2OETDesktopBatch")
        cfg = json.loads(batch.configuration)
        if tuple(cfg["grid"]) != (*dims, study.efficacy_levels, study.toxicity_levels):
            raise ValueError("batch grid dimensions do not match study")
    if operating_characteristics is not None:
        if not isinstance(operating_characteristics, U2OETOperatingCharacteristics):
            raise ValueError("operating_characteristics must be U2OETOperatingCharacteristics")
        if operating_characteristics.selection_probability.shape != dims:
            raise ValueError("operating_characteristics dose grid does not match study")
    if histograms is not None:
        if not isinstance(histograms, U2OETPosteriorHistograms):
            raise ValueError("histograms must be a U2OETPosteriorHistograms")
        if (
            histograms.dose_counts != dims
            or histograms.efficacy_levels != study.efficacy_levels
            or histograms.toxicity_levels != study.toxicity_levels
        ):
            raise ValueError("histograms dimensions do not match study")


def _build_report_payload(
    study: U2OETDesktopStudy,
    *,
    posterior: U2OETPosterior | None = None,
    decision: U2OETPatientDecision | U2OETAllocation | None = None,
    batch: U2OETDesktopBatch | None = None,
    operating_characteristics: U2OETOperatingCharacteristics | None = None,
    histograms: U2OETPosteriorHistograms | None = None,
    title: str = "U2OET Study Report",
) -> dict[str, object]:
    _validate_report_inputs(
        study,
        posterior=posterior,
        decision=decision,
        batch=batch,
        operating_characteristics=operating_characteristics,
        histograms=histograms,
        title=title,
    )
    pts = study.patients_summary()
    patient_counts = {
        "total_assigned": int(pts.treated.sum()),
        "total_complete": int(pts.complete.sum()),
        "total_toxicity_only": int(pts.toxicity_only.sum()),
        "ignored_outcomes": int(pts.ignored_outcomes),
        "treated_by_dose": pts.treated.astype(int).tolist(),
        "complete_by_dose": pts.complete.sum(axis=(2, 3)).astype(int).tolist(),
        "toxicity_only_by_dose": pts.toxicity_only.sum(axis=2).astype(int).tolist(),
        "last_dose_1based": (
            None if pts.last_dose is None else [pts.last_dose[0] + 1, pts.last_dose[1] + 1]
        ),
        "trailing_treatments": int(pts.trailing_treatments),
    }

    posterior_block: dict[str, object] | None = None
    if posterior is not None:
        posterior_block = {
            "draws": int(posterior.draws),
            "mean_utility": _finite_or_none(posterior.mean_utility),
            "inefficacy_probability": _finite_or_none(posterior.inefficacy_probability),
            "toxicity_probability": _finite_or_none(posterior.toxicity_probability),
            "acceptable": posterior.acceptable.tolist(),
        }

    decision_block: dict[str, object] | None = None
    if isinstance(decision, U2OETPatientDecision):
        decision_block = {
            "kind": "next_patient",
            "probabilities": _finite_or_none(decision.probabilities),
            "continuing_cohort": bool(decision.continuing_cohort),
            "cohort_position": int(decision.cohort_position),
            "closed_unacceptable_cohort": bool(decision.closed_unacceptable_cohort),
            "reason": decision.reason,
        }
    elif isinstance(decision, U2OETAllocation):
        decision_block = {
            "kind": "new_cohort_allocation",
            "probabilities": _finite_or_none(decision.probabilities),
            "candidate_mask": decision.candidate_mask.tolist(),
            "best_1based": (
                None if decision.best is None else [decision.best[0] + 1, decision.best[1] + 1]
            ),
            "randomized": bool(decision.randomized),
            "reason": decision.reason,
        }

    batch_block: dict[str, object] | None = None
    if batch is not None:
        batch_block = {
            "trials": batch.trials,
            "selected_trials": batch.selected_trials,
            "configuration_sha256": batch.configuration_sha256,
            "segments": [list(s) for s in batch.segments],
            "rselect_defined": batch.rselect_defined,
            "has_true_acceptable": batch.has_true_acceptable,
            "summary": batch.summary(),
        }

    oc_block: dict[str, object] | None = None
    if operating_characteristics is not None:
        oc = operating_characteristics
        oc_block = {
            "trials": int(oc.trials),
            "selected_trials": int(oc.selected_trials),
            "selection_probability": _finite_or_none(oc.selection_probability),
            "selection_mcse": _finite_or_none(oc.selection_mcse),
            "none_probability": _finite_or_none(oc.none_probability),
            "none_mcse": _finite_or_none(oc.none_mcse),
            "early_stop_probability": _finite_or_none(oc.early_stop_probability),
            "early_stop_mcse": _finite_or_none(oc.early_stop_mcse),
            "mean_enrollment": _finite_or_none(oc.mean_enrollment),
            "enrollment_mcse": _finite_or_none(oc.enrollment_mcse),
            "mean_treated": _finite_or_none(oc.mean_treated),
            "treated_mcse": _finite_or_none(oc.treated_mcse),
            "true_utility": _finite_or_none(oc.true_utility),
            "true_acceptable": oc.true_acceptable.tolist(),
            "true_best": oc.true_best.tolist(),
            "best_probability": _finite_or_none(oc.best_probability),
            "best_mcse": _finite_or_none(oc.best_mcse),
            "mean_rselect": _finite_or_none(oc.mean_rselect),
            "rselect_mcse": _finite_or_none(oc.rselect_mcse),
            "mean_rtreat": _finite_or_none(oc.mean_rtreat),
            "rtreat_mcse": _finite_or_none(oc.rtreat_mcse),
            "mean_duration": _finite_or_none(oc.mean_duration),
            "duration_mcse": _finite_or_none(oc.duration_mcse),
            "max_final_split_rhat": _finite_or_none(float(np.nanmax(oc.final_max_split_rhat))),
        }

    hist_block: dict[str, object] | None = None
    if histograms is not None:
        m1, m2 = histograms.dose_counts
        hist_block = {
            "patient_count": histograms.patient_count,
            "draws": histograms.draws,
            "quantities": list(histograms.quantities),
            "filenames": [histograms.filename(i, j) for i in range(m1) for j in range(m2)],
            "bin_convention": "guide_4_3_lower_edges_0_to_99",
        }

    return {
        "schema": "mdanderson-stats.u2oet-study-report",
        "version": 1,
        "title": title,
        "captured_study": json.loads(study.to_json()),
        "patient_counts": patient_counts,
        "posterior": posterior_block,
        "decision": decision_block,
        "batch": batch_block,
        "operating_characteristics": oc_block,
        "histograms": hist_block,
        "unverified_native_contracts": dict(_UNVERIFIED_NATIVE_CONTRACTS),
    }


def u2oet_study_report_json(
    study: U2OETDesktopStudy,
    *,
    posterior: U2OETPosterior | None = None,
    decision: U2OETPatientDecision | U2OETAllocation | None = None,
    batch: U2OETDesktopBatch | None = None,
    operating_characteristics: U2OETOperatingCharacteristics | None = None,
    histograms: U2OETPosteriorHistograms | None = None,
    title: str = "U2OET Study Report",
) -> str:
    """Render a versioned captured-input JSON study report."""
    payload = _build_report_payload(
        study,
        posterior=posterior,
        decision=decision,
        batch=batch,
        operating_characteristics=operating_characteristics,
        histograms=histograms,
        title=title,
    )
    return json.dumps(payload, indent=2, allow_nan=False) + "\n"


def read_u2oet_study_report_json(text: str) -> dict[str, object]:
    """Read and validate a saved U2OET study report JSON payload."""
    if not isinstance(text, str) or len(text.encode("utf-8")) > _MAX_REPORT_JSON_BYTES:
        raise ValueError("report JSON must be a bounded string")

    def unique(pairs: list[tuple[str, object]]) -> dict[str, object]:
        result: dict[str, object] = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"duplicate JSON key: {key}")
            result[key] = value
        return result

    cleaned = text[1:] if text.startswith("\ufeff") else text
    data = json.loads(cleaned, object_pairs_hook=unique)
    if (
        not isinstance(data, dict)
        or data.get("schema") != "mdanderson-stats.u2oet-study-report"
        or type(data.get("version")) is not int
        or data.get("version") != 1
    ):
        raise ValueError("unsupported U2OET study report schema")
    contracts = data.get("unverified_native_contracts")
    if (
        not isinstance(contracts, dict)
        or not isinstance(contracts.get("native_prior_vector_ordering_verified"), bool)
        or not isinstance(contracts.get("native_make_final_decision_verified"), bool)
    ):
        raise ValueError("report is missing required native-contract disclosures")
    return data


def _dose_grid_table(
    matrix: np.ndarray,
    doses1: np.ndarray,
    doses2: np.ndarray,
    *,
    caption: str,
    digits: int = 4,
    is_bool: bool = False,
) -> str:
    header = "".join(
        f"<th>A2 D{j + 1} ({html.escape(f'{float(d2):g}')})</th>" for j, d2 in enumerate(doses2)
    )
    body_rows: list[str] = []
    for i, d1 in enumerate(doses1):
        cells: list[str] = []
        for j in range(len(doses2)):
            val = matrix[i, j]
            text = ("Yes" if bool(val) else "No") if is_bool else _fmt(float(val), digits)
            cells.append(f"<td>{html.escape(text)}</td>")
        body_rows.append(
            f"<tr><th>A1 D{i + 1} ({html.escape(f'{float(d1):g}')})</th>{''.join(cells)}</tr>"
        )
    return (
        f"<table><caption>{html.escape(caption)}</caption>"
        f"<thead><tr><th>Agent 1 \\ Agent 2</th>{header}</tr></thead>"
        f"<tbody>{''.join(body_rows)}</tbody></table>"
    )


def u2oet_study_report_html(
    study: U2OETDesktopStudy,
    *,
    posterior: U2OETPosterior | None = None,
    decision: U2OETPatientDecision | U2OETAllocation | None = None,
    batch: U2OETDesktopBatch | None = None,
    operating_characteristics: U2OETOperatingCharacteristics | None = None,
    histograms: U2OETPosteriorHistograms | None = None,
    title: str = "U2OET Study Report",
) -> str:
    """Render a self-contained HTML study report with captured JSON provenance."""
    report_json = u2oet_study_report_json(
        study,
        posterior=posterior,
        decision=decision,
        batch=batch,
        operating_characteristics=operating_characteristics,
        histograms=histograms,
        title=title,
    )
    sections: list[str] = []

    # 1. Design summary
    m1, m2 = study.dose_counts
    design_rows = [
        ("Model", study.model.upper()),
        ("Dose Grid", f"{m1} x {m2}"),
        ("Agent 1 Raw Doses", ", ".join(f"{float(v):g}" for v in study.doses1)),
        ("Agent 2 Raw Doses", ", ".join(f"{float(v):g}" for v in study.doses2)),
        (
            "Outcome Categories",
            f"{study.efficacy_levels} efficacy x {study.toxicity_levels} toxicity",
        ),
        ("Utility Identifier", str(study.utility_identifier)),
        (
            "Starting Dose Pair (1-based)",
            f"({study.initial_dose_pair[0] + 1}, {study.initial_dose_pair[1] + 1})",
        ),
        (
            "Cohort Sizes (First/New/Old)",
            f"{study.cohort_sizes[0]} / {study.cohort_sizes[1]} / {study.cohort_sizes[2]}"
            if study.fixed_cohort_size is None
            else str(study.fixed_cohort_size),
        ),
        ("Scenarios Captured", str(len(study.scenarios))),
        ("Patients Captured", str(len(study.patients))),
        (
            "Python Priors Attached",
            "Yes (u2oet_parameter_names order)"
            if study.prior_mean is not None
            else "No (not attached)",
        ),
    ]
    design_html = "".join(
        f"<tr><th scope='row'>{html.escape(k)}</th><td>{html.escape(v)}</td></tr>"
        for k, v in design_rows
    )
    util_headers = "".join(f"<th>Tox {t}</th>" for t in range(study.toxicity_levels))
    util_rows = "".join(
        f"<tr><th>Eff {e}</th>"
        + "".join(
            f"<td>{html.escape(f'{float(study.utility[e, t]):g}')}</td>"
            for t in range(study.toxicity_levels)
        )
        + "</tr>"
        for e in range(study.efficacy_levels)
    )
    trial_rows = "".join(
        f"<tr><td><code>{html.escape(k)}</code></td><td>{html.escape(f'{v:g}')}</td></tr>"
        for k, v in sorted(study.trial_parameters.items())
    )
    sim_rows = "".join(
        f"<tr><td><code>{html.escape(k)}</code></td><td>{html.escape(f'{v:g}')}</td></tr>"
        for k, v in sorted(study.simulation_parameters.items())
    )
    notes_html = (
        "<ul>" + "".join(f"<li>{html.escape(n)}</li>" for n in study.input_notes) + "</ul>"
        if study.input_notes
        else "<p>No input normalization notes recorded.</p>"
    )
    sections.append(
        "<section><h2>Study Configuration</h2>"
        f"<table><tbody>{design_html}</tbody></table>"
        f"<h3>Utility Matrix (ID {study.utility_identifier})</h3>"
        f"<table><thead><tr><th>Efficacy \\ Toxicity</th>{util_headers}</tr></thead>"
        f"<tbody>{util_rows}</tbody></table>"
        "<div class='grid2'>"
        f"<div><h3>Trial Parameters</h3><table><thead>"
        f"<tr><th>Keyword</th><th>Value</th></tr></thead><tbody>{trial_rows}</tbody></table></div>"
        f"<div><h3>Simulation Parameters</h3><table><thead>"
        f"<tr><th>Keyword</th><th>Value</th></tr></thead><tbody>{sim_rows}</tbody></table></div>"
        "</div>"
        f"<h3>Input Notes</h3>{notes_html}</section>"
    )

    # 2. Patient accounting
    pts = study.patients_summary()
    if study.patients:
        sections.append(
            "<section><h2>Patient Snapshot</h2>"
            f"<p>Assigned: <strong>{int(pts.treated.sum())}</strong> | "
            f"Complete: <strong>{int(pts.complete.sum())}</strong> | "
            f"Toxicity-only: <strong>{int(pts.toxicity_only.sum())}</strong> | "
            f"Pending toxicity (ignored by likelihood): <strong>{pts.ignored_outcomes}</strong></p>"
            + _dose_grid_table(
                pts.treated,
                study.doses1,
                study.doses2,
                caption="Assigned Patients per Dose Pair",
                digits=0,
            )
            + "</section>"
        )

    # 3. Posterior & decision
    if posterior is not None or decision is not None:
        parts: list[str] = ["<section><h2>Posterior &amp; Assignment Decision</h2>"]
        if posterior is not None:
            parts.append(f"<p>Posterior draws summarized: <strong>{posterior.draws}</strong></p>")
            parts.append(
                _dose_grid_table(
                    posterior.mean_utility,
                    study.doses1,
                    study.doses2,
                    caption="Posterior Mean Utility",
                    digits=3,
                )
            )
            parts.append(
                _dose_grid_table(
                    posterior.acceptable,
                    study.doses1,
                    study.doses2,
                    caption="Dose-Pair Acceptability",
                    is_bool=True,
                )
            )
        if decision is not None:
            parts.append(f"<p>Decision reason: <strong>{html.escape(decision.reason)}</strong></p>")
            parts.append(
                _dose_grid_table(
                    decision.probabilities,
                    study.doses1,
                    study.doses2,
                    caption="Next Assignment Probabilities",
                    digits=4,
                )
            )
        parts.append("</section>")
        sections.append("".join(parts))

    # 4. Multi-batch OC summary
    if batch is not None:
        summary = batch.summary()
        key_order = [
            "no_selection",
            *(f"select_d{i + 1}_{j + 1}" for i in range(m1) for j in range(m2)),
            "early_stop",
            "best_acceptable_selection",
            "enrollment",
            "stop_time",
            "analysis_time",
            "posterior_fits",
            "rselect",
            "rtreat",
            *(f"treated_d{i + 1}_{j + 1}" for i in range(m1) for j in range(m2)),
        ]
        rows_html = "".join(
            f"<tr><td><code>{html.escape(k)}</code></td>"
            f"<td>{html.escape(_fmt(summary[k]['mean']))}</td>"
            f"<td>{html.escape(_fmt(summary[k]['mcse']))}</td></tr>"
            for k in key_order
            if k in summary
        )
        sections.append(
            "<section><h2>Multi-Batch Operating Characteristics</h2>"
            f"<p>Replicates: <strong>{batch.trials}</strong> "
            f"(selected: <strong>{batch.selected_trials}</strong>) | "
            f"Segments: <strong>{len(batch.segments)}</strong> | "
            f"Config SHA-256: <code>{html.escape(batch.configuration_sha256[:16])}...</code></p>"
            f"<table><thead><tr><th>Metric</th><th>Mean</th><th>MCSE</th></tr></thead>"
            f"<tbody>{rows_html}</tbody></table></section>"
        )

    # 5. Operating characteristics summary
    if operating_characteristics is not None:
        oc = operating_characteristics
        oc_rows = [
            ("Trials", str(oc.trials), "—"),
            ("No Selection", _fmt(oc.none_probability), _fmt(oc.none_mcse)),
            ("Early Stop", _fmt(oc.early_stop_probability), _fmt(oc.early_stop_mcse)),
            ("Best Acceptable Selection", _fmt(oc.best_probability), _fmt(oc.best_mcse)),
            ("Mean Enrollment", _fmt(oc.mean_enrollment, 2), _fmt(oc.enrollment_mcse, 3)),
            ("Mean Rselect (conditional)", _fmt(oc.mean_rselect, 2), _fmt(oc.rselect_mcse, 3)),
            ("Mean Rtreat", _fmt(oc.mean_rtreat, 2), _fmt(oc.rtreat_mcse, 3)),
            ("Mean Follow-up Duration", _fmt(oc.mean_duration, 2), _fmt(oc.duration_mcse, 3)),
        ]
        oc_html = "".join(
            f"<tr><th scope='row'>{html.escape(label)}</th>"
            f"<td>{html.escape(val)}</td><td>{html.escape(err)}</td></tr>"
            for label, val, err in oc_rows
        )
        sections.append(
            "<section><h2>Trial Operating Characteristics</h2>"
            f"<table><thead><tr><th>Metric</th><th>Estimate</th><th>MCSE</th></tr></thead><tbody>{oc_html}</tbody></table>"
            + _dose_grid_table(
                oc.selection_probability,
                study.doses1,
                study.doses2,
                caption="Dose-Pair Selection Probability",
                digits=4,
            )
            + "</section>"
        )

    # 6. Section 4.3 Histograms
    if histograms is not None:
        file_list = "".join(
            f"<li><code>{html.escape(histograms.filename(i, j))}</code> "
            f"(D({i + 1},{j + 1}), {histograms.draws} draws)</li>"
            for i in range(m1)
            for j in range(m2)
        )
        sections.append(
            "<section><h2>Section 4.3 Posterior Histograms</h2>"
            f"<p>100 lower-edge bins [0,1),...,[99,100] over quantities: "
            f"<code>{html.escape(', '.join(histograms.quantities))}</code>.</p>"
            f"<ul>{file_list}</ul></section>"
        )

    notice = (
        "<div class='notice'><strong>Native Verification &amp; Scope:</strong>"
        "<ul>"
        f"<li>{html.escape(str(_UNVERIFIED_NATIVE_CONTRACTS['native_prior_vector_ordering_note']))}</li>"
        f"<li>{html.escape(str(_UNVERIFIED_NATIVE_CONTRACTS['native_make_final_decision_note']))}</li>"
        f"<li>{html.escape(str(_UNVERIFIED_NATIVE_CONTRACTS['native_histogram_rounding_note']))}</li>"
        "<li>No native executable RNG/report byte identity or clinical validation is claimed.</li>"
        "</ul></div>"
    )
    css = (
        "body{font-family:system-ui,-apple-system,sans-serif;max-width:980px;margin:2rem auto;"
        "padding:0 1rem;color:#1b2430;line-height:1.45;}"
        "h1,h2,h3{color:#0f2942;}section{margin:1.75rem 0;}"
        ".notice{background:#fff8e6;border-left:4px solid #c97a00;"
        "padding:0.9rem 1.1rem;margin:1rem 0;}"
        "table{border-collapse:collapse;width:100%;margin:0.75rem 0;font-size:0.92rem;}"
        "th,td{border:1px solid #d4dce6;padding:0.4rem 0.55rem;text-align:left;}"
        "thead th,tbody th{background:#f2f6fa;}"
        "caption{font-weight:600;text-align:left;margin-bottom:0.35rem;}"
        ".grid2{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:1rem;}"
        "pre{background:#f6f8fa;padding:0.9rem;overflow:auto;"
        "font-size:0.82rem;border:1px solid #d4dce6;}"
    )
    return (
        "<!doctype html>\n"
        f"<html lang='en'><head><meta charset='utf-8'><title>{html.escape(title)}</title>"
        f"<style>{css}</style></head><body>"
        f"<h1>{html.escape(title)}</h1>"
        f"{notice}"
        + "".join(sections)
        + "<section><details><summary>Captured JSON Report</summary>"
        f"<pre>{html.escape(report_json)}</pre></details></section>"
        "</body></html>\n"
    )
