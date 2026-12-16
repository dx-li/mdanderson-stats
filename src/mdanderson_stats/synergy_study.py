"""Combined SYNERGY saved-study JSON and self-contained HTML reports.

Connects the four source-validated parametric models (Greco, Machado-Robinson,
Plummer-Short, Carter) with Kong and Lee's (2008) semiparametric thin-plate
spline surface and wild-bootstrap resampling. The unresolved Kong and Lee
(2008) wild-bootstrap pointwise confidence-interval SD centering and
denominator are explicitly documented in all report outputs; no pointwise
confidence intervals are fabricated.
"""

from __future__ import annotations

import html
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike

from ._validation import FloatArray
from .synergy_parametric import SynergyParametricFit, fit_synergy_parametric
from .synergy_surface import SynergySurfaceFit, fit_synergy_surface
from .synergy_surface_bootstrap import SynergySurfaceBootstrap, bootstrap_synergy_surface
from .wfmm_model import _finite_real

_PARAMETRIC_ORDER = ("greco", "machado", "plummer", "carter")
_INTERACTION_INFO: Mapping[str, tuple[str, int, float]] = MappingProxyType(
    {
        "greco": ("alpha", 4, 0.0),
        "machado": ("eta", 4, 1.0),
        "plummer": ("beta4", 4, 0.0),
        "carter": ("beta12", 3, 0.0),
    }
)
_MAX_REPORT_JSON_BYTES = 16_000_000

_UNRESOLVED_SOURCE_CONTRACTS = {
    "kong_lee_2008_wild_bootstrap_ci_convention_verified": False,
    "kong_lee_2008_wild_bootstrap_ci_note": (
        "Kong and Lee (2008) wild-bootstrap pointwise CI standard-deviation centering "
        "(bootstrap draw mean versus original or anchor fit) and denominator (B versus "
        "B - 1) remain unverified without original source code. Reported bootstrap SDs "
        "are descriptive ordinary sample SDs (draw-mean centered, ddof=1) and are NOT "
        "used to form pointwise confidence intervals."
    ),
    "native_nls_optimizer_parity": False,
    "native_nls_optimizer_note": (
        "Parametric models are validated against the recovered SYNERGY S-PLUS/R "
        "response kernels and nls wrappers within declared tolerances; exact native "
        "nls optimizer and endpoint parity is not claimed."
    ),
    "clinical_validation": False,
}


def _frozen(value: ArrayLike) -> FloatArray:
    arr = np.asarray(value, dtype=float)
    return np.frombuffer(arr.tobytes(), dtype=float).reshape(arr.shape)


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
class SynergyStudy:
    """Immutable combined SYNERGY study capturing inputs and fitted models.

    May include any subset of the four parametric models (``greco``,
    ``machado``, ``plummer``, ``carter``), a semiparametric surface fit, and
    an optional wild-bootstrap resampling result. At least one fit is required.
    """

    dose1: FloatArray
    dose2: FloatArray
    parametric_response: FloatArray | None = None
    surface_response: FloatArray | None = None
    surface_response_transform: str = "caller-supplied Y = g(E)"
    parametric_fits: Mapping[str, SynergyParametricFit] = MappingProxyType({})
    surface_fit: SynergySurfaceFit | None = None
    surface_bootstrap: SynergySurfaceBootstrap | None = None
    label: str = "SYNERGY Study"
    notes: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.label, str) or not self.label.strip() or len(self.label) > 200:
            raise ValueError("label must be a nonempty string of at most 200 characters")
        if (
            not isinstance(self.surface_response_transform, str)
            or not self.surface_response_transform.strip()
            or len(self.surface_response_transform) > 200
        ):
            raise ValueError("surface_response_transform must be a bounded nonempty string")

        d1 = _finite_real(self.dose1, "dose1")
        d2 = _finite_real(self.dose2, "dose2")
        if d1.ndim != 1 or d2.shape != d1.shape or not 4 <= d1.size <= 500:
            raise ValueError("dose1 and dose2 must be matching 1D arrays of length 4..500")
        if np.any(d1 < 0.0) or np.any(d2 < 0.0):
            raise ValueError("doses must be nonnegative")

        p_resp: FloatArray | None = None
        if self.parametric_response is not None:
            p_resp = _finite_real(self.parametric_response, "parametric_response")
            if p_resp.shape != d1.shape or np.any((p_resp < 0.0) | (p_resp > 1.0)):
                raise ValueError("parametric_response must match dose length and lie in [0, 1]")

        s_resp: FloatArray | None = None
        if self.surface_response is not None:
            s_resp = _finite_real(self.surface_response, "surface_response")
            if s_resp.shape != d1.shape:
                raise ValueError("surface_response must match dose length")

        if not isinstance(self.parametric_fits, Mapping):
            raise ValueError("parametric_fits must be a mapping from model name to fit")
        ordered_fits: dict[str, SynergyParametricFit] = {}
        for key, fit in self.parametric_fits.items():
            if key not in _PARAMETRIC_ORDER or not isinstance(fit, SynergyParametricFit):
                raise ValueError(
                    "parametric_fits keys must be greco/machado/plummer/carter "
                    "with SynergyParametricFit values"
                )
            if fit.model != key:
                raise ValueError(
                    f"parametric_fits key {key!r} does not match fit.model {fit.model!r}"
                )
            if (
                fit.dose1.shape != d1.shape
                or not np.allclose(fit.dose1, d1, rtol=0.0, atol=1e-12)
                or not np.allclose(fit.dose2, d2, rtol=0.0, atol=1e-12)
            ):
                raise ValueError(f"parametric fit {key!r} doses do not match study doses")
            if p_resp is None:
                p_resp = _frozen(fit.response)
            elif not np.allclose(fit.response, p_resp, rtol=0.0, atol=1e-12):
                raise ValueError(
                    f"parametric fit {key!r} response does not match study parametric_response"
                )
            ordered_fits[key] = fit
        canonical_fits = {k: ordered_fits[k] for k in _PARAMETRIC_ORDER if k in ordered_fits}

        s_fit = self.surface_fit
        s_boot = self.surface_bootstrap
        if s_boot is not None:
            if not isinstance(s_boot, SynergySurfaceBootstrap):
                raise ValueError("surface_bootstrap must be a SynergySurfaceBootstrap")
            if s_fit is None:
                s_fit = s_boot.fit
        if s_fit is not None:
            if not isinstance(s_fit, SynergySurfaceFit):
                raise ValueError("surface_fit must be a SynergySurfaceFit")
            if s_fit.fitted_surface.shape != d1.shape:
                raise ValueError("surface_fit observation count does not match study doses")
            expected_knots = np.unique(np.column_stack((d1, d2)), axis=0)
            if s_fit.knots.shape != expected_knots.shape or not np.allclose(
                s_fit.knots, expected_knots, rtol=0.0, atol=1e-12
            ):
                raise ValueError("surface_fit knots do not match study doses")
            if s_boot is not None:
                other = s_boot.fit
                if (
                    other.baseline != s_fit.baseline
                    or other.knots.shape != s_fit.knots.shape
                    or not np.allclose(
                        other.fitted_surface, s_fit.fitted_surface, rtol=1e-12, atol=1e-12
                    )
                ):
                    raise ValueError("surface_bootstrap.fit does not match surface_fit")

        if not canonical_fits and s_fit is None:
            raise ValueError("SynergyStudy requires at least one parametric or semiparametric fit")

        try:
            notes = tuple(self.notes)
        except TypeError as exc:
            raise ValueError("notes must be a sequence of strings") from exc
        if len(notes) > 100 or any(not isinstance(n, str) or len(n) > 2000 for n in notes):
            raise ValueError("notes exceed bounded text limits")

        object.__setattr__(self, "dose1", _frozen(d1))
        object.__setattr__(self, "dose2", _frozen(d2))
        object.__setattr__(self, "parametric_response", None if p_resp is None else _frozen(p_resp))
        object.__setattr__(self, "surface_response", None if s_resp is None else _frozen(s_resp))
        object.__setattr__(self, "parametric_fits", MappingProxyType(canonical_fits))
        object.__setattr__(self, "surface_fit", s_fit)
        object.__setattr__(self, "surface_bootstrap", s_boot)
        object.__setattr__(self, "notes", notes)

    def to_json(self) -> str:
        """Render the versioned saved-study JSON report."""
        return synergy_study_report_json(self)

    def to_html(self, *, title: str | None = None) -> str:
        """Render the self-contained HTML study report."""
        return synergy_study_report_html(self, title=title)


def build_synergy_study(
    dose1: ArrayLike,
    dose2: ArrayLike,
    *,
    parametric_response: ArrayLike | None = None,
    parametric_models: Sequence[str] = _PARAMETRIC_ORDER,
    parametric_initial: Mapping[str, ArrayLike] | None = None,
    parametric_max_evaluations: int = 1000,
    surface_response: ArrayLike | None = None,
    surface_baseline: Literal["raw", "log"] = "raw",
    surface_smoothing_parameter: float | None = None,
    surface_response_transform: str = "caller-supplied Y = g(E)",
    bootstrap_replicates: int | None = None,
    bootstrap_rng: np.random.Generator | int | None = None,
    bootstrap_multiplier_tape: ArrayLike | None = None,
    bootstrap_store_draws: bool = True,
    surface_tolerance: float = 1e-8,
    surface_max_iterations: int = 200,
    label: str = "SYNERGY Study",
    notes: Sequence[str] = (),
) -> SynergyStudy:
    """Fit requested parametric and semiparametric SYNERGY models into one study.

    No response transformation is guessed: supply ``parametric_response`` as
    fraction surviving in ``[0, 1]`` for parametric models and
    ``surface_response`` on the caller's transformed scale ``Y = g(E)`` for
    the Kong and Lee (2008) semiparametric surface and wild bootstrap.
    """
    d1 = _finite_real(dose1, "dose1")
    d2 = _finite_real(dose2, "dose2")
    fits: dict[str, SynergyParametricFit] = {}
    if parametric_response is not None:
        if not isinstance(parametric_models, Sequence) or isinstance(parametric_models, str):
            raise ValueError("parametric_models must be a sequence of model names")
        seen_models: set[str] = set()
        for model in parametric_models:
            if model not in _PARAMETRIC_ORDER:
                raise ValueError(f"unsupported parametric model: {model!r}")
            if model in seen_models:
                raise ValueError(f"duplicate parametric model: {model!r}")
            seen_models.add(model)
            init = None if parametric_initial is None else parametric_initial.get(model)
            fits[model] = fit_synergy_parametric(
                d1,
                d2,
                parametric_response,
                model=model,
                initial_parameters=init,
                max_evaluations=parametric_max_evaluations,
            )

    s_fit: SynergySurfaceFit | None = None
    s_boot: SynergySurfaceBootstrap | None = None
    if surface_response is not None:
        if bootstrap_replicates is not None:
            s_boot = bootstrap_synergy_surface(
                d1,
                d2,
                surface_response,
                baseline=surface_baseline,
                replicates=bootstrap_replicates,
                smoothing_parameter=surface_smoothing_parameter,
                rng=bootstrap_rng,
                multiplier_tape=bootstrap_multiplier_tape,
                store_draws=bootstrap_store_draws,
                tolerance=surface_tolerance,
                max_iterations=surface_max_iterations,
            )
            s_fit = s_boot.fit
        else:
            s_fit = fit_synergy_surface(
                d1,
                d2,
                surface_response,
                baseline=surface_baseline,
                smoothing_parameter=surface_smoothing_parameter,
                tolerance=surface_tolerance,
                max_iterations=surface_max_iterations,
            )
    elif bootstrap_replicates is not None:
        raise ValueError("bootstrap_replicates requires surface_response")

    return SynergyStudy(
        dose1=d1,
        dose2=d2,
        parametric_response=None if parametric_response is None else _frozen(parametric_response),
        surface_response=None if surface_response is None else _frozen(surface_response),
        surface_response_transform=surface_response_transform,
        parametric_fits=fits,
        surface_fit=s_fit,
        surface_bootstrap=s_boot,
        label=label,
        notes=tuple(notes),
    )


def _parametric_payload(fit: SynergyParametricFit) -> dict[str, object]:
    inter_name, inter_idx, additive_null = _INTERACTION_INFO[fit.model]
    return {
        "model": fit.model,
        "parameter_names": list(fit.parameter_names),
        "initial_parameters": fit.initial_parameters.tolist(),
        "parameters": fit.parameters.tolist(),
        "standard_errors": fit.standard_errors.tolist(),
        "t_statistics_vs_zero": fit.t_statistics.tolist(),
        "p_values_vs_zero": fit.p_values.tolist(),
        "covariance": fit.covariance.tolist(),
        "parameter_correlation": fit.parameter_correlation.tolist(),
        "residual_standard_error": float(fit.residual_standard_error),
        "residual_sum_squares": float(fit.residual_sum_squares),
        "residual_degrees_freedom": int(fit.residual_degrees_freedom),
        "included_rows": list(fit.included_rows),
        "fitted_response": fit.fitted_response.tolist(),
        "observed_control_response": (
            None if fit.observed_control_response is None else float(fit.observed_control_response)
        ),
        "evaluations": int(fit.evaluations),
        "interaction_summary": {
            "parameter": inter_name,
            "additive_null_value": additive_null,
            "estimate": float(fit.parameters[inter_idx]),
            "standard_error": float(fit.standard_errors[inter_idx]),
            "t_statistic_vs_zero": float(fit.t_statistics[inter_idx]),
            "p_value_vs_zero": float(fit.p_values[inter_idx]),
        },
    }


def _surface_payload(fit: SynergySurfaceFit) -> dict[str, object]:
    return {
        "baseline": fit.baseline,
        "baseline_coefficients": fit.baseline_coefficients.tolist(),
        "dose1_marginal": fit.dose1_marginal.tolist(),
        "dose2_marginal": fit.dose2_marginal.tolist(),
        "dose_scale": fit.dose_scale.tolist(),
        "response_scale": float(fit.response_scale),
        "knot_count": int(fit.knots.shape[0]),
        "knots": fit.knots.tolist(),
        "smoothing_parameter": float(fit.smoothing_parameter),
        "residual_variance_scaled": float(fit.residual_variance_scaled),
        "residual_variance_response_scale": float(
            fit.residual_variance_scaled * (fit.response_scale**2)
        ),
        "reml_objective": float(fit.reml_objective),
        "optimizer_success": bool(fit.optimizer_success),
        "optimizer_message": fit.optimizer_message,
        "smoothing_at_boundary": bool(fit.smoothing_at_boundary),
        "optimizer_evaluations": int(fit.optimizer_evaluations),
        "baseline_rank": int(fit.baseline_rank),
        "spline_rank": int(fit.spline_rank),
        "marginal_mask": fit.marginal_mask.tolist(),
        "combination_mask": fit.combination_mask.tolist(),
        "fitted_baseline": _finite_or_none(fit.fitted_baseline),
        "fitted_baseline_defined": np.isfinite(fit.fitted_baseline).tolist(),
        "fitted_surface": fit.fitted_surface.tolist(),
        "fitted_response": _finite_or_none(fit.fitted_response),
    }


def _bootstrap_payload(boot: SynergySurfaceBootstrap) -> dict[str, object]:
    lam = boot.replicate_smoothing_parameters
    return {
        "replicates": int(boot.replicates),
        "multiplier_tape_used": bool(boot.multiplier_tape_used),
        "estimated_work": int(boot.estimated_work),
        "draws_stored": boot.departure_draws is not None,
        "original_departure": boot.original_departure.tolist(),
        "departure_mean": boot.departure_mean.tolist(),
        "departure_standard_deviation": boot.departure_standard_deviation.tolist(),
        "sd_convention": "descriptive_sample_sd_draw_mean_ddof_1",
        "confidence_intervals_computed": False,
        "lower_anchor_smoothing_parameter": float(boot.lower_smoothing_fit.smoothing_parameter),
        "upper_anchor_smoothing_parameter": float(boot.upper_smoothing_fit.smoothing_parameter),
        "replicate_smoothing_summary": {
            "min": float(np.min(lam)),
            "median": float(np.median(lam)),
            "max": float(np.max(lam)),
            "boundary_hits": int(np.sum(boot.replicate_smoothing_at_boundary)),
        },
    }


def synergy_study_report_json(study: SynergyStudy) -> str:
    """Render a versioned captured-input JSON report for a combined SYNERGY study."""
    if not isinstance(study, SynergyStudy):
        raise ValueError("study must be a SynergyStudy")
    comparison = [
        {
            "model": name,
            "residual_degrees_freedom": int(fit.residual_degrees_freedom),
            "residual_sum_squares": float(fit.residual_sum_squares),
            "residual_standard_error": float(fit.residual_standard_error),
            "interaction_parameter": _INTERACTION_INFO[name][0],
            "additive_null_value": _INTERACTION_INFO[name][2],
            "interaction_estimate": float(fit.parameters[_INTERACTION_INFO[name][1]]),
            "interaction_se": float(fit.standard_errors[_INTERACTION_INFO[name][1]]),
        }
        for name, fit in study.parametric_fits.items()
    ]
    payload = {
        "schema": "mdanderson-stats.synergy-study-report",
        "version": 1,
        "label": study.label,
        "notes": list(study.notes),
        "inputs": {
            "observation_count": int(study.dose1.size),
            "single_drug1_count": int(np.sum((study.dose1 > 0.0) & (study.dose2 == 0.0))),
            "single_drug2_count": int(np.sum((study.dose1 == 0.0) & (study.dose2 > 0.0))),
            "combination_count": int(np.sum((study.dose1 > 0.0) & (study.dose2 > 0.0))),
            "control_count": int(np.sum((study.dose1 == 0.0) & (study.dose2 == 0.0))),
            "dose1": study.dose1.tolist(),
            "dose2": study.dose2.tolist(),
            "parametric_response": (
                None if study.parametric_response is None else study.parametric_response.tolist()
            ),
            "surface_response": (
                None if study.surface_response is None else study.surface_response.tolist()
            ),
            "surface_response_transform": study.surface_response_transform,
        },
        "parametric_comparison": comparison,
        "parametric_models": {
            name: _parametric_payload(fit) for name, fit in study.parametric_fits.items()
        },
        "semiparametric_surface": (
            None if study.surface_fit is None else _surface_payload(study.surface_fit)
        ),
        "wild_bootstrap": (
            None if study.surface_bootstrap is None else _bootstrap_payload(study.surface_bootstrap)
        ),
        "unresolved_source_contracts": dict(_UNRESOLVED_SOURCE_CONTRACTS),
    }
    return json.dumps(payload, indent=2, allow_nan=False) + "\n"


def read_synergy_study_report_json(text: str) -> dict[str, object]:
    """Read and validate a saved SYNERGY study report JSON payload."""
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
        or data.get("schema") != "mdanderson-stats.synergy-study-report"
        or type(data.get("version")) is not int
        or data.get("version") != 1
    ):
        raise ValueError("unsupported SYNERGY study report schema")
    contracts = data.get("unresolved_source_contracts")
    if (
        not isinstance(contracts, dict)
        or contracts.get("kong_lee_2008_wild_bootstrap_ci_convention_verified") is not False
    ):
        raise ValueError("report is missing required unresolved-source-contract disclosures")
    return data


def synergy_study_report_html(study: SynergyStudy, *, title: str | None = None) -> str:
    """Render a self-contained HTML study report with captured JSON provenance."""
    if not isinstance(study, SynergyStudy):
        raise ValueError("study must be a SynergyStudy")
    heading = study.label if title is None else title
    if not isinstance(heading, str) or not heading.strip() or len(heading) > 200:
        raise ValueError("title must be a nonempty string of at most 200 characters")
    report_json = synergy_study_report_json(study)
    sections: list[str] = []

    # 1. Input overview
    d1, d2 = study.dose1, study.dose2
    overview_rows = [
        ("Observations", str(int(d1.size))),
        ("Controls (0, 0)", str(int(np.sum((d1 == 0.0) & (d2 == 0.0))))),
        ("Single-Agent Drug 1", str(int(np.sum((d1 > 0.0) & (d2 == 0.0))))),
        ("Single-Agent Drug 2", str(int(np.sum((d1 == 0.0) & (d2 > 0.0))))),
        ("Combinations", str(int(np.sum((d1 > 0.0) & (d2 > 0.0))))),
        (
            "Parametric Models Fitted",
            ", ".join(m.title() for m in study.parametric_fits) or "None",
        ),
        (
            "Semiparametric Surface",
            f"Fitted ({study.surface_fit.baseline} baseline)"
            if study.surface_fit is not None
            else "None",
        ),
        (
            "Wild Bootstrap",
            f"B = {study.surface_bootstrap.replicates} (descriptive SD only, no CI)"
            if study.surface_bootstrap is not None
            else "None",
        ),
        ("Surface Response Transform", study.surface_response_transform),
    ]
    overview_html = "".join(
        f"<tr><th scope='row'>{html.escape(k)}</th><td>{html.escape(v)}</td></tr>"
        for k, v in overview_rows
    )
    notes_html = (
        "<ul>" + "".join(f"<li>{html.escape(n)}</li>" for n in study.notes) + "</ul>"
        if study.notes
        else ""
    )
    sections.append(
        "<section><h2>Study Overview</h2>"
        f"<table><tbody>{overview_html}</tbody></table>{notes_html}</section>"
    )

    # 2. Parametric models
    if study.parametric_fits:
        comp_rows: list[str] = []
        detail_blocks: list[str] = []
        for name, fit in study.parametric_fits.items():
            inter_name, inter_idx, null_val = _INTERACTION_INFO[name]
            comp_rows.append(
                "<tr>"
                f"<td><strong>{html.escape(name.title())}</strong></td>"
                f"<td>{fit.residual_degrees_freedom}</td>"
                f"<td>{html.escape(_fmt(fit.residual_sum_squares, 5))}</td>"
                f"<td>{html.escape(_fmt(fit.residual_standard_error, 5))}</td>"
                f"<td><code>{html.escape(inter_name)}</code> (null={null_val:g})</td>"
                f"<td>{html.escape(_fmt(float(fit.parameters[inter_idx]), 5))}</td>"
                f"<td>{html.escape(_fmt(float(fit.standard_errors[inter_idx]), 5))}</td>"
                "</tr>"
            )
            param_rows = "".join(
                "<tr>"
                f"<td><code>{html.escape(pname)}</code></td>"
                f"<td>{html.escape(_fmt(float(est), 5))}</td>"
                f"<td>{html.escape(_fmt(float(se), 5))}</td>"
                f"<td>{html.escape(_fmt(float(tstat), 4))}</td>"
                f"<td>{html.escape(_fmt(float(pval), 5))}</td>"
                "</tr>"
                for pname, est, se, tstat, pval in zip(
                    fit.parameter_names,
                    fit.parameters,
                    fit.standard_errors,
                    fit.t_statistics,
                    fit.p_values,
                    strict=True,
                )
            )
            detail_blocks.append(
                f"<h3>{html.escape(name.title())} Parameters (df={fit.residual_degrees_freedom}, "
                f"evals={fit.evaluations})</h3>"
                "<table><thead><tr><th>Parameter</th><th>Estimate</th><th>SE</th>"
                "<th>t (vs 0)</th><th>p (vs 0)</th></tr></thead>"
                f"<tbody>{param_rows}</tbody></table>"
            )
        sections.append(
            "<section><h2>Parametric Response Surfaces (Fraction Surviving)</h2>"
            "<table><thead><tr><th>Model</th><th>df</th><th>RSS (logit)</th>"
            "<th>RSE (logit)</th><th>Interaction Term</th><th>Estimate</th><th>SE</th></tr></thead>"
            f"<tbody>{''.join(comp_rows)}</tbody></table>" + "".join(detail_blocks) + "</section>"
        )

    # 3. Semiparametric surface
    if study.surface_fit is not None:
        sf = study.surface_fit
        resp_var = sf.residual_variance_scaled * (sf.response_scale**2)
        sf_rows = [
            ("Baseline Type", sf.baseline),
            ("Unique Dose Knots", str(int(sf.knots.shape[0]))),
            ("REML Smoothing Parameter (lambda)", _fmt(sf.smoothing_parameter, 6)),
            ("Smoothing at Boundary", "Yes" if sf.smoothing_at_boundary else "No"),
            ("Optimizer Success", "Yes" if sf.optimizer_success else "No"),
            ("Optimizer Message", sf.optimizer_message),
            ("Residual Variance (response scale)", _fmt(resp_var, 6)),
            ("REML Objective (scaled)", _fmt(sf.reml_objective, 5)),
        ]
        sf_summary_html = "".join(
            f"<tr><th scope='row'>{html.escape(k)}</th><td>{html.escape(v)}</td></tr>"
            for k, v in sf_rows
        )
        obs_rows = "".join(
            "<tr>"
            f"<td>{idx + 1}</td>"
            f"<td>{html.escape(f'{float(d1[idx]):g}')}</td>"
            f"<td>{html.escape(f'{float(d2[idx]):g}')}</td>"
            f"<td>{html.escape(_fmt(float(sf.fitted_baseline[idx]), 5))}</td>"
            f"<td>{html.escape(_fmt(float(sf.fitted_surface[idx]), 5))}</td>"
            f"<td>{html.escape(_fmt(float(sf.fitted_response[idx]), 5))}</td>"
            "</tr>"
            for idx in range(d1.size)
        )
        sections.append(
            "<section><h2>Semiparametric Response Surface (Kong &amp; Lee 2008)</h2>"
            f"<table><tbody>{sf_summary_html}</tbody></table>"
            "<details><summary>Observation-level baseline, departure, and fitted response</summary>"
            "<table><thead><tr><th>Obs</th><th>Dose 1</th><th>Dose 2</th>"
            "<th>Baseline</th><th>Departure</th><th>Fitted Y</th></tr></thead>"
            f"<tbody>{obs_rows}</tbody></table></details></section>"
        )

    # 4. Wild bootstrap
    if study.surface_bootstrap is not None:
        wb = study.surface_bootstrap
        lam = wb.replicate_smoothing_parameters
        wb_rows = [
            ("Replicates (B)", str(wb.replicates)),
            ("Multiplier Tape Replay", "Yes" if wb.multiplier_tape_used else "No"),
            ("Anchor lambda / 2", _fmt(wb.lower_smoothing_fit.smoothing_parameter, 6)),
            ("Anchor 2 * lambda", _fmt(wb.upper_smoothing_fit.smoothing_parameter, 6)),
            (
                "Replicate lambda Min / Median / Max",
                f"{_fmt(float(np.min(lam)), 5)} / "
                f"{_fmt(float(np.median(lam)), 5)} / "
                f"{_fmt(float(np.max(lam)), 5)}",
            ),
            (
                "Replicate Boundary Hits",
                f"{int(np.sum(wb.replicate_smoothing_at_boundary))} / {wb.replicates}",
            ),
            (
                "SD Convention",
                "Descriptive sample SD (draw-mean centered, ddof=1; NOT a confidence interval)",
            ),
        ]
        wb_summary_html = "".join(
            f"<tr><th scope='row'>{html.escape(k)}</th><td>{html.escape(v)}</td></tr>"
            for k, v in wb_rows
        )
        dep_rows = "".join(
            "<tr>"
            f"<td>{idx + 1}</td>"
            f"<td>{html.escape(f'{float(d1[idx]):g}')}</td>"
            f"<td>{html.escape(f'{float(d2[idx]):g}')}</td>"
            f"<td>{html.escape(_fmt(float(wb.original_departure[idx]), 5))}</td>"
            f"<td>{html.escape(_fmt(float(wb.departure_mean[idx]), 5))}</td>"
            f"<td>{html.escape(_fmt(float(wb.departure_standard_deviation[idx]), 5))}</td>"
            "</tr>"
            for idx in range(d1.size)
        )
        sections.append(
            "<section><h2>Semiparametric Wild-Bootstrap Resampling</h2>"
            f"<table><tbody>{wb_summary_html}</tbody></table>"
            "<details><summary>Observation-level departure draws summary (no CI)</summary>"
            "<table><thead><tr><th>Obs</th><th>Dose 1</th><th>Dose 2</th>"
            "<th>Original Departure</th><th>Draw Mean</th>"
            "<th>Sample SD (ddof=1, not CI)</th></tr></thead>"
            f"<tbody>{dep_rows}</tbody></table></details></section>"
        )

    notice = (
        "<div class='notice'><strong>Unresolved Source Contracts &amp; Scope:</strong>"
        "<ul>"
        f"<li>{html.escape(str(_UNRESOLVED_SOURCE_CONTRACTS['kong_lee_2008_wild_bootstrap_ci_note']))}</li>"
        f"<li>{html.escape(str(_UNRESOLVED_SOURCE_CONTRACTS['native_nls_optimizer_note']))}</li>"
        "<li>No clinical validation is claimed.</li>"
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
        "pre{background:#f6f8fa;padding:0.9rem;overflow:auto;"
        "font-size:0.82rem;border:1px solid #d4dce6;}"
    )
    return (
        "<!doctype html>\n"
        f"<html lang='en'><head><meta charset='utf-8'><title>{html.escape(heading)}</title>"
        f"<style>{css}</style></head><body>"
        f"<h1>{html.escape(heading)}</h1>"
        f"{notice}"
        + "".join(sections)
        + "<section><details><summary>Captured JSON Report</summary>"
        f"<pre>{html.escape(report_json)}</pre></details></section>"
        "</body></html>\n"
    )
