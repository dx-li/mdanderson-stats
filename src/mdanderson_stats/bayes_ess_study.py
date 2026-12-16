"""Saved studies, HTML/JSON reports, and 2D/3D prior-sensitivity surfaces for BayesESS.

Wraps the package's implemented BayesESS calculators (seven conjugate families,
exact linear and logistic regression ESS, and deterministic survival ESS) in an
immutable ``BayesESSStudy`` workflow with JSON and HTML report exports, plus
prior-sensitivity surface evaluation and optional Matplotlib 2D/3D plots
matching the ``ESSplot1`` and ``ESSplot2`` tabs of the BayesESS web app.

Unknown-mean normal variance models (scaled-inverse-chi-squared and
inverse-gamma with unknown mean) remain explicitly unsupported because their
upstream source conventions are unresolved (see
``research/normal-variance-ess-audit.md``).
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from html import escape
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from numpy.typing import ArrayLike

from ._cdflib import _freeze
from ._validation import FloatArray, finite, scalar
from .conjugate_ess import conjugate_prior_ess
from .parameter_distribution import ParameterDistribution
from .regression_ess import logistic_regression_ess, normal_regression_ess
from .survival_ess import survival_prior_ess

if TYPE_CHECKING:
    from matplotlib.axes import Axes

_CONJUGATE_MODELS: dict[str, tuple[str, ...]] = {
    "beta_binomial": ("alpha", "beta"),
    "gamma_exponential": ("shape", "rate"),
    "gamma_poisson": ("shape", "rate"),
    "dirichlet_multinomial": (),
    "normal_normal": ("prior_mean", "sampling_variance", "prior_variance"),
    "inverse_chi_squared_normal": ("degrees_of_freedom", "scale_variance"),
    "inverse_gamma_normal": ("shape", "scale"),
}
_SURFACE_MODELS = (
    "beta_binomial",
    "gamma_exponential",
    "gamma_poisson",
    "linear_regression",
    "logistic_regression",
)
_ALL_MODELS = (*_CONJUGATE_MODELS, "linear_regression", "logistic_regression", "survival")
_BLOCKED_MODELS = frozenset(
    {
        "inverse_chi_squared_normal_unknown_mean",
        "inverse_gamma_normal_unknown_mean",
        "normal_unknown_mean_variance",
    }
)
_MAX_JSON_BYTES = 16_000_000
_MAX_SURFACE_AXIS = 500
_MAX_CONJUGATE_SURFACE_CELLS = 25_000
_MAX_REGRESSION_SURFACE_CELLS = 2_500

PriorSlot = tuple[int | Literal["precision"], str]


def _import_pyplot() -> Any:
    try:
        from matplotlib import pyplot as plt
    except ImportError as exc:
        raise ImportError("install mdanderson-stats[plot] for BayesESS figures") from exc
    return plt


def _check_title(value: str) -> str:
    if not isinstance(value, str) or len(value) > 200:
        raise ValueError("title must be a string of at most 200 characters")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in value):
        raise ValueError("title must not contain control characters")
    return value


def _serialize_dist(dist: ParameterDistribution) -> dict[str, Any]:
    return {
        "family": dist.family,
        "parameter1": float(dist.parameter1),
        "parameter2": float(dist.parameter2),
    }


def _deserialize_dist(raw: Mapping[str, Any]) -> ParameterDistribution:
    if not isinstance(raw, Mapping):
        raise ValueError("prior distribution entry must be a mapping")
    return ParameterDistribution(raw["family"], raw["parameter1"], raw["parameter2"])


def _check_axis_grid(values: ArrayLike, name: str, *, require_positive: bool) -> FloatArray:
    if np.iscomplexobj(values):
        raise ValueError(f"{name} must be real")
    arr = finite(values, name)
    if arr.ndim != 1 or not 2 <= arr.size <= _MAX_SURFACE_AXIS:
        raise ValueError(f"{name} must be a 1D vector of 2..{_MAX_SURFACE_AXIS} finite values")
    if np.any(arr[1:] <= arr[:-1]):
        raise ValueError(f"{name} must be strictly increasing")
    if require_positive and np.any(arr <= 0.0):
        raise ValueError(f"{name} must contain strictly positive values")
    return _freeze(arr)


def _resolve_prior_attr(dist: ParameterDistribution, attr: str) -> tuple[int, str, bool]:
    """Map a prior parameter name to (1 or 2, canonical label, require_positive)."""
    if attr == "parameter1":
        canonical = dist.parameter_names[0]
        return (1, canonical, dist.family not in ("normal", "lognormal"))
    if attr == "parameter2":
        canonical = dist.parameter_names[1]
        return (2, canonical, True)
    if attr == dist.parameter_names[0]:
        return (1, attr, dist.family not in ("normal", "lognormal"))
    if attr == dist.parameter_names[1]:
        return (2, attr, True)
    raise ValueError(
        f"parameter {attr!r} is not valid for {dist.family} prior "
        f"(expected 'parameter1', 'parameter2', {dist.parameter_names[0]!r}, "
        f"or {dist.parameter_names[1]!r})"
    )


def _replace_prior_param(
    dist: ParameterDistribution, slot_index: int, value: float
) -> ParameterDistribution:
    if slot_index == 1:
        return ParameterDistribution(dist.family, value, dist.parameter2)
    return ParameterDistribution(dist.family, dist.parameter1, value)


@dataclass(frozen=True)
class BayesESSStudy:
    """Immutable specification for a reproducible BayesESS analysis."""

    model: str
    title: str = ""
    convention: Literal["information", "native"] = "information"
    parameters: tuple[float, ...] | None = None
    coefficient_priors: tuple[ParameterDistribution, ...] | None = None
    precision_prior: ParameterDistribution | None = None
    covariate_second_moments: tuple[float, ...] | None = None
    covariate_support: FloatArray | None = None
    covariate_probabilities: FloatArray | None = None
    variance_inflation: float = 10_000.0
    subvectors: tuple[tuple[int, ...], ...] = ()
    censoring_time: float = 3.0
    max_patients: int = 100

    def __post_init__(self) -> None:
        if self.model in _BLOCKED_MODELS:
            raise ValueError(
                f"model {self.model!r} is blocked due to unresolved upstream source conventions "
                "(see research/normal-variance-ess-audit.md)"
            )
        if self.model not in _ALL_MODELS:
            raise ValueError(
                f"unsupported BayesESS model {self.model!r}; expected one of {_ALL_MODELS}"
            )
        if self.convention not in ("information", "native"):
            raise ValueError("convention must be 'information' or 'native'")
        title = _check_title(self.title)
        object.__setattr__(self, "title", title)

        if self.model in _CONJUGATE_MODELS:
            if self.parameters is None:
                raise ValueError(f"parameters are required for conjugate model {self.model!r}")
            arr = finite(self.parameters, "parameters")
            if arr.ndim != 1:
                raise ValueError("parameters must be a 1D vector for BayesESSStudy")
            # Validate immediately against conjugate_prior_ess
            conjugate_prior_ess(self.model, arr, convention=self.convention)
            object.__setattr__(self, "parameters", tuple(float(v) for v in arr))
            object.__setattr__(self, "subvectors", ())
        elif self.model == "linear_regression":
            if self.coefficient_priors is None or self.precision_prior is None:
                raise ValueError(
                    "linear_regression requires coefficient_priors and precision_prior"
                )
            if self.covariate_second_moments is None:
                raise ValueError("linear_regression requires covariate_second_moments")
            priors = tuple(self.coefficient_priors)
            if any(not isinstance(p, ParameterDistribution) for p in priors):
                raise TypeError("coefficient_priors must contain ParameterDistribution instances")
            if not isinstance(self.precision_prior, ParameterDistribution):
                raise TypeError("precision_prior must be a ParameterDistribution")
            moments = finite(self.covariate_second_moments, "covariate_second_moments")
            if moments.ndim != 1:
                raise ValueError("covariate_second_moments must be a 1D vector")
            vinfl = scalar(self.variance_inflation, "variance_inflation")
            # Validate via exact calculator
            res = normal_regression_ess(
                priors, moments, self.precision_prior, variance_inflation=vinfl
            )
            subvecs = _validate_subvectors(self.subvectors, len(res.parameter_names))
            object.__setattr__(self, "coefficient_priors", priors)
            object.__setattr__(self, "covariate_second_moments", tuple(float(v) for v in moments))
            object.__setattr__(self, "variance_inflation", vinfl)
            object.__setattr__(self, "subvectors", subvecs)
        elif self.model == "logistic_regression":
            if self.coefficient_priors is None or self.covariate_support is None:
                raise ValueError(
                    "logistic_regression requires coefficient_priors and covariate_support"
                )
            priors = tuple(self.coefficient_priors)
            if any(not isinstance(p, ParameterDistribution) for p in priors):
                raise TypeError("coefficient_priors must contain ParameterDistribution instances")
            support = _freeze(finite(self.covariate_support, "covariate_support"))
            probs = (
                None
                if self.covariate_probabilities is None
                else _freeze(finite(self.covariate_probabilities, "covariate_probabilities"))
            )
            vinfl = scalar(self.variance_inflation, "variance_inflation")
            res = logistic_regression_ess(
                priors, support, probabilities=probs, variance_inflation=vinfl
            )
            subvecs = _validate_subvectors(self.subvectors, len(res.parameter_names))
            object.__setattr__(self, "coefficient_priors", priors)
            object.__setattr__(self, "covariate_support", support)
            object.__setattr__(self, "covariate_probabilities", probs)
            object.__setattr__(self, "variance_inflation", vinfl)
            object.__setattr__(self, "subvectors", subvecs)
        elif self.model == "survival":
            if self.parameters is None:
                raise ValueError("survival requires parameters=(shape, scale)")
            arr = finite(self.parameters, "parameters")
            if arr.shape != (2,):
                raise ValueError("survival parameters must be a length-2 sequence (shape, scale)")
            ctime = scalar(self.censoring_time, "censoring_time")
            survival_prior_ess(
                float(arr[0]),
                float(arr[1]),
                censoring_time=ctime,
                max_patients=self.max_patients,
            )
            object.__setattr__(self, "parameters", (float(arr[0]), float(arr[1])))
            object.__setattr__(self, "censoring_time", ctime)
            object.__setattr__(self, "max_patients", int(self.max_patients))
            object.__setattr__(self, "subvectors", ())

    def run(self) -> BayesESSStudyResult:
        """Evaluate prior ESS and assemble an immutable ``BayesESSStudyResult``."""
        notes: list[str] = []
        if self.model in _CONJUGATE_MODELS:
            assert self.parameters is not None
            ess_val = float(
                conjugate_prior_ess(self.model, self.parameters, convention=self.convention)
            )
            log_ess = float(np.log(ess_val))
            names = (
                tuple(f"alpha_{i + 1}" for i in range(len(self.parameters)))
                if self.model == "dirichlet_multinomial"
                else _CONJUGATE_MODELS[self.model]
            )
            if self.model == "gamma_exponential":
                if self.convention == "information":
                    notes.append(
                        "Using information convention (ESS = shape); native R/Shiny returns rate."
                    )
                else:
                    notes.append(
                        "Using native R/Shiny convention (ESS = rate, prior exposure in time "
                        "units)."
                    )
            if self.model in ("inverse_chi_squared_normal", "inverse_gamma_normal"):
                notes.append(
                    "Assumes known normal sampling mean. Unknown-mean variance ESS remains blocked "
                    "pending upstream source resolution."
                )
            return BayesESSStudyResult(
                study=self,
                ess=ess_val,
                log_ess=log_ess,
                parameter_names=names,
                component_ess=None,
                subvector_ess=MappingProxyType({}),
                grid_ess=None,
                at_search_boundary=None,
                notes=tuple(notes),
            )

        if self.model == "linear_regression":
            assert self.coefficient_priors is not None
            assert self.precision_prior is not None
            assert self.covariate_second_moments is not None
            reg = normal_regression_ess(
                self.coefficient_priors,
                self.covariate_second_moments,
                self.precision_prior,
                variance_inflation=self.variance_inflation,
            )
            sub_map = {sv: reg.subvector_ess(sv) for sv in self.subvectors}
            notes.append(
                "Exact Morita-Thall-Muller regression ESS with "
                f"variance_inflation={self.variance_inflation:g}."
            )
            return BayesESSStudyResult(
                study=self,
                ess=reg.ess,
                log_ess=reg.log_ess,
                parameter_names=reg.parameter_names,
                component_ess=reg.component_ess,
                subvector_ess=MappingProxyType(sub_map),
                grid_ess=None,
                at_search_boundary=None,
                notes=tuple(notes),
            )

        if self.model == "logistic_regression":
            assert self.coefficient_priors is not None
            assert self.covariate_support is not None
            reg = logistic_regression_ess(
                self.coefficient_priors,
                self.covariate_support,
                probabilities=self.covariate_probabilities,
                variance_inflation=self.variance_inflation,
            )
            sub_map = {sv: reg.subvector_ess(sv) for sv in self.subvectors}
            notes.append(
                "Exact expectation over supplied finite covariate support "
                f"(rows={self.covariate_support.shape[0]}, "
                f"variance_inflation={self.variance_inflation:g})."
            )
            return BayesESSStudyResult(
                study=self,
                ess=reg.ess,
                log_ess=reg.log_ess,
                parameter_names=reg.parameter_names,
                component_ess=reg.component_ess,
                subvector_ess=MappingProxyType(sub_map),
                grid_ess=None,
                at_search_boundary=None,
                notes=tuple(notes),
            )

        # survival
        assert self.parameters is not None
        surv = survival_prior_ess(
            self.parameters[0],
            self.parameters[1],
            censoring_time=self.censoring_time,
            max_patients=self.max_patients,
        )
        notes.append(
            "Deterministic expectation of BayesESS::essSurv "
            f"(censoring_time={self.censoring_time:g}, max_patients={self.max_patients})."
        )
        return BayesESSStudyResult(
            study=self,
            ess=surv.ess,
            log_ess=surv.log_ess,
            parameter_names=("shape", "scale"),
            component_ess=None,
            subvector_ess=MappingProxyType({}),
            grid_ess=surv.grid_ess,
            at_search_boundary=surv.at_search_boundary,
            notes=tuple(notes),
        )

    def revise(self, **changes: Any) -> BayesESSStudy:
        """Return a new validated ``BayesESSStudy`` with modified settings."""
        return replace(self, **changes)

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "schema": "mdanderson_stats.bayes_ess_study.v1",
            "model": self.model,
            "title": self.title,
            "convention": self.convention,
        }
        if self.parameters is not None:
            payload["parameters"] = list(self.parameters)
        if self.coefficient_priors is not None:
            payload["coefficient_priors"] = [_serialize_dist(p) for p in self.coefficient_priors]
        if self.precision_prior is not None:
            payload["precision_prior"] = _serialize_dist(self.precision_prior)
        if self.covariate_second_moments is not None:
            payload["covariate_second_moments"] = list(self.covariate_second_moments)
        if self.covariate_support is not None:
            payload["covariate_support"] = self.covariate_support.tolist()
        if self.covariate_probabilities is not None:
            payload["covariate_probabilities"] = self.covariate_probabilities.tolist()
        if self.model in ("linear_regression", "logistic_regression"):
            payload["variance_inflation"] = float(self.variance_inflation)
            payload["subvectors"] = [list(sv) for sv in self.subvectors]
        if self.model == "survival":
            payload["censoring_time"] = float(self.censoring_time)
            payload["max_patients"] = int(self.max_patients)
        return payload

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, allow_nan=False) + "\n"

    def write_json(self, path: str | Path) -> None:
        Path(path).write_text(self.to_json(), encoding="utf-8")

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> BayesESSStudy:
        if not isinstance(payload, Mapping):
            raise ValueError("BayesESSStudy payload must be a mapping")
        if payload.get("schema") not in (None, "mdanderson_stats.bayes_ess_study.v1"):
            raise ValueError("unsupported BayesESSStudy JSON schema")
        coef_raw = payload.get("coefficient_priors")
        coef = None if coef_raw is None else tuple(_deserialize_dist(item) for item in coef_raw)
        prec_raw = payload.get("precision_prior")
        prec = None if prec_raw is None else _deserialize_dist(prec_raw)
        params_raw = payload.get("parameters")
        moments_raw = payload.get("covariate_second_moments")
        support_raw = payload.get("covariate_support")
        probs_raw = payload.get("covariate_probabilities")
        subvecs_raw = payload.get("subvectors", ())
        return cls(
            model=payload["model"],
            title=payload.get("title", ""),
            convention=payload.get("convention", "information"),
            parameters=None if params_raw is None else tuple(params_raw),
            coefficient_priors=coef,
            precision_prior=prec,
            covariate_second_moments=None if moments_raw is None else tuple(moments_raw),
            covariate_support=None if support_raw is None else np.asarray(support_raw, dtype=float),
            covariate_probabilities=(
                None if probs_raw is None else np.asarray(probs_raw, dtype=float)
            ),
            variance_inflation=payload.get("variance_inflation", 10_000.0),
            subvectors=tuple(tuple(int(i) for i in sv) for sv in subvecs_raw),
            censoring_time=payload.get("censoring_time", 3.0),
            max_patients=payload.get("max_patients", 100),
        )

    @classmethod
    def from_json(cls, text: str) -> BayesESSStudy:
        if not isinstance(text, str) or len(text.encode("utf-8")) > _MAX_JSON_BYTES:
            raise ValueError("JSON text exceeds size limit or is not a string")
        payload = json.loads(text)
        if not isinstance(payload, dict):
            raise ValueError("BayesESSStudy JSON must be an object")
        return cls.from_dict(payload)

    @classmethod
    def read_json(cls, path: str | Path) -> BayesESSStudy:
        raw = Path(path).read_bytes()
        if len(raw) > _MAX_JSON_BYTES:
            raise ValueError("JSON file exceeds size limit")
        return cls.from_json(raw.decode("utf-8"))


def _validate_subvectors(
    subvectors: Sequence[Sequence[int]], width: int
) -> tuple[tuple[int, ...], ...]:
    result: list[tuple[int, ...]] = []
    if len(subvectors) > 50:
        raise ValueError("at most 50 subvectors may be requested")
    for sv in subvectors:
        if isinstance(sv, (str, bytes)) or not isinstance(sv, Sequence) or len(sv) == 0:
            raise ValueError("each subvector must be a nonempty sequence of parameter indices")
        indices = tuple(int(i) for i in sv)
        if any(isinstance(i, (bool, np.bool_)) or not 0 <= int(i) < width for i in sv) or len(
            set(indices)
        ) != len(indices):
            raise ValueError("subvector indices must be distinct integers within parameter range")
        result.append(indices)
    return tuple(result)


@dataclass(frozen=True)
class BayesESSStudyResult:
    """Immutable numerical result and report exporter for a ``BayesESSStudy``."""

    study: BayesESSStudy
    ess: float
    log_ess: float
    parameter_names: tuple[str, ...]
    component_ess: FloatArray | None
    subvector_ess: Mapping[tuple[int, ...], float]
    grid_ess: float | None
    at_search_boundary: bool | None
    notes: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "mdanderson_stats.bayes_ess_result.v1",
            "study": self.study.to_dict(),
            "results": {
                "ess": float(self.ess),
                "log_ess": float(self.log_ess),
                "parameter_names": list(self.parameter_names),
                "component_ess": (
                    None if self.component_ess is None else self.component_ess.tolist()
                ),
                "subvector_ess": [
                    {"indices": list(k), "ess": float(v)} for k, v in self.subvector_ess.items()
                ],
                "grid_ess": self.grid_ess,
                "at_search_boundary": self.at_search_boundary,
                "notes": list(self.notes),
            },
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, allow_nan=False) + "\n"

    def write_json(self, path: str | Path) -> None:
        Path(path).write_text(self.to_json(), encoding="utf-8")

    def to_html(self, *, surface: BayesESSSensitivitySurface | None = None) -> str:
        """Render a self-contained escaped HTML report for the BayesESS study."""
        title = self.study.title or f"BayesESS Report: {self.study.model}"
        notes_html = "".join(f"<li>{escape(note)}</li>" for note in self.notes)

        param_rows: list[str] = []
        if self.study.parameters is not None:
            for name, val in zip(self.parameter_names, self.study.parameters, strict=True):
                param_rows.append(f"<tr><th>{escape(name)}</th><td>{val:.10g}</td></tr>")
        if self.study.coefficient_priors is not None:
            for idx, prior in enumerate(self.study.coefficient_priors):
                p1, p2 = prior.parameter_names
                param_rows.append(
                    f"<tr><th>coefficient_{idx}</th>"
                    f"<td>{escape(prior.family)}({escape(p1)}={prior.parameter1:.6g}, "
                    f"{escape(p2)}={prior.parameter2:.6g})</td></tr>"
                )
        if self.study.precision_prior is not None:
            p = self.study.precision_prior
            p1, p2 = p.parameter_names
            param_rows.append(
                f"<tr><th>precision</th>"
                f"<td>{escape(p.family)}({escape(p1)}={p.parameter1:.6g}, "
                f"{escape(p2)}={p.parameter2:.6g})</td></tr>"
            )

        extra_sections: list[str] = []
        if self.component_ess is not None:
            comp_rows = "".join(
                f"<tr><th>{escape(name)}</th><td>{float(val):.6g}</td></tr>"
                for name, val in zip(self.parameter_names, self.component_ess, strict=True)
            )
            extra_sections.append(
                "<h2>Component-wise ESS</h2>"
                "<table><thead><tr><th>Parameter</th><th>Component ESS</th></tr></thead>"
                f"<tbody>{comp_rows}</tbody></table>"
            )
        if self.subvector_ess:
            sv_rows = "".join(
                f"<tr><th>{escape(str(list(indices)))}</th><td>{val:.6g}</td></tr>"
                for indices, val in self.subvector_ess.items()
            )
            extra_sections.append(
                "<h2>Subvector ESS</h2>"
                "<table><thead><tr><th>Parameter Indices</th><th>Subvector ESS</th></tr></thead>"
                f"<tbody>{sv_rows}</tbody></table>"
            )
        if self.grid_ess is not None:
            extra_sections.append(
                "<h2>Survival Grid Summary</h2>"
                "<table><tbody>"
                f"<tr><th>Grid ESS</th><td>{self.grid_ess:.6g}</td></tr>"
                f"<tr><th>At Search Boundary</th>"
                f"<td>{escape(str(self.at_search_boundary))}</td></tr>"
                "</tbody></table>"
            )
        if surface is not None:
            extra_sections.append(
                "<h2>Prior-Sensitivity ESS Surface Summary</h2>"
                "<table><tbody>"
                f"<tr><th>X parameter</th><td>{escape(surface.x_name)} "
                f"[{float(surface.x_values[0]):.6g}, {float(surface.x_values[-1]):.6g}] "
                f"({surface.x_values.size} points)</td></tr>"
                f"<tr><th>Y parameter</th><td>{escape(surface.y_name)} "
                f"[{float(surface.y_values[0]):.6g}, {float(surface.y_values[-1]):.6g}] "
                f"({surface.y_values.size} points)</td></tr>"
                f"<tr><th>ESS range</th><td>[{float(np.min(surface.ess_surface)):.6g}, "
                f"{float(np.max(surface.ess_surface)):.6g}]</td></tr>"
                "</tbody></table>"
            )

        return (
            "<!DOCTYPE html>\n"
            '<html lang="en"><head><meta charset="utf-8">'
            f"<title>{escape(title)}</title>"
            "<style>body{font-family:system-ui,sans-serif;max-width:900px;"
            "margin:2rem auto;padding:0 1rem;}"
            "table{border-collapse:collapse;width:100%;margin:1rem 0;}"
            "th,td{border:1px solid #ccc;padding:0.4rem 0.6rem;text-align:left;}"
            ".summary{background:#f6f8fa;border-left:4px solid #0969da;"
            "padding:0.75rem 1rem;margin:1rem 0;}"
            "</style></head><body>"
            f"<h1>{escape(title)}</h1>"
            '<div class="summary">'
            f"<strong>Model:</strong> <code>{escape(self.study.model)}</code> | "
            f"<strong>Prior ESS:</strong> <code>{self.ess:.6g}</code> | "
            f"<strong>log(ESS):</strong> <code>{self.log_ess:.6g}</code>"
            "</div>"
            f"{f'<ul>{notes_html}</ul>' if notes_html else ''}"
            "<h2>Prior Specification</h2>"
            f"<table><tbody>{''.join(param_rows)}</tbody></table>"
            f"{''.join(extra_sections)}"
            "</body></html>\n"
        )

    def write_html(
        self, path: str | Path, *, surface: BayesESSSensitivitySurface | None = None
    ) -> None:
        Path(path).write_text(self.to_html(surface=surface), encoding="utf-8")


@dataclass(frozen=True)
class BayesESSSensitivitySurface:
    """Immutable 2D prior-sensitivity grid of ESS values for 2D/3D plotting."""

    model: str
    convention: str
    x_name: str
    y_name: str
    x_values: FloatArray
    y_values: FloatArray
    ess_surface: FloatArray
    log_ess_surface: FloatArray
    subvector: tuple[int, ...] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "mdanderson_stats.bayes_ess_surface.v1",
            "model": self.model,
            "convention": self.convention,
            "x_name": self.x_name,
            "y_name": self.y_name,
            "subvector": None if self.subvector is None else list(self.subvector),
            "x_values": self.x_values.tolist(),
            "y_values": self.y_values.tolist(),
            "ess_surface": self.ess_surface.tolist(),
            "log_ess_surface": self.log_ess_surface.tolist(),
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, allow_nan=False) + "\n"


def _default_regression_slots(study: BayesESSStudy) -> tuple[PriorSlot, PriorSlot]:
    assert study.coefficient_priors is not None
    if len(study.coefficient_priors) >= 2:
        return ((0, "parameter2"), (1, "parameter2"))
    if study.model == "linear_regression":
        return ((0, "parameter2"), ("precision", "shape"))
    return ((0, "parameter1"), (0, "parameter2"))


def _resolve_regression_slot(
    study: BayesESSStudy, slot: PriorSlot
) -> tuple[int | Literal["precision"], int, str, bool]:
    if not isinstance(slot, tuple) or len(slot) != 2:
        raise ValueError("x_parameter and y_parameter must be (prior_index_or_'precision', param)")
    target, attr = slot
    if not isinstance(attr, str):
        raise ValueError("parameter attribute name must be a string")
    assert study.coefficient_priors is not None
    if target == "precision":
        if study.model != "linear_regression" or study.precision_prior is None:
            raise ValueError("'precision' slot is only valid for linear_regression")
        idx, canonical, req_pos = _resolve_prior_attr(study.precision_prior, attr)
        return ("precision", idx, f"precision.{canonical}", req_pos)
    if isinstance(target, (bool, np.bool_)) or not isinstance(target, (int, np.integer)):
        raise ValueError("prior target must be a coefficient index or 'precision'")
    cidx = int(target)
    if not 0 <= cidx < len(study.coefficient_priors):
        raise ValueError("coefficient index out of range")
    idx, canonical, req_pos = _resolve_prior_attr(study.coefficient_priors[cidx], attr)
    return (cidx, idx, f"coefficient_{cidx}.{canonical}", req_pos)


def evaluate_bayes_ess_surface(
    model_or_study: str | BayesESSStudy,
    x_values: ArrayLike,
    y_values: ArrayLike,
    *,
    convention: Literal["information", "native"] = "information",
    x_parameter: PriorSlot | None = None,
    y_parameter: PriorSlot | None = None,
    subvector: Sequence[int] | None = None,
) -> BayesESSSensitivitySurface:
    """Evaluate a 2D prior-sensitivity ESS surface for ``ESSplot1`` / ``ESSplot2``.

    Supports the five unblocked surface models in BayesESS ``app.html``:
    ``beta_binomial``, ``gamma_exponential``, ``gamma_poisson``,
    ``linear_regression``, and ``logistic_regression``.

    - For conjugate two-parameter models, ``x_values`` varies parameter 1
      (``alpha`` or ``shape``) and ``y_values`` varies parameter 2 (``beta`` or
      ``rate``).
    - For regression models, pass a ``BayesESSStudy`` plus optional
      ``x_parameter`` / ``y_parameter`` selectors such as ``(0, "variance")``
      or ``("precision", "shape")``.

    Surface rows index ``x_values`` and columns index ``y_values``.
    """
    if isinstance(model_or_study, BayesESSStudy):
        study: BayesESSStudy | None = model_or_study
        model = model_or_study.model
        effective_convention = model_or_study.convention
    elif isinstance(model_or_study, str):
        study = None
        model = model_or_study
        effective_convention = convention
    else:
        raise TypeError("model_or_study must be a model name or BayesESSStudy")

    if model in _BLOCKED_MODELS:
        raise ValueError(
            f"model {model!r} is blocked due to unresolved upstream source conventions "
            "(see research/normal-variance-ess-audit.md)"
        )
    if model not in _SURFACE_MODELS:
        raise ValueError(
            f"prior-sensitivity surfaces are supported for {_SURFACE_MODELS}, got {model!r}"
        )
    if effective_convention not in ("information", "native"):
        raise ValueError("convention must be 'information' or 'native'")

    if model in ("beta_binomial", "gamma_exponential", "gamma_poisson"):
        if x_parameter is not None or y_parameter is not None or subvector is not None:
            raise ValueError(
                "x_parameter, y_parameter, and subvector apply only to regression models"
            )
        xv = _check_axis_grid(x_values, "x_values", require_positive=True)
        yv = _check_axis_grid(y_values, "y_values", require_positive=True)
        if xv.size * yv.size > _MAX_CONJUGATE_SURFACE_CELLS:
            raise ValueError(f"surface grid exceeds {_MAX_CONJUGATE_SURFACE_CELLS} cells")
        xx, yy = np.meshgrid(xv, yv, indexing="ij")
        grid_params = np.stack((xx, yy), axis=-1)
        ess = conjugate_prior_ess(model, grid_params, convention=effective_convention)
        log_ess = _freeze(np.log(ess))
        x_label, y_label = _CONJUGATE_MODELS[model]
        return BayesESSSensitivitySurface(
            model=model,
            convention=effective_convention,
            x_name=x_label,
            y_name=y_label,
            x_values=xv,
            y_values=yv,
            ess_surface=ess,
            log_ess_surface=log_ess,
            subvector=None,
        )

    # Regression surface
    if study is None:
        raise ValueError(f"{model!r} surface evaluation requires a baseline BayesESSStudy")
    default_x, default_y = _default_regression_slots(study)
    slot_x = default_x if x_parameter is None else x_parameter
    slot_y = default_y if y_parameter is None else y_parameter
    target_x, idx_x, label_x, pos_x = _resolve_regression_slot(study, slot_x)
    target_y, idx_y, label_y, pos_y = _resolve_regression_slot(study, slot_y)
    if (target_x, idx_x) == (target_y, idx_y):
        raise ValueError("x_parameter and y_parameter must select distinct prior parameters")

    xv = _check_axis_grid(x_values, "x_values", require_positive=pos_x)
    yv = _check_axis_grid(y_values, "y_values", require_positive=pos_y)
    if xv.size * yv.size > _MAX_REGRESSION_SURFACE_CELLS:
        raise ValueError(f"regression surface grid exceeds {_MAX_REGRESSION_SURFACE_CELLS} cells")

    assert study.coefficient_priors is not None
    base_coefs = list(study.coefficient_priors)
    base_prec = study.precision_prior
    n_params = len(base_coefs) + (1 if model == "linear_regression" else 0)
    sub_tuple: tuple[int, ...] | None = None
    if subvector is not None:
        sub_tuple = _validate_subvectors([subvector], n_params)[0]

    ess_grid = np.empty((xv.size, yv.size), dtype=float)
    log_ess_grid = np.empty((xv.size, yv.size), dtype=float)

    for i, vx in enumerate(xv):
        for j, vy in enumerate(yv):
            coefs = list(base_coefs)
            prec = base_prec
            for target, slot_idx, val in (
                (target_x, idx_x, float(vx)),
                (target_y, idx_y, float(vy)),
            ):
                if target == "precision":
                    assert prec is not None
                    prec = _replace_prior_param(prec, slot_idx, val)
                else:
                    coefs[target] = _replace_prior_param(coefs[target], slot_idx, val)
            if model == "linear_regression":
                assert prec is not None
                assert study.covariate_second_moments is not None
                reg = normal_regression_ess(
                    coefs,
                    study.covariate_second_moments,
                    prec,
                    variance_inflation=study.variance_inflation,
                )
            else:
                assert study.covariate_support is not None
                reg = logistic_regression_ess(
                    coefs,
                    study.covariate_support,
                    probabilities=study.covariate_probabilities,
                    variance_inflation=study.variance_inflation,
                )
            if sub_tuple is None:
                log_ess_grid[i, j] = reg.log_ess
                ess_grid[i, j] = reg.ess
            else:
                log_ess_grid[i, j] = reg.log_subvector_ess(sub_tuple)
                ess_grid[i, j] = reg.subvector_ess(sub_tuple)

    return BayesESSSensitivitySurface(
        model=model,
        convention=effective_convention,
        x_name=label_x,
        y_name=label_y,
        x_values=xv,
        y_values=yv,
        ess_surface=_freeze(ess_grid),
        log_ess_surface=_freeze(log_ess_grid),
        subvector=sub_tuple,
    )


def plot_bayes_ess_surface_2d(
    surface: BayesESSSensitivitySurface,
    *,
    ax: Axes | None = None,
    kind: Literal["contour", "lines"] = "contour",
    levels: int = 12,
    slice_indices: Sequence[int] | None = None,
    log_scale: bool = False,
) -> Axes:
    """Draw a 2D prior-sensitivity ESS plot (matching BayesESS ``ESSplot1``).

    ``kind="contour"`` renders a filled contour plot with colorbar;
    ``kind="lines"`` renders 2D sensitivity curves of ESS versus ``x_name``
    across selected slices of ``y_name``.
    """
    if not isinstance(surface, BayesESSSensitivitySurface):
        raise TypeError("surface must be a BayesESSSensitivitySurface")
    if kind not in ("contour", "lines"):
        raise ValueError("kind must be 'contour' or 'lines'")
    if isinstance(levels, (bool, np.bool_)) or not isinstance(levels, (int, np.integer)):
        raise ValueError("levels must be an integer")
    if not 2 <= int(levels) <= 100:
        raise ValueError("levels must lie in [2, 100]")
    if not isinstance(log_scale, (bool, np.bool_)):
        raise ValueError("log_scale must be boolean")

    values = surface.log_ess_surface if log_scale else surface.ess_surface
    z_label = "log(ESS)" if log_scale else "Prior ESS"

    selected_slices: tuple[int, ...] = ()
    if kind == "lines":
        ny = surface.y_values.size
        if slice_indices is None:
            count = min(5, ny)
            selected_slices = tuple(
                int(idx) for idx in np.unique(np.round(np.linspace(0, ny - 1, count)).astype(int))
            )
        else:
            if len(slice_indices) == 0 or len(slice_indices) > 20:
                raise ValueError("slice_indices must contain 1..20 indices")
            for idx in slice_indices:
                if isinstance(idx, (bool, np.bool_)) or not isinstance(idx, (int, np.integer)):
                    raise ValueError("slice_indices must be integers")
                if not 0 <= int(idx) < ny:
                    raise ValueError("slice_indices out of range for y_values")
            selected_slices = tuple(int(i) for i in slice_indices)

    created_axes = ax is None
    if ax is None:
        plt = _import_pyplot()
        _, ax = plt.subplots(figsize=(6.5, 4.5), layout="constrained")

    if kind == "contour":
        cf = ax.contourf(surface.x_values, surface.y_values, values.T, levels=int(levels))
        ax.figure.colorbar(cf, ax=ax, label=z_label)
        if created_axes:
            ax.set_xlabel(surface.x_name)
            ax.set_ylabel(surface.y_name)
            ax.set_title(f"BayesESS 2D sensitivity: {surface.model}")
    else:
        for idx in selected_slices:
            ax.plot(
                surface.x_values,
                values[:, idx],
                linewidth=2.0,
                label=f"{surface.y_name}={float(surface.y_values[idx]):.4g}",
            )
        ax.legend(loc="best", fontsize=8)
        if created_axes:
            ax.set_xlabel(surface.x_name)
            ax.set_ylabel(z_label)
            ax.set_title(f"BayesESS sensitivity curves: {surface.model}")
    return ax


def plot_bayes_ess_surface_3d(
    surface: BayesESSSensitivitySurface,
    *,
    ax: Any | None = None,
    log_scale: bool = False,
    cmap: str = "viridis",
) -> Any:
    """Draw a 3D prior-sensitivity ESS surface (matching BayesESS ``ESSplot2``)."""
    if not isinstance(surface, BayesESSSensitivitySurface):
        raise TypeError("surface must be a BayesESSSensitivitySurface")
    if not isinstance(log_scale, (bool, np.bool_)):
        raise ValueError("log_scale must be boolean")
    if not isinstance(cmap, str) or not cmap.strip():
        raise ValueError("cmap must be a nonempty colormap name")

    values = surface.log_ess_surface if log_scale else surface.ess_surface
    z_label = "log(ESS)" if log_scale else "Prior ESS"

    created_axes = ax is None
    if ax is None:
        plt = _import_pyplot()
        fig = plt.figure(figsize=(7.0, 5.0))
        ax = fig.add_subplot(projection="3d")

    xx, yy = np.meshgrid(surface.x_values, surface.y_values, indexing="ij")
    ax.plot_surface(xx, yy, values, cmap=cmap)
    if created_axes:
        ax.set_xlabel(surface.x_name)
        ax.set_ylabel(surface.y_name)
        ax.set_zlabel(z_label)
        ax.set_title(f"BayesESS 3D sensitivity: {surface.model}")
    return ax
