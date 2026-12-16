"""Multi-family BCSTTE Bayesian chi-square comparison orchestrator and reports.

Orchestrates all seven BCSTTE distribution families (exponential, gamma,
inverse-gamma, Weibull, log-normal, log-logistic, and generalized log-odds-rate)
for **complete** continuous observations and **rounded-time** interval
observations, using explicit caller-supplied priors.

Scope boundary:
    - All priors must be supplied explicitly by the caller; no unrecovered
      native BCSTTE prior or fallback-prior defaults are assumed.
    - Right-censored observations are explicitly rejected by the goodness-of-fit
      comparison workflows because the public BCSTTE guide does not specify a
      censored-data Johnson chi-square transform.
    - Rychlik order-statistic upper bounds use an explicit ``upper_trim``
      convention (default ``0.005`` following Yuan & Johnson 2012); native
      BCSTTE rank/trimming rules remain unverified.
"""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from html import escape
from numbers import Real
from pathlib import Path
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ._validation import FloatArray, finite, scalar
from .bayesian_chi_square import BayesianChiSquare, _event_indicator, exponential_bayesian_gof
from .lognormal_bayesian_gof import lognormal_complete_data_bayesian_gof
from .rounded_tte_bayesian_gof import rounded_tte_bayesian_gof
from .tte_family_bayesian_gof import (
    gamma_bayesian_gof,
    inverse_gamma_bayesian_gof,
    log_logistic_bayesian_gof,
    log_odds_rate_bayesian_gof,
)
from .weibull_unknown_shape_gof import weibull_unknown_shape_bayesian_gof

BCSTTEFamily = Literal[
    "exponential",
    "gamma",
    "inverse_gamma",
    "weibull",
    "lognormal",
    "log_logistic",
    "log_odds_rate",
]

BCSTTE_FAMILIES: tuple[BCSTTEFamily, ...] = (
    "exponential",
    "gamma",
    "inverse_gamma",
    "weibull",
    "lognormal",
    "log_logistic",
    "log_odds_rate",
)

_ROUNDED_DIMENSIONS: dict[str, int] = {
    "exponential": 1,
    "gamma": 2,
    "inverse_gamma": 2,
    "weibull": 2,
    "lognormal": 2,
    "log_logistic": 2,
    "log_odds_rate": 3,
}

_FORMAT_VERSION = 1
_MAX_JSON_BYTES = 4_194_304
_MAX_LABEL = 160
_MAX_COMMENTS = 500

_DEFAULT_NOTES: tuple[str, ...] = (
    "All family priors are explicit caller-supplied Python specifications; "
    "native BCSTTE executable prior and fallback-prior defaults are unrecovered.",
    "Right-censored goodness-of-fit diagnostics are rejected because no verified "
    "censored-data Johnson chi-square transform is defined in the BCSTTE source guide.",
    "Families are sorted in ascending order of mean Bayesian chi-square statistic. "
    "Reference tails and Rychlik minimum diagnostics are not globally calibrated p-values; "
    "the Bonferroni search-adjusted Rychlik bound assumes the marginal chi-square reference.",
    "Log-odds-rate uses the Shen-Thall survival function S(t) = (1 + c * (t / lambda)^phi)^(-1/c) "
    "matching the Weibull c -> 0 and log-logistic c = 1 limits.",
)


def _readonly_float(values: ArrayLike) -> FloatArray:
    arr = np.array(values, dtype=np.float64, copy=True)
    arr.setflags(write=False)
    return arr


def _readonly_bool(values: ArrayLike) -> NDArray[np.bool_]:
    arr = np.array(values, dtype=bool, copy=True)
    arr.setflags(write=False)
    return arr


def _label(value: object, name: str) -> str:
    if not isinstance(value, str) or not value or len(value) > _MAX_LABEL:
        raise ValueError(f"{name} must be a nonempty string of at most {_MAX_LABEL} characters")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in value):
        raise ValueError(f"{name} must not contain control characters")
    return value


def _strict_int(value: object, name: str, minimum: int, maximum: int) -> int:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be an integer in [{minimum}, {maximum}]")
    if isinstance(value, np.ndarray):
        if value.ndim != 0 or value.dtype.kind not in "iu":
            raise ValueError(f"{name} must be an integer in [{minimum}, {maximum}]")
        raw = int(value.item())
    elif isinstance(value, (int, np.integer)):
        raw = int(value)
    else:
        raise ValueError(f"{name} must be an integer in [{minimum}, {maximum}]")
    if not minimum <= raw <= maximum:
        raise ValueError(f"{name} must be an integer in [{minimum}, {maximum}]")
    return raw


def _strict_float(value: object, name: str) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a finite real number")
    if isinstance(value, np.ndarray):
        if value.ndim != 0 or value.dtype.kind not in "iuf":
            raise ValueError(f"{name} must be a finite real number")
        return scalar(float(value.item()), name)
    if not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite real number")
    return scalar(float(value), name)


def _write_text_atomic(path: str | Path, text: str) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(destination.parent),
        prefix=f".{destination.name}.",
        suffix=".tmp",
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
        os.replace(tmp_name, destination)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    return destination


def _duplicate_safe_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, val in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = val
    return result


def _require_keys(mapping: object, expected: set[str], name: str) -> dict[str, Any]:
    if not isinstance(mapping, dict) or set(mapping) != expected:
        raise ValueError(f"{name} has missing or unexpected fields")
    return mapping


def _fmt(value: float | int | None) -> str:
    if value is None:
        return "—"
    return format(float(value), ".6g")


@dataclass(frozen=True, slots=True)
class ExponentialPrior:
    """Explicit Gamma(prior_shape, prior_rate) prior on exponential rate."""

    prior_shape: float
    prior_rate: float

    def __post_init__(self) -> None:
        shape = _strict_float(self.prior_shape, "prior_shape")
        rate = _strict_float(self.prior_rate, "prior_rate")
        if shape < 0.0 or rate < 0.0:
            raise ValueError("ExponentialPrior requires nonnegative prior_shape and prior_rate")
        object.__setattr__(self, "prior_shape", shape)
        object.__setattr__(self, "prior_rate", rate)

    def describe(self) -> str:
        return f"Gamma(shape={_fmt(self.prior_shape)}, rate={_fmt(self.prior_rate)}) on rate"


@dataclass(frozen=True, slots=True)
class LognormalNIGPrior:
    """Explicit proper Normal-Inverse-Gamma prior for complete-data log-normal fits."""

    prior_location: float
    prior_location_precision: float
    prior_variance_shape: float
    prior_variance_scale: float

    def __post_init__(self) -> None:
        loc = _strict_float(self.prior_location, "prior_location")
        prec = _strict_float(self.prior_location_precision, "prior_location_precision")
        vshape = _strict_float(self.prior_variance_shape, "prior_variance_shape")
        vscale = _strict_float(self.prior_variance_scale, "prior_variance_scale")
        if prec <= 0.0 or vshape <= 0.0 or vscale <= 0.0:
            raise ValueError("LognormalNIGPrior requires positive precision, shape, and scale")
        object.__setattr__(self, "prior_location", loc)
        object.__setattr__(self, "prior_location_precision", prec)
        object.__setattr__(self, "prior_variance_shape", vshape)
        object.__setattr__(self, "prior_variance_scale", vscale)

    def describe(self) -> str:
        return (
            f"NIG(m0={_fmt(self.prior_location)}, kappa0={_fmt(self.prior_location_precision)}, "
            f"a0={_fmt(self.prior_variance_shape)}, b0={_fmt(self.prior_variance_scale)})"
        )


@dataclass(frozen=True, slots=True)
class GaussianLogPrior:
    """Explicit proper multivariate Normal prior in transformed parameter coordinates."""

    prior_mean: FloatArray
    prior_covariance: FloatArray

    def __post_init__(self) -> None:
        mean = finite(self.prior_mean, "prior_mean")
        cov = finite(self.prior_covariance, "prior_covariance")
        if mean.ndim != 1 or mean.size not in (1, 2, 3):
            raise ValueError("prior_mean must be a 1-D vector of length 1, 2, or 3")
        if cov.shape != (mean.size, mean.size) or not np.array_equal(cov, cov.T):
            raise ValueError("prior_covariance must be a symmetric square matrix matching mean")
        try:
            np.linalg.cholesky(cov)
        except np.linalg.LinAlgError as exc:
            raise ValueError("prior_covariance must be positive definite") from exc
        object.__setattr__(self, "prior_mean", _readonly_float(mean))
        object.__setattr__(self, "prior_covariance", _readonly_float(cov))

    def describe(self) -> str:
        mean_str = ", ".join(_fmt(float(v)) for v in self.prior_mean)
        diag_str = ", ".join(_fmt(float(v)) for v in np.diag(self.prior_covariance))
        return f"Normal(mean=[{mean_str}], diag_var=[{diag_str}])"


CompleteFamilyPrior = ExponentialPrior | LognormalNIGPrior | GaussianLogPrior


@dataclass(frozen=True, slots=True)
class BCSTTEInputData:
    """Parsed two-column BCSTTE text input preserving `#` comment lines."""

    times: FloatArray
    event: NDArray[np.bool_]
    comments: tuple[str, ...]
    censor_indicator: bool


def parse_bcstte_data(text: str, *, censor_indicator: bool = False) -> BCSTTEInputData:
    """Parse BCSTTE guide Section 2.1 text format (`time status` + `#` comments).

    By default (`censor_indicator=False`), column 2 is the event/death indicator
    (`1` = uncensored event, `0` = right-censored). With `censor_indicator=True`
    (matching the guide's `--censor` flag definition), column 2 is the censoring
    indicator (`0` = uncensored event, `1` = right-censored).
    """
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    if not isinstance(censor_indicator, bool):
        raise ValueError("censor_indicator must be a bool")
    times_list: list[float] = []
    event_list: list[bool] = []
    comments: list[str] = []
    for lineno, raw_line in enumerate(text.splitlines(), start=1):
        if raw_line.startswith("#"):
            if len(comments) < _MAX_COMMENTS:
                comments.append(raw_line[1:].strip())
            continue
        stripped = raw_line.strip()
        if not stripped:
            continue
        parts = stripped.split()
        if len(parts) != 2:
            raise ValueError(f"line {lineno}: expected two whitespace-separated numbers")
        try:
            t_val = float(parts[0])
        except ValueError as exc:
            raise ValueError(f"line {lineno}: invalid survival time {parts[0]!r}") from exc
        if not np.isfinite(t_val):
            raise ValueError(f"line {lineno}: survival time must be finite")
        if parts[1] not in {"0", "1"}:
            raise ValueError(f"line {lineno}: indicator must be '0' or '1'")
        flag = parts[1] == "1"
        is_event = (not flag) if censor_indicator else flag
        times_list.append(t_val)
        event_list.append(is_event)
    if len(times_list) < 2:
        raise ValueError("BCSTTE input must contain at least two observations")
    return BCSTTEInputData(
        times=_readonly_float(times_list),
        event=_readonly_bool(event_list),
        comments=tuple(comments),
        censor_indicator=censor_indicator,
    )


def bcstte_integer_rounding_intervals(times: ArrayLike) -> tuple[FloatArray, FloatArray]:
    """Convert integer-rounded positive survival times ``t`` to ``(max(0, t-0.5), t+0.5)``."""
    arr = finite(times, "times")
    if arr.ndim != 1 or arr.size < 2:
        raise ValueError("times must be a one-dimensional vector with at least two observations")
    if np.any(arr < 0.0) or np.any(arr != np.floor(arr)):
        raise ValueError("integer-rounded times must be nonnegative integers")
    lower = np.maximum(0.0, arr - 0.5)
    upper = arr + 0.5
    return _readonly_float(lower), _readonly_float(upper)


@dataclass(frozen=True, slots=True)
class BCSTTEParameterSummary:
    """Posterior summary for one distribution parameter in BCSTTE guide parameterization."""

    name: str
    mean: float
    sd: float
    median: float
    lower: float
    upper: float
    rhat: float | None = None
    mcse: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "mean": float(self.mean),
            "sd": float(self.sd),
            "median": float(self.median),
            "lower": float(self.lower),
            "upper": float(self.upper),
            "rhat": None if self.rhat is None else float(self.rhat),
            "mcse": None if self.mcse is None else float(self.mcse),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> BCSTTEParameterSummary:
        keys = {"name", "mean", "sd", "median", "lower", "upper", "rhat", "mcse"}
        data = _require_keys(payload, keys, "parameter summary")
        rhat = None if data["rhat"] is None else _strict_float(data["rhat"], "rhat")
        mcse = None if data["mcse"] is None else _strict_float(data["mcse"], "mcse")
        return cls(
            name=_label(data["name"], "parameter name"),
            mean=_strict_float(data["mean"], "mean"),
            sd=_strict_float(data["sd"], "sd"),
            median=_strict_float(data["median"], "median"),
            lower=_strict_float(data["lower"], "lower"),
            upper=_strict_float(data["upper"], "upper"),
            rhat=rhat,
            mcse=mcse,
        )


@dataclass(frozen=True, slots=True)
class BCSTTEFamilyResult:
    """Immutable goodness-of-fit and parameter summary for one TTE family."""

    family: BCSTTEFamily
    mode: Literal["complete", "rounded"]
    bins: int
    degrees_of_freedom: int
    posterior_draws: int
    mean_statistic: float
    median_statistic: float
    area_against_reference: float
    mean_reference_tail: float
    critical_value: float
    critical_exceedance_fraction: float
    rychlik_minimum_diagnostic: float
    rychlik_minimizing_rank: int
    rychlik_search_adjusted_bound: float
    upper_trim: float
    parameter_summaries: tuple[BCSTTEParameterSummary, ...]
    prior_description: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "family": self.family,
            "mode": self.mode,
            "bins": int(self.bins),
            "degrees_of_freedom": int(self.degrees_of_freedom),
            "posterior_draws": int(self.posterior_draws),
            "mean_statistic": float(self.mean_statistic),
            "median_statistic": float(self.median_statistic),
            "area_against_reference": float(self.area_against_reference),
            "mean_reference_tail": float(self.mean_reference_tail),
            "critical_value": float(self.critical_value),
            "critical_exceedance_fraction": float(self.critical_exceedance_fraction),
            "rychlik_minimum_diagnostic": float(self.rychlik_minimum_diagnostic),
            "rychlik_minimizing_rank": int(self.rychlik_minimizing_rank),
            "rychlik_search_adjusted_bound": float(self.rychlik_search_adjusted_bound),
            "upper_trim": float(self.upper_trim),
            "parameter_summaries": [p.to_dict() for p in self.parameter_summaries],
            "prior_description": self.prior_description,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> BCSTTEFamilyResult:
        keys = {
            "family",
            "mode",
            "bins",
            "degrees_of_freedom",
            "posterior_draws",
            "mean_statistic",
            "median_statistic",
            "area_against_reference",
            "mean_reference_tail",
            "critical_value",
            "critical_exceedance_fraction",
            "rychlik_minimum_diagnostic",
            "rychlik_minimizing_rank",
            "rychlik_search_adjusted_bound",
            "upper_trim",
            "parameter_summaries",
            "prior_description",
        }
        data = _require_keys(payload, keys, "family result")
        if data["family"] not in BCSTTE_FAMILIES:
            raise ValueError(f"unsupported family: {data['family']!r}")
        if data["mode"] not in {"complete", "rounded"}:
            raise ValueError(f"unsupported mode: {data['mode']!r}")
        raw_params = data["parameter_summaries"]
        if not isinstance(raw_params, list) or not 1 <= len(raw_params) <= 5:
            raise ValueError("parameter_summaries must contain 1..5 entries")
        return cls(
            family=data["family"],
            mode=data["mode"],
            bins=_strict_int(data["bins"], "bins", 2, 1000),
            degrees_of_freedom=_strict_int(
                data["degrees_of_freedom"], "degrees_of_freedom", 1, 999
            ),
            posterior_draws=_strict_int(data["posterior_draws"], "posterior_draws", 1, 10_000_000),
            mean_statistic=_strict_float(data["mean_statistic"], "mean_statistic"),
            median_statistic=_strict_float(data["median_statistic"], "median_statistic"),
            area_against_reference=_strict_float(
                data["area_against_reference"], "area_against_reference"
            ),
            mean_reference_tail=_strict_float(data["mean_reference_tail"], "mean_reference_tail"),
            critical_value=_strict_float(data["critical_value"], "critical_value"),
            critical_exceedance_fraction=_strict_float(
                data["critical_exceedance_fraction"], "critical_exceedance_fraction"
            ),
            rychlik_minimum_diagnostic=_strict_float(
                data["rychlik_minimum_diagnostic"], "rychlik_minimum_diagnostic"
            ),
            rychlik_minimizing_rank=_strict_int(
                data["rychlik_minimizing_rank"], "rychlik_minimizing_rank", 1, 10_000_000
            ),
            rychlik_search_adjusted_bound=_strict_float(
                data["rychlik_search_adjusted_bound"], "rychlik_search_adjusted_bound"
            ),
            upper_trim=_strict_float(data["upper_trim"], "upper_trim"),
            parameter_summaries=tuple(BCSTTEParameterSummary.from_dict(p) for p in raw_params),
            prior_description=_label(data["prior_description"], "prior_description"),
        )


@dataclass(frozen=True, slots=True)
class BCSTTEReport:
    """Three-table BCSTTE multi-family comparison snapshot with JSON and HTML export."""

    title: str
    mode: Literal["complete", "rounded"]
    n_observations: int
    bins: int
    degrees_of_freedom: int
    draws: int
    warmup: int
    chains: int
    seed: int
    critical_probability: float
    upper_trim: float
    credible_level: float
    censoring_policy: str
    comments: tuple[str, ...]
    families: tuple[BCSTTEFamilyResult, ...]
    notes: tuple[str, ...] = field(default_factory=lambda: _DEFAULT_NOTES)

    def __post_init__(self) -> None:
        title = _label(self.title, "title")
        if self.mode not in {"complete", "rounded"}:
            raise ValueError("mode must be 'complete' or 'rounded'")
        if not self.families or len(self.families) > len(BCSTTE_FAMILIES):
            raise ValueError("families must contain 1..7 BCSTTEFamilyResult entries")
        object.__setattr__(self, "title", title)
        object.__setattr__(self, "comments", tuple(str(c) for c in self.comments))
        object.__setattr__(self, "families", tuple(self.families))
        object.__setattr__(self, "notes", tuple(str(n) for n in self.notes))

    def to_dict(self) -> dict[str, Any]:
        return {
            "format": "mdanderson-stats.bcstte-report",
            "format_version": _FORMAT_VERSION,
            "title": self.title,
            "mode": self.mode,
            "n_observations": int(self.n_observations),
            "bins": int(self.bins),
            "degrees_of_freedom": int(self.degrees_of_freedom),
            "draws": int(self.draws),
            "warmup": int(self.warmup),
            "chains": int(self.chains),
            "seed": int(self.seed),
            "critical_probability": float(self.critical_probability),
            "upper_trim": float(self.upper_trim),
            "credible_level": float(self.credible_level),
            "censoring_policy": self.censoring_policy,
            "comments": list(self.comments),
            "families": [f.to_dict() for f in self.families],
            "notes": list(self.notes),
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, allow_nan=False) + "\n"

    def save_json(self, path: str | Path) -> Path:
        return _write_text_atomic(path, self.to_json())

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> BCSTTEReport:
        keys = {
            "format",
            "format_version",
            "title",
            "mode",
            "n_observations",
            "bins",
            "degrees_of_freedom",
            "draws",
            "warmup",
            "chains",
            "seed",
            "critical_probability",
            "upper_trim",
            "credible_level",
            "censoring_policy",
            "comments",
            "families",
            "notes",
        }
        data = _require_keys(payload, keys, "bcstte report")
        if data["format"] != "mdanderson-stats.bcstte-report":
            raise ValueError("unexpected BCSTTE report format identifier")
        if data["format_version"] != _FORMAT_VERSION:
            raise ValueError(f"unsupported format_version: {data['format_version']}")
        raw_comments = data["comments"]
        raw_families = data["families"]
        raw_notes = data["notes"]
        if not isinstance(raw_comments, list) or any(not isinstance(c, str) for c in raw_comments):
            raise ValueError("comments must be a list of strings")
        if not isinstance(raw_families, list) or not 1 <= len(raw_families) <= len(BCSTTE_FAMILIES):
            raise ValueError("families must contain 1..7 entries")
        if not isinstance(raw_notes, list) or any(not isinstance(n, str) for n in raw_notes):
            raise ValueError("notes must be a list of strings")
        return cls(
            title=data["title"],
            mode=data["mode"],
            n_observations=_strict_int(data["n_observations"], "n_observations", 2, 10_000_000),
            bins=_strict_int(data["bins"], "bins", 2, 1000),
            degrees_of_freedom=_strict_int(
                data["degrees_of_freedom"], "degrees_of_freedom", 1, 999
            ),
            draws=_strict_int(data["draws"], "draws", 1, 100_000),
            warmup=_strict_int(data["warmup"], "warmup", 0, 100_000),
            chains=_strict_int(data["chains"], "chains", 1, 16),
            seed=_strict_int(data["seed"], "seed", 0, 2**63 - 1),
            critical_probability=_strict_float(
                data["critical_probability"], "critical_probability"
            ),
            upper_trim=_strict_float(data["upper_trim"], "upper_trim"),
            credible_level=_strict_float(data["credible_level"], "credible_level"),
            censoring_policy=_label(data["censoring_policy"], "censoring_policy"),
            comments=tuple(raw_comments),
            families=tuple(BCSTTEFamilyResult.from_dict(item) for item in raw_families),
            notes=tuple(raw_notes),
        )

    def to_html(self) -> str:
        """Render the 3-table BCSTTE HTML report (guide Section 3 structure)."""
        inputs = (
            ("Observation mode", self.mode),
            ("Observations (n)", str(self.n_observations)),
            ("Censoring policy", self.censoring_policy),
            ("Bins (K)", str(self.bins)),
            ("Degrees of freedom (K - 1)", str(self.degrees_of_freedom)),
            (
                "Chains x Draws (Total J)",
                f"{self.chains} x {self.draws} ({self.chains * self.draws})",
            ),
            ("Warmup per chain", str(self.warmup)),
            ("RNG seed", str(self.seed)),
            ("Critical probability", _fmt(self.critical_probability)),
            ("Rychlik upper_trim", _fmt(self.upper_trim)),
            ("Parameter credible level", _fmt(self.credible_level)),
        )
        t1_rows = "".join(
            f'<tr><th scope="row">{escape(k)}</th><td>{escape(v)}</td></tr>' for k, v in inputs
        )
        comments_html = ""
        if self.comments:
            items = "".join(f"<li>{escape(c)}</li>" for c in self.comments)
            comments_html = f"<h3>Input Comments</h3><ul>{items}</ul>"

        t2_rows = "".join(
            "<tr>"
            f"<td>{escape(fam.family)}</td>"
            f"<td>{_fmt(fam.mean_statistic)}</td>"
            f"<td>{_fmt(fam.median_statistic)}</td>"
            f"<td>{fam.degrees_of_freedom}</td>"
            f"<td>{_fmt(fam.area_against_reference)}</td>"
            f"<td>{_fmt(fam.mean_reference_tail)}</td>"
            f"<td>{_fmt(fam.critical_exceedance_fraction)}</td>"
            f"<td>{_fmt(fam.rychlik_minimum_diagnostic)}</td>"
            f"<td>{_fmt(fam.rychlik_search_adjusted_bound)}</td>"
            "</tr>"
            for fam in self.families
        )

        t3_rows_list: list[str] = []
        for fam in self.families:
            for idx, p in enumerate(fam.parameter_summaries):
                fam_cell = escape(fam.family) if idx == 0 else ""
                prior_cell = escape(fam.prior_description) if idx == 0 else ""
                t3_rows_list.append(
                    "<tr>"
                    f"<td>{fam_cell}</td>"
                    f"<td>{escape(p.name)}</td>"
                    f"<td>{_fmt(p.mean)}</td>"
                    f"<td>{_fmt(p.sd)}</td>"
                    f"<td>{_fmt(p.median)}</td>"
                    f"<td>[{_fmt(p.lower)}, {_fmt(p.upper)}]</td>"
                    f"<td>{_fmt(p.rhat)}</td>"
                    f"<td>{_fmt(p.mcse)}</td>"
                    f"<td>{prior_cell}</td>"
                    "</tr>"
                )
        t3_rows = "".join(t3_rows_list)
        notes_html = "".join(f"<li>{escape(n)}</li>" for n in self.notes)

        return (
            "<!DOCTYPE html>\n"
            '<html lang="en"><head><meta charset="utf-8">'
            f"<title>{escape(self.title)}</title>"
            "<style>"
            "body{font-family:system-ui,sans-serif;max-width:1040px;margin:2rem auto;"
            "padding:0 1rem;color:#1f2937;line-height:1.5}"
            "table{border-collapse:collapse;width:100%;margin:1rem 0}"
            "th,td{border:1px solid #d1d5db;padding:0.4rem 0.55rem;text-align:right}"
            "th:first-child,td:first-child{text-align:left}"
            "thead th{background:#f3f4f6}"
            "</style></head><body>"
            f"<h1>{escape(self.title)}</h1>"
            "<h2>Table 1: Echoed Inputs and Settings</h2>"
            f"<table><tbody>{t1_rows}</tbody></table>"
            f"{comments_html}"
            "<h2>Table 2: Bayesian Chi-Square Goodness-of-Fit (Sorted Ascending)</h2>"
            "<table><thead><tr>"
            "<th>Family</th><th>Mean BCS</th><th>Median BCS</th><th>df</th>"
            "<th>Area (A)</th><th>Mean Ref Tail</th><th>Exceed Crit</th>"
            "<th>Rychlik Min</th><th>Rychlik Adj Bound</th>"
            "</tr></thead><tbody>"
            f"{t2_rows}"
            "</tbody></table>"
            "<h2>Table 3: Posterior Parameter Summaries (Guide Section 4 Parameterizations)</h2>"
            "<table><thead><tr>"
            "<th>Family</th><th>Parameter</th><th>Mean</th><th>SD</th>"
            "<th>Median</th><th>Credible Interval</th><th>R-hat</th><th>MCSE</th>"
            "<th>Explicit Prior</th>"
            "</tr></thead><tbody>"
            f"{t3_rows}"
            "</tbody></table>"
            "<h2>Methodological Notes</h2>"
            f"<ul>{notes_html}</ul>"
            "</body></html>\n"
        )

    def save_html(self, path: str | Path) -> Path:
        return _write_text_atomic(path, self.to_html())


def _finite_opt(vec: FloatArray | None, idx: int) -> float | None:
    if vec is None or vec.size <= idx:
        return None
    val = float(vec[idx])
    return val if np.isfinite(val) else None


def _summarize_samples(
    name: str,
    samples: FloatArray,
    credible_level: float,
    *,
    rhat: float | None = None,
    mcse: float | None = None,
) -> BCSTTEParameterSummary:
    flat = np.asarray(samples, dtype=np.float64).ravel()
    alpha = 0.5 * (1.0 - credible_level)
    q_lo, q_med, q_hi = np.quantile(flat, [alpha, 0.5, 1.0 - alpha])
    return BCSTTEParameterSummary(
        name=name,
        mean=float(np.mean(flat)),
        sd=float(np.std(flat, ddof=1 if flat.size > 1 else 0)),
        median=float(q_med),
        lower=float(q_lo),
        upper=float(q_hi),
        rhat=rhat,
        mcse=mcse,
    )


def _guide_parameter_summaries(
    family: BCSTTEFamily,
    raw_params: FloatArray,
    offset: float,
    credible_level: float,
    rhat_vec: FloatArray | None = None,
    mcse_vec: FloatArray | None = None,
    *,
    is_conjugate_exp: bool = False,
    is_conjugate_lnorm: bool = False,
    lnorm_log_var: FloatArray | None = None,
) -> tuple[BCSTTEParameterSummary, ...]:
    """Map posterior samples into BCSTTE guide Section 4 parameterizations."""
    r0, r1, r2 = _finite_opt(rhat_vec, 0), _finite_opt(rhat_vec, 1), _finite_opt(rhat_vec, 2)
    m0, m1, m2 = _finite_opt(mcse_vec, 0), _finite_opt(mcse_vec, 1), _finite_opt(mcse_vec, 2)

    if family == "exponential":
        beta = np.exp(-raw_params) if is_conjugate_exp else np.exp(raw_params[..., 0] + offset)
        return (_summarize_samples("beta (scale/mean)", beta, credible_level, rhat=r0, mcse=m0),)

    if family == "lognormal":
        if is_conjugate_lnorm:
            assert lnorm_log_var is not None
            mu = raw_params + offset
            sigma = np.exp(0.5 * lnorm_log_var)
        else:
            mu = raw_params[..., 0] + offset
            sigma = np.exp(raw_params[..., 1])
        return (
            _summarize_samples("mu (log location)", mu, credible_level, rhat=r0, mcse=m0),
            _summarize_samples("sigma (log SD)", sigma, credible_level, rhat=r1, mcse=m1),
        )

    log_shape = raw_params[..., 0]
    abs_log_scale = raw_params[..., 1] + offset
    shape = np.exp(log_shape)
    scale = np.exp(abs_log_scale)

    if family == "gamma":
        return (
            _summarize_samples("alpha (shape)", shape, credible_level, rhat=r0, mcse=m0),
            _summarize_samples("beta (scale)", scale, credible_level, rhat=r1, mcse=m1),
        )
    if family == "inverse_gamma":
        return (
            _summarize_samples("alpha (shape)", shape, credible_level, rhat=r0, mcse=m0),
            _summarize_samples("beta (scale)", scale, credible_level, rhat=r1, mcse=m1),
        )
    if family == "weibull":
        return (
            _summarize_samples("beta (shape)", shape, credible_level, rhat=r0, mcse=m0),
            _summarize_samples("eta (scale)", scale, credible_level, rhat=r1, mcse=m1),
        )
    if family == "log_logistic":
        # Guide Section 4.4: S(t) = 1 / (1 + exp(theta) * t^k) => theta = -k * log(scale).
        theta = -shape * abs_log_scale
        return (
            _summarize_samples("k (shape)", shape, credible_level, rhat=r0, mcse=m0),
            _summarize_samples("theta (-k*log(scale))", theta, credible_level, rhat=r1, mcse=m1),
        )
    if family == "log_odds_rate":
        c_val = np.exp(raw_params[..., 2])
        return (
            _summarize_samples("phi (shape)", shape, credible_level, rhat=r0, mcse=m0),
            _summarize_samples("lambda (scale)", scale, credible_level, rhat=r1, mcse=m1),
            _summarize_samples("c (odds-rate)", c_val, credible_level, rhat=r2, mcse=m2),
        )
    raise ValueError(f"unsupported family: {family!r}")


def _build_family_result(
    *,
    family: BCSTTEFamily,
    mode: Literal["complete", "rounded"],
    diagnostic: BayesianChiSquare,
    upper_trim: float,
    parameter_summaries: tuple[BCSTTEParameterSummary, ...],
    prior_description: str,
) -> BCSTTEFamilyResult:
    bounds = diagnostic.order_bounds(upper_trim=upper_trim)
    return BCSTTEFamilyResult(
        family=family,
        mode=mode,
        bins=diagnostic.degrees_of_freedom + 1,
        degrees_of_freedom=diagnostic.degrees_of_freedom,
        posterior_draws=int(diagnostic.statistic.size),
        mean_statistic=diagnostic.mean_statistic,
        median_statistic=float(np.median(diagnostic.statistic)),
        area_against_reference=diagnostic.area_against_reference,
        mean_reference_tail=diagnostic.mean_reference_tail,
        critical_value=diagnostic.critical_value,
        critical_exceedance_fraction=diagnostic.critical_exceedance_fraction,
        rychlik_minimum_diagnostic=bounds.minimum_diagnostic,
        rychlik_minimizing_rank=bounds.minimizing_rank,
        rychlik_search_adjusted_bound=bounds.search_adjusted_bound,
        upper_trim=bounds.upper_trim,
        parameter_summaries=parameter_summaries,
        prior_description=prior_description,
    )


def _validate_families(families: Sequence[BCSTTEFamily]) -> tuple[BCSTTEFamily, ...]:
    if not families:
        raise ValueError("families must contain at least one BCSTTE family")
    seen: set[str] = set()
    validated: list[BCSTTEFamily] = []
    for fam in families:
        if fam not in BCSTTE_FAMILIES:
            raise ValueError(f"unsupported BCSTTE family: {fam!r}")
        if fam in seen:
            raise ValueError(f"duplicate family requested: {fam!r}")
        seen.add(fam)
        validated.append(fam)
    return tuple(validated)


def compare_bcstte_complete(
    times: ArrayLike,
    *,
    priors: Mapping[str, CompleteFamilyPrior],
    event: ArrayLike | None = None,
    families: Sequence[BCSTTEFamily] = BCSTTE_FAMILIES,
    draws: int = 250,
    warmup: int = 250,
    chains: int = 4,
    bins: int | None = None,
    critical_probability: float = 0.95,
    upper_trim: float = 0.005,
    credible_level: float = 0.95,
    seed: int = 0,
    comments: Sequence[str] = (),
    title: str = "BCSTTE Multi-Family Goodness-of-Fit Report (Complete Data)",
) -> BCSTTEReport:
    """Compare BCSTTE families on complete continuous times with explicit priors.

    Right-censored observations (any ``False`` entry in ``event``) are rejected
    because the BCSTTE source documentation does not define a censored-data
    Johnson chi-square diagnostic.
    """
    x = finite(times, "times")
    if x.ndim != 1 or x.size < 2 or np.any(x <= 0.0):
        raise ValueError("complete-data BCSTTE requires >= 2 strictly positive times")
    n = int(x.size)
    events = _event_indicator(event, n)
    if not np.all(events):
        raise ValueError(
            "right-censored observations are rejected by BCSTTE goodness-of-fit comparison "
            "because no verified censored-data Bayesian chi-square diagnostic exists"
        )

    selected = _validate_families(families)
    draw_count = _strict_int(draws, "draws", 8, 100_000)
    warm = _strict_int(warmup, "warmup", 0, 100_000)
    chain_count = _strict_int(chains, "chains", 2, 16)
    seed_val = _strict_int(seed, "seed", 0, 2**63 - 1)
    bin_count = (
        max(2, int(np.floor(n**0.4 + 0.5))) if bins is None else _strict_int(bins, "bins", 2, 1000)
    )
    crit_prob = _strict_float(critical_probability, "critical_probability")
    trim = _strict_float(upper_trim, "upper_trim")
    cred = _strict_float(credible_level, "credible_level")
    if not 0.0 < cred < 1.0:
        raise ValueError("credible_level must lie strictly in (0, 1)")

    # Validate explicit priors for every requested family before running samplers.
    for fam in selected:
        if fam not in priors:
            raise ValueError(f"missing explicit prior for family {fam!r}")
        p = priors[fam]
        if fam == "exponential":
            if not isinstance(p, ExponentialPrior):
                raise TypeError("exponential requires an ExponentialPrior")
        elif fam == "lognormal":
            if not isinstance(p, LognormalNIGPrior):
                raise TypeError("lognormal requires a LognormalNIGPrior")
        elif fam == "log_odds_rate":
            if not isinstance(p, GaussianLogPrior) or p.prior_mean.size != 3:
                raise TypeError("log_odds_rate requires a 3-D GaussianLogPrior")
        else:
            if not isinstance(p, GaussianLogPrior) or p.prior_mean.size != 2:
                raise TypeError(f"{fam} requires a 2-D GaussianLogPrior")

    child_seeds = np.random.SeedSequence(seed_val).spawn(len(BCSTTE_FAMILIES))
    family_rngs = {
        fam: np.random.default_rng(child_seeds[idx]) for idx, fam in enumerate(BCSTTE_FAMILIES)
    }
    total_draws = chain_count * draw_count
    results: list[BCSTTEFamilyResult] = []

    for fam in selected:
        rng = family_rngs[fam]
        prior = priors[fam]
        if fam == "exponential":
            assert isinstance(prior, ExponentialPrior)
            fit_exp = exponential_bayesian_gof(
                x,
                prior_shape=prior.prior_shape,
                prior_rate=prior.prior_rate,
                samples=total_draws,
                bins=bin_count,
                critical_probability=crit_prob,
                rng=rng,
            )
            assert fit_exp.diagnostic is not None
            params = _guide_parameter_summaries(
                fam,
                fit_exp.log_rate_samples,
                0.0,
                cred,
                is_conjugate_exp=True,
            )
            results.append(
                _build_family_result(
                    family=fam,
                    mode="complete",
                    diagnostic=fit_exp.diagnostic,
                    upper_trim=trim,
                    parameter_summaries=params,
                    prior_description=prior.describe(),
                )
            )
        elif fam == "lognormal":
            assert isinstance(prior, LognormalNIGPrior)
            fit_ln = lognormal_complete_data_bayesian_gof(
                x,
                prior_location=prior.prior_location,
                prior_location_precision=prior.prior_location_precision,
                prior_variance_shape=prior.prior_variance_shape,
                prior_variance_scale=prior.prior_variance_scale,
                samples=total_draws,
                bins=bin_count,
                critical_probability=crit_prob,
                rng=rng,
            )
            params = _guide_parameter_summaries(
                fam,
                fit_ln.centered_location_samples,
                fit_ln.location_offset,
                cred,
                is_conjugate_lnorm=True,
                lnorm_log_var=fit_ln.log_variance_samples,
            )
            results.append(
                _build_family_result(
                    family=fam,
                    mode="complete",
                    diagnostic=fit_ln.diagnostic,
                    upper_trim=trim,
                    parameter_summaries=params,
                    prior_description=prior.describe(),
                )
            )
        elif fam == "weibull":
            assert isinstance(prior, GaussianLogPrior)
            fit_w = weibull_unknown_shape_bayesian_gof(
                x,
                prior_mean=prior.prior_mean,
                prior_covariance=prior.prior_covariance,
                draws=draw_count,
                warmup=warm,
                chains=chain_count,
                bins=bin_count,
                critical_probability=crit_prob,
                rng=rng,
            )
            assert fit_w.diagnostic is not None
            params = _guide_parameter_summaries(
                fam,
                fit_w.parameters,
                fit_w.log_scale_offset,
                cred,
                rhat_vec=fit_w.parameter_summary.split_rhat,
                mcse_vec=fit_w.parameter_summary.batch_mean_mcse,
            )
            results.append(
                _build_family_result(
                    family=fam,
                    mode="complete",
                    diagnostic=fit_w.diagnostic,
                    upper_trim=trim,
                    parameter_summaries=params,
                    prior_description=prior.describe(),
                )
            )
        elif fam in {"gamma", "inverse_gamma", "log_logistic"}:
            assert isinstance(prior, GaussianLogPrior)
            fitter = {
                "gamma": gamma_bayesian_gof,
                "inverse_gamma": inverse_gamma_bayesian_gof,
                "log_logistic": log_logistic_bayesian_gof,
            }[fam]
            fit_f = fitter(
                x,
                prior_mean=prior.prior_mean,
                prior_covariance=prior.prior_covariance,
                draws=draw_count,
                warmup=warm,
                chains=chain_count,
                bins=bin_count,
                critical_probability=crit_prob,
                rng=rng,
            )
            assert fit_f.diagnostic is not None
            params = _guide_parameter_summaries(
                fam,
                fit_f.parameters,
                fit_f.log_scale_offset,
                cred,
                rhat_vec=fit_f.parameter_summary.split_rhat,
                mcse_vec=fit_f.parameter_summary.batch_mean_mcse,
            )
            results.append(
                _build_family_result(
                    family=fam,
                    mode="complete",
                    diagnostic=fit_f.diagnostic,
                    upper_trim=trim,
                    parameter_summaries=params,
                    prior_description=prior.describe(),
                )
            )
        elif fam == "log_odds_rate":
            assert isinstance(prior, GaussianLogPrior)
            fit_lor = log_odds_rate_bayesian_gof(
                x,
                prior_mean=prior.prior_mean,
                prior_covariance=prior.prior_covariance,
                draws=draw_count,
                warmup=warm,
                chains=chain_count,
                bins=bin_count,
                critical_probability=crit_prob,
                rng=rng,
            )
            assert fit_lor.diagnostic is not None
            params = _guide_parameter_summaries(
                fam,
                fit_lor.parameters,
                fit_lor.log_scale_offset,
                cred,
                rhat_vec=fit_lor.parameter_summary.split_rhat,
                mcse_vec=fit_lor.parameter_summary.batch_mean_mcse,
            )
            results.append(
                _build_family_result(
                    family=fam,
                    mode="complete",
                    diagnostic=fit_lor.diagnostic,
                    upper_trim=trim,
                    parameter_summaries=params,
                    prior_description=prior.describe(),
                )
            )

    results.sort(key=lambda item: (item.mean_statistic, item.family))
    return BCSTTEReport(
        title=title,
        mode="complete",
        n_observations=n,
        bins=bin_count,
        degrees_of_freedom=bin_count - 1,
        draws=draw_count,
        warmup=warm,
        chains=chain_count,
        seed=seed_val,
        critical_probability=crit_prob,
        upper_trim=trim,
        credible_level=cred,
        censoring_policy="complete_only_censored_rejected",
        comments=tuple(str(c) for c in comments),
        families=tuple(results),
    )


def compare_bcstte_rounded(
    lower: ArrayLike,
    upper: ArrayLike,
    *,
    priors: Mapping[str, GaussianLogPrior],
    event: ArrayLike | None = None,
    families: Sequence[BCSTTEFamily] = BCSTTE_FAMILIES,
    draws: int = 250,
    warmup: int = 250,
    chains: int = 4,
    bins: int | None = None,
    critical_probability: float = 0.95,
    upper_trim: float = 0.005,
    credible_level: float = 0.95,
    seed: int = 0,
    comments: Sequence[str] = (),
    title: str = "BCSTTE Multi-Family Goodness-of-Fit Report (Rounded Times)",
) -> BCSTTEReport:
    """Compare BCSTTE families on rounded-time intervals with explicit Gaussian log priors.

    Right-censored observations (any ``False`` entry in ``event``) are rejected
    because neither the rounded-time interval fitter nor the BCSTTE source guide
    defines a censored-data randomized Johnson diagnostic.
    """
    lo = finite(lower, "lower")
    hi = finite(upper, "upper")
    if lo.ndim != 1 or hi.shape != lo.shape or lo.size < 2:
        raise ValueError("lower and upper must be matching 1-D vectors with >= 2 observations")
    if np.any(lo < 0.0) or np.any(hi <= lo):
        raise ValueError("rounded intervals must satisfy 0 <= lower < upper")
    n = int(lo.size)
    events = _event_indicator(event, n)
    if not np.all(events):
        raise ValueError(
            "right-censored observations are rejected by BCSTTE rounded-time comparison "
            "because no verified censored-data Bayesian chi-square diagnostic exists"
        )

    selected = _validate_families(families)
    draw_count = _strict_int(draws, "draws", 8, 100_000)
    warm = _strict_int(warmup, "warmup", 0, 100_000)
    chain_count = _strict_int(chains, "chains", 2, 16)
    seed_val = _strict_int(seed, "seed", 0, 2**63 - 1)
    bin_count = (
        max(2, int(np.floor(n**0.4 + 0.5))) if bins is None else _strict_int(bins, "bins", 2, 1000)
    )
    crit_prob = _strict_float(critical_probability, "critical_probability")
    trim = _strict_float(upper_trim, "upper_trim")
    cred = _strict_float(credible_level, "credible_level")
    if not 0.0 < cred < 1.0:
        raise ValueError("credible_level must lie strictly in (0, 1)")

    for fam in selected:
        if fam not in priors:
            raise ValueError(f"missing explicit prior for family {fam!r}")
        p = priors[fam]
        expected_dim = _ROUNDED_DIMENSIONS[fam]
        if not isinstance(p, GaussianLogPrior) or p.prior_mean.size != expected_dim:
            raise TypeError(f"{fam} requires a {expected_dim}-D GaussianLogPrior")

    child_seeds = np.random.SeedSequence(seed_val).spawn(len(BCSTTE_FAMILIES))
    family_rngs = {
        fam: np.random.default_rng(child_seeds[idx]) for idx, fam in enumerate(BCSTTE_FAMILIES)
    }
    results: list[BCSTTEFamilyResult] = []

    for fam in selected:
        prior = priors[fam]
        fit = rounded_tte_bayesian_gof(
            lo,
            hi,
            family=fam,
            prior_mean=prior.prior_mean,
            prior_covariance=prior.prior_covariance,
            rng=family_rngs[fam],
            draws=draw_count,
            warmup=warm,
            chains=chain_count,
            bins=bin_count,
            critical_probability=crit_prob,
            compute_diagnostic=True,
        )
        assert fit.diagnostic is not None
        params = _guide_parameter_summaries(
            fam,
            fit.parameters,
            fit.time_offset,
            cred,
            rhat_vec=fit.parameter_summary.split_rhat,
            mcse_vec=fit.parameter_summary.batch_mean_mcse,
        )
        results.append(
            _build_family_result(
                family=fam,
                mode="rounded",
                diagnostic=fit.diagnostic,
                upper_trim=trim,
                parameter_summaries=params,
                prior_description=prior.describe(),
            )
        )

    results.sort(key=lambda item: (item.mean_statistic, item.family))
    return BCSTTEReport(
        title=title,
        mode="rounded",
        n_observations=n,
        bins=bin_count,
        degrees_of_freedom=bin_count - 1,
        draws=draw_count,
        warmup=warm,
        chains=chain_count,
        seed=seed_val,
        critical_probability=crit_prob,
        upper_trim=trim,
        credible_level=cred,
        censoring_policy="complete_only_censored_rejected",
        comments=tuple(str(c) for c in comments),
        families=tuple(results),
    )


def load_bcstte_report(path: str | Path) -> BCSTTEReport:
    """Load and strictly validate a saved BCSTTE multi-family JSON report."""
    file_path = Path(path)
    raw_bytes = file_path.read_bytes()
    if len(raw_bytes) > _MAX_JSON_BYTES:
        raise ValueError(f"saved BCSTTE report exceeds {_MAX_JSON_BYTES} bytes")
    payload = json.loads(raw_bytes.decode("utf-8"), object_pairs_hook=_duplicate_safe_object)
    if not isinstance(payload, dict):
        raise ValueError("saved BCSTTE report must be a JSON object")
    return BCSTTEReport.from_dict(payload)


__all__ = [
    "BCSTTE_FAMILIES",
    "BCSTTEFamily",
    "BCSTTEFamilyResult",
    "BCSTTEInputData",
    "BCSTTEParameterSummary",
    "BCSTTEReport",
    "CompleteFamilyPrior",
    "ExponentialPrior",
    "GaussianLogPrior",
    "LognormalNIGPrior",
    "bcstte_integer_rounding_intervals",
    "compare_bcstte_complete",
    "compare_bcstte_rounded",
    "load_bcstte_report",
    "parse_bcstte_data",
]
