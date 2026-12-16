"""Unified multi-family SurvivalContour study workflow, encoding, and reports.

Wraps the package's ten implemented SurvivalContour families behind one
immutable ``SurvivalContourStudy`` specification with:

- Reference-level categorical encoding (sorted levels, matching R
  ``contr.treatment``) and native adjustment defaults matching
  ``research/raw/survivalContour/R/*.R`` (training mean for continuous
  covariates; modal level with sorted-order tie-breaking for categorical
  covariates).
- Unified dispatch across Cox, stratified Cox, Fine-Gray, parametric AFT,
  generalized-gamma, Royston-Parmar spline, random survival forest (RSF),
  interval-censored PH, stratified interval-censored PH, and interval-censored
  competing-risks models.
- JSON serialization (encoding right-censored ``+inf`` interval upper bounds as
  ``"inf"`` so output remains strict RFC 8259 JSON) and escaped HTML reports.
- Optional 2D contour plotting with marginal covariate histogram enabled by
  default (``draw_histogram=True``), matching ``survivalContour.R``.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from html import escape
from numbers import Real
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from numpy.typing import ArrayLike

from ._cdflib import _freeze
from ._validation import FloatArray, finite, scalar
from .fine_gray_contour import FineGrayContour, fine_gray_contour
from .interval_competing_risk import fit_interval_competing_risk
from .interval_competing_risk_contour import (
    IntervalCompetingRiskContour,
    interval_competing_risk_contour,
)
from .interval_survival import fit_interval_survival
from .interval_survival_contour import IntervalSurvivalContour, interval_survival_contour
from .interval_survival_stratified import (
    StratifiedIntervalSurvivalFit,
    fit_stratified_interval_survival,
)
from .parametric_survival_contour import ParametricSurvivalContour, parametric_survival_contour
from .random_survival_forest import fit_random_survival_forest
from .random_survival_forest_contour import (
    RandomSurvivalForestContour,
    random_survival_forest_contour,
)
from .survival_contour import (
    SurvivalCoxContour,
    SurvivalStratifiedCoxContour,
    _import_matplotlib_pyplot,
    survival_cox_contour,
    survival_stratified_cox_contour,
)

if TYPE_CHECKING:
    from matplotlib.axes import Axes

SurvivalFamily = Literal[
    "cox",
    "stratified_cox",
    "fine_gray",
    "aft",
    "generalized_gamma",
    "spline",
    "rsf",
    "interval_ph",
    "stratified_interval_ph",
    "interval_competing_risk",
]

_ALL_FAMILIES: tuple[str, ...] = (
    "cox",
    "stratified_cox",
    "fine_gray",
    "aft",
    "generalized_gamma",
    "spline",
    "rsf",
    "interval_ph",
    "stratified_interval_ph",
    "interval_competing_risk",
)
_AFT_DISTRIBUTIONS = ("weibull", "lognormal", "loglogistic")
_GENGAMMA_DISTRIBUTIONS = ("gengamma", "gengamma.orig")
_SPLINE_DISTRIBUTIONS = ("spline_hazard", "spline_odds", "spline_normal")
_DEFAULT_QUANTILES = (0.10, 0.25, 0.50, 0.75, 0.90)
_MAX_JSON_BYTES = 16_000_000
_MAX_ROWS = 100_000
_MAX_COLUMNS = 100


def _check_name(value: str, field: str, *, allow_empty: bool = False) -> str:
    if not isinstance(value, str) or len(value) > 200:
        raise ValueError(f"{field} must be a string of at most 200 characters")
    if not allow_empty and not value.strip():
        raise ValueError(f"{field} must be a nonempty string")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in value):
        raise ValueError(f"{field} must not contain control characters")
    return value


def _is_numeric_scalar(value: object) -> bool:
    return isinstance(value, (Real, np.integer, np.floating)) and not isinstance(
        value, (bool, np.bool_)
    )


def _normalize_categorical_values(
    values: Sequence[object], column: str
) -> tuple[tuple[str | int, ...], tuple[str | int, ...], str | int]:
    """Validate a categorical column and return (clean_values, sorted_levels, mode)."""
    cleaned: list[str | int] = []
    saw_str = False
    saw_int = False
    for item in values:
        if isinstance(item, str):
            if not item or any(ord(ch) < 32 or ord(ch) == 127 for ch in item):
                raise ValueError(f"categorical column {column!r} contains invalid string label")
            saw_str = True
            cleaned.append(item)
        elif isinstance(item, (int, np.integer)) and not isinstance(item, (bool, np.bool_)):
            saw_int = True
            cleaned.append(int(item))
        else:
            raise ValueError(
                f"categorical column {column!r} must contain nonempty strings or integers"
            )
    if saw_str and saw_int:
        raise ValueError(f"categorical column {column!r} must not mix strings and integers")
    distinct = set(cleaned)
    if len(distinct) < 2:
        raise ValueError(f"categorical column {column!r} must have at least two distinct levels")
    if len(distinct) > 50:
        raise ValueError(f"categorical column {column!r} exceeds the 50-level limit")
    sorted_levels: tuple[str | int, ...] = tuple(sorted(distinct))  # type: ignore[type-var]
    counts = Counter(cleaned)
    max_count = max(counts.values())
    # Matches R's names(which.max(table(x)))[1]: ties broken by sorted level order.
    modal = next(level for level in sorted_levels if counts[level] == max_count)
    return tuple(cleaned), sorted_levels, modal


@dataclass(frozen=True)
class SurvivalCovariateEncoding:
    """Immutable numeric design and native adjustment profile for tabular covariates.

    Continuous columns remain numeric and default to their training means.
    Categorical columns use sorted reference-level dummy coding
    (``contr.treatment``) and default to their modal level (ties broken by
    sorted level order), matching ``research/raw/survivalContour/R/*.R``.
    """

    continuous_covariate: str
    continuous_column: int
    continuous_values: FloatArray
    design: FloatArray
    column_names: tuple[str, ...]
    categorical_levels: Mapping[str, tuple[str | int, ...]]
    modal_levels: Mapping[str, str | int]
    continuous_means: Mapping[str, float]
    adjustment_values: Mapping[str, float | int | str]
    profile: FloatArray


def encode_survival_covariates(
    covariates: Mapping[str, Sequence[Any] | np.ndarray],
    continuous_covariate: str,
    *,
    categorical_columns: Sequence[str] = (),
    adjustment: Mapping[str, float | int | str] | None = None,
) -> SurvivalCovariateEncoding:
    """Encode mixed continuous/categorical covariates and build adjustment profile.

    Columns containing string values or named in ``categorical_columns`` are
    dummy-encoded with their first sorted level as reference. All remaining
    columns must be finite real numeric vectors. ``continuous_covariate`` must
    refer to a continuous numeric column.
    """
    if not isinstance(covariates, Mapping) or len(covariates) == 0:
        raise ValueError("covariates must be a nonempty mapping of column names to sequences")
    if len(covariates) > _MAX_COLUMNS:
        raise ValueError(f"covariates may contain at most {_MAX_COLUMNS} columns")
    cont_name = _check_name(continuous_covariate, "continuous_covariate")
    if cont_name not in covariates:
        raise ValueError(f"continuous_covariate {cont_name!r} not found in covariates")

    if isinstance(categorical_columns, (str, bytes)):
        raise ValueError("categorical_columns must be a sequence of column names")
    cat_set = {_check_name(name, "categorical_columns entry") for name in categorical_columns}
    unknown_cat = cat_set - set(covariates.keys())
    if unknown_cat:
        raise ValueError(f"unknown categorical_columns: {sorted(unknown_cat)}")
    if cont_name in cat_set:
        raise ValueError("continuous_covariate cannot also be listed in categorical_columns")

    adj_input: Mapping[str, float | int | str] = {} if adjustment is None else adjustment
    if not isinstance(adj_input, Mapping):
        raise ValueError("adjustment must be a mapping from covariate name to value")
    unknown_adj = set(adj_input.keys()) - set(covariates.keys())
    if unknown_adj:
        raise ValueError(f"unknown covariate(s) in adjustment: {sorted(unknown_adj)}")

    n_rows: int | None = None
    design_cols: list[FloatArray] = []
    col_names: list[str] = []
    cat_levels: dict[str, tuple[str | int, ...]] = {}
    modal_levels: dict[str, str | int] = {}
    cont_means: dict[str, float] = {}
    adj_values: dict[str, float | int | str] = {}
    profile_entries: list[float] = []
    cont_col_index: int | None = None
    cont_raw_values: FloatArray | None = None

    for raw_name, raw_seq in covariates.items():
        name = _check_name(raw_name, "covariate name")
        if isinstance(raw_seq, np.ndarray):
            if raw_seq.ndim != 1:
                raise ValueError(f"covariate {name!r} must be one-dimensional")
            seq: list[object] = raw_seq.tolist()
        elif isinstance(raw_seq, Sequence) and not isinstance(raw_seq, (str, bytes)):
            seq = list(raw_seq)
        else:
            raise ValueError(f"covariate {name!r} must be a 1D sequence or array")

        if n_rows is None:
            n_rows = len(seq)
            if not 2 <= n_rows <= _MAX_ROWS:
                raise ValueError(f"covariates require 2..{_MAX_ROWS} observations")
        elif len(seq) != n_rows:
            raise ValueError(f"covariate {name!r} length does not match other columns")

        is_cat = name in cat_set or any(isinstance(v, str) for v in seq)
        if is_cat:
            if name == cont_name:
                raise ValueError("continuous_covariate must be numeric, not categorical")
            clean_cat, levels, modal = _normalize_categorical_values(seq, name)
            cat_levels[name] = levels
            modal_levels[name] = modal
            chosen_level: str | int = modal
            if name in adj_input:
                req = adj_input[name]
                if isinstance(req, (bool, np.bool_)) or req not in levels:
                    raise ValueError(
                        f"adjustment for categorical covariate {name!r} must be one of {levels}"
                    )
                chosen_level = int(req) if isinstance(req, (int, np.integer)) else str(req)
            adj_values[name] = chosen_level
            # Reference level is levels[0]; emit indicators for levels[1:].
            for level in levels[1:]:
                indicator = np.array([1.0 if v == level else 0.0 for v in clean_cat], dtype=float)
                design_cols.append(indicator)
                col_names.append(f"{name}[{level}]")
                profile_entries.append(1.0 if chosen_level == level else 0.0)
        else:
            if any(not _is_numeric_scalar(v) for v in seq):
                raise ValueError(
                    f"continuous covariate {name!r} must contain only finite real numbers"
                )
            arr = finite(np.array(seq, dtype=float), name)
            mean_val = float(np.mean(arr))
            cont_means[name] = mean_val
            chosen_num = mean_val
            if name in adj_input:
                req_num = adj_input[name]
                if not _is_numeric_scalar(req_num):
                    raise ValueError(
                        f"adjustment for continuous covariate {name!r} must be a finite real number"
                    )
                chosen_num = scalar(float(req_num), f"adjustment[{name!r}]")
            adj_values[name] = chosen_num
            if name == cont_name:
                cont_col_index = len(design_cols)
                cont_raw_values = _freeze(arr)
            design_cols.append(arr)
            col_names.append(name)
            profile_entries.append(chosen_num)

    assert cont_col_index is not None and cont_raw_values is not None
    if len(design_cols) > _MAX_COLUMNS:
        raise ValueError(f"encoded design exceeds {_MAX_COLUMNS} columns")
    design_matrix = np.column_stack(design_cols)
    return SurvivalCovariateEncoding(
        continuous_covariate=cont_name,
        continuous_column=cont_col_index,
        continuous_values=cont_raw_values,
        design=_freeze(design_matrix),
        column_names=tuple(col_names),
        categorical_levels=MappingProxyType(cat_levels),
        modal_levels=MappingProxyType(modal_levels),
        continuous_means=MappingProxyType(cont_means),
        adjustment_values=MappingProxyType(adj_values),
        profile=_freeze(np.array(profile_entries, dtype=float)),
    )


@dataclass(frozen=True)
class StratifiedIntervalSurvivalContour:
    """Shared interval-PH fit with one ``IntervalSurvivalContour`` per stratum."""

    fit: StratifiedIntervalSurvivalFit
    stratum_labels: tuple[str | int, ...]
    contours: tuple[IntervalSurvivalContour, ...]

    def for_stratum(self, label: str | int) -> IntervalSurvivalContour:
        """Return the interval survival contour for a first-seen stratum label."""
        try:
            return self.contours[self.stratum_labels.index(label)]
        except ValueError as exc:
            raise KeyError(label) from exc


ContourResult = (
    SurvivalCoxContour
    | SurvivalStratifiedCoxContour
    | FineGrayContour
    | ParametricSurvivalContour
    | RandomSurvivalForestContour
    | IntervalSurvivalContour
    | StratifiedIntervalSurvivalContour
    | IntervalCompetingRiskContour
)


def _freeze_column_mapping(
    covariates: Mapping[str, Sequence[Any] | np.ndarray],
) -> Mapping[str, tuple[float | int | str, ...]]:
    if not isinstance(covariates, Mapping) or len(covariates) == 0:
        raise ValueError("covariates must be a nonempty mapping")
    frozen: dict[str, tuple[float | int | str, ...]] = {}
    for key, values in covariates.items():
        name = _check_name(key, "covariate name")
        seq = values.tolist() if isinstance(values, np.ndarray) else list(values)
        items: list[float | int | str] = []
        for item in seq:
            if isinstance(item, str):
                items.append(item)
            elif isinstance(item, (int, np.integer)) and not isinstance(item, (bool, np.bool_)):
                items.append(int(item))
            elif isinstance(item, (float, np.floating)):
                items.append(float(item))
            else:
                raise ValueError(f"unsupported covariate value {item!r} in column {name!r}")
        frozen[name] = tuple(items)
    return MappingProxyType(frozen)


def _freeze_interval_upper(upper: ArrayLike) -> FloatArray:
    if np.iscomplexobj(upper):
        raise ValueError("upper must be real")
    arr = np.asarray(upper, dtype=float)
    if arr.ndim != 1 or arr.size == 0 or np.any(np.isnan(arr)) or np.any(np.isneginf(arr)):
        raise ValueError("upper must be a nonempty 1D vector of finite or +inf values")
    return _freeze(arr)


def _serialize_upper(upper: FloatArray) -> list[float | str]:
    return ["inf" if np.isposinf(v) else float(v) for v in upper]


def _deserialize_upper(raw: Sequence[float | str]) -> FloatArray:
    vals = [np.inf if (isinstance(v, str) and v.lower() == "inf") else float(v) for v in raw]
    return _freeze(np.asarray(vals, dtype=float))


def _freeze_strata(strata: ArrayLike | None) -> tuple[str | int, ...] | None:
    if strata is None:
        return None
    if isinstance(strata, np.ndarray):
        seq: list[object] = strata.tolist()
    elif isinstance(strata, Sequence) and not isinstance(strata, (str, bytes)):
        seq = list(strata)
    else:
        raise ValueError("strata must be a 1D sequence of nonempty strings or integers")
    result: list[str | int] = []
    for item in seq:
        if isinstance(item, str):
            result.append(item)
        elif isinstance(item, (int, np.integer)) and not isinstance(item, (bool, np.bool_)):
            result.append(int(item))
        else:
            raise ValueError("strata must contain nonempty strings or integers")
    return tuple(result)


@dataclass(frozen=True)
class SurvivalContourStudy:
    """Immutable multi-family SurvivalContour study specification."""

    family: SurvivalFamily
    covariates: Mapping[str, Sequence[Any] | np.ndarray]
    continuous_covariate: str
    categorical_columns: tuple[str, ...] = ()
    adjustment: Mapping[str, float | int | str] | None = None
    time: ArrayLike | None = None
    event: ArrayLike | None = None
    status: ArrayLike | None = None
    lower: ArrayLike | None = None
    upper: ArrayLike | None = None
    strata: ArrayLike | None = None
    distribution: str | None = None
    n_grid: int = 30
    grid: ArrayLike | None = None
    times: ArrayLike | None = None
    confidence: float = 0.95
    quantile_probabilities: tuple[float, ...] = _DEFAULT_QUANTILES
    family_options: Mapping[str, Any] = MappingProxyType({})
    title: str = ""

    def __post_init__(self) -> None:
        if self.family not in _ALL_FAMILIES:
            raise ValueError(f"unsupported family {self.family!r}; expected one of {_ALL_FAMILIES}")
        title = _check_name(self.title, "title", allow_empty=True)
        cat_cols = tuple(
            _check_name(c, "categorical_columns entry") for c in self.categorical_columns
        )
        covs = _freeze_column_mapping(self.covariates)
        adj = None if self.adjustment is None else MappingProxyType(dict(self.adjustment))
        # Validate covariate encoding immediately
        encoding = encode_survival_covariates(
            covs,
            self.continuous_covariate,
            categorical_columns=cat_cols,
            adjustment=adj,
        )
        n = encoding.design.shape[0]

        if isinstance(self.n_grid, (bool, np.bool_)) or not isinstance(
            self.n_grid, (int, np.integer)
        ):
            raise ValueError("n_grid must be an integer")
        if not 2 <= int(self.n_grid) <= 2000:
            raise ValueError("n_grid must lie in [2, 2000]")
        conf = scalar(self.confidence, "confidence")
        if not 0.0 < conf < 1.0:
            raise ValueError("confidence must lie strictly in (0, 1)")
        qprobs = finite(self.quantile_probabilities, "quantile_probabilities")
        if qprobs.ndim != 1 or not 1 <= qprobs.size <= 20 or np.any((qprobs <= 0) | (qprobs >= 1)):
            raise ValueError("quantile_probabilities must contain 1..20 values in (0, 1)")

        grid_arr = None if self.grid is None else _freeze(finite(self.grid, "grid"))
        times_arr = None if self.times is None else _freeze(finite(self.times, "times"))
        strata_val = _freeze_strata(self.strata)
        if strata_val is not None and len(strata_val) != n:
            raise ValueError("strata length must match covariate row count")

        # Validate family-specific outcome arrays and distribution defaults
        time_arr: FloatArray | None = None
        event_arr: FloatArray | None = None
        status_arr: FloatArray | None = None
        lower_arr: FloatArray | None = None
        upper_arr: FloatArray | None = None
        dist_val = self.distribution

        if self.family in ("cox", "stratified_cox", "aft", "generalized_gamma", "spline", "rsf"):
            if self.time is None or self.event is None:
                raise ValueError(f"family {self.family!r} requires time and event")
            time_arr = _freeze(finite(self.time, "time"))
            event_arr = _freeze(finite(self.event, "event"))
            if time_arr.shape != (n,) or event_arr.shape != (n,):
                raise ValueError("time and event must match covariate row count")
            if self.family == "stratified_cox" and strata_val is None:
                raise ValueError("stratified_cox requires strata")
            if self.family == "aft":
                dist_val = "weibull" if dist_val is None else dist_val
                if dist_val not in _AFT_DISTRIBUTIONS:
                    raise ValueError(f"aft distribution must be one of {_AFT_DISTRIBUTIONS}")
            elif self.family == "generalized_gamma":
                dist_val = "gengamma" if dist_val is None else dist_val
                if dist_val not in _GENGAMMA_DISTRIBUTIONS:
                    raise ValueError(
                        f"generalized_gamma distribution must be one of {_GENGAMMA_DISTRIBUTIONS}"
                    )
            elif self.family == "spline":
                dist_val = "spline_hazard" if dist_val is None else dist_val
                if dist_val not in _SPLINE_DISTRIBUTIONS:
                    raise ValueError(f"spline distribution must be one of {_SPLINE_DISTRIBUTIONS}")
        elif self.family == "fine_gray":
            if self.time is None or self.status is None:
                raise ValueError("fine_gray requires time and status")
            time_arr = _freeze(finite(self.time, "time"))
            status_arr = _freeze(finite(self.status, "status"))
            if time_arr.shape != (n,) or status_arr.shape != (n,):
                raise ValueError("time and status must match covariate row count")
        elif self.family in ("interval_ph", "stratified_interval_ph", "interval_competing_risk"):
            if self.lower is None or self.upper is None:
                raise ValueError(f"family {self.family!r} requires lower and upper")
            lower_arr = _freeze(finite(self.lower, "lower"))
            upper_arr = _freeze_interval_upper(self.upper)
            if lower_arr.shape != (n,) or upper_arr.shape != (n,):
                raise ValueError("lower and upper must match covariate row count")
            if self.family == "stratified_interval_ph" and strata_val is None:
                raise ValueError("stratified_interval_ph requires strata")
            if self.family == "interval_competing_risk":
                if self.event is None:
                    raise ValueError("interval_competing_risk requires event (0, 1, or 2)")
                event_arr = _freeze(finite(self.event, "event"))
                if event_arr.shape != (n,):
                    raise ValueError("event must match covariate row count")

        opts = MappingProxyType(dict(self.family_options))

        object.__setattr__(self, "covariates", covs)
        object.__setattr__(self, "categorical_columns", cat_cols)
        object.__setattr__(self, "adjustment", adj)
        object.__setattr__(self, "time", time_arr)
        object.__setattr__(self, "event", event_arr)
        object.__setattr__(self, "status", status_arr)
        object.__setattr__(self, "lower", lower_arr)
        object.__setattr__(self, "upper", upper_arr)
        object.__setattr__(self, "strata", strata_val)
        object.__setattr__(self, "distribution", dist_val)
        object.__setattr__(self, "n_grid", int(self.n_grid))
        object.__setattr__(self, "grid", grid_arr)
        object.__setattr__(self, "times", times_arr)
        object.__setattr__(self, "confidence", conf)
        object.__setattr__(self, "quantile_probabilities", tuple(float(q) for q in qprobs))
        object.__setattr__(self, "family_options", opts)
        object.__setattr__(self, "title", title)

    def encode(self) -> SurvivalCovariateEncoding:
        """Encode covariates and compute native adjustment profile."""
        return encode_survival_covariates(
            self.covariates,
            self.continuous_covariate,
            categorical_columns=self.categorical_columns,
            adjustment=self.adjustment,
        )

    def run(self) -> SurvivalContourStudyResult:
        """Fit the configured survival family and return its contour study result."""
        encoding = self.encode()
        x = encoding.design
        col = encoding.continuous_column
        profile = encoding.profile
        opts = dict(self.family_options)
        quantity: Literal["survival", "cumulative_incidence"] = "survival"

        if self.family == "cox":
            assert self.time is not None and self.event is not None
            contour: ContourResult = survival_cox_contour(
                self.time,
                self.event,
                x,
                col,
                grid=self.grid,
                profile=profile,
                times=self.times,
                n_grid=self.n_grid,
                confidence=self.confidence,
                quantile_probabilities=self.quantile_probabilities,
                ties=str(opts.get("ties", "efron")),
            )
        elif self.family == "stratified_cox":
            assert self.time is not None and self.event is not None and self.strata is not None
            contour = survival_stratified_cox_contour(
                self.time,
                self.event,
                x,
                col,
                strata=self.strata,
                grid=self.grid,
                profile=profile,
                times=self.times,
                n_grid=self.n_grid,
                confidence=self.confidence,
                quantile_probabilities=self.quantile_probabilities,
                ties=str(opts.get("ties", "efron")),
            )
        elif self.family == "fine_gray":
            assert self.time is not None and self.status is not None
            quantity = "cumulative_incidence"
            contour = fine_gray_contour(
                self.time,
                self.status,
                x,
                col,
                grid=self.grid,
                profile=profile,
                times=self.times,
                n_grid=self.n_grid,
                censoring_groups=opts.get("censoring_groups"),
                failcode=int(opts.get("failcode", 1)),
                cencode=int(opts.get("cencode", 0)),
            )
        elif self.family in ("aft", "generalized_gamma", "spline"):
            assert (
                self.time is not None and self.event is not None and self.distribution is not None
            )
            contour = parametric_survival_contour(
                self.time,
                self.event,
                x,
                col,
                distribution=self.distribution,
                grid=self.grid,
                profile=profile,
                times=self.times,
                n_grid=self.n_grid,
                confidence=self.confidence,
                quantile_probabilities=self.quantile_probabilities,
                spline_k=opts.get("spline_k"),
                spline_internal_knots=opts.get("spline_internal_knots"),
                interval_method=opts.get("interval_method", "delta"),
                draws=int(opts.get("draws", 1000)),
                rng=opts.get("rng"),
            )
        elif self.family == "rsf":
            assert self.time is not None and self.event is not None
            rsf_fit = fit_random_survival_forest(
                self.time,
                self.event,
                x,
                split_rule=opts.get("split_rule", "logrank"),
                n_trees=int(opts.get("n_trees", 100)),
                mtry=opts.get("mtry"),
                nodesize=int(opts.get("nodesize", 15)),
                nsplit=int(opts.get("nsplit", 10)),
                replace=bool(opts.get("replace", False)),
                random_state=opts.get("random_state"),
            )
            contour = random_survival_forest_contour(
                rsf_fit,
                x,
                col,
                grid=self.grid,
                profile=profile,
                times=self.times,
                n_grid=self.n_grid,
                quantile_probabilities=self.quantile_probabilities,
            )
        elif self.family == "interval_ph":
            assert self.lower is not None and self.upper is not None
            int_fit = fit_interval_survival(
                self.lower,
                self.upper,
                x,
                weights=opts.get("weights"),
                tolerance=float(opts.get("tolerance", 1e-8)),
                max_iterations=int(opts.get("max_iterations", 500)),
                max_support=int(opts.get("max_support", 2000)),
                max_work=int(opts.get("max_work", 20_000_000)),
            )
            contour = interval_survival_contour(
                int_fit,
                x,
                col,
                grid=self.grid,
                profile=profile,
                times=self.times,
                n_grid=self.n_grid,
                quantile_probabilities=self.quantile_probabilities,
            )
        elif self.family == "stratified_interval_ph":
            assert self.lower is not None and self.upper is not None and self.strata is not None
            strat_fit = fit_stratified_interval_survival(
                self.lower,
                self.upper,
                x,
                strata=self.strata,
                weights=opts.get("weights"),
                tolerance=float(opts.get("tolerance", 1e-8)),
                max_iterations=int(opts.get("max_iterations", 500)),
                max_support=int(opts.get("max_support", 2000)),
                max_work=int(opts.get("max_work", 20_000_000)),
            )
            labels = strat_fit.stratum_labels
            stratum_contours = tuple(
                interval_survival_contour(
                    strat_fit.for_stratum(label),
                    x,
                    col,
                    grid=self.grid,
                    profile=profile,
                    times=self.times,
                    n_grid=self.n_grid,
                    quantile_probabilities=self.quantile_probabilities,
                )
                for label in labels
            )
            contour = StratifiedIntervalSurvivalContour(strat_fit, labels, stratum_contours)
        elif self.family == "interval_competing_risk":
            assert self.lower is not None and self.upper is not None and self.event is not None
            quantity = "cumulative_incidence"
            icr_fit = fit_interval_competing_risk(
                self.lower,
                self.upper,
                self.event,
                x,
                alpha=opts.get("alpha", (0.0, 0.0)),
                k=float(opts.get("k", 1.0)),
                tolerance=float(opts.get("tolerance", 1e-7)),
                max_iterations=int(opts.get("max_iterations", 1000)),
            )
            contour = interval_competing_risk_contour(
                icr_fit,
                x,
                col,
                cause=int(opts.get("cause", 1)),
                grid=self.grid,
                profile=profile,
                times=self.times,
                n_grid=self.n_grid,
            )
        else:  # pragma: no cover
            raise ValueError(f"unsupported family {self.family!r}")

        summary = _summarize_contour(contour, encoding, quantity)
        return SurvivalContourStudyResult(
            study=self,
            encoding=encoding,
            contour=contour,
            quantity=quantity,
            surface_summary=MappingProxyType(summary),
        )

    def revise(self, **changes: Any) -> SurvivalContourStudy:
        """Return a new validated study with updated settings."""
        return replace(self, **changes)

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "schema": "mdanderson_stats.survival_contour_study.v1",
            "family": self.family,
            "title": self.title,
            "continuous_covariate": self.continuous_covariate,
            "categorical_columns": list(self.categorical_columns),
            "covariates": {k: list(v) for k, v in self.covariates.items()},
            "adjustment": None if self.adjustment is None else dict(self.adjustment),
            "distribution": self.distribution,
            "n_grid": self.n_grid,
            "grid": None if self.grid is None else np.asarray(self.grid).tolist(),
            "times": None if self.times is None else np.asarray(self.times).tolist(),
            "confidence": self.confidence,
            "quantile_probabilities": list(self.quantile_probabilities),
            "family_options": dict(self.family_options),
        }
        if self.time is not None:
            payload["time"] = np.asarray(self.time).tolist()
        if self.event is not None:
            payload["event"] = np.asarray(self.event).tolist()
        if self.status is not None:
            payload["status"] = np.asarray(self.status).tolist()
        if self.lower is not None:
            payload["lower"] = np.asarray(self.lower).tolist()
        if self.upper is not None:
            payload["upper"] = _serialize_upper(np.asarray(self.upper, dtype=float))
        if self.strata is not None:
            payload["strata"] = list(self.strata)  # type: ignore[arg-type]
        return payload

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, allow_nan=False) + "\n"

    def write_json(self, path: str | Path) -> None:
        Path(path).write_text(self.to_json(), encoding="utf-8")

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> SurvivalContourStudy:
        if not isinstance(payload, Mapping):
            raise ValueError("SurvivalContourStudy payload must be a mapping")
        if payload.get("schema") not in (None, "mdanderson_stats.survival_contour_study.v1"):
            raise ValueError("unsupported SurvivalContourStudy JSON schema")
        upper_raw = payload.get("upper")
        return cls(
            family=payload["family"],
            covariates=payload["covariates"],
            continuous_covariate=payload["continuous_covariate"],
            categorical_columns=tuple(payload.get("categorical_columns", ())),
            adjustment=payload.get("adjustment"),
            time=payload.get("time"),
            event=payload.get("event"),
            status=payload.get("status"),
            lower=payload.get("lower"),
            upper=None if upper_raw is None else _deserialize_upper(upper_raw),
            strata=payload.get("strata"),
            distribution=payload.get("distribution"),
            n_grid=payload.get("n_grid", 30),
            grid=payload.get("grid"),
            times=payload.get("times"),
            confidence=payload.get("confidence", 0.95),
            quantile_probabilities=tuple(payload.get("quantile_probabilities", _DEFAULT_QUANTILES)),
            family_options=payload.get("family_options", {}),
            title=payload.get("title", ""),
        )

    @classmethod
    def from_json(cls, text: str) -> SurvivalContourStudy:
        if not isinstance(text, str) or len(text.encode("utf-8")) > _MAX_JSON_BYTES:
            raise ValueError("JSON text exceeds size limit or is not a string")
        payload = json.loads(text)
        if not isinstance(payload, dict):
            raise ValueError("SurvivalContourStudy JSON must be an object")
        return cls.from_dict(payload)

    @classmethod
    def read_json(cls, path: str | Path) -> SurvivalContourStudy:
        raw = Path(path).read_bytes()
        if len(raw) > _MAX_JSON_BYTES:
            raise ValueError("JSON file exceeds size limit")
        return cls.from_json(raw.decode("utf-8"))


def _extract_primary_surface(
    contour: ContourResult,
    *,
    stratum: str | int | None = None,
    bound: Literal["lower", "upper"] = "lower",
) -> tuple[FloatArray, FloatArray, FloatArray, str]:
    """Return (grid, times, surface_matrix, quantity_label) for any supported contour."""
    if isinstance(contour, (SurvivalStratifiedCoxContour, StratifiedIntervalSurvivalContour)):
        if stratum is None:
            selected: Any = contour.contours[0]
            stratum_suffix = f" (stratum={contour.stratum_labels[0]})"
        else:
            selected = contour.for_stratum(stratum)
            stratum_suffix = f" (stratum={stratum})"
    else:
        if stratum is not None:
            raise ValueError("stratum applies only to stratified survival models")
        selected = contour
        stratum_suffix = ""

    if isinstance(
        selected, (SurvivalCoxContour, ParametricSurvivalContour, RandomSurvivalForestContour)
    ):
        return (
            selected.grid,
            selected.times,
            selected.survival,
            f"Survival probability{stratum_suffix}",
        )
    if isinstance(selected, FineGrayContour):
        return (
            selected.grid,
            selected.times,
            selected.cumulative_incidence,
            "Cumulative incidence",
        )
    if isinstance(selected, IntervalSurvivalContour):
        if bound not in ("lower", "upper"):
            raise ValueError("bound must be 'lower' or 'upper'")
        mat = selected.survival_lower if bound == "lower" else selected.survival_upper
        return (
            selected.grid,
            selected.times,
            mat,
            f"Survival {bound} bound{stratum_suffix}",
        )
    if isinstance(selected, IntervalCompetingRiskContour):
        mat = selected.cif1 if selected.cause == 1 else selected.cif2
        return (
            selected.grid,
            selected.times,
            mat,
            f"Cumulative incidence (cause {selected.cause})",
        )
    raise TypeError(f"unsupported contour type {type(selected).__name__}")


def _summarize_contour(
    contour: ContourResult,
    encoding: SurvivalCovariateEncoding,
    quantity: Literal["survival", "cumulative_incidence"],
) -> dict[str, Any]:
    grid, times, surface, label = _extract_primary_surface(contour)
    summary: dict[str, Any] = {
        "n_observations": int(encoding.design.shape[0]),
        "n_encoded_columns": int(encoding.design.shape[1]),
        "continuous_covariate": encoding.continuous_covariate,
        "continuous_range": [
            float(np.min(encoding.continuous_values)),
            float(np.max(encoding.continuous_values)),
        ],
        "grid_points": int(grid.size),
        "grid_range": [float(grid[0]), float(grid[-1])],
        "time_points": int(times.size),
        "time_range": [float(times[0]), float(times[-1])],
        "quantity": quantity,
        "primary_surface_label": label,
        "surface_min": float(np.min(surface)),
        "surface_max": float(np.max(surface)),
    }
    if isinstance(contour, (SurvivalStratifiedCoxContour, StratifiedIntervalSurvivalContour)):
        summary["strata"] = list(contour.stratum_labels)
    return summary


@dataclass(frozen=True)
class SurvivalContourStudyResult:
    """Immutable fitted multi-family SurvivalContour result and report exporter."""

    study: SurvivalContourStudy
    encoding: SurvivalCovariateEncoding
    contour: ContourResult
    quantity: Literal["survival", "cumulative_incidence"]
    surface_summary: Mapping[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "mdanderson_stats.survival_contour_result.v1",
            "study": self.study.to_dict(),
            "encoding": {
                "continuous_covariate": self.encoding.continuous_covariate,
                "continuous_column": self.encoding.continuous_column,
                "column_names": list(self.encoding.column_names),
                "categorical_levels": {
                    k: list(v) for k, v in self.encoding.categorical_levels.items()
                },
                "modal_levels": dict(self.encoding.modal_levels),
                "continuous_means": dict(self.encoding.continuous_means),
                "adjustment_values": dict(self.encoding.adjustment_values),
                "profile": self.encoding.profile.tolist(),
            },
            "surface_summary": dict(self.surface_summary),
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, allow_nan=False) + "\n"

    def write_json(self, path: str | Path) -> None:
        Path(path).write_text(self.to_json(), encoding="utf-8")

    def to_html(self) -> str:
        """Render a self-contained escaped HTML summary report."""
        title = self.study.title or f"SurvivalContour Report: {self.study.family}"
        enc = self.encoding
        summ = self.surface_summary

        adj_rows = []
        for cov_name, val in enc.adjustment_values.items():
            kind = "categorical" if cov_name in enc.categorical_levels else "continuous"
            default_desc = (
                f"mode={enc.modal_levels[cov_name]}"
                if cov_name in enc.modal_levels
                else f"mean={enc.continuous_means[cov_name]:.6g}"
            )
            adj_rows.append(
                f"<tr><th>{escape(cov_name)}</th><td>{kind}</td>"
                f"<td>{escape(str(val))}</td><td>{escape(default_desc)}</td></tr>"
            )

        strata_row = (
            f"<tr><th>Strata</th><td>{escape(', '.join(str(s) for s in summ['strata']))}</td></tr>"
            if "strata" in summ
            else ""
        )
        dist_row = (
            f"<tr><th>Distribution</th><td><code>{escape(self.study.distribution)}</code></td></tr>"
            if self.study.distribution is not None
            else ""
        )

        return (
            "<!DOCTYPE html>\n"
            '<html lang="en"><head><meta charset="utf-8">'
            f"<title>{escape(title)}</title>"
            "<style>body{font-family:system-ui,sans-serif;max-width:960px;"
            "margin:2rem auto;padding:0 1rem;}"
            "table{border-collapse:collapse;width:100%;margin:1rem 0;}"
            "th,td{border:1px solid #ccc;padding:0.4rem 0.6rem;text-align:left;}"
            ".summary{background:#f6f8fa;border-left:4px solid #0969da;"
            "padding:0.75rem 1rem;margin:1rem 0;}"
            "</style></head><body>"
            f"<h1>{escape(title)}</h1>"
            '<div class="summary">'
            f"<strong>Family:</strong> <code>{escape(self.study.family)}</code> | "
            f"<strong>Quantity:</strong> <code>{escape(self.quantity)}</code> | "
            f"<strong>Continuous Covariate:</strong> "
            f"<code>{escape(enc.continuous_covariate)}</code>"
            "</div>"
            "<h2>Surface Summary</h2>"
            "<table><tbody>"
            f"<tr><th>Observations</th><td>{summ['n_observations']}</td></tr>"
            f"<tr><th>Encoded design columns</th><td>{summ['n_encoded_columns']} "
            f"({escape(', '.join(enc.column_names))})</td></tr>"
            f"{dist_row}"
            f"{strata_row}"
            f"<tr><th>Covariate grid</th><td>{summ['grid_points']} points on "
            f"[{summ['grid_range'][0]:.6g}, {summ['grid_range'][1]:.6g}]</td></tr>"
            f"<tr><th>Time grid</th><td>{summ['time_points']} points on "
            f"[{summ['time_range'][0]:.6g}, {summ['time_range'][1]:.6g}]</td></tr>"
            f"<tr><th>Predicted range</th><td>[{summ['surface_min']:.6g}, "
            f"{summ['surface_max']:.6g}] ({escape(summ['primary_surface_label'])})</td></tr>"
            "</tbody></table>"
            "<h2>Covariate Adjustment Profile</h2>"
            "<p>Continuous covariates default to training means; categorical covariates use "
            "sorted reference-level dummy coding and default to their modal level.</p>"
            "<table><thead><tr><th>Covariate</th><th>Type</th>"
            "<th>Adjustment Value</th><th>Training Default</th></tr></thead>"
            f"<tbody>{''.join(adj_rows)}</tbody></table>"
            "</body></html>\n"
        )

    def write_html(self, path: str | Path) -> None:
        Path(path).write_text(self.to_html(), encoding="utf-8")


def plot_survival_contour_study_2d(
    study_result: SurvivalContourStudyResult,
    *,
    stratum: str | int | None = None,
    bound: Literal["lower", "upper"] = "lower",
    draw_histogram: bool = True,
    levels: int = 12,
    histogram_bins: int | str = "auto",
    ax: Axes | None = None,
) -> Axes:
    """Draw a 2D contour plot for any ``SurvivalContourStudyResult`` family.

    Defaults to ``draw_histogram=True`` (matching ``survivalContour.R``'s
    ``drawHistogram=TRUE``), aligning a marginal histogram of the observed
    continuous covariate above the covariate axis. Returns the main contour
    ``Axes`` (whose ``figure.axes`` includes the marginal histogram axis when
    ``draw_histogram=True``).
    """
    if not isinstance(study_result, SurvivalContourStudyResult):
        raise TypeError("study_result must be a SurvivalContourStudyResult")
    if not isinstance(draw_histogram, (bool, np.bool_)):
        raise ValueError("draw_histogram must be boolean")
    if isinstance(levels, (bool, np.bool_)) or not isinstance(levels, (int, np.integer)):
        raise ValueError("levels must be an integer")
    if not 2 <= int(levels) <= 100:
        raise ValueError("levels must lie in [2, 100]")
    if draw_histogram and ax is not None:
        raise ValueError("ax must be None when draw_histogram=True")

    grid, times, surface, colorbar_label = _extract_primary_surface(
        study_result.contour, stratum=stratum, bound=bound
    )
    x_label = study_result.encoding.continuous_covariate
    hist_vals = study_result.encoding.continuous_values

    plt = _import_matplotlib_pyplot()
    if draw_histogram:
        fig = plt.figure(figsize=(7.0, 5.5))
        gs = fig.add_gridspec(
            2, 2, height_ratios=[1, 4], width_ratios=[20, 1], hspace=0.08, wspace=0.06
        )
        contour_ax = fig.add_subplot(gs[1, 0])
        hist_ax = fig.add_subplot(gs[0, 0], sharex=contour_ax)
        cbar_ax = fig.add_subplot(gs[1, 1])

        contours = contour_ax.contourf(grid, times, surface.T, levels=int(levels))
        fig.colorbar(contours, cax=cbar_ax, label=colorbar_label)
        contour_ax.set_xlabel(x_label)
        contour_ax.set_ylabel("Time")
        contour_ax.set_xlim(float(grid[0]), float(grid[-1]))

        hist_ax.hist(
            hist_vals,
            bins=histogram_bins,
            color="#5b84b1",
            edgecolor="white",
            alpha=0.85,
        )
        hist_ax.set_ylabel("Count")
        hist_ax.set_label("covariate_histogram")
        hist_ax.tick_params(axis="x", labelbottom=False)
        return contour_ax

    if ax is None:
        _, ax = plt.subplots(figsize=(6.5, 4.5), layout="constrained")
    contours = ax.contourf(grid, times, surface.T, levels=int(levels))
    ax.figure.colorbar(contours, ax=ax, label=colorbar_label)
    ax.set_xlabel(x_label)
    ax.set_ylabel("Time")
    return ax
