"""Saved CondiS studies, unified learner dispatch, audited reports, and leakage-free prediction.

This module completes the Python workflow around MD Anderson catalog entry 157
(CondiS / CondiS-X):

1. Versioned, immutable ``CondiSStudy`` specifications with strict JSON
   round-trip and lossless CSV export/import of imputed times and censoring
   bounds.
2. Unified dispatch via ``run_condis_study`` across base ``CondiS`` and all
   eight ``CondiS-X`` learners (``glm``, ``ridge``, ``lasso``, ``knn``,
   ``ann``, ``svm``, ``gbm``, ``rf``), paired with data summaries,
   censoring-bound diagnostics, ``condis_survival_comparison``, and audited
   JSON and self-contained HTML reports.
3. An explicit leakage-free downstream survival-time regression workflow
   (``fit_condis_prediction_model``, ``predict_condis_survival_time``,
   ``evaluate_condis_prediction_split``) that fits base ``CondiS`` imputation
   and optional covariate standardization strictly on the training split,
   excludes censoring status and target-derived columns from predictors, and
   evaluates held-out subjects with observed-event, training-IPCW,
   censoring-hinge, and Harrell's C-index metrics.

The saved JSON schema, CSV layout, report formatting, and leakage-free
prediction workflow are explicit Python conventions. Uninspected interactive
Shiny app layouts and download widgets remain outside verified parity scope.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import os
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass, fields
from html import escape
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ._validation import FloatArray, finite, scalar
from .boin import _owned
from .condis import CondiSImputation, condis_impute
from .condis_boosting import (
    CondiSBoostingRefinement,
    _BoostTree,
    _fit_boosted_path,
    _predict_path_prefix,
    condis_boosting_refine,
)
from .condis_forest import (
    CondiSForestFit,
    CondiSForestRefinement,
    condis_forest_refine,
    fit_condis_forest,
    predict_condis_forest,
)
from .condis_linear import CondiSLinearRefinement, condis_linear_refine
from .condis_neural import (
    _GRID_DECAY,
    _GRID_SIZE,
    CondiSNeuralFit,
    CondiSNeuralRefinement,
    _predict_with_weights,
    condis_neural_refine,
    fit_condis_neural,
)
from .condis_regularized import (
    CondiSRegularizedRefinement,
    _glmnet_path_predict,
    _knn_predict,
    _make_folds,
    condis_regularized_refine,
)
from .condis_survival_comparison import CondiSSurvivalComparison, condis_survival_comparison
from .condis_svm import (
    CondiSSVMRefinement,
    _estimate_sigma,
    _fit_predict,
    _pairs,
    _rbf_kernel,
    condis_svm_refine,
)
from .expsurv import ExploratorySurvival, exploratory_survival

CondiSStudyMethod = Literal["base", "glm", "ridge", "lasso", "knn", "ann", "svm", "gbm", "rf"]
CondiSLearnerMethod = Literal["glm", "ridge", "lasso", "knn", "ann", "svm", "gbm", "rf"]
CondiSRefinement = (
    CondiSLinearRefinement
    | CondiSRegularizedRefinement
    | CondiSNeuralRefinement
    | CondiSSVMRefinement
    | CondiSBoostingRefinement
    | CondiSForestRefinement
)

_STUDY_SCHEMA = "mdanderson_stats.condis.study"
_REPORT_SCHEMA = "mdanderson_stats.condis.report"
_SCHEMA_VERSION = 1
_MAX_TEXT_BYTES = 20_000_000
_STUDY_METHODS: tuple[CondiSStudyMethod, ...] = (
    "base",
    "glm",
    "ridge",
    "lasso",
    "knn",
    "ann",
    "svm",
    "gbm",
    "rf",
)
_LEARNER_METHODS: tuple[CondiSLearnerMethod, ...] = (
    "glm",
    "ridge",
    "lasso",
    "knn",
    "ann",
    "svm",
    "gbm",
    "rf",
)
_IMPUTATION_CSV_HEADER: tuple[str, ...] = (
    "subject_id",
    "observed_time",
    "status",
    "base_imputed_time",
    "base_remaining_time",
    "final_imputed_time",
    "raw_fitted_time",
    "raw_below_censoring",
    "raw_above_horizon",
    "final_below_censoring",
    "censoring_bound_satisfied",
)


def _readonly_int(values: NDArray[np.int64]) -> NDArray[np.int64]:
    out = np.array(values, dtype=np.int64, copy=True)
    out.setflags(write=False)
    return out


def _readonly_bool(values: NDArray[np.bool_]) -> NDArray[np.bool_]:
    out = np.array(values, dtype=np.bool_, copy=True)
    out.setflags(write=False)
    return out


def _atomic_write(path: str | os.PathLike[str], content: str) -> Path:
    destination = Path(path)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=destination.parent,
            prefix=f".{destination.name}.",
            suffix=".tmp",
            delete=False,
        ) as stream:
            temporary = Path(stream.name)
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, destination)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return destination


def _read_bounded_text(path: str | os.PathLike[str]) -> str:
    source = Path(path)
    size = source.stat().st_size
    if size > _MAX_TEXT_BYTES:
        raise ValueError(f"file exceeds {_MAX_TEXT_BYTES} bytes")
    return source.read_text(encoding="utf-8")


def _check_text_size(text: object, name: str) -> str:
    if not isinstance(text, str):
        raise ValueError(f"{name} must be a string")
    if len(text.encode("utf-8")) > _MAX_TEXT_BYTES:
        raise ValueError(f"{name} exceeds {_MAX_TEXT_BYTES} bytes")
    return text


def _strict_bool(value: object, name: str) -> bool:
    if type(value) is not bool:
        raise ValueError(f"{name} must be boolean")
    return value


def _strict_int(value: object, name: str, low: int, high: int) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer in [{low}, {high}]")
    result = int(value)
    if not low <= result <= high:
        raise ValueError(f"{name} must be an integer in [{low}, {high}]")
    return result


def _strict_float(value: object, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise ValueError(f"{name} must be a finite real scalar")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be a finite real scalar")
    return result


def _as_float_array(value: ArrayLike, name: str) -> FloatArray:
    if isinstance(value, (str, bytes)):
        raise ValueError(f"{name} must be numeric")
    raw = np.asarray(value)
    if np.iscomplexobj(raw) or raw.dtype.kind not in "fiu":
        raise ValueError(f"{name} must contain finite real numbers")
    arr = finite(raw, name)
    return _owned(arr)


def _as_int_array(value: ArrayLike, name: str) -> NDArray[np.int64]:
    if isinstance(value, (str, bytes)):
        raise ValueError(f"{name} must contain integers")
    raw = np.asarray(value)
    if np.iscomplexobj(raw) or raw.dtype.kind not in "iu":
        raise ValueError(f"{name} must contain integers")
    return _readonly_int(raw.astype(np.int64, copy=True))


def _printable_string(value: object, name: str, *, max_length: int) -> str:
    if (
        not isinstance(value, str)
        or not value.strip()
        or len(value) > max_length
        or any(ord(ch) < 32 or ord(ch) == 127 for ch in value)
    ):
        raise ValueError(
            f"{name} must be a nonempty printable string of at most {max_length} characters"
        )
    return value


def _unique_names(
    values: object, name: str, *, expected_length: int | None, max_length: int = 80
) -> tuple[str, ...]:
    if not isinstance(values, (list, tuple)):
        raise ValueError(f"{name} must be a sequence of strings")
    items = tuple(_printable_string(v, name, max_length=max_length) for v in values)
    if expected_length is not None and len(items) not in (0, expected_length):
        raise ValueError(f"{name} must be empty or have length {expected_length}")
    if len(set(items)) != len(items):
        raise ValueError(f"{name} entries must be unique")
    return items


def _stable_mean(values: FloatArray) -> float:
    scale = float(np.max(np.abs(values)))
    return 0.0 if scale == 0.0 else scale * float(np.mean(values / scale))


def _stable_rmse(actual: FloatArray, predicted: FloatArray) -> float:
    scale = max(float(np.max(np.abs(actual))), float(np.max(np.abs(predicted))))
    if scale == 0.0:
        return 0.0
    diff = actual / scale - predicted / scale
    return scale * float(np.sqrt(np.mean(diff * diff)))


def _stable_mae(actual: FloatArray, predicted: FloatArray) -> float:
    scale = max(float(np.max(np.abs(actual))), float(np.max(np.abs(predicted))))
    if scale == 0.0:
        return 0.0
    return scale * float(np.mean(np.abs(actual / scale - predicted / scale)))


def _default_risk_times(observed_time: FloatArray) -> FloatArray:
    maximum = float(np.max(observed_time))
    if maximum == 0.0:
        return _owned(np.array([0.0], dtype=np.float64))
    grid = np.unique(np.linspace(0.0, maximum, 5, dtype=np.float64))
    return _owned(grid)


def _km_median_survival(curve: ExploratorySurvival) -> float | None:
    reached = np.flatnonzero(curve.survival <= 0.5)
    if reached.size == 0:
        return None
    return float(curve.time[int(reached[0])])


def _left_continuous_survival(curve: ExploratorySurvival, query: FloatArray) -> FloatArray:
    """Evaluate left-continuous survival G(t-) = P(C >= t)."""
    index = np.searchsorted(curve.time, query, side="left") - 1
    result = np.where(index < 0, 1.0, curve.survival[np.maximum(index, 0)])
    return _owned(result)


def _harrell_c_index(
    time: FloatArray, status: NDArray[np.int64], predicted: FloatArray
) -> tuple[float | None, int]:
    """Compute Harrell's C-index in O(n log n) with exact event/censoring tie handling.

    A pair (i, j) is comparable with i failing first if status[i] == 1 and either
    time[i] < time[j] or (time[i] == time[j] and status[j] == 0). Tied events
    are not comparable. Tied predictions among comparable pairs contribute 0.5.
    """
    n = time.size
    if n < 2 or not np.any(status == 1):
        return None, 0
    _, inverse = np.unique(predicted, return_inverse=True)
    ranks = inverse.astype(np.int64) + 1
    max_rank = int(ranks.max())
    tree = np.zeros(max_rank + 1, dtype=np.int64)

    def add(idx: int) -> None:
        while idx <= max_rank:
            tree[idx] += 1
            idx += idx & -idx

    def prefix(idx: int) -> int:
        total = 0
        while idx > 0:
            total += int(tree[idx])
            idx -= idx & -idx
        return total

    order = np.argsort(time, kind="mergesort")
    sorted_time = time[order]
    unique_times, starts, counts = np.unique(sorted_time, return_index=True, return_counts=True)
    total_inserted = 0
    comparable = 0
    concordant = 0.0
    for idx in range(unique_times.size - 1, -1, -1):
        start = int(starts[idx])
        stop = start + int(counts[idx])
        group = order[start:stop]
        group_status = status[group]
        censored_rows = group[group_status == 0]
        event_rows = group[group_status == 1]
        for row in censored_rows:
            add(int(ranks[row]))
            total_inserted += 1
        if total_inserted > 0:
            for row in event_rows:
                r = int(ranks[row])
                le = prefix(r)
                lt = prefix(r - 1)
                gt = total_inserted - le
                eq = le - lt
                comparable += total_inserted
                concordant += float(gt) + 0.5 * float(eq)
        for row in event_rows:
            add(int(ranks[row]))
            total_inserted += 1
    if comparable == 0:
        return None, 0
    return float(concordant / comparable), comparable


def _arrays_equal(left: np.ndarray | None, right: np.ndarray | None) -> bool:
    if left is None or right is None:
        return left is right
    return (
        left.dtype == right.dtype
        and left.shape == right.shape
        and bool(np.array_equal(left, right))
    )


@dataclass(frozen=True, eq=False)
class CondiSStudy:
    """Versioned, immutable saved-study specification for CondiS / CondiS-X.

    This specification captures observed times, binary event status
    (``1=event``, ``0=right-censored``), optional numeric covariates, method
    selection (``"base"`` plus all eight CondiS-X learners), explicit
    resampling/tuning controls, and report metadata. All array attributes are
    copied and marked read-only.
    """

    observed_time: FloatArray
    status: NDArray[np.int64]
    covariates: FloatArray | None = None
    method: CondiSStudyMethod = "base"
    horizon: float | None = None
    interpolation: Literal["linear", "step"] = "linear"
    enforce_censoring: bool = False
    risk_times: FloatArray | None = None
    covariate_names: tuple[str, ...] = ()
    subject_ids: tuple[str, ...] = ()
    folds: int = 10
    repeats: int = 1
    random_state: int | None = 0
    fold_ids: NDArray[np.int64] | None = None
    lambda_grid: FloatArray | None = None
    neighbor_grid: NDArray[np.int64] | None = None
    sigma: float | None = None
    sigma_pair_indices: NDArray[np.int64] | None = None
    cost_grid: FloatArray | None = None
    epsilon: float | None = None
    solver_tolerance: float | None = None
    max_iterations: int | None = None
    tree_grid: NDArray[np.int64] | None = None
    depth_grid: NDArray[np.int64] | None = None
    n_trees: int | None = None
    title: str = "CondiS survival imputation study"
    time_unit: str = "time units"
    notes: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        t = _as_float_array(self.observed_time, "observed_time")
        d = _as_int_array(self.status, "status")
        if t.ndim != 1 or not 1 <= t.size <= 1_000_000 or d.shape != t.shape:
            raise ValueError(
                "observed_time and status must be matching 1D vectors of length 1..1000000"
            )
        if np.any(t < 0.0) or np.any((d != 0) & (d != 1)):
            raise ValueError("observed_time must be nonnegative and status must be 0 or 1")
        object.__setattr__(self, "observed_time", t)
        object.__setattr__(self, "status", d)
        n = int(t.size)

        if self.method not in _STUDY_METHODS:
            raise ValueError(f"method must be one of {_STUDY_METHODS}")
        if self.interpolation not in ("linear", "step"):
            raise ValueError("interpolation must be 'linear' or 'step'")
        object.__setattr__(
            self, "enforce_censoring", _strict_bool(self.enforce_censoring, "enforce_censoring")
        )

        maximum = float(t.max())
        if self.horizon is not None:
            h = _strict_float(self.horizon, "horizon")
            if not 0.0 <= h <= maximum:
                raise ValueError("horizon must lie between zero and maximum observed follow-up")
            object.__setattr__(self, "horizon", h)

        x: FloatArray | None = None
        if self.covariates is not None:
            x = _as_float_array(self.covariates, "covariates")
            if x.ndim != 2 or x.shape[0] != n or not 1 <= x.shape[1] <= 500 or x.size > 2_000_000:
                raise ValueError(
                    "covariates must have n rows, 1..500 columns, and at most 2 million cells"
                )
            object.__setattr__(self, "covariates", x)
        elif self.method != "base":
            raise ValueError(f"covariates are required for method {self.method!r}")

        if x is None:
            if len(self.covariate_names) != 0:
                raise ValueError("covariate_names cannot be set when covariates is None")
            object.__setattr__(self, "covariate_names", ())
        else:
            cov_names = _unique_names(
                self.covariate_names, "covariate_names", expected_length=int(x.shape[1])
            )
            object.__setattr__(self, "covariate_names", cov_names)

        subj_ids = _unique_names(self.subject_ids, "subject_ids", expected_length=n)
        object.__setattr__(self, "subject_ids", subj_ids)

        if self.risk_times is not None:
            rt = _as_float_array(self.risk_times, "risk_times")
            if (
                rt.ndim != 1
                or not 1 <= rt.size <= 20
                or np.any(rt < 0.0)
                or np.any(np.diff(rt) <= 0.0)
            ):
                raise ValueError(
                    "risk_times must be 1..20 finite, nonnegative, strictly increasing values"
                )
            object.__setattr__(self, "risk_times", rt)

        folds = _strict_int(self.folds, "folds", 2, 100)
        repeats = _strict_int(self.repeats, "repeats", 1, 10)
        object.__setattr__(self, "folds", folds)
        object.__setattr__(self, "repeats", repeats)
        if self.method in ("ann", "rf") and repeats != 1:
            raise ValueError(f"method {self.method!r} supports only repeats=1")

        if self.random_state is not None:
            rs = _strict_int(self.random_state, "random_state", 0, int(np.iinfo(np.uint32).max))
            object.__setattr__(self, "random_state", rs)

        if self.fold_ids is not None:
            if self.method in ("base", "glm"):
                raise ValueError(f"fold_ids is not applicable to method {self.method!r}")
            fids = _as_int_array(self.fold_ids, "fold_ids")
            if fids.ndim not in (1, 2):
                raise ValueError("fold_ids must be 1D (n,) or 2D (repeats, n)")
            if fids.ndim == 1 and fids.shape != (n,):
                raise ValueError("1D fold_ids must have shape (n,)")
            if fids.ndim == 2 and fids.shape != (repeats, n):
                raise ValueError("2D fold_ids must have shape (repeats, n)")
            if fids.ndim == 1 and repeats != 1:
                raise ValueError("1D fold_ids requires repeats=1")
            object.__setattr__(self, "fold_ids", fids)

        if self.lambda_grid is not None:
            if self.method not in ("ridge", "lasso"):
                raise ValueError("lambda_grid applies only to 'ridge' and 'lasso'")
            lg = _as_float_array(self.lambda_grid, "lambda_grid")
            if lg.ndim != 1 or not 1 <= lg.size <= 100 or np.any(lg <= 0.0):
                raise ValueError("lambda_grid must contain 1..100 finite positive values")
            object.__setattr__(self, "lambda_grid", lg)

        if self.neighbor_grid is not None:
            if self.method != "knn":
                raise ValueError("neighbor_grid applies only to 'knn'")
            ng = _as_int_array(self.neighbor_grid, "neighbor_grid")
            if ng.ndim != 1 or not 1 <= ng.size <= 100 or np.any(ng < 1) or np.any(ng >= 1000):
                raise ValueError("neighbor_grid must contain 1..100 integers in [1, 999]")
            object.__setattr__(self, "neighbor_grid", ng)

        if self.sigma is not None and self.sigma_pair_indices is not None:
            raise ValueError("provide sigma or sigma_pair_indices, not both")

        if self.sigma is not None:
            if self.method != "svm":
                raise ValueError("sigma applies only to 'svm'")
            sig = _strict_float(self.sigma, "sigma")
            if sig <= 0.0:
                raise ValueError("sigma must be positive")
            object.__setattr__(self, "sigma", sig)

        if self.sigma_pair_indices is not None:
            if self.method != "svm":
                raise ValueError("sigma_pair_indices applies only to 'svm'")
            spi = _as_int_array(self.sigma_pair_indices, "sigma_pair_indices")
            if spi.shape != (n // 2, 2) or np.any(spi < 0) or np.any(spi >= n):
                raise ValueError(
                    "sigma_pair_indices must have shape (n//2, 2) with valid row indices"
                )
            object.__setattr__(self, "sigma_pair_indices", spi)

        if self.cost_grid is not None:
            if self.method != "svm":
                raise ValueError("cost_grid applies only to 'svm'")
            cg = _as_float_array(self.cost_grid, "cost_grid")
            if cg.ndim != 1 or not 1 <= cg.size <= 20 or np.any(cg <= 0.0):
                raise ValueError("cost_grid must contain 1..20 finite positive values")
            object.__setattr__(self, "cost_grid", cg)

        if self.epsilon is not None:
            if self.method != "svm":
                raise ValueError("epsilon applies only to 'svm'")
            eps = _strict_float(self.epsilon, "epsilon")
            if eps <= 0.0:
                raise ValueError("epsilon must be positive")
            object.__setattr__(self, "epsilon", eps)

        if self.solver_tolerance is not None:
            if self.method != "svm":
                raise ValueError("solver_tolerance applies only to 'svm'")
            tol = _strict_float(self.solver_tolerance, "solver_tolerance")
            if not 1e-12 <= tol <= 1e-2:
                raise ValueError("solver_tolerance must lie in [1e-12, 1e-2]")
            object.__setattr__(self, "solver_tolerance", tol)

        if self.max_iterations is not None:
            if self.method == "ann":
                mi = _strict_int(self.max_iterations, "max_iterations", 0, 10_000)
            elif self.method == "svm":
                mi = _strict_int(self.max_iterations, "max_iterations", 1, 20_000)
            else:
                raise ValueError("max_iterations applies only to 'ann' and 'svm'")
            object.__setattr__(self, "max_iterations", mi)

        if self.tree_grid is not None:
            if self.method != "gbm":
                raise ValueError("tree_grid applies only to 'gbm'")
            tg = _as_int_array(self.tree_grid, "tree_grid")
            if (
                tg.ndim != 1
                or not 1 <= tg.size <= 10
                or np.any(tg < 1)
                or np.any(tg > 150)
                or np.any(np.diff(tg) <= 0)
            ):
                raise ValueError("tree_grid must be 1..10 strictly increasing integers in [1, 150]")
            object.__setattr__(self, "tree_grid", tg)

        if self.depth_grid is not None:
            if self.method != "gbm":
                raise ValueError("depth_grid applies only to 'gbm'")
            dg = _as_int_array(self.depth_grid, "depth_grid")
            if (
                dg.ndim != 1
                or not 1 <= dg.size <= 10
                or np.any(dg < 1)
                or np.any(dg > 3)
                or np.any(np.diff(dg) <= 0)
            ):
                raise ValueError("depth_grid must be 1..10 strictly increasing integers in [1, 3]")
            object.__setattr__(self, "depth_grid", dg)

        if self.n_trees is not None:
            if self.method != "rf":
                raise ValueError("n_trees applies only to 'rf'")
            nt = _strict_int(self.n_trees, "n_trees", 1, 2_000)
            object.__setattr__(self, "n_trees", nt)

        object.__setattr__(self, "title", _printable_string(self.title, "title", max_length=200))
        object.__setattr__(
            self, "time_unit", _printable_string(self.time_unit, "time_unit", max_length=80)
        )
        if not isinstance(self.notes, (list, tuple)):
            raise ValueError("notes must be a sequence of strings")
        notes = tuple(_printable_string(note, "notes", max_length=500) for note in self.notes)
        if len(notes) > 10:
            raise ValueError("notes may contain at most 10 entries")
        object.__setattr__(self, "notes", notes)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, CondiSStudy):
            return NotImplemented
        array_fields = {
            "observed_time",
            "status",
            "covariates",
            "risk_times",
            "fold_ids",
            "lambda_grid",
            "neighbor_grid",
            "sigma_pair_indices",
            "cost_grid",
            "tree_grid",
            "depth_grid",
        }
        for f in fields(CondiSStudy):
            left = getattr(self, f.name)
            right = getattr(other, f.name)
            if f.name in array_fields:
                if not _arrays_equal(left, right):
                    return False
            elif left != right or type(left) is not type(right):
                return False
        return True

    def effective_subject_ids(self) -> tuple[str, ...]:
        """Return explicit subject IDs or deterministic 0-based labels."""
        if self.subject_ids:
            return self.subject_ids
        return tuple(f"subject_{i}" for i in range(self.observed_time.size))

    def effective_covariate_names(self) -> tuple[str, ...]:
        """Return explicit covariate names or deterministic x0..x{p-1} labels."""
        if self.covariates is None:
            return ()
        if self.covariate_names:
            return self.covariate_names
        return tuple(f"x{j}" for j in range(self.covariates.shape[1]))

    def to_json(self) -> str:
        """Serialize this study specification to strict version-1 JSON."""
        payload: dict[str, Any] = {
            "schema": _STUDY_SCHEMA,
            "version": _SCHEMA_VERSION,
            "observed_time": self.observed_time.tolist(),
            "status": self.status.tolist(),
            "covariates": None if self.covariates is None else self.covariates.tolist(),
            "method": self.method,
            "horizon": self.horizon,
            "interpolation": self.interpolation,
            "enforce_censoring": self.enforce_censoring,
            "risk_times": None if self.risk_times is None else self.risk_times.tolist(),
            "covariate_names": list(self.covariate_names),
            "subject_ids": list(self.subject_ids),
            "folds": self.folds,
            "repeats": self.repeats,
            "random_state": self.random_state,
            "fold_ids": None if self.fold_ids is None else self.fold_ids.tolist(),
            "lambda_grid": None if self.lambda_grid is None else self.lambda_grid.tolist(),
            "neighbor_grid": None if self.neighbor_grid is None else self.neighbor_grid.tolist(),
            "sigma": self.sigma,
            "sigma_pair_indices": (
                None if self.sigma_pair_indices is None else self.sigma_pair_indices.tolist()
            ),
            "cost_grid": None if self.cost_grid is None else self.cost_grid.tolist(),
            "epsilon": self.epsilon,
            "solver_tolerance": self.solver_tolerance,
            "max_iterations": self.max_iterations,
            "tree_grid": None if self.tree_grid is None else self.tree_grid.tolist(),
            "depth_grid": None if self.depth_grid is None else self.depth_grid.tolist(),
            "n_trees": self.n_trees,
            "title": self.title,
            "time_unit": self.time_unit,
            "notes": list(self.notes),
        }
        return json.dumps(payload, indent=2, allow_nan=False) + "\n"

    def to_csv(self) -> str:
        """Export the study input table (subject_id, observed_time, status, covariates)."""
        buf = io.StringIO()
        writer = csv.writer(buf, lineterminator="\n")
        cov_names = self.effective_covariate_names()
        writer.writerow(["subject_id", "observed_time", "status", *cov_names])
        ids = self.effective_subject_ids()
        for i in range(self.observed_time.size):
            row: list[str] = [
                ids[i],
                repr(float(self.observed_time[i])),
                str(int(self.status[i])),
            ]
            if self.covariates is not None:
                row.extend(repr(float(v)) for v in self.covariates[i])
            writer.writerow(row)
        return buf.getvalue()


def _strict_json_loads(text: str, name: str) -> dict[str, Any]:
    _check_text_size(text, name)

    def no_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"duplicate JSON key: {key!r}")
            result[key] = value
        return result

    def reject_constant(token: str) -> Any:
        raise ValueError(f"non-finite JSON constant not allowed: {token!r}")

    try:
        parsed = json.loads(text, object_pairs_hook=no_duplicates, parse_constant=reject_constant)
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON in {name}") from exc
    if not isinstance(parsed, dict):
        raise ValueError(f"{name} must decode to a JSON object")
    return parsed


def _json_number_list(value: object, name: str, *, allow_none: bool = False) -> FloatArray | None:
    if value is None and allow_none:
        return None
    if not isinstance(value, list):
        raise ValueError(f"{name} must be a JSON list of numbers")
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in value):
        raise ValueError(f"{name} must contain only finite real numbers")
    return _as_float_array(np.asarray(value, dtype=np.float64), name)


def _json_int_list(
    value: object, name: str, *, allow_none: bool = False
) -> NDArray[np.int64] | None:
    if value is None and allow_none:
        return None
    if not isinstance(value, list):
        raise ValueError(f"{name} must be a JSON list of integers")
    if any(isinstance(v, bool) or not isinstance(v, int) for v in value):
        raise ValueError(f"{name} must contain only integers")
    return _as_int_array(np.asarray(value, dtype=np.int64), name)


def _json_float_matrix(value: object, name: str) -> FloatArray | None:
    if value is None:
        return None
    if not isinstance(value, list) or not value or any(not isinstance(row, list) for row in value):
        raise ValueError(f"{name} must be a nonempty 2D JSON list of numbers")
    width = len(value[0])
    if width == 0 or any(len(row) != width for row in value):
        raise ValueError(f"{name} rows must have equal positive length")
    for row in value:
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in row):
            raise ValueError(f"{name} must contain only finite real numbers")
    return _as_float_array(np.asarray(value, dtype=np.float64), name)


def _json_int_array_1d_or_2d(value: object, name: str) -> NDArray[np.int64] | None:
    if value is None:
        return None
    if not isinstance(value, list) or not value:
        raise ValueError(f"{name} must be a nonempty 1D or 2D JSON list of integers")
    if isinstance(value[0], list):
        width = len(value[0])
        if width == 0 or any(not isinstance(row, list) or len(row) != width for row in value):
            raise ValueError(f"{name} rows must have equal positive length")
        for row in value:
            if any(isinstance(v, bool) or not isinstance(v, int) for v in row):
                raise ValueError(f"{name} must contain only integers")
        return _as_int_array(np.asarray(value, dtype=np.int64), name)
    if any(isinstance(v, bool) or not isinstance(v, int) for v in value):
        raise ValueError(f"{name} must contain only integers")
    return _as_int_array(np.asarray(value, dtype=np.int64), name)


def read_condis_study(text: str) -> CondiSStudy:
    """Parse strict version-1 JSON into a validated, immutable ``CondiSStudy``."""
    data = _strict_json_loads(text, "CondiS study JSON")
    schema = data.pop("schema", None)
    version = data.pop("version", None)
    if schema != _STUDY_SCHEMA or type(version) is not int or version != _SCHEMA_VERSION:
        raise ValueError("unsupported CondiS study schema or version")
    expected_keys = {f.name for f in fields(CondiSStudy)}
    if set(data) != expected_keys:
        raise ValueError("CondiS study JSON fields do not match version 1")
    obs = _json_number_list(data["observed_time"], "observed_time")
    st = _json_int_list(data["status"], "status")
    assert obs is not None and st is not None
    return CondiSStudy(
        observed_time=obs,
        status=st,
        covariates=_json_float_matrix(data["covariates"], "covariates"),
        method=data["method"],
        horizon=data["horizon"],
        interpolation=data["interpolation"],
        enforce_censoring=data["enforce_censoring"],
        risk_times=_json_number_list(data["risk_times"], "risk_times", allow_none=True),
        covariate_names=tuple(data["covariate_names"])
        if isinstance(data["covariate_names"], list)
        else data["covariate_names"],
        subject_ids=tuple(data["subject_ids"])
        if isinstance(data["subject_ids"], list)
        else data["subject_ids"],
        folds=data["folds"],
        repeats=data["repeats"],
        random_state=data["random_state"],
        fold_ids=_json_int_array_1d_or_2d(data["fold_ids"], "fold_ids"),
        lambda_grid=_json_number_list(data["lambda_grid"], "lambda_grid", allow_none=True),
        neighbor_grid=_json_int_list(data["neighbor_grid"], "neighbor_grid", allow_none=True),
        sigma=data["sigma"],
        sigma_pair_indices=_json_int_array_1d_or_2d(
            data["sigma_pair_indices"], "sigma_pair_indices"
        ),
        cost_grid=_json_number_list(data["cost_grid"], "cost_grid", allow_none=True),
        epsilon=data["epsilon"],
        solver_tolerance=data["solver_tolerance"],
        max_iterations=data["max_iterations"],
        tree_grid=_json_int_list(data["tree_grid"], "tree_grid", allow_none=True),
        depth_grid=_json_int_list(data["depth_grid"], "depth_grid", allow_none=True),
        n_trees=data["n_trees"],
        title=data["title"],
        time_unit=data["time_unit"],
        notes=tuple(data["notes"]) if isinstance(data["notes"], list) else data["notes"],
    )


def save_condis_study(study: CondiSStudy, path: str | os.PathLike[str]) -> Path:
    """Atomically save a ``CondiSStudy`` specification to UTF-8 JSON."""
    if not isinstance(study, CondiSStudy):
        raise TypeError("study must be a CondiSStudy")
    return _atomic_write(path, study.to_json())


def load_condis_study(path: str | os.PathLike[str]) -> CondiSStudy:
    """Load and validate a saved ``CondiSStudy`` JSON file."""
    return read_condis_study(_read_bounded_text(path))


def read_condis_study_csv(
    text: str,
    *,
    method: CondiSStudyMethod = "base",
    horizon: float | None = None,
    interpolation: Literal["linear", "step"] = "linear",
    enforce_censoring: bool = False,
    risk_times: ArrayLike | None = None,
    folds: int = 10,
    repeats: int = 1,
    random_state: int | None = 0,
    title: str = "CondiS survival imputation study",
    time_unit: str = "time units",
    notes: Sequence[str] = (),
) -> CondiSStudy:
    """Read a CondiS study input CSV (``subject_id,observed_time,status[,covariates...]``)."""
    _check_text_size(text, "study CSV")
    reader = csv.reader(io.StringIO(text))
    rows = list(reader)
    if len(rows) < 2:
        raise ValueError("study CSV must contain a header and at least one data row")
    header = rows[0]
    if len(header) < 3 or header[:3] != ["subject_id", "observed_time", "status"]:
        raise ValueError("study CSV header must begin with 'subject_id,observed_time,status'")
    cov_names = tuple(header[3:])
    n_cols = len(header)
    subject_ids: list[str] = []
    times: list[float] = []
    statuses: list[int] = []
    cov_rows: list[list[float]] = []
    for row_index, row in enumerate(rows[1:], start=2):
        if len(row) != n_cols:
            raise ValueError(f"study CSV row {row_index} has {len(row)} columns, expected {n_cols}")
        subject_ids.append(row[0])
        try:
            t_val = float(row[1])
        except ValueError as exc:
            raise ValueError(f"invalid observed_time at row {row_index}") from exc
        if row[2] not in ("0", "1"):
            raise ValueError(f"status must be '0' or '1' at row {row_index}")
        times.append(t_val)
        statuses.append(int(row[2]))
        if cov_names:
            try:
                cov_rows.append([float(cell) for cell in row[3:]])
            except ValueError as exc:
                raise ValueError(f"invalid covariate value at row {row_index}") from exc
    covariates = np.asarray(cov_rows, dtype=np.float64) if cov_names else None
    rt_array = None if risk_times is None else _as_float_array(risk_times, "risk_times")
    return CondiSStudy(
        observed_time=np.asarray(times, dtype=np.float64),
        status=np.asarray(statuses, dtype=np.int64),
        covariates=covariates,
        method=method,
        horizon=horizon,
        interpolation=interpolation,
        enforce_censoring=enforce_censoring,
        risk_times=rt_array,
        covariate_names=cov_names,
        subject_ids=tuple(subject_ids),
        folds=folds,
        repeats=repeats,
        random_state=random_state,
        title=title,
        time_unit=time_unit,
        notes=tuple(notes),
    )


@dataclass(frozen=True)
class CondiSDataSummary:
    """Descriptive survival and imputation summary statistics for a CondiS study."""

    n_observations: int
    n_events: int
    n_censored: int
    censoring_fraction: float
    n_covariates: int
    horizon: float
    observed_time_min: float
    observed_time_median: float
    observed_time_mean: float
    observed_time_max: float
    base_imputed_time_min: float
    base_imputed_time_median: float
    base_imputed_time_mean: float
    base_imputed_time_max: float
    final_imputed_time_min: float
    final_imputed_time_median: float
    final_imputed_time_mean: float
    final_imputed_time_max: float
    km_median_survival: float | None


@dataclass(frozen=True)
class CondiSBoundDiagnostics:
    """Censoring lower-bound and event-preservation diagnostics."""

    base_censored_below_observed_count: int
    base_events_exact: bool
    raw_below_censoring_mask: NDArray[np.bool_]
    raw_above_horizon_mask: NDArray[np.bool_]
    raw_below_censoring_count: int
    raw_above_horizon_count: int
    final_below_censoring_mask: NDArray[np.bool_]
    final_above_horizon_mask: NDArray[np.bool_]
    final_below_censoring_count: int
    final_above_horizon_count: int
    final_negative_count: int
    final_events_exact: bool
    max_censoring_deficit: float
    all_censored_bounds_satisfied: bool


@dataclass(frozen=True)
class CondiSImputationTable:
    """Parsed, immutable tabular view of exported imputed times and bound flags."""

    subject_ids: tuple[str, ...]
    observed_time: FloatArray
    status: NDArray[np.int64]
    base_imputed_time: FloatArray
    base_remaining_time: FloatArray
    final_imputed_time: FloatArray
    raw_fitted_time: FloatArray
    raw_below_censoring: NDArray[np.bool_]
    raw_above_horizon: NDArray[np.bool_]
    final_below_censoring: NDArray[np.bool_]
    censoring_bound_satisfied: NDArray[np.bool_]


@dataclass(frozen=True)
class CondiSStudyResult:
    """Complete immutable output of ``run_condis_study``."""

    study: CondiSStudy
    base_imputation: CondiSImputation
    refinement: CondiSRefinement | None
    final_imputed_time: FloatArray
    raw_fitted_time: FloatArray
    data_summary: CondiSDataSummary
    bound_diagnostics: CondiSBoundDiagnostics
    survival_comparison: CondiSSurvivalComparison
    refined_survival_comparison: CondiSSurvivalComparison | None
    risk_times_source: Literal["explicit", "python_default_grid"]

    def to_csv(self) -> str:
        """Export per-subject imputed times and censoring-bound flags as CSV."""
        return condis_imputation_csv(self)

    def to_json(self) -> str:
        """Render the audited JSON study report."""
        return condis_study_report_json(self)

    def to_html(self) -> str:
        """Render the audited self-contained HTML study report."""
        return condis_study_report_html(self)


def _compute_data_summary(
    study: CondiSStudy,
    base: CondiSImputation,
    final_imputed_time: FloatArray,
) -> CondiSDataSummary:
    obs = base.observed_time
    st = base.status
    n = int(obs.size)
    n_events = int(np.count_nonzero(st == 1))
    n_censored = n - n_events
    n_cov = 0 if study.covariates is None else int(study.covariates.shape[1])
    return CondiSDataSummary(
        n_observations=n,
        n_events=n_events,
        n_censored=n_censored,
        censoring_fraction=float(n_censored / n),
        n_covariates=n_cov,
        horizon=base.horizon,
        observed_time_min=float(np.min(obs)),
        observed_time_median=float(np.median(obs)),
        observed_time_mean=_stable_mean(obs),
        observed_time_max=float(np.max(obs)),
        base_imputed_time_min=float(np.min(base.imputed_time)),
        base_imputed_time_median=float(np.median(base.imputed_time)),
        base_imputed_time_mean=_stable_mean(base.imputed_time),
        base_imputed_time_max=float(np.max(base.imputed_time)),
        final_imputed_time_min=float(np.min(final_imputed_time)),
        final_imputed_time_median=float(np.median(final_imputed_time)),
        final_imputed_time_mean=_stable_mean(final_imputed_time),
        final_imputed_time_max=float(np.max(final_imputed_time)),
        km_median_survival=_km_median_survival(base.curve),
    )


def _compute_bound_diagnostics(
    base: CondiSImputation,
    refinement: CondiSRefinement | None,
    final_imputed_time: FloatArray,
) -> CondiSBoundDiagnostics:
    obs = base.observed_time
    censored = base.status == 0
    events = base.status == 1
    base_below = int(np.count_nonzero(censored & (base.imputed_time < obs)))
    base_events_exact = bool(np.array_equal(base.imputed_time[events], obs[events]))
    if refinement is None:
        raw_below = np.zeros(obs.shape, dtype=np.bool_)
        raw_above = np.zeros(obs.shape, dtype=np.bool_)
    else:
        raw_below = np.asarray(refinement.below_censoring, dtype=np.bool_)
        raw_above = np.asarray(refinement.above_horizon, dtype=np.bool_)
    final_below = censored & (final_imputed_time < obs)
    final_above = censored & (final_imputed_time > base.horizon)
    final_events_exact = bool(np.array_equal(final_imputed_time[events], obs[events]))
    if np.any(censored):
        deficit = float(np.max(np.maximum(obs[censored] - final_imputed_time[censored], 0.0)))
    else:
        deficit = 0.0
    final_below_count = int(np.count_nonzero(final_below))
    return CondiSBoundDiagnostics(
        base_censored_below_observed_count=base_below,
        base_events_exact=base_events_exact,
        raw_below_censoring_mask=_readonly_bool(raw_below),
        raw_above_horizon_mask=_readonly_bool(raw_above),
        raw_below_censoring_count=int(np.count_nonzero(raw_below)),
        raw_above_horizon_count=int(np.count_nonzero(raw_above)),
        final_below_censoring_mask=_readonly_bool(final_below),
        final_above_horizon_mask=_readonly_bool(final_above),
        final_below_censoring_count=final_below_count,
        final_above_horizon_count=int(np.count_nonzero(final_above)),
        final_negative_count=int(np.count_nonzero(final_imputed_time < 0.0)),
        final_events_exact=final_events_exact,
        max_censoring_deficit=deficit,
        all_censored_bounds_satisfied=(final_below_count == 0 and final_events_exact),
    )


def run_condis_study(study: CondiSStudy) -> CondiSStudyResult:
    """Run base CondiS and optional CondiS-X refinement with unified diagnostics."""
    if not isinstance(study, CondiSStudy):
        raise TypeError("study must be a CondiSStudy")
    base = condis_impute(
        study.observed_time,
        study.status,
        horizon=study.horizon,
        interpolation=study.interpolation,
    )
    refinement: CondiSRefinement | None = None
    if study.method == "base":
        final_imputed = base.imputed_time
        raw_fitted = base.imputed_time
    else:
        assert study.covariates is not None
        if study.method == "glm":
            refinement = condis_linear_refine(
                base,
                study.covariates,
                enforce_censoring=study.enforce_censoring,
            )
        elif study.method in ("ridge", "lasso", "knn"):
            refinement = condis_regularized_refine(
                base,
                study.covariates,
                method=study.method,
                folds=study.folds,
                repeats=study.repeats,
                random_state=study.random_state,
                fold_ids=study.fold_ids,
                lambda_grid=study.lambda_grid,
                neighbor_grid=study.neighbor_grid,
                enforce_censoring=study.enforce_censoring,
            )
        elif study.method == "ann":
            refinement = condis_neural_refine(
                base,
                study.covariates,
                folds=study.folds,
                fold_ids=study.fold_ids,
                random_state=study.random_state,
                max_iterations=100 if study.max_iterations is None else study.max_iterations,
                enforce_censoring=study.enforce_censoring,
            )
        elif study.method == "svm":
            refinement = condis_svm_refine(
                base,
                study.covariates,
                folds=study.folds,
                repeats=study.repeats,
                random_state=study.random_state,
                fold_ids=study.fold_ids,
                sigma=study.sigma,
                sigma_pair_indices=study.sigma_pair_indices,
                cost_grid=(0.25, 0.5, 1.0) if study.cost_grid is None else study.cost_grid,
                epsilon=0.1 if study.epsilon is None else study.epsilon,
                solver_tolerance=(
                    1e-8 if study.solver_tolerance is None else study.solver_tolerance
                ),
                max_iterations=2_000 if study.max_iterations is None else study.max_iterations,
                enforce_censoring=study.enforce_censoring,
            )
        elif study.method == "gbm":
            refinement = condis_boosting_refine(
                base,
                study.covariates,
                folds=study.folds,
                repeats=study.repeats,
                random_state=study.random_state,
                fold_ids=study.fold_ids,
                tree_grid=(50, 100, 150) if study.tree_grid is None else study.tree_grid,
                depth_grid=(1, 2, 3) if study.depth_grid is None else study.depth_grid,
                enforce_censoring=study.enforce_censoring,
            )
        elif study.method == "rf":
            refinement = condis_forest_refine(
                base,
                study.covariates,
                folds=study.folds,
                fold_ids=study.fold_ids,
                random_state=study.random_state,
                n_trees=500 if study.n_trees is None else study.n_trees,
                enforce_censoring=study.enforce_censoring,
            )
        else:  # pragma: no cover - guarded by CondiSStudy validation
            raise ValueError(f"unsupported CondiS method: {study.method!r}")
        final_imputed = refinement.refined_time
        raw_fitted = refinement.fitted_time

    if study.risk_times is not None:
        risk_times = study.risk_times
        risk_times_source: Literal["explicit", "python_default_grid"] = "explicit"
    else:
        risk_times = _default_risk_times(base.observed_time)
        risk_times_source = "python_default_grid"

    survival_comparison = condis_survival_comparison(base, risk_times=risk_times)
    refined_comparison: CondiSSurvivalComparison | None = None
    if refinement is not None and bool(np.all(final_imputed >= 0.0)):
        refined_wrapper = CondiSImputation(
            base.observed_time,
            base.status,
            final_imputed,
            _owned(final_imputed - base.observed_time),
            base.horizon,
            base.interpolation,
            base.curve,
        )
        refined_comparison = condis_survival_comparison(refined_wrapper, risk_times=risk_times)

    summary = _compute_data_summary(study, base, final_imputed)
    bounds = _compute_bound_diagnostics(base, refinement, final_imputed)
    return CondiSStudyResult(
        study=study,
        base_imputation=base,
        refinement=refinement,
        final_imputed_time=_owned(final_imputed),
        raw_fitted_time=_owned(raw_fitted),
        data_summary=summary,
        bound_diagnostics=bounds,
        survival_comparison=survival_comparison,
        refined_survival_comparison=refined_comparison,
        risk_times_source=risk_times_source,
    )


def condis_imputation_csv(result: CondiSStudyResult) -> str:
    """Export per-subject imputed times and censoring-bound flags as lossless CSV."""
    if not isinstance(result, CondiSStudyResult):
        raise TypeError("result must be a CondiSStudyResult")
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(_IMPUTATION_CSV_HEADER)
    ids = result.study.effective_subject_ids()
    base = result.base_imputation
    diag = result.bound_diagnostics
    for i in range(base.observed_time.size):
        obs = float(base.observed_time[i])
        st = int(base.status[i])
        final_val = float(result.final_imputed_time[i])
        bound_ok = (final_val == obs) if st == 1 else (final_val >= obs)
        writer.writerow(
            [
                ids[i],
                repr(obs),
                str(st),
                repr(float(base.imputed_time[i])),
                repr(float(base.remaining_time[i])),
                repr(final_val),
                repr(float(result.raw_fitted_time[i])),
                "true" if bool(diag.raw_below_censoring_mask[i]) else "false",
                "true" if bool(diag.raw_above_horizon_mask[i]) else "false",
                "true" if bool(diag.final_below_censoring_mask[i]) else "false",
                "true" if bound_ok else "false",
            ]
        )
    return buf.getvalue()


def save_condis_imputation_csv(result: CondiSStudyResult, path: str | os.PathLike[str]) -> Path:
    """Atomically write the per-subject imputed times and bounds CSV."""
    return _atomic_write(path, condis_imputation_csv(result))


def _parse_csv_bool(cell: str, name: str, row_index: int) -> bool:
    if cell == "true":
        return True
    if cell == "false":
        return False
    raise ValueError(f"invalid boolean for {name} at row {row_index}: {cell!r}")


def _parse_csv_float(cell: str, name: str, row_index: int) -> float:
    try:
        value = float(cell)
    except ValueError as exc:
        raise ValueError(f"invalid float for {name} at row {row_index}") from exc
    if not math.isfinite(value):
        raise ValueError(f"non-finite float for {name} at row {row_index}")
    return value


def read_condis_imputation_csv(text: str) -> CondiSImputationTable:
    """Parse an exported CondiS imputation CSV into an immutable table."""
    _check_text_size(text, "imputation CSV")
    rows = list(csv.reader(io.StringIO(text)))
    if len(rows) < 2:
        raise ValueError("imputation CSV must contain a header and at least one row")
    if tuple(rows[0]) != _IMPUTATION_CSV_HEADER:
        raise ValueError("imputation CSV header does not match expected columns")
    n_cols = len(_IMPUTATION_CSV_HEADER)
    ids: list[str] = []
    obs: list[float] = []
    st: list[int] = []
    base_imp: list[float] = []
    base_rem: list[float] = []
    final_imp: list[float] = []
    raw_fit: list[float] = []
    raw_below: list[bool] = []
    raw_above: list[bool] = []
    final_below: list[bool] = []
    bound_ok: list[bool] = []
    for row_index, row in enumerate(rows[1:], start=2):
        if len(row) != n_cols:
            raise ValueError(f"row {row_index} has {len(row)} columns, expected {n_cols}")
        ids.append(_printable_string(row[0], "subject_id", max_length=80))
        obs_val = _parse_csv_float(row[1], "observed_time", row_index)
        if obs_val < 0.0:
            raise ValueError(f"negative observed_time at row {row_index}")
        obs.append(obs_val)
        if row[2] not in ("0", "1"):
            raise ValueError(f"status must be '0' or '1' at row {row_index}")
        st.append(int(row[2]))
        base_imp.append(_parse_csv_float(row[3], "base_imputed_time", row_index))
        base_rem.append(_parse_csv_float(row[4], "base_remaining_time", row_index))
        final_imp.append(_parse_csv_float(row[5], "final_imputed_time", row_index))
        raw_fit.append(_parse_csv_float(row[6], "raw_fitted_time", row_index))
        raw_below.append(_parse_csv_bool(row[7], "raw_below_censoring", row_index))
        raw_above.append(_parse_csv_bool(row[8], "raw_above_horizon", row_index))
        final_below.append(_parse_csv_bool(row[9], "final_below_censoring", row_index))
        bound_ok.append(_parse_csv_bool(row[10], "censoring_bound_satisfied", row_index))
    if len(set(ids)) != len(ids):
        raise ValueError("subject_id values in imputation CSV must be unique")
    return CondiSImputationTable(
        subject_ids=tuple(ids),
        observed_time=_owned(np.asarray(obs, dtype=np.float64)),
        status=_readonly_int(np.asarray(st, dtype=np.int64)),
        base_imputed_time=_owned(np.asarray(base_imp, dtype=np.float64)),
        base_remaining_time=_owned(np.asarray(base_rem, dtype=np.float64)),
        final_imputed_time=_owned(np.asarray(final_imp, dtype=np.float64)),
        raw_fitted_time=_owned(np.asarray(raw_fit, dtype=np.float64)),
        raw_below_censoring=_readonly_bool(np.asarray(raw_below, dtype=np.bool_)),
        raw_above_horizon=_readonly_bool(np.asarray(raw_above, dtype=np.bool_)),
        final_below_censoring=_readonly_bool(np.asarray(final_below, dtype=np.bool_)),
        censoring_bound_satisfied=_readonly_bool(np.asarray(bound_ok, dtype=np.bool_)),
    )


def load_condis_imputation_csv(path: str | os.PathLike[str]) -> CondiSImputationTable:
    """Load and parse a saved CondiS imputation CSV file."""
    return read_condis_imputation_csv(_read_bounded_text(path))


def _learner_summary_dict(result: CondiSStudyResult) -> dict[str, Any]:
    ref = result.refinement
    if ref is None:
        return {"method": "base", "uses_status_as_predictor": False}
    if isinstance(ref, CondiSLinearRefinement):
        return {
            "method": "glm",
            "uses_status_as_predictor": True,
            "rank": ref.rank,
            "residual_degrees_of_freedom": ref.residual_degrees_of_freedom,
            "training_residual_rmse": ref.residual_rmse,
        }
    if isinstance(ref, CondiSRegularizedRefinement):
        return {
            "method": ref.method,
            "uses_status_as_predictor": True,
            "selected_parameter": ref.best_value,
            "best_index": ref.best_index,
            "selected_cv_mean_rmse": float(ref.mean_rmse[ref.best_index]),
            "selected_cv_sd_rmse": float(ref.sd_rmse[ref.best_index]),
            "tuning_values": ref.tuning_values.tolist(),
            "mean_rmse": ref.mean_rmse.tolist(),
        }
    if isinstance(ref, CondiSNeuralRefinement):
        return {
            "method": "ann",
            "uses_status_as_predictor": True,
            "selected_hidden_size": ref.selected_hidden_size,
            "selected_decay": ref.selected_decay,
            "selected_cv_mean_rmse": float(ref.mean_rmse[ref.best_index]),
            "selected_cv_sd_rmse": float(ref.sd_rmse[ref.best_index]),
            "optimizer_status": ref.selected_fit.status,
            "convergence_code": ref.selected_fit.convergence_code,
            "iterations": ref.selected_fit.iterations,
            "objective": ref.selected_fit.objective,
        }
    if isinstance(ref, CondiSSVMRefinement):
        return {
            "method": "svm",
            "uses_status_as_predictor": True,
            "sigma": ref.sigma,
            "best_cost": ref.best_cost,
            "selected_cv_mean_rmse": float(ref.mean_rmse[ref.best_index]),
            "selected_cv_sd_rmse": float(ref.sd_rmse[ref.best_index]),
            "final_kkt_error": ref.final_kkt_error,
            "final_duality_gap": ref.final_duality_gap,
            "final_iterations": ref.final_iterations,
            "support_vector_count": int(ref.support_indices.size),
            "standardized": ref.standardized,
        }
    if isinstance(ref, CondiSBoostingRefinement):
        return {
            "method": "gbm",
            "uses_status_as_predictor": True,
            "best_tree_count": ref.best_tree_count,
            "best_depth": ref.best_depth,
            "shrinkage": ref.shrinkage,
            "selected_cv_mean_rmse": float(ref.mean_rmse[ref.best_index]),
            "selected_cv_sd_rmse": float(ref.sd_rmse[ref.best_index]),
        }
    if isinstance(ref, CondiSForestRefinement):
        return {
            "method": "rf",
            "uses_status_as_predictor": True,
            "mtry": ref.mtry,
            "n_trees": ref.fit.n_trees,
            "nodesize": ref.fit.nodesize,
            "cv_mean_rmse": ref.mean_rmse,
            "cv_sd_rmse": ref.sd_rmse,
            "node_count": ref.fit.node_count,
        }
    raise TypeError(f"unsupported refinement type: {type(ref)!r}")  # pragma: no cover


def condis_study_report_json(result: CondiSStudyResult) -> str:
    """Render an audited version-1 JSON report for a completed ``CondiSStudyResult``."""
    if not isinstance(result, CondiSStudyResult):
        raise TypeError("result must be a CondiSStudyResult")
    study = result.study
    summary = result.data_summary
    diag = result.bound_diagnostics
    comp = result.survival_comparison
    study_sha256 = hashlib.sha256(study.to_json().encode("utf-8")).hexdigest()
    payload: dict[str, Any] = {
        "schema": _REPORT_SCHEMA,
        "version": _SCHEMA_VERSION,
        "study_sha256": study_sha256,
        "title": study.title,
        "time_unit": study.time_unit,
        "notes": list(study.notes),
        "method": study.method,
        "interpolation": study.interpolation,
        "horizon": result.base_imputation.horizon,
        "enforce_censoring": study.enforce_censoring,
        "random_state": study.random_state,
        "risk_times_source": result.risk_times_source,
        "data_summary": {
            "n_observations": summary.n_observations,
            "n_events": summary.n_events,
            "n_censored": summary.n_censored,
            "censoring_fraction": summary.censoring_fraction,
            "n_covariates": summary.n_covariates,
            "horizon": summary.horizon,
            "observed_time": {
                "min": summary.observed_time_min,
                "median": summary.observed_time_median,
                "mean": summary.observed_time_mean,
                "max": summary.observed_time_max,
            },
            "base_imputed_time": {
                "min": summary.base_imputed_time_min,
                "median": summary.base_imputed_time_median,
                "mean": summary.base_imputed_time_mean,
                "max": summary.base_imputed_time_max,
            },
            "final_imputed_time": {
                "min": summary.final_imputed_time_min,
                "median": summary.final_imputed_time_median,
                "mean": summary.final_imputed_time_mean,
                "max": summary.final_imputed_time_max,
            },
            "km_median_survival": summary.km_median_survival,
        },
        "bound_diagnostics": {
            "base_censored_below_observed_count": diag.base_censored_below_observed_count,
            "base_events_exact": diag.base_events_exact,
            "raw_below_censoring_count": diag.raw_below_censoring_count,
            "raw_above_horizon_count": diag.raw_above_horizon_count,
            "final_below_censoring_count": diag.final_below_censoring_count,
            "final_above_horizon_count": diag.final_above_horizon_count,
            "final_negative_count": diag.final_negative_count,
            "final_events_exact": diag.final_events_exact,
            "max_censoring_deficit": diag.max_censoring_deficit,
            "all_censored_bounds_satisfied": diag.all_censored_bounds_satisfied,
        },
        "learner_summary": _learner_summary_dict(result),
        "survival_comparison": {
            "risk_times": comp.risk_times.tolist(),
            "observed_at_risk": comp.observed_at_risk.tolist(),
            "base_imputed_at_risk": comp.imputed_at_risk.tolist(),
            "refined_imputed_at_risk": (
                None
                if result.refined_survival_comparison is None
                else result.refined_survival_comparison.imputed_at_risk.tolist()
            ),
            "censor_mark_count": int(comp.censor_time.size),
        },
        "scope_disclosures": [
            (
                "CondiS-X refinement fits the supplied sample using censoring status as a "
                "predictor (matching native pred_time ~ .) and is not an out-of-sample "
                "survival predictor; use fit_condis_prediction_model for leakage-free "
                "covariate-only prediction."
            ),
            (
                "The all-events imputed Kaplan-Meier curve is descriptive only and does "
                "not justify standard censoring-based confidence intervals."
            ),
            (
                "Interactive MD Anderson Shiny app layouts, upload controls, and native "
                "download formats were unobserved and are outside verified parity scope."
            ),
        ],
    }
    return json.dumps(payload, indent=2, allow_nan=False) + "\n"


def condis_study_report_html(result: CondiSStudyResult) -> str:
    """Render an audited, self-contained HTML5 report with strict HTML escaping."""
    if not isinstance(result, CondiSStudyResult):
        raise TypeError("result must be a CondiSStudyResult")
    study = result.study
    summary = result.data_summary
    diag = result.bound_diagnostics
    comp = result.survival_comparison
    learner = _learner_summary_dict(result)
    study_sha256 = hashlib.sha256(study.to_json().encode("utf-8")).hexdigest()

    def esc(value: object) -> str:
        return escape(str(value), quote=True)

    def fmt(value: float | None) -> str:
        return "not reached" if value is None else f"{value:.6g}"

    notes_html = (
        "<ul>" + "".join(f"<li>{esc(note)}</li>" for note in study.notes) + "</ul>"
        if study.notes
        else "<p>None recorded.</p>"
    )

    learner_rows = "".join(
        f"<tr><th>{esc(k)}</th><td>{esc(v)}</td></tr>" for k, v in learner.items()
    )

    risk_headers = "".join(f"<th>{esc(f'{t:g}')}</th>" for t in comp.risk_times)
    obs_risk_cells = "".join(f"<td>{int(c)}</td>" for c in comp.observed_at_risk)
    base_risk_cells = "".join(f"<td>{int(c)}</td>" for c in comp.imputed_at_risk)
    refined_risk_row = ""
    if result.refined_survival_comparison is not None:
        ref_cells = "".join(
            f"<td>{int(c)}</td>" for c in result.refined_survival_comparison.imputed_at_risk
        )
        refined_risk_row = f"<tr><th>At risk: refined imputed</th>{ref_cells}</tr>"
    elif study.method != "base":
        refined_risk_row = (
            "<tr><th>At risk: refined imputed</th>"
            f"<td colspan='{comp.risk_times.size}'>Unavailable because raw refined "
            "predictions include negative times (set enforce_censoring=True to clip).</td></tr>"
        )

    preview_limit = min(50, summary.n_observations)
    ids = study.effective_subject_ids()
    base = result.base_imputation
    preview_rows: list[str] = []
    for i in range(preview_limit):
        obs = float(base.observed_time[i])
        st = int(base.status[i])
        fin = float(result.final_imputed_time[i])
        ok = (fin == obs) if st == 1 else (fin >= obs)
        preview_rows.append(
            "<tr>"
            f"<td>{esc(ids[i])}</td>"
            f"<td>{obs:.6g}</td>"
            f"<td>{st}</td>"
            f"<td>{float(base.imputed_time[i]):.6g}</td>"
            f"<td>{float(result.raw_fitted_time[i]):.6g}</td>"
            f"<td>{fin:.6g}</td>"
            f"<td>{'yes' if ok else 'no'}</td>"
            "</tr>"
        )
    preview_note = (
        f"<p>Showing first {preview_limit} of {summary.n_observations} subjects.</p>"
        if summary.n_observations > preview_limit
        else f"<p>Showing all {summary.n_observations} subjects.</p>"
    )

    return (
        "<!doctype html>\n"
        "<html lang='en'>\n"
        "<head>\n"
        "<meta charset='utf-8'>\n"
        f"<title>{esc(study.title)}</title>\n"
        "<style>"
        "body{font-family:system-ui,-apple-system,sans-serif;max-width:960px;"
        "margin:2rem auto;padding:0 1rem;color:#1b1f23;line-height:1.5;}"
        "h1,h2{border-bottom:1px solid #d0d7de;padding-bottom:0.3rem;}"
        "table{border-collapse:collapse;width:100%;margin:1rem 0;font-size:0.92rem;}"
        "th,td{border:1px solid #d0d7de;padding:0.4rem 0.6rem;text-align:left;}"
        "th{background:#f6f8fa;}"
        ".disclosure{background:#fff8c5;border:1px solid #d4a72c;padding:0.8rem 1rem;"
        "border-radius:6px;}"
        "code{background:#f6f8fa;padding:0.1rem 0.3rem;border-radius:3px;}"
        "</style>\n"
        "</head>\n"
        "<body>\n"
        f"<h1>{esc(study.title)}</h1>\n"
        "<h2>Study Specification &amp; Provenance</h2>\n"
        "<table>"
        f"<tr><th>Method</th><td><code>{esc(study.method)}</code></td></tr>"
        f"<tr><th>Interpolation</th><td><code>{esc(study.interpolation)}</code></td></tr>"
        f"<tr><th>Horizon ({esc(study.time_unit)})</th><td>{fmt(base.horizon)}</td></tr>"
        f"<tr><th>Enforce Censoring Lower Bound</th><td>{esc(study.enforce_censoring)}</td></tr>"
        f"<tr><th>Random State</th><td>{esc(study.random_state)}</td></tr>"
        f"<tr><th>Risk Times Source</th><td><code>{esc(result.risk_times_source)}</code></td></tr>"
        f"<tr><th>Study SHA-256</th><td><code>{esc(study_sha256)}</code></td></tr>"
        "</table>\n"
        f"<h3>Study Notes</h3>{notes_html}\n"
        "<h2>Data Summary</h2>\n"
        "<table>"
        f"<tr><th>Observations</th><td>{summary.n_observations}</td>"
        f"<th>Events / Censored</th><td>{summary.n_events} / {summary.n_censored} "
        f"({summary.censoring_fraction:.1%} censored)</td></tr>"
        f"<tr><th>Covariates</th><td>{summary.n_covariates}</td>"
        f"<th>KM Median Survival ({esc(study.time_unit)})</th>"
        f"<td>{fmt(summary.km_median_survival)}</td></tr>"
        "</table>\n"
        "<table>"
        f"<tr><th>Quantity ({esc(study.time_unit)})</th>"
        "<th>Min</th><th>Median</th><th>Mean</th><th>Max</th></tr>"
        f"<tr><th>Observed time</th><td>{fmt(summary.observed_time_min)}</td>"
        f"<td>{fmt(summary.observed_time_median)}</td>"
        f"<td>{fmt(summary.observed_time_mean)}</td>"
        f"<td>{fmt(summary.observed_time_max)}</td></tr>"
        f"<tr><th>Base CondiS imputed time</th><td>{fmt(summary.base_imputed_time_min)}</td>"
        f"<td>{fmt(summary.base_imputed_time_median)}</td>"
        f"<td>{fmt(summary.base_imputed_time_mean)}</td>"
        f"<td>{fmt(summary.base_imputed_time_max)}</td></tr>"
        f"<tr><th>Final imputed time</th><td>{fmt(summary.final_imputed_time_min)}</td>"
        f"<td>{fmt(summary.final_imputed_time_median)}</td>"
        f"<td>{fmt(summary.final_imputed_time_mean)}</td>"
        f"<td>{fmt(summary.final_imputed_time_max)}</td></tr>"
        "</table>\n"
        "<h2>Censoring-Bound Diagnostics</h2>\n"
        "<table>"
        f"<tr><th>Base events preserved exactly</th><td>{esc(diag.base_events_exact)}</td></tr>"
        "<tr><th>Base censored times below observed</th>"
        f"<td>{diag.base_censored_below_observed_count}</td></tr>"
        f"<tr><th>Raw learner censored predictions below observed</th>"
        f"<td>{diag.raw_below_censoring_count}</td></tr>"
        f"<tr><th>Raw learner censored predictions above horizon</th>"
        f"<td>{diag.raw_above_horizon_count}</td></tr>"
        f"<tr><th>Final events preserved exactly</th><td>{esc(diag.final_events_exact)}</td></tr>"
        f"<tr><th>Final censored times below observed</th>"
        f"<td>{diag.final_below_censoring_count}</td></tr>"
        f"<tr><th>Final censored times above horizon</th>"
        f"<td>{diag.final_above_horizon_count}</td></tr>"
        f"<tr><th>Final negative times</th><td>{diag.final_negative_count}</td></tr>"
        f"<tr><th>Max censoring deficit ({esc(study.time_unit)})</th>"
        f"<td>{fmt(diag.max_censoring_deficit)}</td></tr>"
        f"<tr><th>All censoring bounds satisfied</th>"
        f"<td>{esc(diag.all_censored_bounds_satisfied)}</td></tr>"
        "</table>\n"
        "<h2>Learner Diagnostics</h2>\n"
        f"<table>{learner_rows}</table>\n"
        "<h2>Survival Comparison Risk Table</h2>\n"
        f"<table><tr><th>Risk time ({esc(study.time_unit)})</th>{risk_headers}</tr>"
        f"<tr><th>At risk: censored (observed)</th>{obs_risk_cells}</tr>"
        f"<tr><th>At risk: base CondiS imputed</th>{base_risk_cells}</tr>"
        f"{refined_risk_row}</table>\n"
        "<h2>Subject Imputation Preview</h2>\n"
        f"{preview_note}\n"
        "<table><tr><th>Subject</th><th>Observed</th><th>Status</th>"
        "<th>Base Imputed</th><th>Raw Fitted</th><th>Final Imputed</th>"
        "<th>Bound Satisfied</th></tr>" + "".join(preview_rows) + "</table>\n"
        "<h2>Methodological &amp; Scope Disclosures</h2>\n"
        "<div class='disclosure'><ul>"
        "<li>CondiS-X refinement includes censoring status as a predictor (matching native "
        "<code>pred_time ~ .</code>) and refines the supplied sample only. Use "
        "<code>fit_condis_prediction_model</code> and "
        "<code>evaluate_condis_prediction_split</code> "
        "for leakage-free, covariate-only downstream survival prediction.</li>"
        "<li>The all-events imputed Kaplan-Meier curve is descriptive; treating imputed "
        "times as observed failures does not justify standard censoring-based confidence "
        "intervals.</li>"
        "<li>Interactive MD Anderson Shiny app reactive layouts, upload widgets, and native "
        "download formats remain uninspected and outside verified parity scope.</li>"
        "</ul></div>\n"
        "</body>\n"
        "</html>\n"
    )


def save_condis_study_report_json(result: CondiSStudyResult, path: str | os.PathLike[str]) -> Path:
    """Atomically write the audited JSON study report."""
    return _atomic_write(path, condis_study_report_json(result))


def save_condis_study_report_html(result: CondiSStudyResult, path: str | os.PathLike[str]) -> Path:
    """Atomically write the audited self-contained HTML study report."""
    return _atomic_write(path, condis_study_report_html(result))


# ---------------------------------------------------------------------------
# Leakage-free downstream survival-time regression prediction workflow
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _LinearPredictionPayload:
    x_scale: FloatArray
    x_center: FloatArray
    x_contrast: FloatArray
    active: NDArray[np.bool_]
    coefficients: FloatArray
    time_scale: float
    rank: int


@dataclass(frozen=True)
class _RegularizedPredictionPayload:
    train_x: FloatArray
    train_y: FloatArray
    alpha: float
    selected_lambda: float
    max_sweeps: int


@dataclass(frozen=True)
class _KNNPredictionPayload:
    train_x: FloatArray
    train_y: FloatArray
    selected_k: int


@dataclass(frozen=True)
class _NeuralPredictionPayload:
    fit: CondiSNeuralFit


@dataclass(frozen=True)
class _SVMPredictionPayload:
    support_vectors: FloatArray
    support_dual_coefficients: FloatArray
    intercept: float
    sigma: float
    response_center: float
    response_scale: float
    predictor_magnitude: FloatArray
    predictor_center: FloatArray
    predictor_scale: FloatArray
    standardized: bool
    best_cost: float
    kkt_error: float
    duality_gap: float


@dataclass(frozen=True)
class _BoostingPredictionPayload:
    trees: tuple[_BoostTree, ...]
    initial_mean: float
    shrinkage: float
    best_tree_count: int
    best_depth: int


@dataclass(frozen=True)
class _ForestPredictionPayload:
    fit: CondiSForestFit
    mtry: int


_PredictionPayload = (
    _LinearPredictionPayload
    | _RegularizedPredictionPayload
    | _KNNPredictionPayload
    | _NeuralPredictionPayload
    | _SVMPredictionPayload
    | _BoostingPredictionPayload
    | _ForestPredictionPayload
)


@dataclass(frozen=True)
class CondiSPredictionModel:
    """Leakage-free covariate-only downstream survival-time regression model.

    Base CondiS imputation, optional covariate standardization, hyperparameter
    tuning, and the training censoring-survival curve ``G_train(t)`` are all
    fitted strictly on the training split. Censoring status and target-derived
    features (such as ``pred_time_2``) are never included as predictors.
    """

    method: CondiSLearnerMethod
    training_imputation: CondiSImputation
    censoring_curve: ExploratorySurvival
    n_train: int
    n_covariates: int
    covariate_names: tuple[str, ...]
    standardize_covariates: bool
    feature_mean: FloatArray
    feature_scale: FloatArray
    horizon: float
    interpolation: Literal["linear", "step"]
    status_excluded: bool
    selected_hyperparameters: tuple[tuple[str, float | int], ...]
    cv_mean_rmse: FloatArray | None
    cv_sd_rmse: FloatArray | None
    selected_cv_rmse: float | None
    training_residual_rmse: float
    random_state: int | None
    _payload: _PredictionPayload


@dataclass(frozen=True)
class CondiSPredictionEvaluation:
    """Held-out evaluation of a leakage-free CondiS downstream prediction split."""

    model: CondiSPredictionModel
    train_indices: NDArray[np.int64]
    test_indices: NDArray[np.int64]
    test_observed_time: FloatArray
    test_status: NDArray[np.int64]
    predicted_time: FloatArray
    n_train: int
    n_test: int
    test_event_count: int
    test_censored_count: int
    event_mae: float | None
    event_rmse: float | None
    ipcw_horizon: float
    ipcw_min_censoring_survival: float
    ipcw_eligible_events: int
    ipcw_excluded_events: int
    ipcw_weight_sum: float
    ipcw_mae: float | None
    ipcw_rmse: float | None
    censored_below_observed_count: int
    censored_hinge_mae: float | None
    concordance_index: float | None
    comparable_pairs: int
    clip_nonnegative: bool
    train_test_disjoint: bool
    imputation_fitted_on_train_only: bool
    censoring_weights_fitted_on_train_only: bool
    status_excluded_from_predictors: bool


def _fit_training_standardization(
    x: FloatArray, standardize: bool
) -> tuple[FloatArray, FloatArray, FloatArray]:
    p = x.shape[1]
    if not standardize:
        return (
            x.copy(),
            _owned(np.zeros(p, dtype=np.float64)),
            _owned(np.ones(p, dtype=np.float64)),
        )
    magnitude = np.max(np.abs(x), axis=0)
    safe_mag = np.where(magnitude > 0.0, magnitude, 1.0)
    scaled = x / safe_mag
    mean_scaled = np.mean(scaled, axis=0)
    centered = scaled - mean_scaled
    if x.shape[0] > 1:
        sd_scaled = np.sqrt(np.sum(centered * centered, axis=0) / (x.shape[0] - 1))
    else:
        sd_scaled = np.zeros(p, dtype=np.float64)
    feature_mean = mean_scaled * safe_mag
    feature_scale = np.where(sd_scaled > 0.0, sd_scaled * safe_mag, 1.0)
    z = np.where(sd_scaled > 0.0, centered / np.where(sd_scaled > 0.0, sd_scaled, 1.0), 0.0)
    if not np.isfinite(z).all():
        raise ArithmeticError("standardized training covariates are not finite")
    return z, _owned(feature_mean), _owned(feature_scale)


def _apply_standardization(
    x: FloatArray, standardize: bool, feature_mean: FloatArray, feature_scale: FloatArray
) -> FloatArray:
    if not standardize:
        return x.copy()
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        z = (x - feature_mean) / feature_scale
    if not np.isfinite(z).all():
        raise ArithmeticError("standardized prediction covariates are not finite")
    return z


def _predict_from_payload(payload: _PredictionPayload, x_std: FloatArray) -> FloatArray:
    if isinstance(payload, _LinearPredictionPayload):
        z = np.zeros_like(x_std)
        active = payload.active
        if np.any(active):
            z[:, active] = (
                x_std[:, active] / payload.x_scale[active] - payload.x_center[active]
            ) / payload.x_contrast[active]
        design = np.column_stack((np.ones(x_std.shape[0], dtype=np.float64), z))
        with np.errstate(over="ignore", under="ignore"):
            pred = (design @ payload.coefficients) * payload.time_scale
        if not np.isfinite(pred).all():
            raise ArithmeticError("linear prediction cannot be represented in these time units")
        return pred
    if isinstance(payload, _RegularizedPredictionPayload):
        pred = _glmnet_path_predict(
            payload.train_x,
            payload.train_y,
            x_std,
            np.asarray([payload.selected_lambda], dtype=np.float64),
            payload.alpha,
            payload.max_sweeps,
        )[:, 0]
        if not np.isfinite(pred).all():
            raise ArithmeticError("regularized prediction produced non-finite values")
        return pred
    if isinstance(payload, _KNNPredictionPayload):
        pred = _knn_predict(payload.train_x, payload.train_y, x_std, payload.selected_k)
        if not np.isfinite(pred).all():
            raise ArithmeticError("kNN prediction produced non-finite values")
        return pred
    if isinstance(payload, _NeuralPredictionPayload):
        pred = _predict_with_weights(x_std, payload.fit.weights, payload.fit.hidden_size)
        if not np.isfinite(pred).all():
            raise ArithmeticError("neural prediction produced non-finite values")
        return pred
    if isinstance(payload, _SVMPredictionPayload):
        if payload.standardized:
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                z_new = (
                    x_std / payload.predictor_magnitude - payload.predictor_center
                ) / payload.predictor_scale
            if not np.isfinite(z_new).all():
                raise ArithmeticError("standardized SVM prediction covariates are not finite")
        else:
            z_new = x_std
        kernel = _rbf_kernel(z_new, payload.support_vectors, payload.sigma)
        raw = kernel @ payload.support_dual_coefficients + payload.intercept
        pred = payload.response_center + payload.response_scale * raw
        if not np.isfinite(pred).all():
            raise ArithmeticError("SVM prediction produced non-finite values")
        return pred
    if isinstance(payload, _BoostingPredictionPayload):
        pred = _predict_path_prefix(
            x_std, payload.trees, payload.best_tree_count, payload.initial_mean
        )
        if not np.isfinite(pred).all():
            raise ArithmeticError("boosting prediction produced non-finite values")
        return pred
    if isinstance(payload, _ForestPredictionPayload):
        return predict_condis_forest(payload.fit, x_std)
    raise TypeError(f"unsupported prediction payload: {type(payload)!r}")  # pragma: no cover


def fit_condis_prediction_model(
    time: ArrayLike,
    status: ArrayLike,
    covariates: ArrayLike,
    *,
    method: CondiSLearnerMethod = "svm",
    horizon: float | None = None,
    interpolation: Literal["linear", "step"] = "linear",
    standardize_covariates: bool = False,
    folds: int = 10,
    repeats: int = 1,
    random_state: int | None = 0,
    fold_ids: ArrayLike | None = None,
    lambda_grid: ArrayLike | None = None,
    neighbor_grid: ArrayLike | None = None,
    sigma: float | None = None,
    sigma_pair_indices: ArrayLike | None = None,
    cost_grid: ArrayLike = (0.25, 0.5, 1.0),
    epsilon: float = 0.1,
    solver_tolerance: float = 1e-8,
    max_iterations: int | None = None,
    tree_grid: ArrayLike = (50, 100, 150),
    depth_grid: ArrayLike = (1, 2, 3),
    n_trees: int = 500,
    covariate_names: Sequence[str] = (),
) -> CondiSPredictionModel:
    """Fit a leakage-free covariate-only survival-time regression model.

    Base CondiS imputation is fitted strictly on the supplied training
    ``(time, status)`` vectors, and the downstream regression learner is fitted
    strictly on ``covariates`` without censoring status or target-derived
    columns.
    """
    if method not in _LEARNER_METHODS:
        raise ValueError(f"method must be one of {_LEARNER_METHODS}")
    _strict_bool(standardize_covariates, "standardize_covariates")
    t = _as_float_array(time, "time")
    d = _as_int_array(status, "status")
    x = _as_float_array(covariates, "covariates")
    if t.ndim != 1 or t.size < 2 or t.size > 1_000_000 or d.shape != t.shape:
        raise ValueError("time and status must be matching 1D vectors of length 2..1000000")
    if np.any(t < 0.0) or np.any((d != 0) & (d != 1)):
        raise ValueError("time must be nonnegative and status must be 0 or 1")
    n = int(t.size)
    if x.ndim != 2 or x.shape[0] != n or not 1 <= x.shape[1] <= 500 or x.size > 2_000_000:
        raise ValueError("covariates must have n rows, 1..500 columns, and <=2 million cells")
    p = int(x.shape[1])
    cov_names = _unique_names(covariate_names, "covariate_names", expected_length=p)
    if not cov_names:
        cov_names = tuple(f"x{j}" for j in range(p))

    if random_state is not None:
        random_state = _strict_int(random_state, "random_state", 0, int(np.iinfo(np.uint32).max))

    base = condis_impute(t, d, horizon=horizon, interpolation=interpolation)
    censoring_curve = exploratory_survival(t, 1 - d)
    y = base.imputed_time
    x_fit, feature_mean, feature_scale = _fit_training_standardization(x, standardize_covariates)

    payload: _PredictionPayload
    selected_hyperparameters: tuple[tuple[str, float | int], ...]
    cv_mean_rmse: FloatArray | None = None
    cv_sd_rmse: FloatArray | None = None
    selected_cv_rmse: float | None = None

    if method == "glm":
        col_scale = np.abs(x_fit).max(axis=0)
        safe_scale = np.where(col_scale > 0.0, col_scale, 1.0)
        normalized = x_fit / safe_scale
        col_center = normalized.mean(axis=0)
        normalized = normalized - col_center
        col_contrast = np.abs(normalized).max(axis=0)
        active = (col_scale > 0.0) & (col_contrast > 0.0)
        safe_contrast = np.where(col_contrast > 0.0, col_contrast, 1.0)
        normalized = np.where(active, normalized / safe_contrast, 0.0)
        design = np.column_stack((np.ones(n, dtype=np.float64), normalized))
        time_scale = float(y.max()) or 1.0
        target = y / time_scale
        coefficients, _, rank, _ = np.linalg.lstsq(design, target, rcond=None)
        payload = _LinearPredictionPayload(
            x_scale=_owned(safe_scale),
            x_center=_owned(col_center),
            x_contrast=_owned(safe_contrast),
            active=_readonly_bool(active),
            coefficients=_owned(coefficients),
            time_scale=time_scale,
            rank=int(rank),
        )
        selected_hyperparameters = (("rank", int(rank)),)

    elif method in ("ridge", "lasso", "knn"):
        fold_count = min(_strict_int(folds, "folds", 2, 100), n)
        rep_count = _strict_int(repeats, "repeats", 1, 10)
        assignments = _make_folds(n, y, fold_count, rep_count, random_state, fold_ids)
        if method == "knn":
            if lambda_grid is not None:
                raise ValueError("lambda_grid applies only to ridge and lasso")
            raw_grid = np.asarray([5, 7, 9] if neighbor_grid is None else neighbor_grid)
            if (
                np.iscomplexobj(raw_grid)
                or raw_grid.ndim != 1
                or raw_grid.size == 0
                or raw_grid.dtype.kind not in "iu"
                or np.any(raw_grid < 1)
                or np.any(raw_grid >= 1000)
                or raw_grid.size > 100
            ):
                raise ValueError("neighbor_grid must contain 1..100 integers in [1, 999]")
            tuning = np.unique(raw_grid.astype(np.int64))[::-1].astype(np.float64)
            if n * n * rep_count * tuning.size * p > 100_000_000:
                raise ValueError("kNN cross-validation exceeds bounded distance-work budget")
            scores = np.empty((rep_count, fold_count, tuning.size), dtype=np.float64)
            for rep in range(rep_count):
                for fold in range(fold_count):
                    test_mask = assignments[rep] == fold
                    train_mask = ~test_mask
                    for j, k_val in enumerate(tuning):
                        pred_cv = _knn_predict(
                            x_fit[train_mask], y[train_mask], x_fit[test_mask], int(k_val)
                        )
                        scores[rep, fold, j] = _stable_rmse(y[test_mask], pred_cv)
            flat = scores.reshape((-1, tuning.size))
            mean_rmse = flat.mean(axis=0)
            sd_rmse = flat.std(axis=0, ddof=1) if flat.shape[0] > 1 else np.zeros(tuning.size)
            best = int(np.argmin(mean_rmse))
            selected_k = int(tuning[best])
            payload = _KNNPredictionPayload(
                train_x=_owned(x_fit), train_y=_owned(y), selected_k=selected_k
            )
            selected_hyperparameters = (("k", selected_k),)
            cv_mean_rmse = _owned(mean_rmse)
            cv_sd_rmse = _owned(sd_rmse)
            selected_cv_rmse = float(mean_rmse[best])
        else:
            if neighbor_grid is not None:
                raise ValueError("neighbor_grid applies only to knn")
            raw_lam = np.asarray(
                np.linspace(0.01, 10.0, 10) if lambda_grid is None else lambda_grid
            )
            if (
                np.iscomplexobj(raw_lam)
                or raw_lam.ndim != 1
                or raw_lam.size == 0
                or raw_lam.dtype.kind not in "fiu"
            ):
                raise ValueError("lambda_grid must contain 1..100 finite positive values")
            tuning = np.unique(raw_lam.astype(np.float64))[::-1]
            if tuning.size > 100 or not np.isfinite(tuning).all() or np.any(tuning <= 0.0):
                raise ValueError("lambda_grid must contain 1..100 finite positive values")
            work = n * p * fold_count * rep_count * 100
            if work > 250_000_000:
                raise ValueError("regularized regression exceeds bounded path-work budget")
            max_sweeps = max(
                1, min(1_000, 250_000_000 // (n * p * 100 * (fold_count * rep_count + 1)))
            )
            alpha = 0.0 if method == "ridge" else 1.0
            scores = np.empty((rep_count, fold_count, tuning.size), dtype=np.float64)
            for rep in range(rep_count):
                for fold in range(fold_count):
                    test_mask = assignments[rep] == fold
                    train_mask = ~test_mask
                    pred_cv = _glmnet_path_predict(
                        x_fit[train_mask],
                        y[train_mask],
                        x_fit[test_mask],
                        tuning,
                        alpha,
                        max_sweeps,
                    )
                    for j in range(tuning.size):
                        scores[rep, fold, j] = _stable_rmse(y[test_mask], pred_cv[:, j])
            flat = scores.reshape((-1, tuning.size))
            mean_rmse = flat.mean(axis=0)
            sd_rmse = flat.std(axis=0, ddof=1) if flat.shape[0] > 1 else np.zeros(tuning.size)
            best = int(np.argmin(mean_rmse))
            selected_lambda = float(tuning[best])
            payload = _RegularizedPredictionPayload(
                train_x=_owned(x_fit),
                train_y=_owned(y),
                alpha=alpha,
                selected_lambda=selected_lambda,
                max_sweeps=max_sweeps,
            )
            selected_hyperparameters = (("lambda", selected_lambda), ("alpha", alpha))
            cv_mean_rmse = _owned(mean_rmse)
            cv_sd_rmse = _owned(sd_rmse)
            selected_cv_rmse = float(mean_rmse[best])

    elif method == "ann":
        if n > 2_000:
            raise ValueError("neural prediction is limited to 2000 training rows")
        if repeats != 1:
            raise ValueError("ann prediction supports only repeats=1")
        max_iter = (
            100
            if max_iterations is None
            else _strict_int(max_iterations, "max_iterations", 0, 10_000)
        )
        fold_count = min(_strict_int(folds, "folds", 2, 100), n)
        assignments_1d = _make_folds(n, y, fold_count, 1, random_state, fold_ids)[0]
        candidates = [(int(s), float(dec)) for s in _GRID_SIZE for dec in _GRID_DECAY]
        expected_w = [(p + 1) * s + s + 1 for s, _ in candidates]
        if max(expected_w) > 1_000:
            raise ValueError("size-5 candidate exceeds the 1000-weight limit")
        rng = np.random.default_rng(random_state)
        ann_scores = np.empty((fold_count, len(candidates)), dtype=np.float64)
        for fold in range(fold_count):
            test_mask = assignments_1d == fold
            train_mask = ~test_mask
            for j, (size, decay) in enumerate(candidates):
                start = rng.uniform(-0.7, 0.7, expected_w[j])
                fold_fit = fit_condis_neural(
                    x_fit[train_mask],
                    y[train_mask],
                    hidden_size=size,
                    decay=decay,
                    initial_weights=start,
                    random_state=0,
                    max_iterations=max_iter,
                )
                pred_cv = _predict_with_weights(x_fit[test_mask], fold_fit.weights, size)
                ann_scores[fold, j] = _stable_rmse(y[test_mask], pred_cv)
        mean_rmse = ann_scores.mean(axis=0)
        sd_rmse = ann_scores.std(axis=0, ddof=1) if fold_count > 1 else np.zeros(len(candidates))
        best = int(np.argmin(mean_rmse))
        best_size, best_decay = candidates[best]
        full_start = rng.uniform(-0.7, 0.7, expected_w[best])
        selected_fit = fit_condis_neural(
            x_fit,
            y,
            hidden_size=best_size,
            decay=best_decay,
            initial_weights=full_start,
            random_state=0,
            max_iterations=max_iter,
        )
        payload = _NeuralPredictionPayload(fit=selected_fit)
        selected_hyperparameters = (("hidden_size", best_size), ("decay", best_decay))
        cv_mean_rmse = _owned(mean_rmse)
        cv_sd_rmse = _owned(sd_rmse)
        selected_cv_rmse = float(mean_rmse[best])

    elif method == "svm":
        if n < 3:
            raise ValueError("SVM prediction requires at least 3 training observations")
        if n * n > 1_000_000:
            raise ValueError("SVM training data exceed the one-million-cell kernel budget")
        if sigma is not None and sigma_pair_indices is not None:
            raise ValueError("provide sigma or sigma_pair_indices, not both")
        max_iter = (
            2_000
            if max_iterations is None
            else _strict_int(max_iterations, "max_iterations", 1, 20_000)
        )
        eps = scalar(epsilon, "epsilon")
        tol = scalar(solver_tolerance, "solver_tolerance")
        if eps <= 0.0:
            raise ValueError("epsilon must be positive")
        if not 1e-12 <= tol <= 1e-2:
            raise ValueError("solver_tolerance must lie in [1e-12, 1e-2]")
        raw_costs = _as_float_array(cost_grid, "cost_grid")
        if raw_costs.ndim != 1 or not 1 <= raw_costs.size <= 20 or np.any(raw_costs <= 0.0):
            raise ValueError("cost_grid must contain 1..20 finite positive values")
        costs = np.unique(raw_costs)
        fold_count = min(_strict_int(folds, "folds", 2, 100), n)
        rep_count = _strict_int(repeats, "repeats", 1, 10)
        assignments = _make_folds(n, y, fold_count, rep_count, random_state, fold_ids)
        for rep in range(rep_count):
            for fold in range(fold_count):
                if int(np.count_nonzero(assignments[rep] != fold)) < 2:
                    raise ValueError("each SVM CV training fold must contain at least 2 rows")
        if sigma is None:
            pairs = _pairs(n, sigma_pair_indices, random_state)
            sigma_value = _estimate_sigma(x_fit, pairs)
        else:
            sigma_value = _strict_float(sigma, "sigma")
            if sigma_value <= 0.0:
                raise ValueError("sigma must be positive")
        svm_scores = np.empty((rep_count, fold_count, costs.size), dtype=np.float64)
        for rep in range(rep_count):
            for fold in range(fold_count):
                test_mask = assignments[rep] == fold
                train_mask = ~test_mask
                for j, cost in enumerate(costs):
                    fit_cv = _fit_predict(
                        x_fit[train_mask],
                        y[train_mask],
                        x_fit[test_mask],
                        float(cost),
                        sigma_value,
                        eps,
                        tol,
                        max_iter,
                    )
                    svm_scores[rep, fold, j] = _stable_rmse(y[test_mask], fit_cv.prediction)
        flat = svm_scores.reshape((-1, costs.size))
        mean_rmse = flat.mean(axis=0)
        sd_rmse = flat.std(axis=0, ddof=1) if flat.shape[0] > 1 else np.zeros(costs.size)
        best = int(np.argmin(mean_rmse))
        best_cost = float(costs[best])
        final = _fit_predict(x_fit, y, x_fit, best_cost, sigma_value, eps, tol, max_iter)
        if final.standardized:
            xs_train = (
                x_fit / final.predictor_magnitude - final.predictor_center
            ) / final.predictor_scale
        else:
            xs_train = x_fit
        payload = _SVMPredictionPayload(
            support_vectors=_owned(xs_train[final.support_indices]),
            support_dual_coefficients=_owned(final.dual_coefficients[final.support_indices]),
            intercept=final.intercept,
            sigma=sigma_value,
            response_center=final.response_center,
            response_scale=final.response_scale,
            predictor_magnitude=_owned(final.predictor_magnitude),
            predictor_center=_owned(final.predictor_center),
            predictor_scale=_owned(final.predictor_scale),
            standardized=final.standardized,
            best_cost=best_cost,
            kkt_error=final.kkt_error,
            duality_gap=final.duality_gap,
        )
        selected_hyperparameters = (("cost", best_cost), ("sigma", sigma_value))
        cv_mean_rmse = _owned(mean_rmse)
        cv_sd_rmse = _owned(sd_rmse)
        selected_cv_rmse = float(mean_rmse[best])

    elif method == "gbm":
        trees = _as_int_array(tree_grid, "tree_grid")
        depths = _as_int_array(depth_grid, "depth_grid")
        if (
            trees.ndim != 1
            or not 1 <= trees.size <= 10
            or np.any(trees < 1)
            or np.any(trees > 150)
            or np.any(np.diff(trees) <= 0)
        ):
            raise ValueError("tree_grid must be 1..10 strictly increasing integers in [1, 150]")
        if (
            depths.ndim != 1
            or not 1 <= depths.size <= 10
            or np.any(depths < 1)
            or np.any(depths > 3)
            or np.any(np.diff(depths) <= 0)
        ):
            raise ValueError("depth_grid must be 1..10 strictly increasing integers in [1, 3]")
        fold_count = min(_strict_int(folds, "folds", 2, 100), n)
        rep_count = _strict_int(repeats, "repeats", 1, 10)
        assignments = _make_folds(n, y, fold_count, rep_count, random_state, fold_ids)
        for rep in range(rep_count):
            for fold in range(fold_count):
                if int(np.count_nonzero(assignments[rep] != fold)) * 0.5 <= 21:
                    raise ValueError("each boosting CV training fold must contain at least 43 rows")
        rng = np.random.default_rng(random_state)
        score_grid = [(int(nt), int(dp)) for nt in trees for dp in depths]
        gbm_scores = np.empty((rep_count, fold_count, len(score_grid)), dtype=np.float64)
        max_trees = int(np.max(trees))
        for rep in range(rep_count):
            for fold in range(fold_count):
                test_mask = assignments[rep] == fold
                train_mask = ~test_mask
                for dp in depths:
                    fitted_trees, _, initial = _fit_boosted_path(
                        x_fit[train_mask], y[train_mask], rng, n_trees=max_trees, depth=int(dp)
                    )
                    for idx, (nt, grid_dp) in enumerate(score_grid):
                        if grid_dp != int(dp):
                            continue
                        pred_cv = _predict_path_prefix(
                            x_fit[test_mask], fitted_trees, nt, float(initial[0])
                        )
                        gbm_scores[rep, fold, idx] = _stable_rmse(y[test_mask], pred_cv)
        flat = gbm_scores.reshape((-1, len(score_grid)))
        mean_rmse = flat.mean(axis=0)
        sd_rmse = flat.std(axis=0, ddof=1) if flat.shape[0] > 1 else np.zeros(len(score_grid))
        best = int(np.argmin(mean_rmse))
        best_count, best_depth = score_grid[best]
        final_trees, _, initial_array = _fit_boosted_path(
            x_fit, y, rng, n_trees=best_count, depth=best_depth
        )
        payload = _BoostingPredictionPayload(
            trees=final_trees,
            initial_mean=float(initial_array[0]),
            shrinkage=0.1,
            best_tree_count=best_count,
            best_depth=best_depth,
        )
        selected_hyperparameters = (("n_trees", best_count), ("depth", best_depth))
        cv_mean_rmse = _owned(mean_rmse)
        cv_sd_rmse = _owned(sd_rmse)
        selected_cv_rmse = float(mean_rmse[best])

    elif method == "rf":
        if repeats != 1:
            raise ValueError("rf prediction supports only repeats=1")
        if n > 5_000 or p > 100:
            raise ValueError("rf prediction is limited to 5000 rows and 100 covariates")
        tree_count = _strict_int(n_trees, "n_trees", 1, 2_000)
        fold_count = min(_strict_int(folds, "folds", 2, 100), n)
        assignments_1d = _make_folds(n, y, fold_count, 1, random_state, fold_ids)[0]
        mtry = min(p, max(1, int(np.rint(np.sqrt(p)))))
        rng = np.random.default_rng(random_state)
        seed_max = int(np.iinfo(np.int32).max)
        rf_scores = np.empty(fold_count, dtype=np.float64)
        for fold in range(fold_count):
            test_mask = assignments_1d == fold
            train_mask = ~test_mask
            seed = int(rng.integers(0, seed_max))
            fold_forest = fit_condis_forest(
                x_fit[train_mask],
                y[train_mask],
                n_trees=tree_count,
                mtry=mtry,
                nodesize=5,
                random_state=seed,
            )
            pred_cv = predict_condis_forest(fold_forest, x_fit[test_mask])
            rf_scores[fold] = _stable_rmse(y[test_mask], pred_cv)
        full_seed = int(rng.integers(0, seed_max))
        full_forest = fit_condis_forest(
            x_fit, y, n_trees=tree_count, mtry=mtry, nodesize=5, random_state=full_seed
        )
        mean_val = float(rf_scores.mean())
        sd_val = float(rf_scores.std(ddof=1)) if fold_count > 1 else 0.0
        payload = _ForestPredictionPayload(fit=full_forest, mtry=mtry)
        selected_hyperparameters = (("mtry", mtry), ("n_trees", tree_count))
        cv_mean_rmse = _owned(np.array([mean_val], dtype=np.float64))
        cv_sd_rmse = _owned(np.array([sd_val], dtype=np.float64))
        selected_cv_rmse = mean_val

    else:  # pragma: no cover - guarded by _LEARNER_METHODS check
        raise ValueError(f"unsupported prediction method: {method!r}")

    train_pred = _predict_from_payload(payload, x_fit)
    training_rmse = _stable_rmse(y, train_pred)
    return CondiSPredictionModel(
        method=method,
        training_imputation=base,
        censoring_curve=censoring_curve,
        n_train=n,
        n_covariates=p,
        covariate_names=cov_names,
        standardize_covariates=standardize_covariates,
        feature_mean=feature_mean,
        feature_scale=feature_scale,
        horizon=base.horizon,
        interpolation=interpolation,
        status_excluded=True,
        selected_hyperparameters=selected_hyperparameters,
        cv_mean_rmse=cv_mean_rmse,
        cv_sd_rmse=cv_sd_rmse,
        selected_cv_rmse=selected_cv_rmse,
        training_residual_rmse=training_rmse,
        random_state=random_state,
        _payload=payload,
    )


def predict_condis_survival_time(
    model: CondiSPredictionModel,
    covariates: ArrayLike,
    *,
    clip_nonnegative: bool = False,
) -> FloatArray:
    """Predict survival times for new subjects from covariates alone."""
    if not isinstance(model, CondiSPredictionModel):
        raise TypeError("model must be a CondiSPredictionModel")
    _strict_bool(clip_nonnegative, "clip_nonnegative")
    x = _as_float_array(covariates, "covariates")
    if x.ndim != 2 or x.shape[0] < 1 or x.shape[1] != model.n_covariates or x.size > 2_000_000:
        raise ValueError(
            f"covariates must be a 2D matrix with {model.n_covariates} columns "
            "and <=2 million cells"
        )
    x_std = _apply_standardization(
        x, model.standardize_covariates, model.feature_mean, model.feature_scale
    )
    predicted = _predict_from_payload(model._payload, x_std)
    if clip_nonnegative:
        predicted = np.maximum(predicted, 0.0)
    return _owned(predicted)


def evaluate_condis_prediction_split(
    time: ArrayLike,
    status: ArrayLike,
    covariates: ArrayLike,
    *,
    method: CondiSLearnerMethod = "svm",
    test_fraction: float = 0.25,
    train_indices: ArrayLike | None = None,
    test_indices: ArrayLike | None = None,
    random_state: int | None = 0,
    horizon: float | None = None,
    interpolation: Literal["linear", "step"] = "linear",
    standardize_covariates: bool = False,
    clip_nonnegative: bool = False,
    ipcw_horizon: float | None = None,
    min_censoring_survival: float = 0.05,
    folds: int = 10,
    repeats: int = 1,
    fold_ids: ArrayLike | None = None,
    lambda_grid: ArrayLike | None = None,
    neighbor_grid: ArrayLike | None = None,
    sigma: float | None = None,
    sigma_pair_indices: ArrayLike | None = None,
    cost_grid: ArrayLike = (0.25, 0.5, 1.0),
    epsilon: float = 0.1,
    solver_tolerance: float = 1e-8,
    max_iterations: int | None = None,
    tree_grid: ArrayLike = (50, 100, 150),
    depth_grid: ArrayLike = (1, 2, 3),
    n_trees: int = 500,
    covariate_names: Sequence[str] = (),
) -> CondiSPredictionEvaluation:
    """Evaluate leakage-free CondiS downstream prediction on a disjoint train/test split.

    Base CondiS imputation, optional covariate standardization, hyperparameter
    tuning, and the IPCW censoring survival curve ``G_train(t)`` are all fitted
    strictly on ``train_indices``. Held-out observations never enter imputation
    or model fitting.
    """
    t = _as_float_array(time, "time")
    d = _as_int_array(status, "status")
    x = _as_float_array(covariates, "covariates")
    if t.ndim != 1 or t.size < 3 or t.size > 1_000_000 or d.shape != t.shape:
        raise ValueError("time and status must be matching 1D vectors of length 3..1000000")
    if np.any(t < 0.0) or np.any((d != 0) & (d != 1)):
        raise ValueError("time must be nonnegative and status must be 0 or 1")
    n = int(t.size)
    if x.ndim != 2 or x.shape[0] != n or not 1 <= x.shape[1] <= 500 or x.size > 2_000_000:
        raise ValueError("covariates must have n rows, 1..500 columns, and <=2 million cells")

    min_surv = _strict_float(min_censoring_survival, "min_censoring_survival")
    if not 0.0 < min_surv <= 1.0:
        raise ValueError("min_censoring_survival must lie in (0, 1]")
    _strict_bool(clip_nonnegative, "clip_nonnegative")

    if (train_indices is None) != (test_indices is None):
        raise ValueError("provide both train_indices and test_indices, or neither")

    if train_indices is not None and test_indices is not None:
        tr_idx = _as_int_array(train_indices, "train_indices")
        te_idx = _as_int_array(test_indices, "test_indices")
        if tr_idx.ndim != 1 or te_idx.ndim != 1 or tr_idx.size < 2 or te_idx.size < 1:
            raise ValueError(
                "train_indices must be 1D with >=2 rows and test_indices must be 1D with >=1 row"
            )
        if np.any(tr_idx < 0) or np.any(tr_idx >= n) or np.any(te_idx < 0) or np.any(te_idx >= n):
            raise ValueError("train_indices and test_indices must lie in [0, n-1]")
        if np.unique(tr_idx).size != tr_idx.size or np.unique(te_idx).size != te_idx.size:
            raise ValueError("train_indices and test_indices must not contain duplicates")
        if np.intersect1d(tr_idx, te_idx).size > 0:
            raise ValueError("train_indices and test_indices must be disjoint")
    else:
        frac = _strict_float(test_fraction, "test_fraction")
        if not 0.0 < frac < 1.0:
            raise ValueError("test_fraction must lie strictly in (0, 1)")
        split_seed = (
            None
            if random_state is None
            else _strict_int(random_state, "random_state", 0, int(np.iinfo(np.uint32).max))
        )
        rng = np.random.default_rng(split_seed)
        perm = rng.permutation(n).astype(np.int64)
        n_train = int(math.floor((1.0 - frac) * n))
        if not 2 <= n_train <= n - 1:
            raise ValueError("test_fraction must leave at least 2 training rows and 1 test row")
        tr_idx = _readonly_int(perm[:n_train])
        te_idx = _readonly_int(perm[n_train:])

    # Fit strictly on training slice only: held-out rows never enter imputation or model fitting.
    model = fit_condis_prediction_model(
        t[tr_idx],
        d[tr_idx],
        x[tr_idx],
        method=method,
        horizon=horizon,
        interpolation=interpolation,
        standardize_covariates=standardize_covariates,
        folds=folds,
        repeats=repeats,
        random_state=random_state,
        fold_ids=fold_ids,
        lambda_grid=lambda_grid,
        neighbor_grid=neighbor_grid,
        sigma=sigma,
        sigma_pair_indices=sigma_pair_indices,
        cost_grid=cost_grid,
        epsilon=epsilon,
        solver_tolerance=solver_tolerance,
        max_iterations=max_iterations,
        tree_grid=tree_grid,
        depth_grid=depth_grid,
        n_trees=n_trees,
        covariate_names=covariate_names,
    )

    test_t = _owned(t[te_idx])
    test_d = _readonly_int(d[te_idx])
    pred = predict_condis_survival_time(model, x[te_idx], clip_nonnegative=clip_nonnegative)

    event_mask = test_d == 1
    censored_mask = test_d == 0
    event_count = int(np.count_nonzero(event_mask))
    censored_count = int(np.count_nonzero(censored_mask))

    if event_count > 0:
        event_mae: float | None = _stable_mae(test_t[event_mask], pred[event_mask])
        event_rmse: float | None = _stable_rmse(test_t[event_mask], pred[event_mask])
    else:
        event_mae = None
        event_rmse = None

    eval_horizon = (
        model.horizon if ipcw_horizon is None else _strict_float(ipcw_horizon, "ipcw_horizon")
    )
    if not 0.0 <= eval_horizon <= model.horizon:
        raise ValueError("ipcw_horizon must lie between 0 and the training imputation horizon")

    g_left = _left_continuous_survival(model.censoring_curve, test_t)
    eligible = event_mask & (test_t <= eval_horizon) & (g_left >= min_surv)
    eligible_count = int(np.count_nonzero(eligible))
    excluded_count = event_count - eligible_count
    if eligible_count > 0:
        weights = 1.0 / g_left[eligible]
        weight_sum = float(np.sum(weights))
        norm_w = weights / weight_sum
        actual_el = test_t[eligible]
        pred_el = pred[eligible]
        scale = max(float(np.max(np.abs(actual_el))), float(np.max(np.abs(pred_el))))
        if scale == 0.0:
            ipcw_mae: float | None = 0.0
            ipcw_rmse: float | None = 0.0
        else:
            err = actual_el / scale - pred_el / scale
            ipcw_mae = scale * float(np.sum(norm_w * np.abs(err)))
            ipcw_rmse = scale * float(np.sqrt(np.sum(norm_w * err * err)))
    else:
        weight_sum = 0.0
        ipcw_mae = None
        ipcw_rmse = None

    if censored_count > 0:
        deficit = np.maximum(test_t[censored_mask] - pred[censored_mask], 0.0)
        censored_below_count = int(np.count_nonzero(pred[censored_mask] < test_t[censored_mask]))
        censored_hinge_mae: float | None = _stable_mean(cast(FloatArray, deficit))
    else:
        censored_below_count = 0
        censored_hinge_mae = None

    c_index, comparable_pairs = _harrell_c_index(test_t, test_d, pred)
    return CondiSPredictionEvaluation(
        model=model,
        train_indices=tr_idx,
        test_indices=te_idx,
        test_observed_time=test_t,
        test_status=test_d,
        predicted_time=pred,
        n_train=int(tr_idx.size),
        n_test=int(te_idx.size),
        test_event_count=event_count,
        test_censored_count=censored_count,
        event_mae=event_mae,
        event_rmse=event_rmse,
        ipcw_horizon=eval_horizon,
        ipcw_min_censoring_survival=min_surv,
        ipcw_eligible_events=eligible_count,
        ipcw_excluded_events=excluded_count,
        ipcw_weight_sum=weight_sum,
        ipcw_mae=ipcw_mae,
        ipcw_rmse=ipcw_rmse,
        censored_below_observed_count=censored_below_count,
        censored_hinge_mae=censored_hinge_mae,
        concordance_index=c_index,
        comparable_pairs=comparable_pairs,
        clip_nonnegative=clip_nonnegative,
        train_test_disjoint=True,
        imputation_fitted_on_train_only=True,
        censoring_weights_fitted_on_train_only=True,
        status_excluded_from_predictors=True,
    )
