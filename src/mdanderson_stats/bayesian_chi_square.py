"""Johnson's posterior chi-square diagnostics for continuous and discrete data."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, cast

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.special import gammainc, gammaincc, gammaincinv, logsumexp

from ._validation import FloatArray, finite, scalar
from .boin import _owned
from .chi_square_order_bounds import ChiSquareOrderBounds, chi_square_order_bounds

_MAX_DISCRETE_CDF_CELLS = 1_000_000
_MAX_DISCRETE_COUNT_CELLS = 2_000_000
BinConvention = Literal["upper_inclusive", "lower_inclusive"]


@dataclass(frozen=True)
class BCSTTERychlikBound:
    """Fixed-quantile Rychlik order-statistic upper bound from BCSTTE.

    Attributes:
        quantile: Nominal quantile level (e.g. ``0.95`` in BCSTTE Table 2).
        rank: One-based order-statistic rank used in the Rychlik denominator.
        sample_index: Zero-based index into the ascending sorted statistics.
        order_statistic: Selected chi-square order statistic.
        degrees_of_freedom: Reference chi-square degrees of freedom (``bins - 1``).
        sample_size: Number of posterior draws ``J``.
        reference_tail: Asymptotic chi-square survival probability at ``order_statistic``.
        p_value_bound: ``min(1, J * reference_tail / (J - rank + 1))``.
        native_indexing: Whether BCSTTE.exe's zero-based ``k = int(J * q + 0.5)``
            indexing convention was used (where ``sample_index = k`` while the
            denominator uses ``J - k + 1``).
    """

    quantile: float
    rank: int
    sample_index: int
    order_statistic: float
    degrees_of_freedom: int
    sample_size: int
    reference_tail: float
    p_value_bound: float
    native_indexing: bool


def bcstte_rychlik_bound(
    statistics: ArrayLike,
    degrees_of_freedom: int,
    *,
    quantile: float = 0.95,
    native_indexing: bool = False,
) -> BCSTTERychlikBound:
    """Evaluate Rychlik's single-quantile upper bound matching BCSTTE Table 2.

    Native ``BCSTTE.exe`` evaluates Rychlik's inequality at a single fixed
    quantile (reporting ``0.95`` in the HTML table and computing ``0.80``,
    ``0.90``, ``0.95`` internally) rather than searching across all ranks:

    .. math::
        P(X^2_{(r)} > t) \\le \\min(1, J \\cdot S_{\\chi^2_{K-1}}(t) / (J - r + 1)).

    With ``native_indexing=False`` (default), ``rank = clamp(round_half_up(J * q), 1, J)``
    selects the exact 1-based order statistic ``sorted[rank - 1]``. With
    ``native_indexing=True``, this reproduces ``BCSTTE.exe``'s exact binary
    indexing: ``k = floor(J * q + 0.5)``, indexing ``sorted[k]`` (requiring
    ``k < J``) with denominator ``J - k + 1``.
    """
    values = finite(statistics, "statistics")
    if values.ndim != 1 or values.size < 1:
        raise ValueError("statistics must be a nonempty one-dimensional real vector")
    if np.any(values < 0.0):
        raise ValueError("statistics must be nonnegative")
    df_raw = scalar(degrees_of_freedom, "degrees_of_freedom")
    if df_raw != int(df_raw) or not 1 <= int(df_raw) <= 1000:
        raise ValueError("degrees_of_freedom must be an integer in 1..1000")
    df = int(df_raw)
    q = scalar(quantile, "quantile")
    if not 0.0 < q < 1.0:
        raise ValueError("quantile must lie strictly in (0, 1)")
    if not isinstance(native_indexing, bool):
        raise ValueError("native_indexing must be a bool")

    j_count = int(values.size)
    sorted_vals = np.sort(values)
    k = int(np.floor(j_count * q + 0.5))
    if native_indexing:
        if not 0 <= k < j_count:
            raise ValueError(
                f"native BCSTTE indexing requires floor(J * quantile + 0.5) < J "
                f"(got k={k} for J={j_count}, quantile={q})"
            )
        sample_index = k
        rank = k
    else:
        rank = max(1, min(j_count, k))
        sample_index = rank - 1

    order_stat = float(sorted_vals[sample_index])
    tail = float(gammaincc(df / 2.0, order_stat / 2.0))
    denom = j_count - rank + 1
    bound = float(min(1.0, (j_count * tail) / denom))
    return BCSTTERychlikBound(
        quantile=q,
        rank=rank,
        sample_index=sample_index,
        order_statistic=order_stat,
        degrees_of_freedom=df,
        sample_size=j_count,
        reference_tail=tail,
        p_value_bound=bound,
        native_indexing=native_indexing,
    )


@dataclass(frozen=True)
class BayesianChiSquare:
    bin_counts: NDArray[np.int64]
    statistic: FloatArray
    reference_tail_probability: FloatArray
    degrees_of_freedom: int
    mean_statistic: float
    area_against_reference: float
    mean_reference_tail: float
    critical_value: float
    critical_exceedance_fraction: float

    def order_bounds(self, *, upper_trim: float = 0.005) -> ChiSquareOrderBounds:
        """Order-statistic diagnostic and fixed-rank bounds; see returned conventions."""
        return chi_square_order_bounds(
            self.statistic, self.degrees_of_freedom, upper_trim=upper_trim
        )

    def rychlik_bound(
        self, *, quantile: float = 0.95, native_indexing: bool = False
    ) -> BCSTTERychlikBound:
        """Single-quantile Rychlik upper bound matching BCSTTE Table 2."""
        return bcstte_rychlik_bound(
            self.statistic,
            self.degrees_of_freedom,
            quantile=quantile,
            native_indexing=native_indexing,
        )


def bayesian_chi_square_cdf(
    cdf_samples: ArrayLike,
    *,
    bins: int | None = None,
    critical_probability: float = 0.95,
    bin_convention: BinConvention = "upper_inclusive",
) -> BayesianChiSquare:
    """Evaluate Johnson (2004) equations (2)-(3) for posterior CDF draws.

    Input shape is (posterior samples, observations); each row evaluates the
    *observed* data under one jointly sampled parameter vector. Do not substitute
    posterior-predictive observations or repeated MLEs. Equal-probability bins
    include the upper boundary when ``bin_convention="upper_inclusive"`` (default,
    where CDF zero belongs to the first bin), or include the lower boundary when
    ``bin_convention="lower_inclusive"`` (matching native ``BCSTTE.exe``, where
    ``bin = K - 1 if u >= 1 else floor(K * u)``). Reference tails and their
    posterior average are not calibrated p-values for the averaged statistic.
    Degrees of freedom are bins-1, with no parameter deduction.
    """
    if bin_convention not in {"upper_inclusive", "lower_inclusive"}:
        raise ValueError("bin_convention must be 'upper_inclusive' or 'lower_inclusive'")
    cdf = finite(cdf_samples, "cdf_samples")
    if cdf.ndim != 2 or cdf.shape[0] < 1 or cdf.shape[1] < 2 or cdf.size > 20000000:
        raise ValueError(
            "require a sample-by-observation matrix, >=2 observations and <=20 million cells"
        )
    if np.any((cdf < 0) | (cdf > 1)):
        raise ValueError("CDF samples must be in [0,1]")
    n = cdf.shape[1]
    k = max(2, int(np.floor(n**0.4 + 0.5))) if bins is None else scalar(bins, "bins")
    level = scalar(critical_probability, "critical_probability")
    if k != int(k) or not 2 <= k <= 1000 or not 0 < level < 1 or cdf.shape[0] * k > 20000000:
        raise ValueError(
            "require 2..1000 bins, critical probability in (0,1), <=20 million count cells"
        )
    k = int(k)
    counts = np.empty((cdf.shape[0], k), dtype=np.int64)
    edges = np.arange(1, k) / k
    for start in range(0, cdf.shape[0], 256):
        batch = cdf[start : start + 256]
        if bin_convention == "upper_inclusive":
            ids = np.searchsorted(edges, batch, side="left")
        else:
            ids = np.where(batch >= 1.0, k - 1, np.floor(batch * k).astype(np.int64))
            ids = np.clip(ids, 0, k - 1)
        counts[start : start + len(batch)] = np.bincount(
            (ids + np.arange(len(batch))[:, None] * k).ravel(),
            minlength=len(batch) * k,
        ).reshape(len(batch), k)
    statistic = np.sum((counts - n / k) ** 2 / (n / k), axis=1)
    tails = gammaincc((k - 1) / 2, statistic / 2)
    area = float(np.mean(gammainc((k - 1) / 2, statistic / 2)))
    critical = float(2 * gammaincinv((k - 1) / 2, level))
    return BayesianChiSquare(
        _owned(counts),
        _owned(statistic),
        _owned(tails),
        k - 1,
        float(statistic.mean()),
        area,
        float(tails.mean()),
        critical,
        float(np.mean(statistic > critical)),
    )


def _bounded_matrix_shape(value: object, name: str) -> tuple[int, int]:
    """Inspect only bounded built-in matrix forms before NumPy materialization."""
    if isinstance(value, np.ndarray):
        if value.ndim != 2:
            raise ValueError(f"{name} must be a two-dimensional real matrix")
        rows, columns = value.shape
    elif isinstance(value, (list, tuple)):
        rows = len(value)
        if rows < 1:
            raise ValueError(f"{name} must have at least one posterior draw")
        if rows > _MAX_DISCRETE_CDF_CELLS:
            raise ValueError(f"{name} exceeds the discrete CDF cell limit")
        first = value[0]
        if isinstance(first, np.ndarray):
            if first.ndim != 1:
                raise ValueError(f"{name} must be a rectangular matrix")
            columns = first.size
        elif isinstance(first, (list, tuple)):
            columns = len(first)
        else:
            raise ValueError(f"{name} must be a rectangular matrix")
        if columns < 1 or rows * columns > _MAX_DISCRETE_CDF_CELLS:
            raise ValueError(f"{name} exceeds the discrete CDF cell limit")
        for row in value:
            if isinstance(row, np.ndarray):
                if row.ndim != 1:
                    raise ValueError(f"{name} must be a rectangular matrix")
                row_length = row.size
                if row.dtype.kind not in "fiu":
                    raise ValueError(f"{name} must contain real numeric values")
            elif isinstance(row, (list, tuple)):
                row_length = len(row)
            else:
                raise ValueError(f"{name} must be a rectangular matrix")
            if row_length != columns:
                raise ValueError(f"{name} must be a rectangular matrix")
            if isinstance(row, (list, tuple)):
                for item in row:
                    if isinstance(item, np.ndarray):
                        if item.ndim != 0 or item.dtype.kind not in "fiu":
                            raise ValueError(f"{name} cells must be real numeric scalars")
                        item = item.item()
                    if isinstance(item, (bool, np.bool_)) or not isinstance(
                        item, (int, float, np.integer, np.floating)
                    ):
                        raise ValueError(f"{name} cells must be real numeric scalars")
        return rows, columns
    else:
        raise TypeError(f"{name} must be a NumPy array or a bounded list/tuple matrix")
    if rows < 1 or columns < 1 or rows * columns > _MAX_DISCRETE_CDF_CELLS:
        raise ValueError(f"{name} must be nonempty and within the discrete CDF cell limit")
    if value.dtype.kind not in "fiu":
        raise ValueError(f"{name} must contain real numeric values")
    return rows, columns


def _discrete_cdf_matrix(value: object, shape: tuple[int, int], name: str) -> FloatArray:
    if isinstance(value, np.ndarray) and value.dtype.kind not in "fiu":
        raise ValueError(f"{name} must contain real numeric values")
    try:
        with np.errstate(over="ignore", invalid="ignore"):
            matrix = np.array(value, dtype=np.float64, copy=True)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must contain real numeric values") from exc
    if matrix.shape != shape or np.any(~np.isfinite(matrix)) or np.any((matrix < 0) | (matrix > 1)):
        raise ValueError(f"{name} must match the matrix shape and contain values in [0,1]")
    return matrix


def bayesian_chi_square_discrete_cdf(
    left_cdf_samples: ArrayLike,
    right_cdf_samples: ArrayLike,
    *,
    rng: int | np.random.Generator,
    bins: int | None = None,
    critical_probability: float = 0.95,
) -> BayesianChiSquare:
    """Randomize posterior CDF mass for observed discrete or rounded data.

    Each input has shape ``(posterior draws, observations)``. For a discrete
    observation, its CDF mass is ``(F(y-), F(y)]``; for a rounded observation,
    it is the CDF mass over the reported rounding interval. The same row in the
    two inputs must come from one joint posterior parameter draw. Independent
    uniforms allocate each observed mass across the equal-probability bins by
    forming ``F_left + U * (F_right - F_left)``. The resulting values are
    analyzed by :func:`bayesian_chi_square_cdf` using its upper-inclusive bin
    boundaries. Zero or unrepresentable mass (equal CDF bounds) is rejected.

    This function does not fit a discrete or rounded-data likelihood. The
    posterior draws must already condition on the corresponding discrete mass
    or rounded interval probability. Right-censored observations are not
    supported by this transform. RNG is an explicit nonnegative integer seed
    or NumPy Generator. The asymptotic chi-square reference retains the
    regularity limitations described for the continuous diagnostic.
    """
    left_shape = _bounded_matrix_shape(left_cdf_samples, "left_cdf_samples")
    right_shape = _bounded_matrix_shape(right_cdf_samples, "right_cdf_samples")
    if left_shape != right_shape:
        raise ValueError("left_cdf_samples and right_cdf_samples must have matching shapes")
    draws, observations = left_shape
    if observations < 2:
        raise ValueError("at least two observations are required")
    bin_count = (
        max(2, int(np.floor(observations**0.4 + 0.5))) if bins is None else scalar(bins, "bins")
    )
    level = scalar(critical_probability, "critical_probability")
    if (
        not np.isfinite(bin_count)
        or bin_count != int(bin_count)
        or not 2 <= bin_count <= 1000
        or not 0 < level < 1
        or draws * int(bin_count) > _MAX_DISCRETE_COUNT_CELLS
    ):
        raise ValueError(
            "require 2..1000 bins, critical probability in (0,1), "
            "and at most 2 million posterior-draw/bin cells"
        )
    if isinstance(rng, np.random.Generator):
        generator = rng
    elif isinstance(rng, (int, np.integer)) and not isinstance(rng, (bool, np.bool_)):
        seed = int(rng)
        if not 0 <= seed <= np.iinfo(np.uint64).max:
            raise ValueError("rng seed must be a nonnegative uint64 integer")
        generator = np.random.default_rng(seed)
    else:
        raise TypeError("rng must be an explicit nonnegative integer seed or NumPy Generator")

    left = _discrete_cdf_matrix(left_cdf_samples, left_shape, "left_cdf_samples")
    right = _discrete_cdf_matrix(right_cdf_samples, right_shape, "right_cdf_samples")
    if np.any(left >= right):
        raise ValueError("every observed discrete/rounded value must have positive CDF mass")
    uniform = generator.random(left_shape)
    with np.errstate(over="ignore", invalid="ignore"):
        randomized_cdf = left + uniform * (right - left)
    # A positive uniform can round back to the open lower endpoint. Keep it
    # inside the mass interval so a boundary atom is not assigned below itself.
    # If adjacent floats leave no representable interior, this selects right;
    # the binning routine's upper-inclusive edge rule then remains authoritative.
    randomized_cdf = np.maximum(randomized_cdf, np.nextafter(left, right))
    randomized_cdf = np.minimum(randomized_cdf, right)
    if np.any(~np.isfinite(randomized_cdf)):
        raise ArithmeticError("randomized CDF values are not representable")
    return bayesian_chi_square_cdf(randomized_cdf, bins=int(bin_count), critical_probability=level)


def bayesian_chi_square_censored_cdf(
    cdf_samples: ArrayLike,
    event: ArrayLike,
    *,
    rng: int | np.random.Generator,
    bins: int | None = None,
    critical_probability: float = 0.95,
    lower_cdf_samples: ArrayLike | None = None,
    upper_cdf_samples: ArrayLike | None = None,
    bin_convention: BinConvention = "upper_inclusive",
) -> BayesianChiSquare:
    """Evaluate BCSTTE's native right-censored Bayesian chi-square diagnostic.

    Verified directly against ``BCSTTE.exe`` (``BayesianChiSquareFinder::ChiSquare``):
    for each posterior draw ``j`` and observation ``i``:

    - If ``event[i]`` is ``False`` (right-censored at ``t_i``), randomize the
      probability integral transform uniformly on ``[F(t_i | theta_j), 1]``:
      ``U_{j,i} = F(t_i | theta_j) + (1 - F(t_i | theta_j)) * V_{j,i}`` with
      ``V_{j,i} ~ Uniform(0, 1)``.
    - If ``event[i]`` is ``True`` and ``lower_cdf_samples`` / ``upper_cdf_samples``
      are omitted (continuous observation), use ``U_{j,i} = F(t_i | theta_j)``.
    - If ``event[i]`` is ``True`` and ``lower_cdf_samples`` / ``upper_cdf_samples``
      are supplied (discrete/rounded observation, matching ``BCSTTE.exe --discrete``),
      draw ``U_{j,i} ~ Uniform(F_lo, F_hi)``. Note that native ``BCSTTE.exe``
      still uses ``(F(t_i), 1)`` for right-censored observations even under
      ``--discrete``.

    All ``n`` observations (both uncensored events and randomized right-censored
    observations) are counted into the ``K`` equal-probability bins, yielding the
    standard Pearson statistic ``X^2 = (K / n) * sum(m_b^2) - n`` against
    ``chi2(K - 1)``.
    """
    if bin_convention not in {"upper_inclusive", "lower_inclusive"}:
        raise ValueError("bin_convention must be 'upper_inclusive' or 'lower_inclusive'")
    cdf = finite(cdf_samples, "cdf_samples")
    if cdf.ndim != 2 or cdf.shape[0] < 1 or cdf.shape[1] < 2 or cdf.size > 20000000:
        raise ValueError(
            "require a sample-by-observation matrix, >=2 observations and <=20 million cells"
        )
    if np.any((cdf < 0.0) | (cdf > 1.0)):
        raise ValueError("CDF samples must be in [0,1]")
    draws, observations = cdf.shape
    events = _event_indicator(event, observations)
    if (lower_cdf_samples is None) != (upper_cdf_samples is None):
        raise ValueError("lower_cdf_samples and upper_cdf_samples must be supplied together")

    if isinstance(rng, np.random.Generator):
        generator = rng
    elif isinstance(rng, (int, np.integer)) and not isinstance(rng, (bool, np.bool_)):
        seed = int(rng)
        if not 0 <= seed <= np.iinfo(np.uint64).max:
            raise ValueError("rng seed must be a nonnegative uint64 integer")
        generator = np.random.default_rng(seed)
    else:
        raise TypeError("rng must be an explicit nonnegative integer seed or NumPy Generator")

    pit = np.array(cdf, dtype=np.float64, copy=True)

    if lower_cdf_samples is not None and upper_cdf_samples is not None:
        lo = finite(lower_cdf_samples, "lower_cdf_samples")
        hi = finite(upper_cdf_samples, "upper_cdf_samples")
        if lo.shape != cdf.shape or hi.shape != cdf.shape:
            raise ValueError("lower_cdf_samples and upper_cdf_samples must match cdf_samples shape")
        if np.any((lo < 0.0) | (lo > 1.0)) or np.any((hi < 0.0) | (hi > 1.0)):
            raise ValueError("lower_cdf_samples and upper_cdf_samples must lie in [0,1]")
        ev_idx = np.flatnonzero(events)
        if ev_idx.size > 0:
            ev_lo = lo[:, ev_idx]
            ev_hi = hi[:, ev_idx]
            if np.any(ev_lo > ev_hi):
                raise ValueError("lower_cdf_samples must not exceed upper_cdf_samples on events")
            u_ev = generator.random((draws, ev_idx.size))
            pit[:, ev_idx] = ev_lo + u_ev * (ev_hi - ev_lo)

    cens_idx = np.flatnonzero(~events)
    if cens_idx.size > 0:
        f_cens = pit[:, cens_idx]
        v_cens = generator.random((draws, cens_idx.size))
        pit[:, cens_idx] = f_cens + (1.0 - f_cens) * v_cens

    pit = np.clip(pit, 0.0, 1.0)
    return bayesian_chi_square_cdf(
        pit,
        bins=bins,
        critical_probability=critical_probability,
        bin_convention=bin_convention,
    )


@dataclass(frozen=True)
class ExponentialBayesianGOF:
    log_rate_samples: FloatArray
    posterior_shape: float
    log_posterior_rate: float
    diagnostic: BayesianChiSquare | None


def _event_indicator(event: ArrayLike | None, n: int) -> NDArray[np.bool_]:
    """Validate an optional actual-Boolean event vector."""
    if event is None:
        return np.ones(n, dtype=bool)
    shape = getattr(event, "shape", None)
    if shape is not None:
        if tuple(shape) != (n,):
            raise ValueError("event must be a one-dimensional Boolean vector matching times")
    else:
        sequence = cast(Sequence[object], event)
        try:
            event_length = len(sequence)
        except TypeError as exc:
            raise ValueError(
                "event must be a one-dimensional Boolean vector matching times"
            ) from exc
        if event_length != n:
            raise ValueError("event must be a one-dimensional Boolean vector matching times")
        if any(not isinstance(value, (bool, np.bool_)) for value in sequence):
            raise ValueError("event must contain actual Boolean values")
    raw = np.asarray(event)
    if raw.shape != (n,) or raw.dtype.kind != "b":
        raise ValueError("event must be a one-dimensional Boolean vector matching times")
    return raw.astype(bool, copy=True)


def exponential_bayesian_gof(
    times: ArrayLike,
    *,
    prior_shape: float,
    prior_rate: float,
    event: ArrayLike | None = None,
    samples: int = 1000,
    bins: int | None = None,
    critical_probability: float = 0.95,
    rng: int | np.random.Generator | None = None,
) -> ExponentialBayesianGOF:
    """Exact Gamma-prior posterior for exponential rates with optional censoring.

    prior_rate has time units; Gamma density is proportional to
    rate**(prior_shape-1)*exp(-prior_rate*rate). Both hyperparameters are explicit.
    ``event=True`` marks an exact event; ``False`` marks a right-censored time.
    The noninformative-censoring likelihood updates shape by the event count and
    rate by the sum of all observed times. Shape=rate=0 denotes the improper
    1/rate prior; it is accepted only when the posterior is proper. This is an
    independent prior convention, not a recovered BCSTTE default. A censored
    fit has no Johnson diagnostic because the source does not define a censored
    CDF transform.
    """
    if np.iscomplexobj(times):
        raise ValueError("times must be real")
    x = finite(times, "times")
    a, b = scalar(prior_shape, "prior_shape"), scalar(prior_rate, "prior_rate")
    size = scalar(samples, "samples")
    if x.ndim != 1 or x.size < 2 or a < 0 or b < 0:
        raise ValueError("require >=2 observations and nonnegative prior parameters")
    events = _event_indicator(event, x.size)
    if np.any(x < 0) or np.any(x[events] <= 0):
        raise ValueError("event times must be positive and all times nonnegative")
    if size != int(size) or not 1 <= size <= 100000 or size * x.size > 20000000:
        raise ValueError(
            "require 1..100000 posterior samples and <=20 million sample-observation cells"
        )
    bin_count = max(2, int(np.floor(x.size**0.4 + 0.5))) if bins is None else scalar(bins, "bins")
    level = scalar(critical_probability, "critical_probability")
    if (
        not np.isfinite(bin_count)
        or bin_count != int(bin_count)
        or not 2 <= bin_count <= 1000
        or not 0 < level < 1
        or (np.all(events) and size * bin_count > 20000000)
    ):
        raise ValueError("bins must be 2..1000 and critical_probability must lie in (0,1)")
    shape = a + int(np.count_nonzero(events))
    log_exposure = float(logsumexp(np.log(x[x > 0]))) if np.any(x > 0) else -np.inf
    log_rate = float(np.logaddexp(log_exposure, np.log(b) if b > 0 else -np.inf))
    if not np.isfinite(shape) or shape <= 0 or not np.isfinite(log_rate):
        raise ValueError("the Gamma posterior must have positive shape and rate")
    draws = np.random.default_rng(rng).gamma(shape, size=int(size))
    if np.any(~np.isfinite(draws)) or np.any(draws <= 0):
        raise ArithmeticError("Gamma posterior draws cannot be represented")
    log_draws = np.log(draws) - log_rate
    diagnostic = None
    if np.all(events):
        with np.errstate(over="ignore", under="ignore"):
            cdf = -np.expm1(-np.exp(log_draws[:, None] + np.log(x)))
        diagnostic = bayesian_chi_square_cdf(cdf, bins=int(bin_count), critical_probability=level)
    return ExponentialBayesianGOF(_owned(log_draws), shape, log_rate, diagnostic)
