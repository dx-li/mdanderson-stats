"""Coefficient-domain wavelet functional mixed-model likelihood and sampler.

The inputs are already in an orthogonal coefficient basis. This module does
not implement a transform or empirical-Bayes initialization.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.linalg import cho_factor, cho_solve
from scipy.linalg.lapack import dpotrf, dtrtrs
from scipy.special import log_ndtr, ndtri

from ._validation import FloatArray, finite
from .hierarchical_binomial import ChainSummary, summarize_chains
from .wfmm_hyperprior import WFMMShrinkageHyperprior, _draw_hyperparameters, _hyperprior_arrays

_SQRT1_2 = 1.0 / math.sqrt(2.0)
_TINY_FLOAT = float(np.finfo(np.float64).tiny)
_MAX_FLOAT = float(np.finfo(np.float64).max)
_HAS_EXTENDED_LONGDOUBLE = int(np.finfo(np.longdouble).bits) > 64

_MAX_DESIGN_CELLS = 2_000_000
_MAX_RETAINED_CELLS = 2_000_000
_MAX_WORK = 250_000_000
_MAX_ROWS = 500
_MAX_FIXED_EFFECTS = 100
_MAX_RANDOM_EFFECTS = 500
_MAX_COEFFICIENTS = 512


def _owned(value: ArrayLike) -> FloatArray:
    array = np.array(value, dtype=np.float64, copy=True)
    array.flags.writeable = False
    return array


def _owned_bool(value: ArrayLike) -> NDArray[np.bool_]:
    array = np.array(value, dtype=np.bool_, copy=True)
    array.flags.writeable = False
    return array


def _owned_int(value: ArrayLike) -> NDArray[np.int64]:
    array = np.array(value, dtype=np.int64, copy=True)
    array.flags.writeable = False
    return array


def _finite_real(value: ArrayLike, name: str) -> FloatArray:
    raw = np.asarray(value)
    if np.iscomplexobj(raw):
        raise ValueError(f"{name} must be real-valued")
    return finite(raw, name)


def _integer(value: int, name: str, low: int, high: int) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer in [{low},{high}]")
    result = int(value)
    if not low <= result <= high:
        raise ValueError(f"{name} must be an integer in [{low},{high}]")
    return result


def _positive_array(value: ArrayLike | None, name: str) -> FloatArray | None:
    if value is None:
        return None
    array = _finite_real(value, name)
    if np.any(array <= 0.0):
        raise ValueError(f"{name} must be strictly positive")
    return _owned(array)


@dataclass(frozen=True)
class WFMMPrior:
    """Explicit spike-and-slab and inverse-gamma prior parameters.

    ``inclusion_probability`` and ``slab_variance`` are scalar or
    coefficient-specific arrays. A zero slab variance is permitted only for
    a zero inclusion probability, representing the canonical all-spike limit.
    Variance priors use inverse-gamma
    shape/scale density proportional to ``v**(-a-1)*exp(-b/v)``. Random
    variance prior arrays may be omitted only when the model has no random
    effects; variance priors are required only when estimating those
    variances.
    """

    inclusion_probability: ArrayLike
    slab_variance: ArrayLike
    random_shape: ArrayLike | None = None
    random_scale: ArrayLike | None = None
    residual_shape: ArrayLike | None = None
    residual_scale: ArrayLike | None = None

    def __post_init__(self) -> None:
        raw_pi = np.asarray(self.inclusion_probability)
        raw_tau = np.asarray(self.slab_variance)
        max_prior_cells = _MAX_FIXED_EFFECTS * _MAX_COEFFICIENTS
        if (
            raw_pi.ndim > 2
            or raw_tau.ndim > 2
            or raw_pi.size > max_prior_cells
            or raw_tau.size > max_prior_cells
        ):
            raise ValueError("coefficient prior arrays exceed supported shape bounds")
        if raw_pi.ndim > 0 and raw_tau.ndim > 0 and raw_pi.shape != raw_tau.shape:
            raise ValueError("inclusion_probability and slab_variance array shapes must match")
        pi = _finite_real(self.inclusion_probability, "inclusion_probability")
        tau = _finite_real(self.slab_variance, "slab_variance")
        if np.any((pi < 0.0) | (pi > 1.0)):
            raise ValueError("inclusion_probability must lie in [0,1]")
        if np.any(tau < 0.0) or np.any((tau == 0.0) & (pi != 0.0)):
            raise ValueError(
                "zero slab_variance is allowed only when inclusion_probability is zero"
            )
        object.__setattr__(self, "inclusion_probability", _owned(pi))
        object.__setattr__(self, "slab_variance", _owned(tau))
        for name in ("random_shape", "random_scale", "residual_shape", "residual_scale"):
            object.__setattr__(self, name, _positive_array(getattr(self, name), name))


def _component_array(
    value: ArrayLike | None,
    shape: tuple[int, int],
    name: str,
    *,
    positive: bool = False,
    default_empty: bool = False,
) -> FloatArray:
    if value is None:
        if default_empty and shape[0] == 0:
            return np.empty(shape, dtype=np.float64)
        raise ValueError(f"{name} must be supplied explicitly")
    array = _finite_real(value, name)
    if array.ndim == 0:
        result = np.full(shape, float(array), dtype=np.float64)
    elif array.shape == shape:
        result = np.array(array, copy=True)
    elif shape[0] == 1 and array.shape == (shape[1],):
        result = np.array(array[None, :], copy=True)
    else:
        raise ValueError(f"{name} must be scalar or have shape {shape}")
    if positive and np.any(result <= 0.0):
        raise ValueError(f"{name} must be strictly positive")
    if not np.isfinite(result).all():
        raise ValueError(f"{name} is not representable")
    return result


def _coefficient_prior(
    value: ArrayLike,
    shape: tuple[int, int],
    name: str,
    *,
    probability: bool = False,
    allow_zero: bool = False,
) -> FloatArray:
    array = _finite_real(value, name)
    if array.ndim == 0:
        result = np.full(shape, float(array), dtype=np.float64)
    elif array.shape == shape:
        result = np.array(array, copy=True)
    else:
        raise ValueError(f"{name} must be scalar or have shape {shape}")
    if probability:
        if np.any((result < 0.0) | (result > 1.0)):
            raise ValueError(f"{name} must lie in [0,1]")
    elif np.any(result < 0.0) or (not allow_zero and np.any(result == 0.0)):
        qualifier = "nonnegative" if allow_zero else "strictly positive"
        raise ValueError(f"{name} must be {qualifier}")
    return result


def _strata(value: ArrayLike | None, size: int, name: str) -> NDArray[np.int64]:
    if value is None:
        return np.zeros(size, dtype=np.int64)
    raw = np.asarray(value)
    if raw.shape != (size,):
        raise ValueError(f"{name} must have length {size}")
    numeric = _finite_real(raw, name)
    if (
        np.any(numeric < 0.0)
        or np.any(numeric > max(0, size - 1))
        or np.any(numeric != np.floor(numeric))
    ):
        raise ValueError(f"{name} must contain nonnegative integer group labels")
    labels = numeric.astype(np.int64)
    unique = np.unique(labels)
    if not np.array_equal(unique, np.arange(unique.size)):
        raise ValueError(f"{name} group labels must be contiguous from zero")
    return labels


def _logdet_and_solve(
    covariance: FloatArray, response: FloatArray
) -> tuple[FloatArray, FloatArray, float]:
    try:
        factor = cho_factor(covariance, lower=True, check_finite=False)
    except np.linalg.LinAlgError as exc:
        raise ArithmeticError("marginal coefficient covariance is not positive definite") from exc
    solved_response = cho_solve(factor, response, check_finite=False)
    logdet = 2.0 * float(np.log(np.diag(factor[0])).sum())
    if not np.all(np.isfinite(solved_response)) or not np.isfinite(logdet):
        raise ArithmeticError("marginal Gaussian solve is nonfinite")
    return factor, solved_response, logdet


def _marginal_covariance(
    random_design: FloatArray,
    random_strata: NDArray[np.int64],
    random_variances: FloatArray,
    residual_strata: NDArray[np.int64],
    residual_variances: FloatArray,
    coefficient: int,
) -> FloatArray:
    rows = residual_strata.size
    covariance = np.zeros((rows, rows), dtype=np.float64)
    for group in range(random_variances.shape[0]):
        columns = random_strata == group
        block = random_design[:, columns]
        covariance += random_variances[group, coefficient] * (block @ block.T)
    diagonal = np.arange(rows)
    covariance[diagonal, diagonal] += residual_variances[residual_strata, coefficient]
    if not np.all(np.isfinite(covariance)):
        raise ArithmeticError("marginal covariance is outside floating-point range")
    return covariance


def _marginal_log_likelihood(
    residual: FloatArray,
    random_design: FloatArray,
    random_strata: NDArray[np.int64],
    random_variances: FloatArray,
    residual_strata: NDArray[np.int64],
    residual_variances: FloatArray,
    coefficient: int,
) -> float:
    covariance = _marginal_covariance(
        random_design,
        random_strata,
        random_variances,
        residual_strata,
        residual_variances,
        coefficient,
    )
    _, solved, logdet = _logdet_and_solve(covariance, residual)
    quadratic = float(residual @ solved)
    value = -0.5 * (residual.size * np.log(2.0 * np.pi) + logdet + quadratic)
    if not np.isfinite(value):
        raise ArithmeticError("marginal Gaussian log likelihood is nonfinite")
    return value


def _expit_scalar(value: float) -> float:
    if value >= 0.0:
        if value > 709.0:
            return 1.0
        return 1.0 / (1.0 + math.exp(-value))
    if value < -745.0:
        return 0.0
    ex = math.exp(value)
    return ex / (1.0 + ex)


def _logaddexp_zero(value: float) -> float:
    if value > 0.0:
        return value if value > 709.0 else value + math.log1p(math.exp(-value))
    return 0.0 if value < -745.0 else math.log1p(math.exp(value))


def _log_inverse_gamma_ratio(new: float, old: float, shape: float, scale: float) -> float:
    """Stable log IG(new)/IG(old); normalizing constants cancel."""
    if not _HAS_EXTENDED_LONGDOUBLE:
        log_ratio = math.log(new) - math.log(old)
        reciprocal_difference = 1.0 / new - 1.0 / old
        result_f = -(shape + 1.0) * log_ratio - scale * reciprocal_difference
        if math.isnan(result_f):
            raise ArithmeticError("inverse-gamma log density ratio is indeterminate")
        return result_f
    extended = np.longdouble
    log_ratio_ld = np.log(extended(new)) - np.log(extended(old))
    reciprocal_difference_ld = 1 / extended(new) - 1 / extended(old)
    result = -(extended(shape) + 1) * log_ratio_ld - extended(scale) * reciprocal_difference_ld
    if np.isnan(result):
        raise ArithmeticError("inverse-gamma log density ratio is indeterminate")
    if result > _MAX_FLOAT:
        return np.inf
    if result < -_MAX_FLOAT:
        return -np.inf
    return float(result)


def _propose_positive(current: float, sd: float, rng: np.random.Generator) -> float:
    u = rng.random()
    ratio = current / sd
    sf_lower = 0.5 * math.erfc(-ratio * _SQRT1_2)
    if u <= 0.5:
        p = 0.5 * math.erfc(ratio * _SQRT1_2) + u * sf_lower
        if p <= 0.0:
            p = _TINY_FLOAT
        proposal = current + sd * float(ndtri(p))
    else:
        q = (1.0 - u) * sf_lower
        if q <= 0.0:
            q = _TINY_FLOAT
        proposal = current - sd * float(ndtri(q))
    if not math.isfinite(proposal) or proposal <= 0.0:
        raise ArithmeticError("positive variance proposal is not representable")
    return float(proposal)


def _draw_fixed_coefficient(
    bhat: float,
    variance: float,
    inclusion_probability: float,
    slab_variance: float,
    rng: np.random.Generator,
) -> tuple[float, bool]:
    if inclusion_probability == 0.0:
        return 0.0, False
    if math.isinf(variance):
        included = inclusion_probability == 1.0 or rng.random() < inclusion_probability
        if not included:
            return 0.0, False
        draw = math.sqrt(slab_variance) * rng.normal()
        if not math.isfinite(draw):
            raise ArithmeticError("fixed-effect prior draw is nonfinite")
        return float(draw), True
    log_tau_over_v = math.log(slab_variance) - math.log(variance)
    slab_fraction = _expit_scalar(log_tau_over_v)
    if inclusion_probability == 1.0:
        included = True
    else:
        z = bhat / math.sqrt(variance)
        log_odds = (
            math.log(inclusion_probability)
            - math.log1p(-inclusion_probability)
            - 0.5 * _logaddexp_zero(log_tau_over_v)
            + 0.5 * z * z * slab_fraction
        )
        included = rng.random() < _expit_scalar(log_odds)
    if not included:
        return 0.0, False
    posterior_mean = bhat * slab_fraction
    posterior_variance = variance * slab_fraction
    draw = posterior_mean + math.sqrt(posterior_variance) * rng.normal()
    if not math.isfinite(draw):
        raise ArithmeticError("fixed-effect posterior draw is nonfinite")
    return float(draw), True


def _sample_random_effects(
    residual: FloatArray,
    random_design: FloatArray,
    random_strata: NDArray[np.int64],
    random_variances: FloatArray,
    residual_strata: NDArray[np.int64],
    residual_variances: FloatArray,
    coefficient: int,
    rng: np.random.Generator,
    *,
    eye_levels: FloatArray | None = None,
) -> FloatArray:
    levels = random_design.shape[1]
    if levels == 0:
        return np.empty(0, dtype=np.float64)
    q = random_variances[random_strata, coefficient]
    root_q = np.sqrt(q)
    inv_s = 1.0 / residual_variances[residual_strata, coefficient]
    scaled_design = random_design * root_q
    weighted_design_t = scaled_design.T * inv_s
    precision = weighted_design_t @ scaled_design
    if eye_levels is not None:
        precision += eye_levels
    else:
        precision.flat[:: levels + 1] += 1.0
    rhs = weighted_design_t @ residual
    factor, info = dpotrf(precision, lower=1, clean=0, overwrite_a=0)
    if info != 0:
        raise ArithmeticError("conditional random-effect precision is not positive definite")
    y_vec, info_1 = dtrtrs(factor, rhs, lower=1, trans=0, unitdiag=0, overwrite_b=0)
    z_vec, info_2 = dtrtrs(
        factor, y_vec + rng.normal(size=levels), lower=1, trans=1, unitdiag=0, overwrite_b=0
    )
    if info_1 != 0 or info_2 != 0:
        raise ArithmeticError("conditional random-effect solve failed")
    draw = root_q * z_vec
    if not np.all(np.isfinite(draw)):
        raise ArithmeticError("random-effect posterior draw is nonfinite")
    return draw


@dataclass(frozen=True)
class WFMMCoefficientFit:
    """Posterior draws for coefficient-domain fixed/random effects and variances."""

    coefficients: FloatArray
    inclusion_indicators: NDArray[np.bool_]
    random_variances: FloatArray
    residual_variances: FloatArray
    random_effects: FloatArray | None
    log_likelihood: FloatArray
    summary: ChainSummary
    random_strata: NDArray[np.int64]
    residual_strata: NDArray[np.int64]
    coefficient_partition: NDArray[np.int64]
    coefficient_scale: NDArray[np.int64]
    warmup: int
    estimate_variances: bool
    variance_acceptance: FloatArray
    likelihood_evaluations: int
    variance_proposals: FloatArray | None = None
    thin: int = 1
    inclusion_probabilities: FloatArray | None = None
    slab_variances: FloatArray | None = None
    hyperparameter_partitions: NDArray[np.int64] | None = None
    hyperparameter_update_mask: NDArray[np.bool_] | None = None


def fit_wfmm_coefficients(
    coefficients: ArrayLike,
    fixed_design: ArrayLike,
    random_design: ArrayLike | None = None,
    *,
    prior: WFMMPrior,
    shrinkage_hyperprior: WFMMShrinkageHyperprior | None = None,
    random_variance: ArrayLike | None = None,
    residual_variance: ArrayLike,
    random_strata: ArrayLike | None = None,
    residual_strata: ArrayLike | None = None,
    coefficient_partition: ArrayLike | None = None,
    coefficient_scale: ArrayLike | None = None,
    estimate_variances: bool = True,
    proposal_sd: tuple[ArrayLike | None, ArrayLike] | None = None,
    zero_proposal_policy: str = "error",
    draws: int = 1000,
    warmup: int = 500,
    thin: int = 1,
    chains: int = 2,
    sample_random_effects: bool = False,
    rng: np.random.Generator,
) -> WFMMCoefficientFit:
    """Fit an orthogonal-coefficient WFMM by marginal Bayesian MCMC.

    ``coefficients`` is N×K, ``fixed_design`` is N×P and ``random_design`` is
    N×M (or omitted). Random-effect columns are grouped by ``random_strata``;
    rows share residual variance components according to ``residual_strata``.
    Random and residual variances are supplied as starting values. They are
    sampled only with ``estimate_variances=True``; then positive-truncated
    normal proposals and inverse-gamma priors are used. ``proposal_sd`` is a
    pair ``(random, residual)`` in that order. Explicit
    ``zero_proposal_policy="freeze"`` conditions on components with zero proposal
    SD; they retain their positive starting values and consume no proposal draws.
    The default rejects zero SDs. Frozen components have zero proposal counts,
    not evidence of failed mixing. Variance priors remain required for this mode.
    The model uses independent
    random-effect levels and independent residual rows, with coefficient-
    specific variance components. This fits the wavelet-domain model, not a
    generic mixed model; input transforms and empirical-Bayes defaults are
    intentionally outside this API. ``draws`` counts retained samples; after
    warmup, retain every ``thin``-th transition (1..100). Discarded transitions
    still consume the same random numbers, including conditional random effects,
    as the corresponding unthinned run. Thinning is a storage control, not a
    claim of improved Monte Carlo efficiency. An optional ``shrinkage_hyperprior``
    adds shared partition-level Beta/inverse-gamma Gibbs updates after each full
    coefficient sweep. Initial pi/tau must be constant within each partition.
    Prior arrays address sorted retained partition labels. Masked pairs retain
    initial values; no native hyperprior conversion or RNG identity is implied.
    """
    if zero_proposal_policy not in ("error", "freeze"):
        raise ValueError("zero_proposal_policy must be error or freeze")
    if zero_proposal_policy != "error" and not estimate_variances:
        raise ValueError("zero_proposal_policy requires estimate_variances=True")
    if not isinstance(prior, WFMMPrior):
        raise ValueError("prior must be a WFMMPrior")
    if not isinstance(rng, np.random.Generator):
        raise ValueError("rng must be an explicit NumPy Generator")
    if not isinstance(estimate_variances, (bool, np.bool_)):
        raise ValueError("estimate_variances must be boolean")
    if not isinstance(sample_random_effects, (bool, np.bool_)):
        raise ValueError("sample_random_effects must be boolean")

    raw_d, raw_x = np.asarray(coefficients), np.asarray(fixed_design)
    if (
        raw_d.ndim != 2
        or not 1 <= raw_d.shape[0] <= _MAX_ROWS
        or not 1 <= raw_d.shape[1] <= _MAX_COEFFICIENTS
    ):
        raise ValueError("coefficients must be an N-by-K matrix within supported dimensions")
    rows, coefficient_count = raw_d.shape
    if raw_x.ndim != 2 or raw_x.shape[0] != rows or not 1 <= raw_x.shape[1] <= _MAX_FIXED_EFFECTS:
        raise ValueError("fixed_design must be an N-by-P matrix with 1..100 columns")
    fixed_count = raw_x.shape[1]
    if random_design is None:
        z = np.empty((rows, 0), dtype=np.float64)
    else:
        raw_z = np.asarray(random_design)
        if raw_z.ndim != 2 or raw_z.shape[0] != rows or raw_z.shape[1] > _MAX_RANDOM_EFFECTS:
            raise ValueError("random_design must be N-by-M with at most 500 columns")
        z = _finite_real(raw_z, "random_design")
    if rows * (fixed_count + z.shape[1] + coefficient_count) > _MAX_DESIGN_CELLS:
        raise ValueError("WFMM design and coefficient data exceed 2000000 cells")
    d, x = _finite_real(raw_d, "coefficients"), _finite_real(raw_x, "fixed_design")
    if not (np.all(np.isfinite(z)) and np.all(np.isfinite(d)) and np.all(np.isfinite(x))):
        raise ValueError("WFMM arrays must be finite")

    random_groups = (
        _strata(random_strata, z.shape[1], "random_strata")
        if z.shape[1]
        else np.empty(0, dtype=np.int64)
    )
    if z.shape[1] == 0 and random_strata is not None:
        raise ValueError("random_strata requires a nonempty random_design")
    residual_groups = _strata(residual_strata, rows, "residual_strata")
    random_group_count = int(random_groups.max()) + 1 if random_groups.size else 0
    residual_group_count = int(residual_groups.max()) + 1
    pi = _coefficient_prior(
        prior.inclusion_probability,
        (fixed_count, coefficient_count),
        "inclusion_probability",
        probability=True,
    )
    tau = _coefficient_prior(
        prior.slab_variance,
        (fixed_count, coefficient_count),
        "slab_variance",
        allow_zero=True,
    )
    if np.any((tau == 0.0) & (pi != 0.0)):
        raise ValueError("zero slab_variance is allowed only when inclusion_probability is zero")
    q = _component_array(
        random_variance,
        (random_group_count, coefficient_count),
        "random_variance",
        positive=True,
        default_empty=random_group_count == 0,
    )
    s = _component_array(
        residual_variance,
        (residual_group_count, coefficient_count),
        "residual_variance",
        positive=True,
    )
    random_shape_input = prior.random_shape
    random_scale_input = prior.random_scale
    residual_shape_input = prior.residual_shape
    residual_scale_input = prior.residual_scale
    if not estimate_variances:
        if random_group_count and random_shape_input is None:
            random_shape_input = np.ones((random_group_count, coefficient_count))
        if random_group_count and random_scale_input is None:
            random_scale_input = np.ones((random_group_count, coefficient_count))
        if residual_shape_input is None:
            residual_shape_input = np.ones((residual_group_count, coefficient_count))
        if residual_scale_input is None:
            residual_scale_input = np.ones((residual_group_count, coefficient_count))
    random_shape = _component_array(
        random_shape_input,
        (random_group_count, coefficient_count),
        "prior.random_shape",
        positive=True,
        default_empty=random_group_count == 0,
    )
    random_scale = _component_array(
        random_scale_input,
        (random_group_count, coefficient_count),
        "prior.random_scale",
        positive=True,
        default_empty=random_group_count == 0,
    )
    residual_shape = _component_array(
        residual_shape_input,
        (residual_group_count, coefficient_count),
        "prior.residual_shape",
        positive=True,
    )
    residual_scale = _component_array(
        residual_scale_input,
        (residual_group_count, coefficient_count),
        "prior.residual_scale",
        positive=True,
    )
    if estimate_variances:
        if proposal_sd is None or len(proposal_sd) != 2:
            raise ValueError("proposal_sd must be (random, residual) when estimating variances")
        q_proposal = _component_array(
            proposal_sd[0],
            (random_group_count, coefficient_count),
            "random proposal_sd",
            positive=zero_proposal_policy == "error",
            default_empty=random_group_count == 0,
        )
        s_proposal = _component_array(
            proposal_sd[1],
            (residual_group_count, coefficient_count),
            "residual proposal_sd",
            positive=zero_proposal_policy == "error",
        )
        if np.any(q_proposal < 0.0) or np.any(s_proposal < 0.0):
            raise ValueError("proposal SDs must be nonnegative under freeze policy")
    else:
        if proposal_sd is not None:
            raise ValueError("proposal_sd is only used when estimate_variances=True")
        q_proposal = np.empty_like(q)
        s_proposal = np.empty_like(s)

    def coefficient_labels(value: ArrayLike | None, name: str) -> NDArray[np.int64]:
        if value is None:
            return np.zeros(coefficient_count, dtype=np.int64)
        raw = np.asarray(value)
        if raw.shape != (coefficient_count,):
            raise ValueError(f"{name} must have one nonnegative integer per coefficient")
        array = _finite_real(raw, name)
        if (
            np.any(array < 0)
            or np.any(array > np.iinfo(np.int64).max)
            or np.any(array != np.floor(array))
        ):
            raise ValueError(f"{name} must contain nonnegative integer labels")
        return array.astype(np.int64)

    partitions = coefficient_labels(coefficient_partition, "coefficient_partition")
    scales = coefficient_labels(coefficient_scale, "coefficient_scale")
    hyper_labels, hyper_first, hyper_groups = np.unique(
        partitions, return_index=True, return_inverse=True
    )
    hyper_arrays = None
    if shrinkage_hyperprior is not None:
        hyper_arrays = _hyperprior_arrays(shrinkage_hyperprior, (fixed_count, len(hyper_labels)))
        if not np.array_equal(pi, pi[:, hyper_first][:, hyper_groups]) or not np.array_equal(
            tau, tau[:, hyper_first][:, hyper_groups]
        ):
            raise ValueError("initial pi and tau must be constant within each hyperprior partition")
    draw_count = _integer(draws, "draws", 8, 5000)
    warm = _integer(warmup, "warmup", 0, 5000)
    thinning = _integer(thin, "thin", 1, 100)
    chain_count = _integer(chains, "chains", 2, 4)
    if not np.all(np.isfinite(q)) or not np.all(np.isfinite(s)):
        raise ValueError("starting variances must be positive and finite")
    if (q.size and np.any(q <= 0.0)) or np.any(s <= 0.0):
        raise ValueError("starting variances must be positive and finite")
    kept_fixed = chain_count * draw_count * fixed_count * coefficient_count
    kept_variance = chain_count * draw_count * (q.size + s.size)
    kept_random_effects = (
        chain_count * draw_count * z.shape[1] * coefficient_count if sample_random_effects else 0
    )
    kept_hyper = (
        2 * chain_count * draw_count * fixed_count * len(hyper_labels)
        if hyper_arrays is not None
        else 0
    )
    if kept_fixed * 2 + kept_variance + kept_random_effects + kept_hyper > _MAX_RETAINED_CELLS:
        raise ValueError("retained WFMM posterior arrays exceed 2000000 cells")
    iterations = warm + draw_count * thinning
    likelihood_factorizations = (
        random_group_count + residual_group_count + 3 if estimate_variances else 2
    )
    per_coefficient_work = (
        likelihood_factorizations * rows**3
        + (z.shape[1] + random_group_count + residual_group_count + 2) * rows**2
        + rows * fixed_count
    )
    work = chain_count * iterations * coefficient_count * per_coefficient_work
    if hyper_arrays is not None:
        work += chain_count * iterations * fixed_count * coefficient_count * 4
    if work > _MAX_WORK:
        raise ValueError("WFMM sampling work exceeds the supported budget")
    random_sampling_work = (
        chain_count
        * draw_count
        * thinning
        * coefficient_count
        * (z.shape[1] ** 3 + rows * z.shape[1] ** 2)
    )
    if sample_random_effects and random_sampling_work > _MAX_WORK:
        raise ValueError("random-effect posterior sampling exceeds the supported budget")

    if sample_random_effects and z.shape[1] == 0:
        raise ValueError("sample_random_effects requires a nonempty random_design")
    coefficients_draws = np.empty(
        (chain_count, draw_count, fixed_count, coefficient_count), dtype=np.float64
    )
    inclusion_draws = np.empty(
        (chain_count, draw_count, fixed_count, coefficient_count), dtype=np.bool_
    )
    random_draws = np.empty(
        (chain_count, draw_count, random_group_count, coefficient_count), dtype=np.float64
    )
    residual_draws = np.empty(
        (chain_count, draw_count, residual_group_count, coefficient_count), dtype=np.float64
    )
    likelihood_draws = np.empty((chain_count, draw_count), dtype=np.float64)
    effect_draws = (
        np.empty((chain_count, draw_count, z.shape[1], coefficient_count), dtype=np.float64)
        if sample_random_effects
        else None
    )
    pi_draws = (
        np.empty((chain_count, draw_count, fixed_count, len(hyper_labels)))
        if hyper_arrays is not None
        else None
    )
    tau_draws = None if pi_draws is None else np.empty_like(pi_draws)
    acceptance = np.zeros((random_group_count + residual_group_count, coefficient_count))
    proposals = np.zeros_like(acceptance)
    likelihood_evaluations = 0

    has_random = random_group_count > 0
    z_grams = (
        np.array(
            [
                z[:, random_groups == group] @ z[:, random_groups == group].T
                for group in range(random_group_count)
            ],
            dtype=np.float64,
        )
        if has_random
        else None
    )
    z_grams_flat = (
        np.ascontiguousarray(z_grams.reshape(random_group_count, rows * rows))
        if z_grams is not None
        else None
    )
    diag_idx = np.arange(rows)
    const_ll_term = rows * math.log(2.0 * math.pi)
    eye_levels = np.eye(z.shape[1], dtype=np.float64) if sample_random_effects else None

    def _factor_marginal(q_col: FloatArray, s_col: FloatArray) -> tuple[FloatArray, float]:
        if not has_random:
            diag_cov = s_col[residual_groups]
            if not np.isfinite(diag_cov).all() or (diag_cov <= 0.0).any():
                raise ArithmeticError("marginal coefficient covariance is not positive definite")
            logdet = float(np.log(diag_cov).sum())
            if not math.isfinite(logdet):
                raise ArithmeticError("marginal Gaussian solve is nonfinite")
            return diag_cov, logdet
        assert z_grams is not None and z_grams_flat is not None
        if random_group_count == 1:
            sigma = float(q_col[0]) * z_grams[0]
        else:
            sigma = (q_col @ z_grams_flat).reshape(rows, rows)
        sigma[diag_idx, diag_idx] += s_col[residual_groups]
        if not np.isfinite(sigma).all():
            raise ArithmeticError("marginal covariance is outside floating-point range")
        factor, info = dpotrf(sigma, lower=1, clean=0, overwrite_a=0)
        if info != 0:
            raise ArithmeticError("marginal coefficient covariance is not positive definite")
        logdet = 2.0 * float(np.log(factor.diagonal()).sum())
        if not math.isfinite(logdet):
            raise ArithmeticError("marginal Gaussian solve is nonfinite")
        return factor, logdet

    def _whiten_x(factor: FloatArray) -> tuple[FloatArray, ...]:
        if not has_random:
            inv_sqrt = 1.0 / np.sqrt(factor)
            wx = x * inv_sqrt[:, None]
        else:
            wx, info = dtrtrs(factor, x, lower=1, trans=0, unitdiag=0, overwrite_b=0)
            if info != 0:
                raise ArithmeticError("marginal Gaussian solve is nonfinite")
        return tuple(np.ascontiguousarray(wx[:, i]) for i in range(fixed_count))

    def _whiten_vec(factor: FloatArray, vec: FloatArray) -> FloatArray:
        if not has_random:
            w = vec / np.sqrt(factor)
        else:
            w, info = dtrtrs(factor, vec, lower=1, trans=0, unitdiag=0, overwrite_b=0)
            if info != 0:
                raise ArithmeticError("marginal Gaussian solve is nonfinite")
        if not math.isfinite(float(np.dot(w, w))):
            raise ArithmeticError("marginal Gaussian solve is nonfinite")
        return w

    def _ll_from_factor(factor: FloatArray, logdet: float, vec: FloatArray) -> float:
        if not has_random:
            solved = vec / factor
            quadratic = float(np.dot(vec, solved))
            if not math.isfinite(quadratic):
                raise ArithmeticError("marginal Gaussian solve is nonfinite")
        else:
            w, info = dtrtrs(factor, vec, lower=1, trans=0, unitdiag=0, overwrite_b=0)
            if info != 0:
                raise ArithmeticError("marginal Gaussian solve is nonfinite")
            quadratic = float(np.dot(w, w))
            if not math.isfinite(quadratic):
                raise ArithmeticError("marginal Gaussian solve is nonfinite")
        value = -0.5 * (const_ll_term + logdet + quadratic)
        if not math.isfinite(value):
            raise ArithmeticError("marginal Gaussian log likelihood is nonfinite")
        return value

    for chain in range(chain_count):
        pi_chain, tau_chain = pi.copy(), tau.copy()
        group_pi, group_tau = pi[:, hyper_first].copy(), tau[:, hyper_first].copy()
        gamma = np.zeros((fixed_count, coefficient_count), dtype=np.bool_)
        beta = np.zeros((fixed_count, coefficient_count), dtype=np.float64)
        for i in range(fixed_count):
            for k in range(coefficient_count):
                probability = pi[i, k]
                if probability == 1.0:
                    gamma[i, k] = True
                elif probability > 0.0:
                    gamma[i, k] = rng.random() < probability
                if gamma[i, k]:
                    beta[i, k] = math.sqrt(tau[i, k]) * rng.normal()

        q_chain, s_chain = q.copy(), s.copy()
        cached_factors: list[FloatArray | None] = [None] * coefficient_count
        cached_logdets = np.zeros(coefficient_count, dtype=np.float64)
        cached_wx: list[tuple[FloatArray, ...] | None] = [None] * coefficient_count
        cached_info: list[tuple[float, ...] | None] = [None] * coefficient_count

        for iteration in range(iterations):
            log_likelihood = 0.0
            for k in range(coefficient_count):
                factor = cached_factors[k]
                if factor is None:
                    factor, logdet = _factor_marginal(q_chain[:, k], s_chain[:, k])
                    cached_factors[k] = factor
                    cached_logdets[k] = logdet
                    wx_cols = _whiten_x(factor)
                    cached_wx[k] = wx_cols
                    cached_info[k] = tuple(float(np.dot(wi, wi)) for wi in wx_cols)
                else:
                    logdet = float(cached_logdets[k])
                    wx_cols_opt = cached_wx[k]
                    if wx_cols_opt is None:
                        wx_cols = _whiten_x(factor)
                        cached_wx[k] = wx_cols
                        cached_info[k] = tuple(float(np.dot(wi, wi)) for wi in wx_cols)
                    else:
                        wx_cols = wx_cols_opt
                info_cols = cached_info[k]
                assert info_cols is not None
                residual = d[:, k] - x @ beta[:, k]
                whitened_residual = _whiten_vec(factor, residual)
                for i in range(fixed_count):
                    wi = wx_cols[i]
                    information = info_cols[i]
                    old = float(beta[i, k])
                    whitened_without = (
                        whitened_residual + wi * old if old != 0.0 else whitened_residual
                    )
                    if information <= 0.0 or not math.isfinite(information):
                        if information == 0.0:
                            bhat, conditional_variance = 0.0, np.inf
                        else:
                            raise ArithmeticError("fixed-effect conditional information is invalid")
                    else:
                        conditional_variance = 1.0 / information
                        bhat = conditional_variance * float(np.dot(wi, whitened_without))
                    if information > 0.0 and not math.isfinite(conditional_variance):
                        raise ArithmeticError(
                            "fixed-effect conditional variance is not representable"
                        )
                    new, included = _draw_fixed_coefficient(
                        bhat,
                        conditional_variance,
                        float(pi_chain[i, k]),
                        float(tau_chain[i, k]),
                        rng,
                    )
                    gamma[i, k] = included
                    beta[i, k] = new
                    whitened_residual = (
                        whitened_without - wi * new if new != 0.0 else whitened_without
                    )

                residual = d[:, k] - x @ beta[:, k]
                current_ll = _ll_from_factor(factor, logdet, residual)
                if estimate_variances:
                    likelihood_evaluations += 1
                    q_col = q_chain[:, k]
                    s_col = s_chain[:, k]
                    for group in range(random_group_count):
                        prop_sd = float(q_proposal[group, k])
                        if prop_sd == 0.0:
                            continue
                        proposals[group, k] += 1
                        old = float(q_col[group])
                        new = _propose_positive(old, prop_sd, rng)
                        q_col[group] = new
                        cand_factor, cand_logdet = _factor_marginal(q_col, s_col)
                        candidate_ll = _ll_from_factor(cand_factor, cand_logdet, residual)
                        likelihood_evaluations += 1
                        log_alpha = (
                            candidate_ll
                            - current_ll
                            + _log_inverse_gamma_ratio(
                                new,
                                old,
                                float(random_shape[group, k]),
                                float(random_scale[group, k]),
                            )
                            + float(log_ndtr(old / prop_sd))
                            - float(log_ndtr(new / prop_sd))
                        )
                        if math.isnan(log_alpha):
                            raise ArithmeticError("random variance MH acceptance ratio is NaN")
                        u_acc = rng.random()
                        if (u_acc == 0.0 and log_alpha > -math.inf) or (
                            u_acc > 0.0 and math.log(u_acc) < min(0.0, log_alpha)
                        ):
                            current_ll = candidate_ll
                            factor, logdet = cand_factor, cand_logdet
                            cached_factors[k] = factor
                            cached_logdets[k] = logdet
                            cached_wx[k] = None
                            cached_info[k] = None
                            acceptance[group, k] += 1
                        else:
                            q_col[group] = old
                    for group in range(residual_group_count):
                        prop_sd = float(s_proposal[group, k])
                        if prop_sd == 0.0:
                            continue
                        proposals[random_group_count + group, k] += 1
                        old = float(s_col[group])
                        new = _propose_positive(old, prop_sd, rng)
                        s_col[group] = new
                        cand_factor, cand_logdet = _factor_marginal(q_col, s_col)
                        candidate_ll = _ll_from_factor(cand_factor, cand_logdet, residual)
                        likelihood_evaluations += 1
                        log_alpha = (
                            candidate_ll
                            - current_ll
                            + _log_inverse_gamma_ratio(
                                new,
                                old,
                                float(residual_shape[group, k]),
                                float(residual_scale[group, k]),
                            )
                            + float(log_ndtr(old / prop_sd))
                            - float(log_ndtr(new / prop_sd))
                        )
                        if math.isnan(log_alpha):
                            raise ArithmeticError("residual variance MH acceptance ratio is NaN")
                        u_acc = rng.random()
                        if (u_acc == 0.0 and log_alpha > -math.inf) or (
                            u_acc > 0.0 and math.log(u_acc) < min(0.0, log_alpha)
                        ):
                            current_ll = candidate_ll
                            factor, logdet = cand_factor, cand_logdet
                            cached_factors[k] = factor
                            cached_logdets[k] = logdet
                            cached_wx[k] = None
                            cached_info[k] = None
                            acceptance[random_group_count + group, k] += 1
                        else:
                            s_col[group] = old

                log_likelihood += current_ll
                likelihood_evaluations += 1
                if effect_draws is not None and iteration >= warm:
                    sampled_effects = _sample_random_effects(
                        residual,
                        z,
                        random_groups,
                        q_chain,
                        residual_groups,
                        s_chain,
                        k,
                        rng,
                        eye_levels=eye_levels,
                    )

                    if (iteration - warm + 1) % thinning == 0:
                        effect_draws[chain, (iteration - warm + 1) // thinning - 1, :, k] = (
                            sampled_effects
                        )

            if hyper_arrays is not None:
                group_pi, group_tau = _draw_hyperparameters(
                    beta, gamma, hyper_groups, hyper_arrays, group_pi, group_tau, rng
                )
                pi_chain, tau_chain = group_pi[:, hyper_groups], group_tau[:, hyper_groups]
            if iteration >= warm and (iteration - warm + 1) % thinning == 0:
                index = (iteration - warm + 1) // thinning - 1
                coefficients_draws[chain, index] = beta
                inclusion_draws[chain, index] = gamma
                random_draws[chain, index] = q_chain
                residual_draws[chain, index] = s_chain
                likelihood_draws[chain, index] = log_likelihood
                if pi_draws is not None and tau_draws is not None:
                    pi_draws[chain, index] = group_pi
                    tau_draws[chain, index] = group_tau

    acceptance_rate = np.divide(
        acceptance, proposals, out=np.zeros_like(acceptance), where=proposals > 0
    )
    return WFMMCoefficientFit(
        _owned(coefficients_draws),
        _owned_bool(inclusion_draws),
        _owned(random_draws),
        _owned(residual_draws),
        None if effect_draws is None else _owned(effect_draws),
        _owned(likelihood_draws),
        summarize_chains(coefficients_draws),
        _owned_int(random_groups),
        _owned_int(residual_groups),
        _owned_int(partitions),
        _owned_int(scales),
        warm,
        bool(estimate_variances),
        _owned(acceptance_rate),
        likelihood_evaluations,
        _owned(proposals),
        thinning,
        None if pi_draws is None else _owned(pi_draws),
        None if tau_draws is None else _owned(tau_draws),
        None if hyper_arrays is None else _owned_int(hyper_labels),
        None if hyper_arrays is None else _owned_bool(hyper_arrays[4]),
    )
