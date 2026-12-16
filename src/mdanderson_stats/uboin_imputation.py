"""Stage-II U-BOIN delayed-efficacy models and multiple-imputation evaluation.

Includes:
- ``uboin_stage2_multiple_imputation``: averages complete-data posterior
  functionals over caller-supplied or fitted posterior-predictive efficacy
  probabilities (Eqs. 14-15 of Zhou, Lee & Yuan 2019, PMC7927960).
- ``fit_uboin_delayed_efficacy_model``: fits the scaled logistic regression
  model (Eqs. 12-13) predicting delayed binary efficacy from quickly observed
  biological/immune activity ``Y_I`` under the paper's independent priors.
- ``uboin_immune_admissibility``: exact closed-form Bayesian normal/Student-t
  insufficient-activity screen (Eqs. 16-17) under ``f(mu, sigma^2) propto sigma^-2``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.special import expit
from scipy.stats import t as student_t

from ._validation import FloatArray, count, finite, scalar
from .hierarchical_binomial import ChainSummary, summarize_chains
from .uboin_conduct import UBOINDesign, _int_scalar, _readonly

_MAX_PENDING = 1_000
_MAX_OBSERVED_IMMUNE = 1_000
_MAX_IMPUTATIONS = 1_000
_MAX_PREDICTIVE_CELLS = 100_000
_MAX_POSTERIOR_CELLS = 2_000_000
_MAX_DELAYED_FIT_WORK = 20_000_000


def _bounded_vector(value: ArrayLike, name: str, limit: int) -> NDArray[np.float64]:
    if isinstance(value, np.ndarray):
        if value.ndim != 1 or value.size > limit:
            raise ValueError(f"{name} must be a one-dimensional vector of at most {limit} values")
        if np.iscomplexobj(value):
            raise ValueError(f"{name} must contain real values")
    elif isinstance(value, (list, tuple)):
        if len(value) > limit or any(isinstance(item, (list, tuple, np.ndarray)) for item in value):
            raise ValueError(f"{name} must be a flat vector of at most {limit} values")
    else:
        raise ValueError(f"{name} must be a one-dimensional array or flat sequence")
    result = finite(value, name)
    if result.ndim != 1 or result.size > limit:
        raise ValueError(f"{name} must be a one-dimensional vector of at most {limit} values")
    return np.array(result, dtype=np.float64, copy=True)


def _predictive_matrix(value: ArrayLike) -> NDArray[np.float64]:
    if isinstance(value, np.ndarray):
        if value.ndim != 2 or value.shape[0] > _MAX_IMPUTATIONS or value.shape[1] > _MAX_PENDING:
            raise ValueError("efficacy_probabilities must be a bounded H by M matrix")
        if np.iscomplexobj(value):
            raise ValueError("efficacy_probabilities must be real")
        shape = value.shape
    elif isinstance(value, (list, tuple)):
        if len(value) > _MAX_IMPUTATIONS:
            raise ValueError("efficacy_probabilities has too many imputation rows")
        widths: list[int] = []
        for row in value:
            if not isinstance(row, (list, tuple, np.ndarray)):
                raise ValueError("efficacy_probabilities must be a rectangular H by M matrix")
            if isinstance(row, np.ndarray):
                if row.ndim != 1 or np.iscomplexobj(row):
                    raise ValueError("efficacy_probabilities rows must be real vectors")
                width = row.size
            else:
                if any(isinstance(item, (list, tuple, np.ndarray)) for item in row):
                    raise ValueError("efficacy_probabilities must be a rectangular H by M matrix")
                width = len(row)
            if width > _MAX_PENDING:
                raise ValueError("efficacy_probabilities has too many pending-patient columns")
            widths.append(width)
        if len(set(widths)) > 1:
            raise ValueError("efficacy_probabilities must be rectangular")
        shape = (len(value), widths[0] if widths else 0)
    else:
        raise ValueError("efficacy_probabilities must be a bounded two-dimensional array")
    if shape[0] < 5:
        raise ValueError("at least five posterior-predictive imputations are required")
    if shape[0] * shape[1] > _MAX_PREDICTIVE_CELLS:
        raise ValueError("efficacy probability matrix exceeds the 100,000-cell limit")
    result = finite(value, "efficacy_probabilities")
    if result.shape != shape or np.any((result < 0) | (result > 1)):
        raise ValueError("efficacy_probabilities must be finite probabilities in [0,1]")
    return np.array(result, dtype=np.float64, copy=True)


@dataclass(frozen=True)
class UBOINMIDecision:
    """Stage-II conduct and compact summaries over completed efficacy data."""

    stage: int
    action: str
    allocation_probabilities: NDArray[np.float64]
    next_dose: int | None
    selected_dose: int | None
    eliminated: NDArray[np.bool_]
    observed_counts: NDArray[np.float64]
    pending_dose: NDArray[np.int64]
    pending_toxicity: NDArray[np.int64]
    efficacy_probabilities: NDArray[np.float64]
    imputed_response: NDArray[np.bool_]
    mean_utility_by_imputation: NDArray[np.float64]
    low_efficacy_probability_by_imputation: NDArray[np.float64]
    overdose_probability: NDArray[np.float64]
    mean_utility: NDArray[np.float64]
    low_efficacy_probability: NDArray[np.float64]
    admissible: NDArray[np.bool_]


def uboin_stage2_multiple_imputation(
    design: UBOINDesign,
    observed_counts: ArrayLike,
    pending_dose: ArrayLike,
    pending_toxicity: ArrayLike,
    efficacy_probabilities: ArrayLike,
    *,
    current_dose: int,
    eliminated: ArrayLike | None = None,
    rng: np.random.Generator,
) -> UBOINMIDecision:
    """Average complete-data posterior functionals across pending-response MI.

    ``efficacy_probabilities[h, j]`` is the externally supplied predictive
    efficacy probability for pending patient ``j`` in posterior draw ``h``.
    A shared row therefore represents one predictive-model draw across that
    row's patients. Each row is completed independently and evaluated with
    the existing Dirichlet posterior; posterior counts are never pooled.
    ``observed_counts`` excludes pending patients, which are added exactly
    once from the two one-based pending ledgers. Efficacy is binary; toxicity
    may have two or three categories.
    """
    if not isinstance(design, UBOINDesign):
        raise TypeError("design must be a UBOINDesign")
    if not isinstance(rng, np.random.Generator):
        raise ValueError("rng must be an explicit numpy.random.Generator")
    prior_shape = np.asarray(design.prior).shape
    if prior_shape[-2] != 2 or design.response_level != 1:
        raise ValueError("multiple-imputation efficacy evaluation requires binary efficacy")

    observed, d, e, t = design._validate_counts(observed_counts)
    if e != 2:
        raise ValueError("multiple-imputation efficacy evaluation requires two efficacy categories")
    probabilities = _predictive_matrix(efficacy_probabilities)
    h, m = probabilities.shape
    doses = _bounded_vector(pending_dose, "pending_dose", _MAX_PENDING)
    tox = _bounded_vector(pending_toxicity, "pending_toxicity", _MAX_PENDING)
    if doses.size != m or tox.size != m:
        raise ValueError("pending_dose and pending_toxicity must match probability columns")
    dose_codes = count(doses, "pending_dose")
    tox_codes = count(tox, "pending_toxicity")
    if np.any((dose_codes < 1) | (dose_codes > d)):
        raise ValueError("pending_dose values must be one-based configured dose indices")
    if np.any((tox_codes < 1) | (tox_codes > t)):
        raise ValueError("pending_toxicity values must be one-based toxicity categories")
    if int(observed.sum()) + m > design.max_patients or int(observed.sum()) + m > 1_000:
        raise ValueError("observed plus pending patients exceed the design patient limit")
    if h * d * e * t > _MAX_POSTERIOR_CELLS:
        raise ValueError("imputation-by-posterior workload exceeds the 2,000,000-cell limit")

    current = _int_scalar(current_dose, "current_dose", 1, d)
    mask = design._mask(eliminated, d)
    conduct_counts = np.array(observed, copy=True)
    for dose, toxicity in zip(dose_codes, tox_codes, strict=True):
        conduct_counts[int(dose) - 1, 0, int(toxicity) - 1] += 1
    conduct_n = conduct_counts.sum(axis=(1, 2))
    if conduct_n.sum() == 0:
        raise ValueError("Stage II requires at least one observed or pending patient")
    if conduct_n[current - 1] == 0:
        raise ValueError(
            "current_dose must have treated patients in the observed-plus-pending ledger"
        )
    overdose = design._posterior(conduct_counts).overdose_probability

    # A single H x M tape is the only patient-by-imputation state retained.
    response_draws = rng.random((h, m)) < probabilities
    utility_rows = np.empty((h, d), dtype=np.float64)
    low_rows = np.empty((h, d), dtype=np.float64)
    for index in range(h):
        completed = np.array(observed, copy=True)
        for dose, toxicity, response in zip(
            dose_codes, tox_codes, response_draws[index], strict=True
        ):
            completed[int(dose) - 1, int(response), int(toxicity) - 1] += 1
        if int(completed.sum()) > 1_000 or np.any(completed > 1_000_000):
            raise ValueError("completed counts exceed posterior limits")
        posterior = design._posterior(completed)
        utility_rows[index] = posterior.mean_utility
        low_rows[index] = posterior.low_efficacy_probability

    # Centered averaging preserves exact equality for identical completions.
    mean_utility = utility_rows[0] + (utility_rows - utility_rows[0]).mean(axis=0)
    low_probability = low_rows[0] + (low_rows - low_rows[0]).mean(axis=0)
    admissible = (overdose <= design.safety_cutoff) & (low_probability <= design.efficacy_cutoff)
    action, allocation, next_dose, selected = design._stage2_action(
        conduct_counts, mask, mean_utility, admissible
    )
    return UBOINMIDecision(
        2,
        action,
        _readonly(allocation),
        next_dose,
        selected,
        _readonly(mask, dtype=np.bool_),
        _readonly(observed),
        _readonly(dose_codes, dtype=np.int64),
        _readonly(tox_codes, dtype=np.int64),
        _readonly(probabilities),
        _readonly(response_draws, dtype=np.bool_),
        _readonly(utility_rows),
        _readonly(low_rows),
        _readonly(overdose),
        _readonly(mean_utility),
        _readonly(low_probability),
        _readonly(admissible, dtype=np.bool_),
    )


@dataclass(frozen=True)
class UBOINImmuneActivity:
    """Closed-form Bayesian normal immune-activity summaries (Eqs. 16-17).

    Under ``Y_I | d=j ~ N(mu_{I,j}, sigma_j^2)`` with Jeffreys prior
    ``f(mu_{I,j}, sigma_j^2) propto sigma_j^-2``, the marginal posterior for
    ``mu_{I,j}`` given ``n_j >= 2`` observations is
    ``(mu_{I,j} - ybar_j) / (s_j / sqrt(n_j)) ~ t_{n_j - 1}``.
    Doses with fewer than two observations have an improper posterior and
    report ``NaN`` probability; they are not marked inadmissible.
    """

    n: NDArray[np.int64]
    sample_mean: FloatArray
    sample_sd: FloatArray
    insufficient_activity_probability: FloatArray
    admissible: NDArray[np.bool_]
    lower_mean: float
    cutoff: float


def uboin_immune_admissibility(
    doses: ArrayLike,
    immune_response: ArrayLike,
    *,
    n_doses: int,
    lower_mean: float,
    cutoff: float = 0.90,
) -> UBOINImmuneActivity:
    """Evaluate U-BOIN Eq. (16)-(17) insufficient-activity admissibility.

    A dose ``j`` is deemed inadmissible for insufficient biological/immune
    activity when ``n_j >= 2`` and ``Pr(mu_{I,j} < lower_mean | D) > cutoff``.
    Doses with ``n_j < 2`` have an improper posterior under the reference prior
    and remain admissible (with ``NaN`` probability) rather than assuming an
    unverified prior.
    """
    d = _int_scalar(n_doses, "n_doses", 1, 100)
    mu_lower = scalar(lower_mean, "lower_mean")
    c_i = scalar(cutoff, "cutoff")
    if not 0.0 < c_i < 1.0:
        raise ValueError("cutoff must lie strictly between 0 and 1")
    dose_vec = _bounded_vector(doses, "doses", _MAX_OBSERVED_IMMUNE)
    yi_vec = _bounded_vector(immune_response, "immune_response", _MAX_OBSERVED_IMMUNE)
    if dose_vec.size != yi_vec.size:
        raise ValueError("doses and immune_response must have matching lengths")
    dose_codes = count(dose_vec, "doses").astype(np.int64)
    if np.any((dose_codes < 1) | (dose_codes > d)):
        raise ValueError("doses must contain one-based integers in [1, n_doses]")

    n_by_dose = np.zeros(d, dtype=np.int64)
    means = np.full(d, np.nan, dtype=np.float64)
    sds = np.full(d, np.nan, dtype=np.float64)
    probs = np.full(d, np.nan, dtype=np.float64)
    admissible = np.ones(d, dtype=bool)
    for j in range(d):
        vals = yi_vec[dose_codes == j + 1]
        nj = int(vals.size)
        n_by_dose[j] = nj
        if nj == 0:
            continue
        mean_j = float(np.mean(vals))
        means[j] = mean_j
        if nj < 2:
            continue
        sd_j = float(np.std(vals, ddof=1))
        sds[j] = sd_j
        if sd_j == 0.0:
            # Degenerate zero-variance sample collapses the posterior at mean_j.
            prob_j = 1.0 if mean_j < mu_lower else 0.0
        else:
            t_stat = (mu_lower - mean_j) / (sd_j / float(np.sqrt(nj)))
            prob_j = float(student_t.cdf(t_stat, df=nj - 1))
        probs[j] = prob_j
        admissible[j] = prob_j <= c_i

    return UBOINImmuneActivity(
        n=_readonly(n_by_dose, dtype=np.int64),
        sample_mean=_readonly(means),
        sample_sd=_readonly(sds),
        insufficient_activity_probability=_readonly(probs),
        admissible=_readonly(admissible, dtype=np.bool_),
        lower_mean=mu_lower,
        cutoff=c_i,
    )


@dataclass(frozen=True)
class UBOINImmuneLogisticFit:
    """Posterior draws and predictive efficacy probabilities for U-BOIN Eq. (12)-(13).

    Model: ``logit(pi_E / lambda) = beta0 + beta1 * z_I`` with independent
    priors ``lambda ~ Unif(0, 1)``, ``beta0 ~ N(0, 1.25^2)``, and
    ``beta1 ~ Gamma(shape=1, rate=1.2)``. When ``standardize=True``,
    ``z_I = (Y_I - standardization_mean) / standardization_scale`` maps
    observed ``Y_I`` to sample mean 0 and sample SD 0.5 (ddof=1).

    ``diagnostics`` summarizes ``(beta0, beta1, lambda)`` in that order along
    the last axis using classical split R-hat and batch-means MCSE.
    ``predictive_probabilities`` has shape ``(imputations, n_pending)`` and
    can be passed directly to ``uboin_stage2_multiple_imputation``.
    """

    beta0_draws: FloatArray
    beta1_draws: FloatArray
    lambda_draws: FloatArray
    thinned_beta0: FloatArray
    thinned_beta1: FloatArray
    thinned_lambda: FloatArray
    standardization_mean: float
    standardization_scale: float
    acceptance_rate: FloatArray
    diagnostics: ChainSummary
    predictive_probabilities: FloatArray | None


def _log_posterior_scaled_logistic(
    theta: NDArray[np.float64], z: FloatArray, y: FloatArray
) -> float:
    """Unnormalized log-posterior for unconstrained (beta0, log(beta1), logit(lambda))."""
    beta0 = float(theta[0])
    u = float(theta[1])
    v = float(theta[2])
    if not (np.isfinite(beta0) and np.isfinite(u) and np.isfinite(v)):
        return -np.inf
    if u > 300.0 or abs(v) > 500.0 or abs(beta0) > 1e6:
        return -np.inf
    beta1 = float(np.exp(u))
    # Independent priors + Jacobian for beta1=exp(u) and lambda=expit(v):
    # log N(beta0; 0, 1.25^2) + log Exp(beta1; rate=1.2) + u + log(lam) + log(1-lam)
    log_lam = -float(np.logaddexp(0.0, -v))
    log_1mlam = -float(np.logaddexp(0.0, v))
    log_prior_jac = -0.5 * (beta0 / 1.25) ** 2 - 1.2 * beta1 + u + log_lam + log_1mlam
    if z.size == 0:
        return log_prior_jac
    eta = beta0 + beta1 * z
    # For y=1: log(lam * expit(eta)) = log_lam - logaddexp(0, -eta)
    # For y=0: log(1 - lam * expit(eta)) = logaddexp(0, log_1mlam + eta) - logaddexp(0, eta)
    ll_one = log_lam - np.logaddexp(0.0, -eta)
    ll_zero = np.logaddexp(0.0, log_1mlam + eta) - np.logaddexp(0.0, eta)
    ll = float(np.sum(np.where(y == 1.0, ll_one, ll_zero)))
    total = log_prior_jac + ll
    return total if np.isfinite(total) else -np.inf


def fit_uboin_delayed_efficacy_model(
    observed_immune: ArrayLike,
    observed_efficacy: ArrayLike,
    *,
    pending_immune: ArrayLike | None = None,
    imputations: int = 20,
    standardize: bool = True,
    chains: int = 4,
    warmup: int = 1_000,
    draws: int = 1_000,
    rng: np.random.Generator,
    max_work: int = 2_000_000,
) -> UBOINImmuneLogisticFit:
    """Sample U-BOIN Eq. (12)-(13) scaled logistic posterior and predict pending efficacy.

    Uses multi-chain random-walk Metropolis-Hastings on unconstrained
    ``(beta0, log(beta1), logit(lambda))`` with proposal scale/covariance
    adapted during warmup and frozen for all post-warmup draws. This is an
    explicit Python MCMC sampler for the paper's exact posterior (Eq. 13), not
    the paper's ARMS implementation.
    """
    if not isinstance(rng, np.random.Generator):
        raise ValueError("rng must be an explicit numpy.random.Generator")
    if not isinstance(standardize, (bool, np.bool_)):
        raise ValueError("standardize must be boolean")
    n_chains = _int_scalar(chains, "chains", 2, 16)
    n_warmup = _int_scalar(warmup, "warmup", 100, 100_000)
    n_draws = _int_scalar(draws, "draws", 20, 100_000)
    h = _int_scalar(imputations, "imputations", 5, _MAX_IMPUTATIONS)
    work_limit = _int_scalar(max_work, "max_work", 1, _MAX_DELAYED_FIT_WORK)
    if h > n_chains * n_draws:
        raise ValueError("imputations must not exceed chains * draws")

    obs_yi = _bounded_vector(observed_immune, "observed_immune", _MAX_OBSERVED_IMMUNE)
    obs_ye = _bounded_vector(observed_efficacy, "observed_efficacy", _MAX_OBSERVED_IMMUNE)
    if obs_yi.size != obs_ye.size or obs_yi.size == 0:
        raise ValueError("observed_immune and observed_efficacy must be matching nonempty vectors")
    if np.any((obs_ye != 0.0) & (obs_ye != 1.0)):
        raise ValueError("observed_efficacy must contain binary 0/1 outcomes")

    pend_yi: FloatArray | None = None
    if pending_immune is not None:
        pend_yi = _bounded_vector(pending_immune, "pending_immune", _MAX_PENDING)
        if h * pend_yi.size > _MAX_PREDICTIVE_CELLS:
            raise ValueError("predictive probability matrix exceeds the 100,000-cell limit")

    work = n_chains * (n_warmup + n_draws) * max(1, obs_yi.size)
    if work > work_limit:
        raise ValueError(f"delayed-efficacy fit work {work} exceeds max_work={work_limit}")

    if standardize:
        if obs_yi.size < 2:
            raise ValueError(
                "standardize=True requires at least two observed immune responses; "
                "pass standardize=False for pre-standardized values"
            )
        std_mean = float(np.mean(obs_yi))
        sd_val = float(np.std(obs_yi, ddof=1))
        if not np.isfinite(sd_val) or sd_val <= 0.0:
            raise ValueError(
                "cannot standardize constant observed_immune values; pass standardize=False"
            )
        std_scale = 2.0 * sd_val
    else:
        std_mean = 0.0
        std_scale = 1.0

    z_obs = (obs_yi - std_mean) / std_scale
    beta0_out = np.empty((n_chains, n_draws), dtype=np.float64)
    beta1_out = np.empty((n_chains, n_draws), dtype=np.float64)
    lam_out = np.empty((n_chains, n_draws), dtype=np.float64)
    acc_rates = np.empty(n_chains, dtype=np.float64)

    for c in range(n_chains):
        theta = rng.normal(loc=0.0, scale=0.4, size=3)
        current_lp = _log_posterior_scaled_logistic(theta, z_obs, obs_ye)
        chol = np.diag([0.6, 0.5, 0.6])
        scale = 1.0
        warmup_trace = np.empty((n_warmup, 3), dtype=np.float64)
        batch_accept = 0
        batch_len = 50
        for it in range(n_warmup):
            proposal = theta + scale * (chol @ rng.standard_normal(3))
            prop_lp = _log_posterior_scaled_logistic(proposal, z_obs, obs_ye)
            if np.log(rng.random()) < prop_lp - current_lp:
                theta = proposal
                current_lp = prop_lp
                batch_accept += 1
            warmup_trace[it] = theta
            if (it + 1) % batch_len == 0:
                rate = batch_accept / batch_len
                if rate < 0.20:
                    scale *= 0.8
                elif rate > 0.45:
                    scale *= 1.25
                scale = float(np.clip(scale, 0.05, 5.0))
                batch_accept = 0
                if it + 1 >= max(100, n_warmup // 2):
                    window = warmup_trace[max(0, it + 1 - n_warmup // 2) : it + 1]
                    cov = np.cov(window, rowvar=False) + 1e-4 * np.eye(3)
                    try:
                        chol = np.linalg.cholesky(cov) * (2.38 / np.sqrt(3.0))
                        scale = 1.0
                    except np.linalg.LinAlgError:
                        pass

        # Freeze proposal covariance and scale strictly for post-warmup sampling.
        post_accept = 0
        for it in range(n_draws):
            proposal = theta + scale * (chol @ rng.standard_normal(3))
            prop_lp = _log_posterior_scaled_logistic(proposal, z_obs, obs_ye)
            if np.log(rng.random()) < prop_lp - current_lp:
                theta = proposal
                current_lp = prop_lp
                post_accept += 1
            beta0_out[c, it] = theta[0]
            beta1_out[c, it] = float(np.exp(theta[1]))
            lam_out[c, it] = float(expit(theta[2]))
        acc_rates[c] = post_accept / n_draws

    stacked = np.stack((beta0_out, beta1_out, lam_out), axis=-1)
    diagnostics = summarize_chains(stacked)

    pooled_b0 = beta0_out.reshape(-1)
    pooled_b1 = beta1_out.reshape(-1)
    pooled_lam = lam_out.reshape(-1)
    indices = np.linspace(0, pooled_b0.size - 1, num=h, dtype=np.int64)
    thin_b0 = pooled_b0[indices]
    thin_b1 = pooled_b1[indices]
    thin_lam = pooled_lam[indices]

    pred: FloatArray | None = None
    if pend_yi is not None:
        z_pend = (pend_yi - std_mean) / std_scale
        eta_pred = thin_b0[:, None] + thin_b1[:, None] * z_pend[None, :]
        pred_raw = thin_lam[:, None] * expit(eta_pred)
        pred = _readonly(np.clip(pred_raw, 0.0, 1.0))

    return UBOINImmuneLogisticFit(
        beta0_draws=_readonly(beta0_out),
        beta1_draws=_readonly(beta1_out),
        lambda_draws=_readonly(lam_out),
        thinned_beta0=_readonly(thin_b0),
        thinned_beta1=_readonly(thin_b1),
        thinned_lambda=_readonly(thin_lam),
        standardization_mean=std_mean,
        standardization_scale=std_scale,
        acceptance_rate=_readonly(acc_rates),
        diagnostics=diagnostics,
        predictive_probabilities=pred,
    )
