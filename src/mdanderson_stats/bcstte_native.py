"""Native BCSTTE (Bayesian Chi-Square TTE) workflow matching ``BCSTTE.exe``.

Implements the verified statistical pipeline of MD Anderson's ``BCSTTE.exe``
(v1.0, August 15, 2006) across all seven time-to-event distribution families
(exponential, gamma, inverse-gamma, Weibull, log-normal, log-logistic, and
generalized log-odds-rate):

1. **Continuous right-censored MLE** in the User's Guide Section 4
   parameterizations (including the Shen-Thall survival function
   ``S(t) = (1 + c * (t / lambda)^phi)^(-1/c)`` for ``log_odds_rate``, verified
   against ``BCSTTE.exe`` on ``sample2.txt``).
2. **Laplace / observed Fisher-information posterior approximation**:
   draws ``theta ~ N(theta_hat, I(theta_hat)^(-1))`` rejected outside each
   family's valid parameter domain.
3. **Native ``Beta(5, 5)`` fallback sampler** (marked with ``*`` in the native
   HTML output): triggered when the observed Fisher information matrix is not
   positive definite or domain acceptance fails; draws each parameter
   independently as ``theta_d = theta_hat_d * (0.9 + 0.2 * B_d)`` with
   ``B_d ~ Beta(5, 5)``.
4. **Native right-censored & discrete Bayesian chi-square diagnostic**:
   - Right-censored observations: ``U ~ Uniform(F(t | theta), 1)`` (even when
     ``discrete=True``).
   - Rounded/discrete uncensored observations (``discrete=True``):
     ``U ~ Uniform(F(max(0, t - 0.5) | theta), F(t + 0.5 | theta))``.
   - Continuous uncensored observations: ``U = F(t | theta)``.
   - Equal-probability lower-inclusive bins ``bin = K - 1 if U >= 1 else floor(K * U)``.
5. **Single-quantile Rychlik p-value bounds** at ``q = 0.80, 0.90, 0.95``
   (reporting ``q = 0.95`` in Table 2, with selectable exact 1-based rank or
   native ``BCSTTE.exe`` indexing).
6. **BIC** (``-2 * log L(theta_hat) + p * log(n)``, using total sample size
   ``n``) and **DIC / effective parameter count** (standard Spiegelhalter DIC
   by default, with an explicit ``dic_method="native_independent_mh"`` option
   reproducing ``BCSTTE.exe``'s 5000-step independent-proposal MH where
   omission of the proposal density ratio yields ``p_D ~ p / 2``).
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from html import escape
from pathlib import Path
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike
from scipy import optimize, special

from ._validation import FloatArray, finite
from .bayesian_chi_square import (
    BCSTTERychlikBound,
    _event_indicator,
    bayesian_chi_square_censored_cdf,
    bcstte_rychlik_bound,
)
from .bcstte_report import (
    BCSTTE_FAMILIES,
    BCSTTEFamily,
    _duplicate_safe_object,
    _fmt,
    _label,
    _readonly_float,
    _require_keys,
    _strict_float,
    _strict_int,
    _write_text_atomic,
)

DICMethod = Literal["spiegelhalter", "native_independent_mh"]

_FORMAT_VERSION = 1
_MAX_JSON_BYTES = 4_194_304
_MAX_COMMENTS = 500
_LOG_SQRT_2PI = 0.5 * math.log(2.0 * math.pi)

_FAMILY_DISPLAY: dict[BCSTTEFamily, str] = {
    "exponential": "Exponential",
    "gamma": "Gamma",
    "inverse_gamma": "InverseGamma",
    "weibull": "Weibull",
    "lognormal": "LogNormal",
    "log_logistic": "LogLogistic",
    "log_odds_rate": "LogOddsRate",
}

_FAMILY_PARAM_NAMES: dict[BCSTTEFamily, tuple[str, ...]] = {
    "exponential": ("beta (scale/mean)",),
    "gamma": ("alpha (shape)", "beta (scale)"),
    "inverse_gamma": ("alpha (shape)", "beta (scale)"),
    "weibull": ("beta (shape)", "eta (scale)"),
    "lognormal": ("mu (log-location)", "sigma (log-sd)"),
    "log_logistic": ("k (shape)", "theta (-k*log(scale))"),
    "log_odds_rate": ("phi (shape)", "lambda (scale)", "c (odds-rate)"),
}

_NATIVE_NOTES: tuple[str, ...] = (
    "Native BCSTTE Laplace workflow: right-censored MLE with truncated MVN draws "
    "from the observed Fisher information.",
    "Non-PD Fisher information (flagged '*') triggers Beta(5, 5) fallback "
    "theta_d = mle_d * (0.9 + 0.2 * B_d).",
    "Right-censored PITs draw U ~ Uniform(F(t), 1); discrete events draw "
    "U ~ Uniform(F(max(0, t-0.5)), F(t+0.5)).",
    "BIC = -2*log L(mle) + p*log(n). Default DIC is Spiegelhalter; "
    "native_independent_mh reproduces BCSTTE.exe (p_D ~ p/2).",
)


def _valid_params(family: BCSTTEFamily, theta: FloatArray) -> bool:
    if not np.all(np.isfinite(theta)):
        return False
    if family == "exponential":
        return theta.size == 1 and float(theta[0]) > 0.0
    if family in {"gamma", "inverse_gamma", "weibull"}:
        return theta.size == 2 and float(theta[0]) > 0.0 and float(theta[1]) > 0.0
    if family == "lognormal":
        return theta.size == 2 and float(theta[1]) > 0.0
    if family == "log_logistic":
        return theta.size == 2 and float(theta[0]) > 0.0
    if family == "log_odds_rate":
        return (
            theta.size == 3
            and float(theta[0]) > 0.0
            and float(theta[1]) > 0.0
            and float(theta[2]) > 0.0
        )
    raise ValueError(f"unsupported family: {family!r}")


def _to_native_params(family: BCSTTEFamily, u: FloatArray) -> FloatArray:
    """Map unconstrained optimization coordinates to Section 4 native parameters."""
    if family == "exponential":
        return np.array([math.exp(float(np.clip(u[0], -50.0, 50.0)))], dtype=np.float64)
    if family in {"gamma", "inverse_gamma", "weibull"}:
        return np.array(
            [
                math.exp(float(np.clip(u[0], -30.0, 30.0))),
                math.exp(float(np.clip(u[1], -50.0, 50.0))),
            ],
            dtype=np.float64,
        )
    if family == "lognormal":
        return np.array(
            [float(np.clip(u[0], -50.0, 50.0)), math.exp(float(np.clip(u[1], -30.0, 30.0)))],
            dtype=np.float64,
        )
    if family == "log_logistic":
        return np.array(
            [math.exp(float(np.clip(u[0], -30.0, 30.0))), float(np.clip(u[1], -200.0, 200.0))],
            dtype=np.float64,
        )
    if family == "log_odds_rate":
        return np.array(
            [
                math.exp(float(np.clip(u[0], -30.0, 20.0))),
                math.exp(float(np.clip(u[1], -50.0, 50.0))),
                math.exp(float(np.clip(u[2], -30.0, 20.0))),
            ],
            dtype=np.float64,
        )
    raise ValueError(f"unsupported family: {family!r}")


def _log_likelihood(
    family: BCSTTEFamily,
    theta: FloatArray,
    times: FloatArray,
    events: np.ndarray,
) -> float:
    """Evaluate exact continuous right-censored log-likelihood in Section 4 coordinates."""
    if not _valid_params(family, theta):
        return -np.inf

    t_ev = times[events]
    t_ce = times[~events]
    with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
        if family == "exponential":
            beta = float(theta[0])
            ll = -t_ev.size * math.log(beta) - float(np.sum(times)) / beta
        elif family == "gamma":
            alpha, beta = float(theta[0]), float(theta[1])
            log_norm = special.gammaln(alpha) + alpha * math.log(beta)
            ll_ev = float(np.sum((alpha - 1.0) * np.log(t_ev) - t_ev / beta - log_norm))
            if t_ce.size > 0:
                s_ce = special.gammaincc(alpha, t_ce / beta)
                if np.any(s_ce <= 0.0):
                    return -np.inf
                ll_ce = float(np.sum(np.log(s_ce)))
            else:
                ll_ce = 0.0
            ll = ll_ev + ll_ce
        elif family == "inverse_gamma":
            alpha, beta = float(theta[0]), float(theta[1])
            log_norm = alpha * math.log(beta) - special.gammaln(alpha)
            ll_ev = float(np.sum(log_norm - (alpha + 1.0) * np.log(t_ev) - beta / t_ev))
            if t_ce.size > 0:
                s_ce = special.gammainc(alpha, beta / t_ce)
                if np.any(s_ce <= 0.0):
                    return -np.inf
                ll_ce = float(np.sum(np.log(s_ce)))
            else:
                ll_ce = 0.0
            ll = ll_ev + ll_ce
        elif family == "weibull":
            beta, eta = float(theta[0]), float(theta[1])
            log_eta = math.log(eta)
            z_ev = beta * (np.log(t_ev) - log_eta)
            if np.any(z_ev > 500.0):
                return -np.inf
            ll_ev = float(
                np.sum(
                    math.log(beta)
                    - log_eta
                    + (beta - 1.0) * (np.log(t_ev) - log_eta)
                    - np.exp(z_ev)
                )
            )
            if t_ce.size > 0:
                z_ce = beta * (np.log(t_ce) - log_eta)
                if np.any(z_ce > 500.0):
                    return -np.inf
                ll_ce = float(-np.sum(np.exp(z_ce)))
            else:
                ll_ce = 0.0
            ll = ll_ev + ll_ce
        elif family == "lognormal":
            mu, sigma = float(theta[0]), float(theta[1])
            log_ev = np.log(t_ev)
            z_ev = (log_ev - mu) / sigma
            ll_ev = float(np.sum(-log_ev - math.log(sigma) - _LOG_SQRT_2PI - 0.5 * z_ev * z_ev))
            if t_ce.size > 0:
                z_ce = (np.log(t_ce) - mu) / sigma
                ll_ce = float(np.sum(special.log_ndtr(-z_ce)))
            else:
                ll_ce = 0.0
            ll = ll_ev + ll_ce
        elif family == "log_logistic":
            k, th = float(theta[0]), float(theta[1])
            log_ev = np.log(t_ev)
            eta_ev = th + k * log_ev
            ll_ev = float(
                np.sum(math.log(k) + th + (k - 1.0) * log_ev - 2.0 * np.logaddexp(0.0, eta_ev))
            )
            if t_ce.size > 0:
                eta_ce = th + k * np.log(t_ce)
                ll_ce = float(np.sum(-np.logaddexp(0.0, eta_ce)))
            else:
                ll_ce = 0.0
            ll = ll_ev + ll_ce
        elif family == "log_odds_rate":
            phi, lam, c = float(theta[0]), float(theta[1]), float(theta[2])
            log_lam = math.log(lam)
            log_c = math.log(c)
            z_ev = phi * (np.log(t_ev) - log_lam)
            if c < 1e-8:
                if np.any(z_ev > 500.0):
                    return -np.inf
                ll_ev = float(
                    np.sum(
                        math.log(phi)
                        - log_lam
                        + (phi - 1.0) * (np.log(t_ev) - log_lam)
                        - np.exp(z_ev)
                    )
                )
                if t_ce.size > 0:
                    z_ce = phi * (np.log(t_ce) - log_lam)
                    if np.any(z_ce > 500.0):
                        return -np.inf
                    ll_ce = float(-np.sum(np.exp(z_ce)))
                else:
                    ll_ce = 0.0
            else:
                log1p_ev = np.logaddexp(0.0, log_c + z_ev)
                ll_ev = float(
                    np.sum(
                        math.log(phi)
                        - log_lam
                        + (phi - 1.0) * (np.log(t_ev) - log_lam)
                        - (1.0 / c + 1.0) * log1p_ev
                    )
                )
                if t_ce.size > 0:
                    z_ce = phi * (np.log(t_ce) - log_lam)
                    ll_ce = float(np.sum(-(1.0 / c) * np.logaddexp(0.0, log_c + z_ce)))
                else:
                    ll_ce = 0.0
            ll = ll_ev + ll_ce
        else:
            raise ValueError(f"unsupported family: {family!r}")

    return ll if math.isfinite(ll) else -np.inf


def _evaluate_cdf_matrix(
    family: BCSTTEFamily,
    draws: FloatArray,
    times: FloatArray,
) -> FloatArray:
    """Evaluate CDF matrix of shape ``(J, n)`` for nonnegative times."""
    t = np.asarray(times, dtype=np.float64)[None, :]
    pos = t > 0.0
    out = np.zeros((draws.shape[0], times.size), dtype=np.float64)
    if not np.any(pos):
        return out

    t_pos = np.where(pos, t, 1.0)
    log_t = np.log(t_pos)

    with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
        if family == "exponential":
            beta = draws[:, 0:1]
            cdf = -np.expm1(-t_pos / beta)
        elif family == "gamma":
            alpha = draws[:, 0:1]
            beta = draws[:, 1:2]
            cdf = special.gammainc(alpha, t_pos / beta)
        elif family == "inverse_gamma":
            alpha = draws[:, 0:1]
            beta = draws[:, 1:2]
            cdf = special.gammaincc(alpha, beta / t_pos)
        elif family == "weibull":
            beta = draws[:, 0:1]
            eta = draws[:, 1:2]
            z = np.clip(beta * (log_t - np.log(eta)), -700.0, 700.0)
            cdf = -np.expm1(-np.exp(z))
        elif family == "lognormal":
            mu = draws[:, 0:1]
            sigma = draws[:, 1:2]
            cdf = special.ndtr((log_t - mu) / sigma)
        elif family == "log_logistic":
            k = draws[:, 0:1]
            th = draws[:, 1:2]
            cdf = special.expit(th + k * log_t)
        elif family == "log_odds_rate":
            phi = draws[:, 0:1]
            lam = draws[:, 1:2]
            c = draws[:, 2:3]
            z = phi * (log_t - np.log(lam))
            small_c = c < 1e-8
            log_s_weib = -np.exp(np.clip(z, -700.0, 700.0))
            log_s_gen = -(1.0 / np.where(small_c, 1.0, c)) * np.logaddexp(
                0.0, np.log(np.where(small_c, 1.0, c)) + z
            )
            log_s = np.where(small_c, log_s_weib, log_s_gen)
            cdf = -np.expm1(log_s)
        else:
            raise ValueError(f"unsupported family: {family!r}")

    out = np.where(pos, np.clip(cdf, 0.0, 1.0), 0.0)
    return out


def _initial_guesses(
    family: BCSTTEFamily,
    times: FloatArray,
    events: np.ndarray,
) -> list[FloatArray]:
    """Generate unconstrained starting points for MLE optimization."""
    t_ev = times[events]
    d = max(1, int(t_ev.size))
    exp_scale = max(1e-8, float(np.sum(times)) / d)
    log_ev = np.log(np.maximum(t_ev, 1e-12))
    mu0 = float(np.mean(log_ev))
    sd0 = max(0.15, float(np.std(log_ev)) if t_ev.size > 1 else 1.0)
    log_s = math.log(exp_scale)

    if family == "gamma":
        var0 = float(np.var(t_ev)) if t_ev.size > 1 else exp_scale * exp_scale
        mean0 = max(1e-8, float(np.mean(t_ev)))
        shape0 = max(0.2, min(50.0, (mean0 * mean0) / max(var0, 1e-12)))
        scale0 = max(1e-8, mean0 / shape0)
        return [
            np.array([math.log(shape0), math.log(scale0)]),
            np.array([0.0, log_s]),
            np.array([math.log(2.0), math.log(exp_scale / 2.0)]),
        ]
    if family == "inverse_gamma":
        inv_ev = 1.0 / np.maximum(t_ev, 1e-12)
        mean_inv = float(np.mean(inv_ev))
        var_inv = float(np.var(inv_ev)) if t_ev.size > 1 else mean_inv * mean_inv
        a0 = max(0.3, min(50.0, (mean_inv * mean_inv) / max(var_inv, 1e-12)))
        b0 = max(1e-8, a0 / max(mean_inv, 1e-12))
        return [
            np.array([math.log(a0), math.log(b0)]),
            np.array([0.0, log_s]),
            np.array([math.log(2.0), math.log(exp_scale)]),
        ]
    if family == "weibull":
        shape0 = max(0.25, min(20.0, 1.2825 / sd0))
        scale0 = max(1e-8, math.exp(mu0 + 0.5772 / shape0))
        return [
            np.array([math.log(shape0), math.log(scale0)]),
            np.array([0.0, log_s]),
            np.array([math.log(2.0), math.log(exp_scale)]),
        ]
    if family == "lognormal":
        return [
            np.array([mu0, math.log(sd0)]),
            np.array([log_s, 0.0]),
        ]
    if family == "log_logistic":
        k0 = max(0.25, min(20.0, (math.pi / math.sqrt(3.0)) / sd0))
        th0 = -k0 * mu0
        return [
            np.array([math.log(k0), th0]),
            np.array([0.0, -log_s]),
            np.array([math.log(2.0), -2.0 * log_s]),
        ]
    if family == "log_odds_rate":
        shape0 = max(0.25, min(20.0, 1.2825 / sd0))
        scale0 = max(1e-8, math.exp(mu0 + 0.5772 / shape0))
        return [
            np.array([math.log(shape0), math.log(scale0), math.log(0.5)]),
            np.array([math.log(shape0), math.log(scale0), math.log(1e-4)]),
            np.array([math.log(shape0), math.log(scale0), math.log(2.0)]),
            np.array([0.0, log_s, math.log(0.2)]),
        ]
    return [np.array([log_s])]


def _fit_mle(
    family: BCSTTEFamily,
    times: FloatArray,
    events: np.ndarray,
) -> tuple[FloatArray, float]:
    """Find the continuous right-censored MLE in Section 4 native coordinates."""
    if family == "exponential":
        beta_hat = float(np.sum(times)) / float(np.count_nonzero(events))
        theta = np.array([beta_hat], dtype=np.float64)
        return theta, _log_likelihood(family, theta, times, events)

    if family == "lognormal" and bool(np.all(events)):
        log_t = np.log(times)
        mu_hat = float(np.mean(log_t))
        sigma_hat = float(np.std(log_t, ddof=0))
        if sigma_hat > 0.0:
            theta = np.array([mu_hat, sigma_hat], dtype=np.float64)
            return theta, _log_likelihood(family, theta, times, events)

    def nll_u(u: FloatArray) -> float:
        theta = _to_native_params(family, u)
        ll = _log_likelihood(family, theta, times, events)
        if not math.isfinite(ll):
            return 1e30
        return -ll

    best_u: FloatArray | None = None
    best_nll = float("inf")

    for start in _initial_guesses(family, times, events):
        res_bfgs = optimize.minimize(
            nll_u,
            start,
            method="L-BFGS-B",
            options={"ftol": 1e-12, "gtol": 1e-8, "maxiter": 400},
        )
        cand_u = np.asarray(res_bfgs.x, dtype=np.float64)
        cand_val = nll_u(cand_u)
        if cand_val < best_nll:
            best_nll = cand_val
            best_u = cand_u

        res_nm = optimize.minimize(
            nll_u,
            cand_u,
            method="Nelder-Mead",
            options={"xatol": 1e-9, "fatol": 1e-11, "maxiter": 800},
        )
        nm_u = np.asarray(res_nm.x, dtype=np.float64)
        nm_val = nll_u(nm_u)
        if nm_val < best_nll:
            best_nll = nm_val
            best_u = nm_u

    if best_u is None or not math.isfinite(best_nll) or best_nll >= 1e29:
        raise RuntimeError(f"failed to find finite MLE for {family}")

    theta_hat = _to_native_params(family, best_u)
    ll_hat = _log_likelihood(family, theta_hat, times, events)
    return theta_hat, ll_hat


def _observed_fisher_information(
    family: BCSTTEFamily,
    theta_hat: FloatArray,
    times: FloatArray,
    events: np.ndarray,
) -> FloatArray:
    """Compute observed Fisher information ``nabla^2 (-log L)`` in Section 4 coordinates."""
    if family == "exponential":
        d = float(np.count_nonzero(events))
        beta = float(theta_hat[0])
        return np.array([[d / (beta * beta)]], dtype=np.float64)

    dim = theta_hat.size
    positive_mask = {
        "gamma": (True, True),
        "inverse_gamma": (True, True),
        "weibull": (True, True),
        "lognormal": (False, True),
        "log_logistic": (True, False),
        "log_odds_rate": (True, True, True),
    }[family]

    steps = np.empty(dim, dtype=np.float64)
    for i in range(dim):
        h = 1e-4 * max(1.0, abs(float(theta_hat[i])))
        if positive_mask[i]:
            h = min(h, 0.25 * float(theta_hat[i]))
        steps[i] = max(h, 1e-10)

    def nll(theta: FloatArray) -> float:
        val = _log_likelihood(family, theta, times, events)
        return -val if math.isfinite(val) else float("nan")

    f0 = nll(theta_hat)
    hess = np.empty((dim, dim), dtype=np.float64)
    for i in range(dim):
        ei = np.zeros(dim, dtype=np.float64)
        ei[i] = steps[i]
        fp = nll(theta_hat + ei)
        fm = nll(theta_hat - ei)
        hess[i, i] = (fp - 2.0 * f0 + fm) / (steps[i] * steps[i])
        for j in range(i + 1, dim):
            ej = np.zeros(dim, dtype=np.float64)
            ej[j] = steps[j]
            fpp = nll(theta_hat + ei + ej)
            fpm = nll(theta_hat + ei - ej)
            fmp = nll(theta_hat - ei + ej)
            fmm = nll(theta_hat - ei - ej)
            val = (fpp - fpm - fmp + fmm) / (4.0 * steps[i] * steps[j])
            hess[i, j] = val
            hess[j, i] = val
    return hess


def bcstte_fallback_draws(
    mle: ArrayLike,
    draws: int,
    *,
    rng: int | np.random.Generator,
) -> FloatArray:
    """Draw native ``BCSTTE.exe`` ``Beta(5, 5)`` fallback parameter perturbations.

    Verified from ``BCSTTE.exe`` (address ``0x0041be20``): when the observed
    Fisher information matrix is not positive definite, each coordinate is
    drawn independently as ``theta_d = mle_d * (0.9 + 0.2 * B_d)`` where
    ``B_d ~ Beta(5, 5)``, concentrating smoothly on ``[0.9 * mle_d, 1.1 * mle_d]``.
    """
    center = finite(mle, "mle")
    if center.ndim != 1 or center.size < 1:
        raise ValueError("mle must be a nonempty one-dimensional vector")
    n_draws = _strict_int(draws, "draws", 1, 100_000)
    generator = rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng)
    beta_draws = generator.beta(5.0, 5.0, size=(n_draws, center.size))
    result = center[None, :] * (0.9 + 0.2 * beta_draws)
    return _readonly_float(result)


def _sample_native_posterior(
    family: BCSTTEFamily,
    theta_hat: FloatArray,
    fisher: FloatArray,
    draws: int,
    rng: np.random.Generator,
    *,
    force_fallback: bool = False,
) -> tuple[FloatArray, bool, FloatArray | None]:
    """Sample from truncated N(theta_hat, I^-1), falling back to Beta(5, 5) on failure."""
    if not force_fallback and np.all(np.isfinite(fisher)):
        try:
            np.linalg.cholesky(fisher)
            cov = np.linalg.inv(fisher)
            cov = 0.5 * (cov + cov.T)
            chol = np.linalg.cholesky(cov)
        except np.linalg.LinAlgError:
            pass
        else:
            collected: list[FloatArray] = []
            max_batches = 64
            batch_size = max(draws * 2, 128)
            for _ in range(max_batches):
                z = rng.standard_normal((batch_size, theta_hat.size))
                candidates = theta_hat[None, :] + z @ chol.T
                for row in candidates:
                    if _valid_params(family, row):
                        collected.append(row)
                        if len(collected) >= draws:
                            return np.asarray(collected[:draws], dtype=np.float64), False, chol
            # Domain acceptance collapsed — trigger native Beta(5, 5) fallback.

    fallback = np.array(bcstte_fallback_draws(theta_hat, draws, rng=rng), dtype=np.float64)
    return fallback, True, None


def _compute_dic(
    family: BCSTTEFamily,
    theta_hat: FloatArray,
    posterior_draws: FloatArray,
    chol_cov: FloatArray | None,
    times: FloatArray,
    events: np.ndarray,
    *,
    dic_method: DICMethod,
    dic_draws: int,
    rng: np.random.Generator,
) -> tuple[float, float]:
    """Compute DIC and effective parameter count ``p_D``."""
    if dic_method == "spiegelhalter":
        deviances = np.empty(posterior_draws.shape[0], dtype=np.float64)
        valid_rows: list[FloatArray] = []
        valid_devs: list[float] = []
        for row in posterior_draws:
            ll = _log_likelihood(family, row, times, events)
            if math.isfinite(ll):
                valid_rows.append(row)
                valid_devs.append(-2.0 * ll)
        if not valid_devs:
            return float("nan"), float("nan")
        deviances = np.asarray(valid_devs, dtype=np.float64)
        d_bar = float(np.mean(deviances))
        theta_bar = np.mean(np.asarray(valid_rows, dtype=np.float64), axis=0)
        ll_bar = _log_likelihood(family, theta_bar, times, events)
        if not math.isfinite(ll_bar):
            return float("nan"), float("nan")
        d_theta_bar = -2.0 * ll_bar
        p_d = d_bar - d_theta_bar
        return d_bar + p_d, p_d

    # Exact native BCSTTE.exe DIC chain (independent Gaussian proposal, no proposal ratio).
    curr = theta_hat.copy()
    curr_nll = -_log_likelihood(family, curr, times, events)
    sum_theta = np.zeros_like(curr)
    sum_dev = 0.0
    for _ in range(dic_draws):
        if chol_cov is not None:
            prop = theta_hat + rng.standard_normal(theta_hat.size) @ chol_cov.T
        else:
            prop = theta_hat * (0.9 + 0.2 * rng.beta(5.0, 5.0, size=theta_hat.size))
        if _valid_params(family, prop):
            prop_ll = _log_likelihood(family, prop, times, events)
            if math.isfinite(prop_ll):
                prop_nll = -prop_ll
                if (curr_nll - prop_nll) > math.log(max(float(rng.random()), 1e-300)):
                    curr = prop
                    curr_nll = prop_nll
        sum_theta += curr
        sum_dev += 2.0 * curr_nll
    d_bar = sum_dev / dic_draws
    theta_bar = sum_theta / dic_draws
    d_theta_bar = -2.0 * _log_likelihood(family, theta_bar, times, events)
    p_d = d_bar - d_theta_bar
    return d_bar + p_d, p_d


@dataclass(frozen=True, slots=True)
class BCSTTENativeFamilyResult:
    """Native BCSTTE Table 2 & Table 3 summary for one TTE family."""

    family: BCSTTEFamily
    display_name: str
    bins: int
    degrees_of_freedom: int
    posterior_draws: int
    mean_x2: float
    var_x2: float
    quantile_80: float
    rychlik_p_bound_80: float
    quantile_90: float
    rychlik_p_bound_90: float
    quantile_95: float
    rychlik_p_bound_95: float
    bic: float
    dic: float
    dic_effective_params: float
    log_likelihood_mle: float
    used_fallback: bool
    parameter_names: tuple[str, ...]
    mle_parameters: tuple[float, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "family": self.family,
            "display_name": self.display_name,
            "bins": int(self.bins),
            "degrees_of_freedom": int(self.degrees_of_freedom),
            "posterior_draws": int(self.posterior_draws),
            "mean_x2": float(self.mean_x2),
            "var_x2": float(self.var_x2),
            "quantile_80": float(self.quantile_80),
            "rychlik_p_bound_80": float(self.rychlik_p_bound_80),
            "quantile_90": float(self.quantile_90),
            "rychlik_p_bound_90": float(self.rychlik_p_bound_90),
            "quantile_95": float(self.quantile_95),
            "rychlik_p_bound_95": float(self.rychlik_p_bound_95),
            "bic": float(self.bic),
            "dic": float(self.dic),
            "dic_effective_params": float(self.dic_effective_params),
            "log_likelihood_mle": float(self.log_likelihood_mle),
            "used_fallback": bool(self.used_fallback),
            "parameter_names": list(self.parameter_names),
            "mle_parameters": [float(v) for v in self.mle_parameters],
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> BCSTTENativeFamilyResult:
        keys = {
            "family",
            "display_name",
            "bins",
            "degrees_of_freedom",
            "posterior_draws",
            "mean_x2",
            "var_x2",
            "quantile_80",
            "rychlik_p_bound_80",
            "quantile_90",
            "rychlik_p_bound_90",
            "quantile_95",
            "rychlik_p_bound_95",
            "bic",
            "dic",
            "dic_effective_params",
            "log_likelihood_mle",
            "used_fallback",
            "parameter_names",
            "mle_parameters",
        }
        data = _require_keys(payload, keys, "native family result")
        if data["family"] not in BCSTTE_FAMILIES:
            raise ValueError(f"unsupported family: {data['family']!r}")
        if not isinstance(data["used_fallback"], bool):
            raise ValueError("used_fallback must be a bool")
        names = data["parameter_names"]
        params = data["mle_parameters"]
        if (
            not isinstance(names, list)
            or not isinstance(params, list)
            or len(names) != len(params)
            or not 1 <= len(params) <= 3
        ):
            raise ValueError("parameter_names and mle_parameters must have matching length 1..3")
        return cls(
            family=data["family"],
            display_name=_label(data["display_name"], "display_name"),
            bins=_strict_int(data["bins"], "bins", 2, 1000),
            degrees_of_freedom=_strict_int(
                data["degrees_of_freedom"], "degrees_of_freedom", 1, 999
            ),
            posterior_draws=_strict_int(data["posterior_draws"], "posterior_draws", 1, 100_000),
            mean_x2=_strict_float(data["mean_x2"], "mean_x2"),
            var_x2=_strict_float(data["var_x2"], "var_x2"),
            quantile_80=_strict_float(data["quantile_80"], "quantile_80"),
            rychlik_p_bound_80=_strict_float(data["rychlik_p_bound_80"], "rychlik_p_bound_80"),
            quantile_90=_strict_float(data["quantile_90"], "quantile_90"),
            rychlik_p_bound_90=_strict_float(data["rychlik_p_bound_90"], "rychlik_p_bound_90"),
            quantile_95=_strict_float(data["quantile_95"], "quantile_95"),
            rychlik_p_bound_95=_strict_float(data["rychlik_p_bound_95"], "rychlik_p_bound_95"),
            bic=_strict_float(data["bic"], "bic"),
            dic=_strict_float(data["dic"], "dic"),
            dic_effective_params=_strict_float(
                data["dic_effective_params"], "dic_effective_params"
            ),
            log_likelihood_mle=_strict_float(data["log_likelihood_mle"], "log_likelihood_mle"),
            used_fallback=data["used_fallback"],
            parameter_names=tuple(_label(n, "parameter name") for n in names),
            mle_parameters=tuple(_strict_float(v, "mle parameter") for v in params),
        )


@dataclass(frozen=True, slots=True)
class BCSTTENativeReport:
    """Three-table native BCSTTE report supporting complete, censored, and discrete data."""

    title: str
    n_observations: int
    n_events: int
    n_censored: int
    discrete: bool
    bins: int
    degrees_of_freedom: int
    numreps: int
    seed: int
    dic_method: DICMethod
    native_rychlik_indexing: bool
    comments: tuple[str, ...]
    families: tuple[BCSTTENativeFamilyResult, ...]
    notes: tuple[str, ...] = field(default_factory=lambda: _NATIVE_NOTES)

    def to_dict(self) -> dict[str, Any]:
        return {
            "format": "mdanderson-stats.bcstte-native-report",
            "version": _FORMAT_VERSION,
            "title": self.title,
            "n_observations": int(self.n_observations),
            "n_events": int(self.n_events),
            "n_censored": int(self.n_censored),
            "discrete": bool(self.discrete),
            "bins": int(self.bins),
            "degrees_of_freedom": int(self.degrees_of_freedom),
            "numreps": int(self.numreps),
            "seed": int(self.seed),
            "dic_method": self.dic_method,
            "native_rychlik_indexing": bool(self.native_rychlik_indexing),
            "comments": list(self.comments),
            "families": [f.to_dict() for f in self.families],
            "notes": list(self.notes),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> BCSTTENativeReport:
        keys = {
            "format",
            "version",
            "title",
            "n_observations",
            "n_events",
            "n_censored",
            "discrete",
            "bins",
            "degrees_of_freedom",
            "numreps",
            "seed",
            "dic_method",
            "native_rychlik_indexing",
            "comments",
            "families",
            "notes",
        }
        data = _require_keys(payload, keys, "BCSTTE native report")
        if data["format"] != "mdanderson-stats.bcstte-native-report":
            raise ValueError(f"unsupported report format: {data['format']!r}")
        if _strict_int(data["version"], "version", 1, 1) != _FORMAT_VERSION:
            raise ValueError("unsupported BCSTTE native report version")
        if not isinstance(data["discrete"], bool):
            raise ValueError("discrete must be a bool")
        if not isinstance(data["native_rychlik_indexing"], bool):
            raise ValueError("native_rychlik_indexing must be a bool")
        if data["dic_method"] not in {"spiegelhalter", "native_independent_mh"}:
            raise ValueError("invalid dic_method")
        raw_comments = data["comments"]
        raw_families = data["families"]
        raw_notes = data["notes"]
        if not isinstance(raw_comments, list) or len(raw_comments) > _MAX_COMMENTS:
            raise ValueError("invalid comments list")
        if not isinstance(raw_families, list) or not 1 <= len(raw_families) <= 7:
            raise ValueError("families must contain 1..7 entries")
        if not isinstance(raw_notes, list) or len(raw_notes) > 20:
            raise ValueError("invalid notes list")
        return cls(
            title=_label(data["title"], "title"),
            n_observations=_strict_int(data["n_observations"], "n_observations", 2, 1_000_000),
            n_events=_strict_int(data["n_events"], "n_events", 1, 1_000_000),
            n_censored=_strict_int(data["n_censored"], "n_censored", 0, 1_000_000),
            discrete=data["discrete"],
            bins=_strict_int(data["bins"], "bins", 2, 1000),
            degrees_of_freedom=_strict_int(
                data["degrees_of_freedom"], "degrees_of_freedom", 1, 999
            ),
            numreps=_strict_int(data["numreps"], "numreps", 1, 100_000),
            seed=_strict_int(data["seed"], "seed", 0, 2**63 - 1),
            dic_method=data["dic_method"],
            native_rychlik_indexing=data["native_rychlik_indexing"],
            comments=tuple(_label(c, "comment") for c in raw_comments),
            families=tuple(BCSTTENativeFamilyResult.from_dict(f) for f in raw_families),
            notes=tuple(_label(n, "note") for n in raw_notes),
        )

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, allow_nan=False) + "\n"

    def save_json(self, path: str | Path) -> Path:
        return _write_text_atomic(path, self.to_json())

    def to_html(self) -> str:
        """Render the native BCSTTE three-table HTML report."""
        comment_html = (
            "<ul>" + "".join(f"<li>{escape(c)}</li>" for c in self.comments) + "</ul>"
            if self.comments
            else "<p>None</p>"
        )
        t2_rows = []
        t3_rows = []
        for fam in self.families:
            star = "*" if fam.used_fallback else ""
            t2_rows.append(
                "<tr>"
                f"<td>{escape(fam.display_name)}</td>"
                f"<td>{_fmt(fam.mean_x2)}{star}</td>"
                f"<td>{_fmt(fam.var_x2)}</td>"
                f"<td>{_fmt(fam.quantile_95)}</td>"
                f"<td>{_fmt(fam.rychlik_p_bound_95)}</td>"
                f"<td>{_fmt(fam.bic)}</td>"
                f"<td>{_fmt(fam.dic)}</td>"
                f"<td>{_fmt(fam.dic_effective_params)}</td>"
                "</tr>"
            )
            padded = list(fam.mle_parameters) + [None] * (3 - len(fam.mle_parameters))
            t3_rows.append(
                "<tr>"
                f"<td>{escape(fam.display_name)}</td>"
                f"<td>{_fmt(padded[0])}</td>"
                f"<td>{_fmt(padded[1])}</td>"
                f"<td>{_fmt(padded[2])}</td>"
                "</tr>"
            )
        notes_html = "".join(f"<li>{escape(note)}</li>" for note in self.notes)
        return (
            "<!DOCTYPE html>\n"
            "<html lang='en'>\n<head>\n<meta charset='utf-8'>\n"
            f"<title>{escape(self.title)}</title>\n"
            "<style>body{font-family:sans-serif;max-width:960px;margin:1.5rem auto;}"
            "table{border-collapse:collapse;width:100%;margin-bottom:1.25rem;}"
            "th,td{border:1px solid #cbd5e1;padding:0.4rem 0.6rem;text-align:left;}"
            "th{background:#f1f5f9;}</style>\n"
            "</head>\n<body>\n"
            f"<h1>{escape(self.title)}</h1>\n"
            "<h2>Table 1: Input Options</h2>\n"
            "<table>\n"
            f"<tr><th>Observations</th><td>{self.n_observations} "
            f"({self.n_events} events, {self.n_censored} right-censored)</td></tr>\n"
            f"<tr><th>Number of bins</th><td>{self.bins} "
            f"(df = {self.degrees_of_freedom})</td></tr>\n"
            f"<tr><th>Discrete time</th><td>{'yes' if self.discrete else 'no'}</td></tr>\n"
            f"<tr><th>Posterior samples</th><td>{self.numreps}</td></tr>\n"
            f"<tr><th>RNG seed</th><td>{self.seed}</td></tr>\n"
            f"<tr><th>DIC method</th><td>{escape(self.dic_method)}</td></tr>\n"
            "</table>\n"
            f"<h3>Comments</h3>\n{comment_html}\n"
            "<h2>Table 2: Bayesian Chi-Square and Related Statistics</h2>\n"
            "<table>\n"
            "<tr><th>Distribution</th><th>mean X2</th><th>var X2</th>"
            "<th>95th percentile</th><th>p-value bound</th>"
            "<th>BIC</th><th>DIC</th><th>DIC # parameters</th></tr>\n"
            + "\n".join(t2_rows)
            + "\n</table>\n"
            "<h2>Table 3: Distribution Parameters (MLE)</h2>\n"
            "<table>\n"
            "<tr><th>Distribution</th><th>param1</th><th>param2</th><th>param3</th></tr>\n"
            + "\n".join(t3_rows)
            + "\n</table>\n"
            f"<h2>Notes</h2>\n<ul>{notes_html}</ul>\n"
            "</body>\n</html>\n"
        )

    def save_html(self, path: str | Path) -> Path:
        return _write_text_atomic(path, self.to_html())


def load_bcstte_native_report(path: str | Path) -> BCSTTENativeReport:
    """Load and validate a saved JSON :class:`BCSTTENativeReport`."""
    raw = Path(path).read_bytes()
    if len(raw) > _MAX_JSON_BYTES:
        raise ValueError("BCSTTE native report JSON exceeds size limit")
    payload = json.loads(raw.decode("utf-8"), object_pairs_hook=_duplicate_safe_object)
    return BCSTTENativeReport.from_dict(payload)


def run_bcstte_native(
    times: ArrayLike,
    *,
    event: ArrayLike | None = None,
    families: Sequence[BCSTTEFamily] = BCSTTE_FAMILIES,
    bins: int | None = None,
    numreps: int = 1000,
    discrete: bool = False,
    seed: int = 12345,
    dic_method: DICMethod = "spiegelhalter",
    dic_draws: int = 5000,
    native_rychlik_indexing: bool = False,
    comments: Sequence[str] = (),
    title: str = "Bayesian Chi-Square Test Results (Native BCSTTE Workflow)",
) -> BCSTTENativeReport:
    """Run the native ``BCSTTE.exe`` multi-family comparison workflow.

    Supports complete continuous data, right-censored continuous data, and
    right-censored integer-rounded (``discrete=True``) data across all seven
    BCSTTE families without requiring caller-specified priors.

    Args:
        times: Positive survival/follow-up times (at least 2 observations).
        event: Optional Boolean indicator vector (``True`` = event,
            ``False`` = right-censored). Defaults to all uncensored events.
            At least one observation must be uncensored (matching BCSTTE).
        families: Nonempty subset of :data:`BCSTTE_FAMILIES`.
        bins: Number of equal-probability chi-square bins (default
            ``max(2, floor(n**0.4 + 0.5))`` matching ``BCSTTE.exe``).
        numreps: Number of posterior samples per family (default 1000).
        discrete: If ``True``, uncensored times are treated as integer-rounded
            on ``(max(0, t - 0.5), t + 0.5)`` for the chi-square diagnostic
            while right-censored times retain ``Uniform(F(t), 1)``, matching
            ``BCSTTE.exe --discrete``.
        seed: Nonnegative integer seed for reproducible sampling.
        dic_method: ``"spiegelhalter"`` (standard Spiegelhalter DIC on the
            posterior draws, default) or ``"native_independent_mh"`` (exact
            ``BCSTTE.exe`` 5000-step independent-proposal MH chain).
        dic_draws: Iteration count when ``dic_method="native_independent_mh"``.
        native_rychlik_indexing: If ``True``, uses ``BCSTTE.exe``'s zero-based
            ``k = floor(J * q + 0.5)`` order-statistic indexing (requires
            ``numreps >= 11`` at ``q = 0.95``). Default ``False`` uses exact
            1-based Rychlik order-statistic rank ``r = round(J * q)``.
        comments: Optional comment strings echoed in Table 1.
        title: Report title.
    """
    t = finite(times, "times")
    if t.ndim != 1 or t.size < 2:
        raise ValueError("times must be a one-dimensional vector with at least 2 observations")
    events = _event_indicator(event, t.size)
    if np.any(t <= 0.0):
        raise ValueError("all survival times must be strictly positive")
    n_events = int(np.count_nonzero(events))
    if n_events < 1:
        raise ValueError("at least one observation must be uncensored")
    if not isinstance(discrete, bool):
        raise ValueError("discrete must be a bool")
    if not isinstance(native_rychlik_indexing, bool):
        raise ValueError("native_rychlik_indexing must be a bool")
    if dic_method not in {"spiegelhalter", "native_independent_mh"}:
        raise ValueError("dic_method must be 'spiegelhalter' or 'native_independent_mh'")

    n_reps = _strict_int(numreps, "numreps", 2, 100_000)
    n_dic = _strict_int(dic_draws, "dic_draws", 10, 50_000)
    seed_int = _strict_int(seed, "seed", 0, 2**63 - 1)
    n_obs = int(t.size)
    k_bins = (
        max(2, int(np.floor(n_obs**0.4 + 0.5)))
        if bins is None
        else _strict_int(bins, "bins", 2, 1000)
    )
    if native_rychlik_indexing and int(np.floor(n_reps * 0.95 + 0.5)) >= n_reps:
        raise ValueError("native_rychlik_indexing=True requires numreps >= 11 for q=0.95")

    req_families = tuple(families)
    if not req_families or len(set(req_families)) != len(req_families):
        raise ValueError("families must be a nonempty sequence of distinct BCSTTE family names")
    for fam in req_families:
        if fam not in BCSTTE_FAMILIES:
            raise ValueError(f"unsupported BCSTTE family: {fam!r}")

    clean_comments = tuple(_label(c, "comment") for c in comments[:_MAX_COMMENTS])
    clean_title = _label(title, "title")

    ss = np.random.SeedSequence(seed_int)
    child_seeds = ss.spawn(len(req_families))

    t_lo = np.maximum(0.0, t - 0.5) if discrete else None
    t_hi = (t + 0.5) if discrete else None

    results: list[BCSTTENativeFamilyResult] = []
    for fam, cseed in zip(req_families, child_seeds, strict=True):
        rng = np.random.default_rng(cseed)
        mle, ll_mle = _fit_mle(fam, t, events)
        fisher = _observed_fisher_information(fam, mle, t, events)
        draws_arr, used_fallback, chol_cov = _sample_native_posterior(fam, mle, fisher, n_reps, rng)

        cdf_mat = _evaluate_cdf_matrix(fam, draws_arr, t)
        if discrete and t_lo is not None and t_hi is not None:
            lo_mat = _evaluate_cdf_matrix(fam, draws_arr, t_lo)
            hi_mat = _evaluate_cdf_matrix(fam, draws_arr, t_hi)
            diag = bayesian_chi_square_censored_cdf(
                cdf_mat,
                events,
                rng=rng,
                bins=k_bins,
                lower_cdf_samples=lo_mat,
                upper_cdf_samples=hi_mat,
                bin_convention="lower_inclusive",
            )
        else:
            diag = bayesian_chi_square_censored_cdf(
                cdf_mat,
                events,
                rng=rng,
                bins=k_bins,
                bin_convention="lower_inclusive",
            )

        r80: BCSTTERychlikBound = bcstte_rychlik_bound(
            diag.statistic,
            diag.degrees_of_freedom,
            quantile=0.80,
            native_indexing=native_rychlik_indexing,
        )
        r90: BCSTTERychlikBound = bcstte_rychlik_bound(
            diag.statistic,
            diag.degrees_of_freedom,
            quantile=0.90,
            native_indexing=native_rychlik_indexing,
        )
        r95: BCSTTERychlikBound = bcstte_rychlik_bound(
            diag.statistic,
            diag.degrees_of_freedom,
            quantile=0.95,
            native_indexing=native_rychlik_indexing,
        )

        bic = -2.0 * ll_mle + float(mle.size) * math.log(float(n_obs))
        dic_val, p_d = _compute_dic(
            fam,
            mle,
            draws_arr,
            chol_cov,
            t,
            events,
            dic_method=dic_method,
            dic_draws=n_dic,
            rng=rng,
        )
        if not math.isfinite(dic_val) or not math.isfinite(p_d):
            dic_val = -2.0 * ll_mle
            p_d = 0.0

        results.append(
            BCSTTENativeFamilyResult(
                family=fam,
                display_name=_FAMILY_DISPLAY[fam],
                bins=k_bins,
                degrees_of_freedom=k_bins - 1,
                posterior_draws=n_reps,
                mean_x2=float(np.mean(diag.statistic)),
                var_x2=float(np.var(diag.statistic, ddof=1)),
                quantile_80=r80.order_statistic,
                rychlik_p_bound_80=r80.p_value_bound,
                quantile_90=r90.order_statistic,
                rychlik_p_bound_90=r90.p_value_bound,
                quantile_95=r95.order_statistic,
                rychlik_p_bound_95=r95.p_value_bound,
                bic=bic,
                dic=dic_val,
                dic_effective_params=p_d,
                log_likelihood_mle=ll_mle,
                used_fallback=used_fallback,
                parameter_names=_FAMILY_PARAM_NAMES[fam],
                mle_parameters=tuple(float(v) for v in mle),
            )
        )

    results.sort(key=lambda r: (r.mean_x2, r.family))
    return BCSTTENativeReport(
        title=clean_title,
        n_observations=n_obs,
        n_events=n_events,
        n_censored=n_obs - n_events,
        discrete=discrete,
        bins=k_bins,
        degrees_of_freedom=k_bins - 1,
        numreps=n_reps,
        seed=seed_int,
        dic_method=dic_method,
        native_rychlik_indexing=native_rychlik_indexing,
        comments=clean_comments,
        families=tuple(results),
    )


__all__ = [
    "BCSTTENativeFamilyResult",
    "BCSTTENativeReport",
    "DICMethod",
    "bcstte_fallback_draws",
    "load_bcstte_native_report",
    "run_bcstte_native",
]
