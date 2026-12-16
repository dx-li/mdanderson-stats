"""Posterior calculations for the Bayesian model-averaged CRM."""

import heapq
from dataclasses import dataclass
from math import log, pi, sqrt
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike
from scipy.special import gammaln, logsumexp
from scipy.stats import norm

from ._cdflib import _freeze
from ._validation import FloatArray

_MAX_MODELS = 5
_MAX_DOSES = 20
_MAX_SUBJECTS = 10_000
_MAX_EVALUATIONS = 200_000
_LOG_2PI = log(2 * pi)
_SQRT2PI = sqrt(2 * pi)
_EPS = float(np.finfo(float).eps)
_TINY = float(np.finfo(float).tiny)

# Standard QUADPACK 21-point Gauss-Kronrod nodes and weights on [-1, 1].
_GK21_X = np.array(
    [
        0.995657163025808080735527280689003,
        0.973906528517171720077964012084452,
        0.930157491355708226001207180059508,
        0.865063366688984510732096688423493,
        0.780817726586416897063717578345042,
        0.679409568299024406234327365114874,
        0.562757134668604683339000099272694,
        0.433395394129247190799265943165784,
        0.294392862701460198131126603103866,
        0.148874338981631210884826001129720,
        0.0,
        -0.148874338981631210884826001129720,
        -0.294392862701460198131126603103866,
        -0.433395394129247190799265943165784,
        -0.562757134668604683339000099272694,
        -0.679409568299024406234327365114874,
        -0.780817726586416897063717578345042,
        -0.865063366688984510732096688423493,
        -0.930157491355708226001207180059508,
        -0.973906528517171720077964012084452,
        -0.995657163025808080735527280689003,
    ],
    dtype=np.float64,
)
_GK21_W = np.array(
    [
        0.066671344308688137593568809893332,
        0.149451349150580593145776339657697,
        0.219086362515982043995534934228163,
        0.269266719309996355091226921569469,
        0.295524224714752870173892994651338,
        0.295524224714752870173892994651338,
        0.269266719309996355091226921569469,
        0.219086362515982043995534934228163,
        0.149451349150580593145776339657697,
        0.066671344308688137593568809893332,
    ],
    dtype=np.float64,
)
_GK21_V = np.array(
    [
        0.011694638867371874278064396062192,
        0.032558162307964727478818972459390,
        0.054755896574351996031381300244580,
        0.075039674810919952767043140916190,
        0.093125454583697605535065465083366,
        0.109387158802297641899210590325805,
        0.123491976262065851077958109831074,
        0.134709217311473325928054001771707,
        0.142775938577060080797094273138717,
        0.147739104901338491374841515972068,
        0.149445554002916905664936468389821,
        0.147739104901338491374841515972068,
        0.142775938577060080797094273138717,
        0.134709217311473325928054001771707,
        0.123491976262065851077958109831074,
        0.109387158802297641899210590325805,
        0.093125454583697605535065465083366,
        0.075039674810919952767043140916190,
        0.054755896574351996031381300244580,
        0.032558162307964727478818972459390,
        0.011694638867371874278064396062192,
    ],
    dtype=np.float64,
)


@dataclass(frozen=True)
class BMACRMPosterior:
    """Immutable model-specific and model-averaged BMA-CRM posterior summaries.

    ``prior_model_weights`` are normalized probabilities. The optional
    ``input_model_prior`` retains the original relative weights before
    normalization can round a very small positive weight to zero.
    """

    skeletons: FloatArray
    events: FloatArray
    subjects: FloatArray
    target: float
    prior_sd: float
    prior_model_weights: FloatArray
    posterior_model_weights: FloatArray
    model_log_evidence: FloatArray
    model_dose_mean: FloatArray
    model_overdose_probability: FloatArray
    dose_mean: FloatArray
    overdose_probability: FloatArray
    alpha_mean: FloatArray
    alpha_sd: FloatArray
    integration_error: FloatArray
    evaluations: int
    input_model_prior: FloatArray | None = None
    aggregation: Literal["bma", "bms", "occam"] = "bma"
    occam_threshold: float | None = None
    aggregation_model_weights: FloatArray | None = None


class _Budget:
    def __init__(self, limit: int) -> None:
        self.limit = limit
        self.count = 0

    def use(self, amount: int = 1) -> None:
        if self.count + amount > self.limit:
            raise RuntimeError("BMA-CRM integration exceeded max_evaluations")
        self.count += amount


def _raw_numeric(value: ArrayLike, name: str, max_size: int) -> FloatArray:
    raw = np.asarray(value)
    if raw.size > max_size:
        raise ValueError(f"{name} exceeds its size limit")
    if raw.dtype.kind not in "iuf":
        raise ValueError(f"{name} must contain real numeric values")
    result = np.asarray(raw, dtype=float)
    if np.any(~np.isfinite(result)):
        raise ValueError(f"{name} must contain only finite values")
    return result


def _scalar_value(value: ArrayLike, name: str) -> float:
    raw = np.asarray(value)
    if raw.ndim != 0 or raw.dtype.kind not in "iuf":
        raise ValueError(f"{name} must be a finite real scalar")
    result = float(raw)
    if not np.isfinite(result):
        raise ValueError(f"{name} must be a finite real scalar")
    return result


def _logistic_t_log_failure(log_t: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Return t = exp(log_t) and log(1 - exp(-t)) stably without unused derivatives."""
    over = log_t > 700.0
    t = np.exp(np.minimum(log_t, 700.0))
    if np.any(over):
        t[over] = np.inf
    small = t < 1e-5
    log_failure = np.empty_like(t)
    if np.any(small):
        ts = t[small]
        log_failure[small] = log_t[small] + np.log1p(ts * (-0.5 + ts / 6.0))
    other = ~small
    if np.any(other):
        to = t[other]
        finite_other = ~np.isinf(to)
        lf_other = np.zeros_like(to)
        if np.any(finite_other):
            lf_other[finite_other] = np.log(-np.expm1(-to[finite_other]))
        log_failure[other] = lf_other
    return t, log_failure


def _logistic_t_r_curv(log_t: FloatArray) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Return t, t/(exp(t)-1), and its curvature term without log_failure."""
    over = log_t > 700.0
    t = np.exp(np.minimum(log_t, 700.0))
    if np.any(over):
        t[over] = np.inf
    small = t < 1e-5
    mid = (~small) & (t < 50.0)
    r = np.zeros_like(t)
    curvature_term = np.zeros_like(t)
    if np.any(small):
        ts = t[small]
        r[small] = 1.0 + ts * (-0.5 + ts / 12.0)
        curvature_term[small] = ts * (-0.5 + ts / 6.0)
    if np.any(mid):
        tm = t[mid]
        rm = tm / np.expm1(tm)
        r[mid] = rm
        curvature_term[mid] = rm * (1.0 - tm - rm)
    return t, r, curvature_term


def _logistic_terms(log_t: FloatArray) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    """Return t, log(1-exp(-t)), t/(exp(t)-1), and its curvature term."""
    over = log_t > 700.0
    t = np.exp(np.minimum(log_t, 700.0))
    if np.any(over):
        t[over] = np.inf
    small = t < 1e-5
    mid = (~small) & (t < 50.0)
    r = np.zeros_like(t)
    curvature_term = np.zeros_like(t)
    log_failure = np.empty_like(t)
    if np.any(small):
        ts = t[small]
        r[small] = 1.0 + ts * (-0.5 + ts / 12.0)
        curvature_term[small] = ts * (-0.5 + ts / 6.0)
        log_failure[small] = log_t[small] + np.log1p(ts * (-0.5 + ts / 6.0))
    if np.any(mid):
        tm = t[mid]
        rm = tm / np.expm1(tm)
        r[mid] = rm
        curvature_term[mid] = rm * (1.0 - tm - rm)
    other = ~small
    if np.any(other):
        to = t[other]
        finite_other = ~np.isinf(to)
        lf_other = np.zeros_like(to)
        if np.any(finite_other):
            lf_other[finite_other] = np.log(-np.expm1(-to[finite_other]))
        log_failure[other] = lf_other
    return t, log_failure, r, curvature_term


def _log_likelihood(
    alpha: float,
    log_neglog_skeleton: FloatArray,
    events: FloatArray,
    subjects: FloatArray,
    log_binomial: float,
) -> float:
    log_t = log_neglog_skeleton + alpha
    t, log_failure = _logistic_t_log_failure(log_t)
    toxic = events > 0
    nontoxic = subjects > events
    value = log_binomial
    if np.any(toxic):
        with np.errstate(over="ignore", invalid="ignore"):
            toxic_term = np.sum(events[toxic] * -t[toxic])
        value += float(toxic_term)
    if np.any(nontoxic):
        value += float(np.sum((subjects[nontoxic] - events[nontoxic]) * log_failure[nontoxic]))
    return value


def _posterior_derivatives(
    alpha: float,
    log_neglog_skeleton: FloatArray,
    events: FloatArray,
    subjects: FloatArray,
    prior_sd: float,
    budget: _Budget,
) -> tuple[float, float]:
    budget.use()
    t, r, curvature_term = _logistic_t_r_curv(log_neglog_skeleton + alpha)
    toxic = events > 0
    nontoxic = subjects > events
    with np.errstate(over="ignore", invalid="ignore"):
        toxic_term = float(np.sum(events[toxic] * t[toxic])) if np.any(toxic) else 0.0
        if np.any(nontoxic):
            n_non = subjects[nontoxic] - events[nontoxic]
            nontoxic_slope = float(np.sum(n_non * r[nontoxic]))
            nontoxic_curvature = float(np.sum(n_non * curvature_term[nontoxic]))
        else:
            nontoxic_slope = 0.0
            nontoxic_curvature = 0.0
    inv_var = 1.0 / (prior_sd * prior_sd)
    slope = -toxic_term + nontoxic_slope - alpha * inv_var
    curvature = -toxic_term + nontoxic_curvature - inv_var
    return slope, curvature


def _mode_and_scale(
    log_neglog_skeleton: FloatArray,
    events: FloatArray,
    subjects: FloatArray,
    prior_sd: float,
    budget: _Budget,
) -> tuple[float, float]:
    def slope(alpha: float) -> float:
        return _posterior_derivatives(
            alpha, log_neglog_skeleton, events, subjects, prior_sd, budget
        )[0]

    step = prior_sd
    lower, upper = -step, step
    lower_value, upper_value = slope(lower), slope(upper)
    for _ in range(80):
        if lower_value > 0 and upper_value < 0:
            break
        step *= 2
        if lower_value <= 0:
            lower = -step
            lower_value = slope(lower)
        if upper_value >= 0:
            upper = step
            upper_value = slope(upper)
    else:
        raise ArithmeticError("could not bracket the unique BMA-CRM posterior mode")
    from scipy.optimize import brentq

    mode = float(brentq(slope, lower, upper, xtol=1e-12, rtol=1e-12))
    _, curvature = _posterior_derivatives(
        mode, log_neglog_skeleton, events, subjects, prior_sd, budget
    )
    if not np.isfinite(curvature) or curvature >= 0:
        raise ArithmeticError("posterior curvature is not strictly negative at its mode")
    scale = 1 / sqrt(-curvature)
    if not np.isfinite(scale) or scale <= 0:
        raise ArithmeticError("posterior integration scale is not representable")
    return mode, scale


def _gk21_eval_batch(
    fv: FloatArray,
    half_widths: FloatArray,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Evaluate GK21 integrals, QUADPACK error estimates, and roundoff floors for a batch."""
    # fv has shape (M, 21, D), half_widths has shape (M,)
    s_k = np.einsum("k,mkd->md", _GK21_V, fv)
    s_k_abs = np.einsum("k,mkd->md", _GK21_V, np.abs(fv))
    s_g = np.einsum("k,mkd->md", _GK21_W, fv[:, 1::2, :])
    y0 = 0.5 * s_k
    s_k_dabs = np.einsum("k,mkd->md", _GK21_V, np.abs(fv - y0[:, None, :]))
    h_col = half_widths[:, None]
    integral = h_col * s_k
    raw_err = np.max(np.abs((s_k - s_g) * h_col), axis=1)
    dabs = np.max(np.abs(s_k_dabs * h_col), axis=1)
    safe_dabs = np.where(dabs != 0.0, dabs, 1.0)
    scaled = dabs * np.minimum(1.0, (200.0 * raw_err / safe_dabs) ** 1.5)
    err = np.where((dabs != 0.0) & (raw_err != 0.0), scaled, raw_err)
    round_err = np.max(50.0 * _EPS * np.abs(h_col * s_k_abs), axis=1)
    err = np.where(round_err > _TINY, np.maximum(err, round_err), err)
    return integral, err, round_err


def _fit_model(
    skeleton: FloatArray,
    events: FloatArray,
    subjects: FloatArray,
    target: float,
    prior_sd: float,
    budget: _Budget,
) -> tuple[float, FloatArray, FloatArray, float, float, float]:
    log_neglog = np.log(-np.log(skeleton))
    log_binomial = float(
        np.sum(gammaln(subjects + 1) - gammaln(events + 1) - gammaln(subjects - events + 1))
    )
    mode, scale = _mode_and_scale(log_neglog, events, subjects, prior_sd, budget)
    log_norm_const = log(prior_sd) + 0.5 * _LOG_2PI
    inv_sd = 1.0 / prior_sd
    mode_logpost = (
        _log_likelihood(mode, log_neglog, events, subjects, log_binomial)
        - 0.5 * (mode * inv_sd) ** 2
        - log_norm_const
    )
    thresholds = np.log(-np.log(target)) - log_neglog
    scaled_thresholds = (thresholds - mode) / scale
    max_cut = float(np.max(np.abs(scaled_thresholds)))
    if not np.isfinite(max_cut):
        raise ArithmeticError("overdose threshold is not representable in posterior coordinates")
    scaffold_power = int(np.ceil(np.log2(max(1.0, max_cut))))
    scaffold = np.ldexp(1.0, np.arange(scaffold_power + 1, dtype=int))
    cuts = np.unique(
        np.concatenate(([-4.0, -1.0, 0.0, 1.0, 4.0], scaffold, -scaffold, scaled_thresholds))
    )
    dose_count = skeleton.size
    output_size = dose_count + 3
    toxic = events > 0
    nontoxic = subjects > events
    has_toxic = bool(np.any(toxic))
    has_nontoxic = bool(np.any(nontoxic))
    events_toxic = events[toxic]
    n_non_nontoxic = subjects[nontoxic] - events[nontoxic]

    def integrand_batch(x: FloatArray) -> FloatArray:
        n_pts = x.size
        budget.use(n_pts)
        alphas = mode + scale * x
        log_t = log_neglog[None, :] + alphas[:, None]
        t, log_fail = _logistic_t_log_failure(log_t)
        ll = np.full(n_pts, log_binomial, dtype=np.float64)
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            if has_toxic:
                ll -= t[:, toxic] @ events_toxic
            if has_nontoxic:
                ll += log_fail[:, nontoxic] @ n_non_nontoxic
        logpost = ll - 0.5 * (alphas * inv_sd) ** 2 - log_norm_const
        log_weight = logpost - mode_logpost
        out = np.zeros((n_pts, output_size), dtype=np.float64)
        active = np.isfinite(log_weight) & (log_weight >= -745.0)
        if np.any(active):
            w = np.exp(log_weight[active])
            xa = x[active]
            out[active, 0] = w
            out[active, 1] = xa * w
            out[active, 2] = xa * xa * w
            out[active, 3:] = np.exp(-t[active]) * w[:, None]
        return out

    endpoints = np.concatenate(([-np.inf], cuts, [np.inf]))
    n_seg = endpoints.size - 1

    # Evaluate all initial segments in one vectorized GK21 batch.
    u_lefts = np.empty(n_seg, dtype=np.float64)
    u_rights = np.empty(n_seg, dtype=np.float64)
    kinds = np.zeros(n_seg, dtype=np.int8)  # 0: finite, -1: (-inf, b], +1: [a, +inf)
    anchors = np.zeros(n_seg, dtype=np.float64)
    for s in range(n_seg):
        left = float(endpoints[s])
        right = float(endpoints[s + 1])
        if np.isneginf(left):
            kinds[s] = -1
            anchors[s] = right
            u_lefts[s], u_rights[s] = 0.0, 1.0
        elif np.isposinf(right):
            kinds[s] = 1
            anchors[s] = left
            u_lefts[s], u_rights[s] = 0.0, 1.0
        else:
            u_lefts[s], u_rights[s] = left, right

    mids = 0.5 * (u_lefts + u_rights)
    halfs = 0.5 * (u_rights - u_lefts)
    u_nodes = mids[:, None] + halfs[:, None] * _GK21_X[None, :]  # (n_seg, 21)
    x_nodes = u_nodes.copy()
    jac = np.ones_like(u_nodes)
    neg_inf_mask = kinds == -1
    pos_inf_mask = kinds == 1
    if np.any(neg_inf_mask):
        u_sub = u_nodes[neg_inf_mask]
        x_nodes[neg_inf_mask] = anchors[neg_inf_mask, None] - (1.0 - u_sub) / u_sub
        jac[neg_inf_mask] = 1.0 / (u_sub * u_sub)
    if np.any(pos_inf_mask):
        u_sub = u_nodes[pos_inf_mask]
        x_nodes[pos_inf_mask] = anchors[pos_inf_mask, None] + (1.0 - u_sub) / u_sub
        jac[pos_inf_mask] = 1.0 / (u_sub * u_sub)

    fv_all = integrand_batch(x_nodes.ravel()).reshape(n_seg, 21, output_size) * jac[:, :, None]
    seg_vals, seg_errs, seg_rounds = _gk21_eval_batch(fv_all, halfs)

    epsabs = 1e-11
    epsrel = 2e-9
    limit = 300
    parts = seg_vals.copy()
    total_error = 0.0

    for s in range(n_seg):
        val = parts[s]
        err = float(seg_errs[s])
        rnd = float(seg_rounds[s])
        tol = max(epsabs, epsrel * float(np.max(np.abs(val))))
        if err > tol:
            kind = int(kinds[s])
            anchor = float(anchors[s])
            heap: list[tuple[float, int, float, float, FloatArray, float]] = [
                (-err, 0, float(u_lefts[s]), float(u_rights[s]), val, rnd)
            ]
            counter = 1
            subintervals = 1
            seg_total = val.copy()
            seg_err = err
            seg_round = rnd
            while seg_err > max(epsabs, epsrel * float(np.max(np.abs(seg_total)))):
                if subintervals >= limit:
                    raise ArithmeticError(
                        "BMA-CRM posterior quadrature failed: maximum subdivisions reached"
                    )
                neg_e, _, a_u, b_u, old_val, old_rnd = heapq.heappop(heap)
                old_e = -neg_e
                m_u = 0.5 * (a_u + b_u)
                if m_u == a_u or m_u == b_u:
                    break
                pair_halfs = np.array([0.5 * (m_u - a_u), 0.5 * (b_u - m_u)], dtype=np.float64)
                pair_mids = np.array([0.5 * (a_u + m_u), 0.5 * (m_u + b_u)], dtype=np.float64)
                u_pair = pair_mids[:, None] + pair_halfs[:, None] * _GK21_X[None, :]
                if kind == 0:
                    fv_pair = integrand_batch(u_pair.ravel()).reshape(2, 21, output_size)
                elif kind == -1:
                    x_pair = anchor - (1.0 - u_pair) / u_pair
                    fv_pair = (
                        integrand_batch(x_pair.ravel()).reshape(2, 21, output_size)
                        / (u_pair * u_pair)[:, :, None]
                    )
                else:
                    x_pair = anchor + (1.0 - u_pair) / u_pair
                    fv_pair = (
                        integrand_batch(x_pair.ravel()).reshape(2, 21, output_size)
                        / (u_pair * u_pair)[:, :, None]
                    )
                p_vals, p_errs, p_rnds = _gk21_eval_batch(fv_pair, pair_halfs)
                seg_total = seg_total - old_val + p_vals[0] + p_vals[1]
                seg_err = seg_err - old_e + float(p_errs[0]) + float(p_errs[1])
                seg_round = seg_round - old_rnd + float(p_rnds[0]) + float(p_rnds[1])
                heapq.heappush(
                    heap, (-float(p_errs[0]), counter, a_u, m_u, p_vals[0], float(p_rnds[0]))
                )
                counter += 1
                heapq.heappush(
                    heap, (-float(p_errs[1]), counter, m_u, b_u, p_vals[1], float(p_rnds[1]))
                )
                counter += 1
                subintervals += 1
                if seg_err <= seg_round:
                    break
            parts[s] = seg_total
            err = seg_err
        total_error += err

    segment = parts
    total = np.sum(segment, axis=0)
    mass = float(total[0])
    if not np.isfinite(mass) or mass <= 0:
        raise ArithmeticError("posterior normalizing integral is not representable")
    relative_error = total_error / mass
    if not np.isfinite(relative_error) or relative_error > 2e-7:
        raise ArithmeticError("BMA-CRM posterior quadrature did not meet its error tolerance")

    model_mean = total[3:] / mass
    mean_x, second_x = float(total[1] / mass), float(total[2] / mass)
    alpha_mean = mode + scale * mean_x
    alpha_variance = scale * scale * (second_x - mean_x * mean_x)
    if alpha_variance < -128 * _EPS * max(prior_sd * prior_sd, 1.0):
        raise ArithmeticError("posterior alpha variance is negative beyond rounding error")
    alpha_sd = sqrt(max(0.0, alpha_variance))
    cumulative_mass = np.cumsum(segment[:, 0])
    overdose = np.empty(dose_count)
    for j, threshold in enumerate(thresholds):
        cut_index = int(np.searchsorted(cuts, (threshold - mode) / scale))
        overdose[j] = cumulative_mass[cut_index] / mass
    if np.all(subjects == 0):
        overdose = norm.cdf(thresholds / prior_sd)
        model_log_evidence = 0.0
    else:
        model_log_evidence = mode_logpost + np.log(scale) + np.log(mass)
    if np.any(~np.isfinite(model_mean) | (model_mean < 0) | (model_mean > 1)):
        raise ArithmeticError("posterior dose mean is not representable")
    if np.any(~np.isfinite(overdose) | (overdose < -1e-12) | (overdose > 1 + 1e-12)):
        raise ArithmeticError("posterior overdose probability is not representable")
    return (
        float(model_log_evidence),
        model_mean,
        np.clip(overdose, 0, 1),
        float(alpha_mean),
        alpha_sd,
        relative_error,
    )


def fit_bmacrm(
    skeletons: ArrayLike,
    events: ArrayLike,
    subjects: ArrayLike,
    *,
    target: float,
    model_prior: ArrayLike | None = None,
    prior_sd: float = sqrt(2),
    max_evaluations: int = _MAX_EVALUATIONS,
    aggregation: Literal["bma", "bms", "occam"] = "bma",
    occam_threshold: float | None = None,
) -> BMACRMPosterior:
    """Fit model-averaged CRM posterior summaries for binomial dose outcomes.

    One-dimensional ``skeletons`` denotes one model; a two-dimensional array
    denotes rows of candidate models. Current BMA-CRM skeletons are prior
    medians and enter the power model directly. ``prior_sd`` may vary from
    the documented native value ``sqrt(2)`` as an explicit Python extension.
    The adaptive integrations cover the full real prior domain and share the
    ``max_evaluations`` budget across all candidate models. The Python
    extension allows ``prior_sd`` in ``[1e-3, 10]``; the native default is
    ``sqrt(2)``. ``input_model_prior`` retains the supplied relative weights,
    or all ones for the equal-weight default, to support faithful refits.
    ``aggregation`` selects summaries from BMA, the highest-posterior model
    (BMS), or the strict Occam window. Occam includes models whose posterior
    weight divided by the maximum exceeds ``occam_threshold``. Full posterior
    model probabilities remain available regardless of the summary method.
    """
    raw_skeletons = _raw_numeric(skeletons, "skeletons", _MAX_MODELS * _MAX_DOSES)
    raw_events = _raw_numeric(events, "events", _MAX_DOSES)
    raw_subjects = _raw_numeric(subjects, "subjects", _MAX_DOSES)
    if raw_skeletons.ndim == 1:
        raw_skeletons = raw_skeletons[None, :]
    if raw_skeletons.ndim != 2:
        raise ValueError("skeletons must be one- or two-dimensional")
    model_count, dose_count = raw_skeletons.shape
    if not 1 <= model_count <= _MAX_MODELS or not 1 <= dose_count <= _MAX_DOSES:
        raise ValueError("skeletons must contain 1..5 models and 1..20 doses")
    if (
        raw_events.ndim != 1
        or raw_subjects.ndim != 1
        or raw_events.shape != (dose_count,)
        or raw_subjects.shape != (dose_count,)
    ):
        raise ValueError("events and subjects must have one value per dose")
    if np.any((raw_skeletons <= 0) | (raw_skeletons >= 1)) or np.any(
        np.diff(raw_skeletons, axis=1) < 0
    ):
        raise ValueError("each skeleton must be nondecreasing in (0,1)")
    if (
        np.any(raw_events < 0)
        or np.any(raw_subjects < 0)
        or np.any(raw_events > raw_subjects)
        or np.any(raw_events != np.floor(raw_events))
        or np.any(raw_subjects != np.floor(raw_subjects))
        or np.any(raw_subjects >= 2**53)
        or np.sum(raw_subjects) > _MAX_SUBJECTS
    ):
        raise ValueError(
            "events/subjects must be integer counts with events<=subjects and total<=10000"
        )
    target_value = _scalar_value(target, "target")
    sd_value = _scalar_value(prior_sd, "prior_sd")
    if not 0 < target_value < 1:
        raise ValueError("target must lie strictly between 0 and 1")
    if not np.isfinite(sd_value) or not 1e-3 <= sd_value <= 10:
        raise ValueError("prior_sd must lie in [1e-3,10]")
    if aggregation not in {"bma", "bms", "occam"}:
        raise ValueError("aggregation must be 'bma', 'bms' or 'occam'")
    if aggregation == "occam":
        if occam_threshold is None:
            raise ValueError("occam_threshold is required for aggregation='occam'")
        threshold_value = _scalar_value(occam_threshold, "occam_threshold")
        if not 0 <= threshold_value < 1:
            raise ValueError("occam_threshold must lie in [0,1)")
    else:
        if occam_threshold is not None:
            raise ValueError("occam_threshold applies only to aggregation='occam'")
        threshold_value = None
    if (
        isinstance(max_evaluations, bool)
        or not isinstance(max_evaluations, (int, np.integer))
        or not 1 <= max_evaluations <= _MAX_EVALUATIONS
    ):
        raise ValueError(f"max_evaluations must be an integer from 1 to {_MAX_EVALUATIONS}")
    if model_prior is None:
        log_prior_weights = np.full(model_count, -np.log(model_count))
        log_relative_prior = np.zeros(model_count)
        input_model_prior = np.ones(model_count, dtype=float)
    else:
        raw_prior = _raw_numeric(model_prior, "model_prior", _MAX_MODELS)
        if raw_prior.ndim != 1 or raw_prior.shape != (model_count,) or np.any(raw_prior < 0):
            raise ValueError("model_prior must be a nonnegative weight per model")
        if not np.any(raw_prior > 0):
            raise ValueError("model_prior weights must have positive sum")
        raw_log_prior = np.log(raw_prior, where=raw_prior > 0, out=np.full_like(raw_prior, -np.inf))
        log_prior_weights = raw_log_prior - logsumexp(raw_log_prior)
        log_relative_prior = raw_log_prior
        input_model_prior = raw_prior.copy()
    prior_weights = np.exp(log_prior_weights)

    budget = _Budget(int(max_evaluations))
    log_evidence = np.empty(model_count)
    model_means = np.empty((model_count, dose_count))
    model_overdose = np.empty_like(model_means)
    alpha_means = np.empty(model_count)
    alpha_sds = np.empty(model_count)
    errors = np.empty(model_count)
    for k in range(model_count):
        (
            log_evidence[k],
            model_means[k],
            model_overdose[k],
            alpha_means[k],
            alpha_sds[k],
            errors[k],
        ) = _fit_model(raw_skeletons[k], raw_events, raw_subjects, target_value, sd_value, budget)
    if np.any(~np.isfinite(log_evidence)):
        raise ArithmeticError("model evidence is not representable")
    log_model_mass = log_relative_prior + log_evidence
    posterior_weights = np.exp(log_model_mass - logsumexp(log_model_mass))
    posterior_weights /= np.sum(posterior_weights)
    if aggregation == "bma":
        aggregation_weights = posterior_weights.copy()
    elif aggregation == "bms":
        aggregation_weights = np.zeros(model_count)
        aggregation_weights[int(np.argmax(log_model_mass))] = 1.0
    else:
        if threshold_value is None:
            raise RuntimeError("Occam aggregation lost its validated threshold")
        maximum_log_mass = float(np.max(log_model_mass))
        if threshold_value == 0:
            included = np.isfinite(log_relative_prior)
        else:
            included = log_model_mass - maximum_log_mass > log(threshold_value)
        if not np.any(included):
            raise ArithmeticError("Occam window retained no positive-prior models")
        selected_log_mass = np.where(included, log_model_mass, -np.inf)
        aggregation_weights = np.exp(selected_log_mass - logsumexp(selected_log_mass))
        aggregation_weights /= np.sum(aggregation_weights)
    dose_mean = aggregation_weights @ model_means
    overdose_probability = aggregation_weights @ model_overdose
    for name, value in (
        ("model-averaged dose mean", dose_mean),
        ("model-averaged overdose probability", overdose_probability),
    ):
        if np.any(~np.isfinite(value) | (value < -1e-12) | (value > 1 + 1e-12)):
            raise ArithmeticError(f"{name} is not representable in [0,1]")
    dose_mean = np.clip(dose_mean, 0, 1)
    overdose_probability = np.clip(overdose_probability, 0, 1)
    return BMACRMPosterior(
        _freeze(raw_skeletons),
        _freeze(raw_events),
        _freeze(raw_subjects),
        target_value,
        sd_value,
        _freeze(prior_weights),
        _freeze(posterior_weights),
        _freeze(log_evidence),
        _freeze(model_means),
        _freeze(model_overdose),
        _freeze(dose_mean),
        _freeze(overdose_probability),
        _freeze(alpha_means),
        _freeze(alpha_sds),
        _freeze(errors),
        budget.count,
        _freeze(input_model_prior),
        aggregation,
        threshold_value,
        _freeze(aggregation_weights),
    )
