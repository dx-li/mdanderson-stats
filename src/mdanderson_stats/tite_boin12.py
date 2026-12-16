"""Approximated-likelihood TITE-BOIN12 calculations.

This module accepts patient-level endpoint histories. Pending endpoints are
represented by ``-1`` and are converted to effective binomial observations
using their follow-up fractions. It provides interim conduct and complete-data
final selection; the Bayesian data-augmentation route remains separate.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.special import betainc, betaincc

from ._validation import scalar
from .boin12 import BOIN12Design, BOIN12Posterior, BOIN12Selection

type FloatArray = NDArray[np.float64]
type IntArray = NDArray[np.int64]


def _readonly(value: ArrayLike, dtype: type[np.generic] = np.float64) -> NDArray:
    out = np.asarray(value, dtype=dtype).copy()
    out.setflags(write=False)
    return out


@dataclass(frozen=True)
class TITEBOIN12Posterior:
    N: IntArray
    observed_events: IntArray
    pending_counts: IntArray
    ESS: FloatArray
    MLE: FloatArray
    patient_conditional_means: FloatArray
    expected_joint_counts: FloatArray
    posterior: BOIN12Posterior
    admissible: NDArray[np.bool_]


@dataclass(frozen=True)
class TITEBOIN12Decision:
    action: str
    next_dose: int | None
    eliminated: NDArray[np.bool_]
    pending_counts: IntArray
    posterior: TITEBOIN12Posterior | None


def _valid_trinary(arr: np.ndarray) -> bool:
    if arr.dtype.kind in "iu":
        return not bool(np.any((arr < -1) | (arr > 1)))
    if arr.dtype.kind == "f":
        return not bool(np.any(~np.isfinite(arr)) or np.any((arr != -1) & (arr != 0) & (arr != 1)))
    return not bool(np.any(~np.isin(arr, (-1, 0, 1))))


def _inputs(
    doses: ArrayLike,
    toxicity: ArrayLike,
    efficacy: ArrayLike,
    toxicity_followup: ArrayLike,
    efficacy_followup: ArrayLike,
    toxicity_window: float,
    efficacy_window: float,
    n_doses: int,
) -> tuple[IntArray, IntArray, IntArray, FloatArray, FloatArray, float, float, int]:
    if isinstance(n_doses, (bool, np.bool_)) or not isinstance(n_doses, (int, np.integer)):
        raise ValueError("n_doses must be an integer")
    k = int(n_doses)
    if not 1 <= k <= 100:
        raise ValueError("n_doses must lie in [1,100]")
    d = np.asarray(doses)
    t = np.asarray(toxicity)
    e = np.asarray(efficacy)
    tf = np.asarray(toxicity_followup, dtype=float)
    ef = np.asarray(efficacy_followup, dtype=float)
    if any(x.ndim != 1 for x in (d, t, e, tf, ef)) or not (
        d.size == t.size == e.size == tf.size == ef.size
    ):
        raise ValueError("patient arrays must be matching one-dimensional arrays")
    if d.size > 1000:
        raise ValueError("at most 1000 patients are supported")
    if d.dtype.kind in "iu":
        if np.any((d < 1) | (d > k)):
            raise ValueError("doses must be integer values in [1,n_doses]")
    elif np.any(~np.isfinite(d)) or np.any(d != np.floor(d)) or np.any((d < 1) | (d > k)):
        raise ValueError("doses must be integer values in [1,n_doses]")
    if not _valid_trinary(t) or not _valid_trinary(e):
        raise ValueError("endpoint outcomes must be -1, 0, or 1")
    tw = scalar(toxicity_window, "toxicity_window")
    ew = scalar(efficacy_window, "efficacy_window")
    if tw <= 0 or ew <= 0:
        raise ValueError("assessment windows must be positive")
    if np.any(~np.isfinite(tf)) or np.any(~np.isfinite(ef)) or np.any(tf < 0) or np.any(ef < 0):
        raise ValueError("follow-up times must be finite and nonnegative")
    for y, f, window, name in ((t, tf, tw, "toxicity"), (e, ef, ew, "efficacy")):
        pending = y == -1
        if np.any(f[pending] >= window):
            raise ValueError(f"pending {name} follow-up must be strictly below its window")
        if np.any((y == 0) & (f < window)):
            raise ValueError(f"completed non-event {name} follow-up must reach its window")
    return (
        d if d.dtype == np.int64 else d.astype(np.int64),
        t if t.dtype == np.int64 else t.astype(np.int64),
        e if e.dtype == np.int64 else e.astype(np.int64),
        tf,
        ef,
        tw,
        ew,
        k,
    )


def _endpoint(
    y: IntArray, f: FloatArray, doses: IntArray, window: float, k: int
) -> tuple[IntArray, IntArray, IntArray, IntArray, FloatArray, FloatArray, FloatArray]:
    n: IntArray = np.bincount(doses, minlength=k + 1)[1:].astype(np.int64)
    observed: IntArray = np.bincount(doses[y >= 0], minlength=k + 1)[1:].astype(np.int64)
    events: IntArray = np.bincount(doses[y == 1], minlength=k + 1)[1:].astype(np.int64)
    pending: IntArray = np.bincount(doses[y == -1], minlength=k + 1)[1:].astype(np.int64)
    weights = np.zeros(y.size, dtype=float)
    pending_mask = y == -1
    weights[pending_mask] = f[pending_mask] / window
    ess = np.bincount(doses, weights=np.where(y >= 0, 1.0, weights), minlength=k + 1)[1:]
    failure = np.bincount(doses, weights=np.where(y == 0, 1.0, weights), minlength=k + 1)[1:]
    mle = np.full(k, np.nan)
    treated = n > 0
    valid = treated & (ess > 0)
    mle[valid] = events[valid] / ess[valid]
    return n, observed, events, pending, ess, failure, mle


def _boin12_transition(
    design: BOIN12Design,
    current: int,
    patients: IntArray,
    toxicity_rate: FloatArray,
    utility_probability: FloatArray,
    allowed: NDArray[np.bool_],
    observed_dlt_count: int,
    *,
    run_in_3plus3: bool,
) -> tuple[str, int | None]:
    """Apply the shared BOIN12 movement policy to method-specific summaries."""
    if run_in_3plus3 and patients[current] in (3, 6) and observed_dlt_count >= 2:
        if current == 0:
            return "stop_safety", None
        lower_dose = current - 1
        if allowed[lower_dose]:
            return "deescalate", lower_dose + 1
        return "stop_no_admissible_neighbor", None

    rate = float(toxicity_rate[current])
    if design.early_stop_patients is not None and patients[current] >= design.early_stop_patients:
        return "stop_precision", None
    if rate >= design._boin.deescalation_boundary:
        target = max(current - 1, 0)
        if allowed[target]:
            return "deescalate", target + 1
        return "stop_no_admissible_neighbor", None
    if (
        patients[current] >= design.exploration_patients
        and current + 1 < patients.size
        and patients[current + 1] == 0
        and allowed[current + 1]
        and rate < design._boin.deescalation_boundary
    ):
        return "explore_escalate", current + 2
    candidates = np.arange(max(0, current - 1), min(patients.size, current + 2))
    candidates = candidates[allowed[candidates]]
    if rate > design._boin.escalation_boundary and patients[current] >= design.stay_patients:
        candidates = candidates[candidates <= current]
    if candidates.size == 0:
        return "stop_no_admissible_neighbor", None
    best = int(candidates[np.argmax(utility_probability[candidates])])
    action = "stay" if best == current else "escalate" if best > current else "deescalate"
    return action, best + 1


def _posterior_from_endpoints(
    design: BOIN12Design,
    d: IntArray,
    t: IntArray,
    e: IntArray,
    tf: FloatArray,
    ef: FloatArray,
    tw: float,
    ew: float,
    k: int,
    ct: float,
    ce: float,
    nt: IntArray,
    yt: IntArray,
    pt: IntArray,
    et: FloatArray,
    qt: FloatArray,
    mt: FloatArray,
    ne: IntArray,
    ye: IntArray,
    pe: IntArray,
    ee: FloatArray,
    qe: FloatArray,
    me: FloatArray,
    *,
    pending_imputation: Literal["conditional", "unconditional"] = "conditional",
) -> TITEBOIN12Posterior:
    if np.any((nt > 0) & (et <= 0)) or np.any((ne > 0) & (ee <= 0)):
        raise ValueError("a treated endpoint has zero effective sample size")
    n = nt
    cond = np.empty((d.size, 2), dtype=np.float64)
    cond_zero = np.empty((d.size, 2), dtype=np.float64)
    d_idx = d - 1
    for j, (y, f, window, p, q, ess_arr) in enumerate(
        ((t, tf, tw, mt, qt, et), (e, ef, ew, me, qe, ee))
    ):
        pending = y == -1
        if np.any(pending):
            dp = d_idx[pending]
            p_i = p[dp]
            q_i = q[dp] / ess_arr[dp]
            if pending_imputation == "unconditional":
                cond[pending, j] = p_i
                cond_zero[pending, j] = q_i
            else:
                w_i = f[pending] / window
                denom = q_i + p_i * (1.0 - w_i)
                cond[pending, j] = p_i * (1.0 - w_i) / denom
                cond_zero[pending, j] = q_i / denom
        not_pending = ~pending
        if np.any(not_pending):
            yv = y[not_pending]
            cond[not_pending, j] = yv
            cond_zero[not_pending, j] = 1.0 - yv
    pt_i, pe_i = cond[:, 0], cond[:, 1]
    pt_zero, pe_zero = cond_zero[:, 0], cond_zero[:, 1]
    cells: FloatArray = np.zeros((k, 4), dtype=float)
    for j, values in enumerate((pt_zero * pe_i, pt_zero * pe_zero, pt_i * pe_i, pt_i * pe_zero)):
        np.add.at(cells[:, j], d_idx, values)
    utilities = np.asarray(design.utilities, dtype=float)
    x = cells @ utilities / 100.0
    alpha = 1.0 + x
    beta = 1.0 + (n - x)
    utility_mean = 100.0 * alpha / (alpha + beta)
    u = (
        utilities[0] * (1 - design.toxicity_limit) * design.efficacy_limit
        + utilities[1] * (1 - design.toxicity_limit) * (1 - design.efficacy_limit)
        + utilities[2] * design.toxicity_limit * design.efficacy_limit
        + utilities[3] * design.toxicity_limit * (1 - design.efficacy_limit)
    )
    benchmark = u + (100 - u) / 2
    util_prob = betaincc(alpha, beta, benchmark / 100.0)
    tox_over = betaincc(1 + yt, 1 + qt, design.toxicity_limit)
    eff_futile = betainc(1 + ye, 1 + qe, design.efficacy_limit)
    posterior = BOIN12Posterior(
        _readonly(tox_over),
        _readonly(eff_futile),
        _readonly(utility_mean),
        _readonly(util_prob),
        _readonly(x),
    )
    admissible = (tox_over < ct) & (eff_futile < ce)
    if (
        not np.all(np.isfinite(tox_over))
        or not np.all(np.isfinite(eff_futile))
        or not np.all(np.isfinite(util_prob))
    ):
        raise ValueError("posterior probabilities are not finite")
    pending_both = np.column_stack((pt, pe)).astype(np.int64)
    events_both = np.column_stack((yt, ye)).astype(np.int64)
    ess_both = np.column_stack((et, ee))
    mle_both = np.column_stack((mt, me))
    return TITEBOIN12Posterior(
        _readonly(n, np.int64),
        _readonly(events_both, np.int64),
        _readonly(pending_both, np.int64),
        _readonly(ess_both),
        _readonly(mle_both),
        _readonly(cond),
        _readonly(cells),
        posterior,
        _readonly(admissible, np.bool_),
    )


def tite_boin12_posterior(
    design: BOIN12Design,
    doses: ArrayLike,
    toxicity: ArrayLike,
    efficacy: ArrayLike,
    toxicity_followup: ArrayLike,
    efficacy_followup: ArrayLike,
    *,
    toxicity_window: float,
    efficacy_window: float,
    n_doses: int,
    pending_imputation: Literal["conditional", "unconditional"] = "conditional",
) -> TITEBOIN12Posterior:
    if not isinstance(design, BOIN12Design):
        raise ValueError("design must be a BOIN12Design")
    if pending_imputation not in ("conditional", "unconditional"):
        raise ValueError("pending_imputation must be 'conditional' or 'unconditional'")
    ct = scalar(design.toxicity_cutoff, "toxicity_cutoff")
    ce = scalar(design.efficacy_cutoff, "efficacy_cutoff")
    if not 0 < ct < 1 or not 0 < ce < 1:
        raise ValueError("toxicity_cutoff and efficacy_cutoff must lie in (0,1)")
    d, t, e, tf, ef, tw, ew, k = _inputs(
        doses,
        toxicity,
        efficacy,
        toxicity_followup,
        efficacy_followup,
        toxicity_window,
        efficacy_window,
        n_doses,
    )
    nt, _, yt, pt, et, qt, mt = _endpoint(t, tf, d, tw, k)
    ne, _, ye, pe, ee, qe, me = _endpoint(e, ef, d, ew, k)
    return _posterior_from_endpoints(
        design,
        d,
        t,
        e,
        tf,
        ef,
        tw,
        ew,
        k,
        ct,
        ce,
        nt,
        yt,
        pt,
        et,
        qt,
        mt,
        ne,
        ye,
        pe,
        ee,
        qe,
        me,
        pending_imputation=pending_imputation,
    )


def _tite_boin12_decision_core(
    design: BOIN12Design,
    d: IntArray,
    t: IntArray,
    e: IntArray,
    tf: FloatArray,
    ef: FloatArray,
    tw: float,
    ew: float,
    k: int,
    current: int,
    prior: NDArray[np.bool_],
    ct: float,
    ce: float,
    max_pending_toxicity: float,
    max_pending_efficacy: float,
    run_in_3plus3: bool,
    *,
    need_result: bool = True,
    pending_imputation: Literal["conditional", "unconditional"] = "conditional",
) -> tuple[str, int | None, NDArray[np.bool_], IntArray | None, TITEBOIN12Posterior | None]:
    nt, _, yt, pt, et, qt, mt = _endpoint(t, tf, d, tw, k)
    ne, _, ye, pe, ee, qe, me = _endpoint(e, ef, d, ew, k)
    if np.all(prior):
        pending_out = _readonly(np.column_stack((pt, pe)), np.int64) if need_result else None
        return "stop_safety", None, prior.copy(), pending_out, None
    if nt[current] == 0 or ne[current] == 0:
        raise ValueError("current_dose must identify a treated dose")
    frac_t = pt[current] / nt[current]
    frac_e = pe[current] / ne[current]
    zero = np.any((nt > 0) & (et <= 0)) or np.any((ne > 0) & (ee <= 0))
    if frac_t > max_pending_toxicity or frac_e > max_pending_efficacy or zero:
        action = "suspend_pending" if not zero else "suspend_no_information"
        pending_out = _readonly(np.column_stack((pt, pe)), np.int64) if need_result else None
        return action, None, prior.copy(), pending_out, None
    if need_result:
        result = _posterior_from_endpoints(
            design,
            d,
            t,
            e,
            tf,
            ef,
            tw,
            ew,
            k,
            ct,
            ce,
            nt,
            yt,
            pt,
            et,
            qt,
            mt,
            ne,
            ye,
            pe,
            ee,
            qe,
            me,
            pending_imputation=pending_imputation,
        )
        allowed = result.admissible & ~prior
        if not np.any(allowed):
            return "stop_safety", None, ~allowed, result.pending_counts, result
        action, next_dose = _boin12_transition(
            design,
            current,
            result.N,
            result.MLE[:, 0],
            result.posterior.utility_probability,
            allowed,
            int(result.observed_events[current, 0]),
            run_in_3plus3=run_in_3plus3,
        )
        return action, next_dose, ~allowed, result.pending_counts, result
    # Fast simulation path: compute admissible and utility_probability without building wrappers.
    d_idx = d - 1
    pt_i = np.empty(d.size, dtype=np.float64)
    pt_zero = np.empty(d.size, dtype=np.float64)
    pending_t = t == -1
    if np.any(pending_t):
        dp = d_idx[pending_t]
        p_i = mt[dp]
        q_i = qt[dp] / et[dp]
        if pending_imputation == "unconditional":
            pt_i[pending_t] = p_i
            pt_zero[pending_t] = q_i
        else:
            w_i = tf[pending_t] / tw
            denom = q_i + p_i * (1.0 - w_i)
            pt_i[pending_t] = p_i * (1.0 - w_i) / denom
            pt_zero[pending_t] = q_i / denom
    not_pt = ~pending_t
    if np.any(not_pt):
        yv = t[not_pt]
        pt_i[not_pt] = yv
        pt_zero[not_pt] = 1.0 - yv
    pe_i = np.empty(d.size, dtype=np.float64)
    pe_zero = np.empty(d.size, dtype=np.float64)
    pending_e = e == -1
    if np.any(pending_e):
        dp = d_idx[pending_e]
        p_i = me[dp]
        q_i = qe[dp] / ee[dp]
        if pending_imputation == "unconditional":
            pe_i[pending_e] = p_i
            pe_zero[pending_e] = q_i
        else:
            w_i = ef[pending_e] / ew
            denom = q_i + p_i * (1.0 - w_i)
            pe_i[pending_e] = p_i * (1.0 - w_i) / denom
            pe_zero[pending_e] = q_i / denom
    not_pe = ~pending_e
    if np.any(not_pe):
        yv = e[not_pe]
        pe_i[not_pe] = yv
        pe_zero[not_pe] = 1.0 - yv
    utilities = design.utilities
    u0, u1, u2, u3 = (
        float(utilities[0]),
        float(utilities[1]),
        float(utilities[2]),
        float(utilities[3]),
    )
    patient_u = (pt_zero * (pe_i * u0 + pe_zero * u1) + pt_i * (pe_i * u2 + pe_zero * u3)) / 100.0
    x = np.bincount(d, weights=patient_u, minlength=k + 1)[1:]
    alpha = 1.0 + x
    beta = 1.0 + (nt - x)
    tl = design.toxicity_limit
    el = design.efficacy_limit
    u = u0 * (1.0 - tl) * el + u1 * (1.0 - tl) * (1.0 - el) + u2 * tl * el + u3 * tl * (1.0 - el)
    benchmark = (u + (100.0 - u) * 0.5) / 100.0
    util_prob = betaincc(alpha, beta, benchmark)
    tox_over = betaincc(1 + yt, 1 + qt, tl)
    eff_futile = betainc(1 + ye, 1 + qe, el)
    if (
        not np.all(np.isfinite(tox_over))
        or not np.all(np.isfinite(eff_futile))
        or not np.all(np.isfinite(util_prob))
    ):
        raise ValueError("posterior probabilities are not finite")
    allowed = (tox_over < ct) & (eff_futile < ce) & ~prior
    if not np.any(allowed):
        return "stop_safety", None, ~allowed, None, None
    action, next_dose = _boin12_transition(
        design,
        current,
        nt,
        mt,
        util_prob,
        allowed,
        int(yt[current]),
        run_in_3plus3=run_in_3plus3,
    )
    return action, next_dose, ~allowed, None, None


def tite_boin12_decision(
    design: BOIN12Design,
    doses: ArrayLike,
    toxicity: ArrayLike,
    efficacy: ArrayLike,
    toxicity_followup: ArrayLike,
    efficacy_followup: ArrayLike,
    *,
    toxicity_window: float,
    efficacy_window: float,
    n_doses: int,
    current_dose: int,
    eliminated: ArrayLike | None = None,
    max_pending_toxicity: float = 0.5,
    max_pending_efficacy: float = 0.5,
    run_in_3plus3: bool = False,
    pending_imputation: Literal["conditional", "unconditional"] = "conditional",
) -> TITEBOIN12Decision:
    if not isinstance(design, BOIN12Design):
        raise ValueError("design must be a BOIN12Design")
    if pending_imputation not in ("conditional", "unconditional"):
        raise ValueError("pending_imputation must be 'conditional' or 'unconditional'")
    ct = scalar(design.toxicity_cutoff, "toxicity_cutoff")
    ce = scalar(design.efficacy_cutoff, "efficacy_cutoff")
    if not 0 < ct < 1 or not 0 < ce < 1:
        raise ValueError("toxicity_cutoff and efficacy_cutoff must lie in (0,1)")
    if not isinstance(run_in_3plus3, (bool, np.bool_)):
        raise ValueError("run_in_3plus3 must be a boolean")
    if run_in_3plus3 and design.toxicity_limit != 0.25:
        raise ValueError("the 3+3 run-in is available only when toxicity_limit is 0.25")
    current_value = scalar(current_dose, "current_dose")
    if current_value != int(current_value):
        raise ValueError("current_dose must be an integer dose index in [1,n_doses]")
    d, t, e, tf, ef, tw, ew, k = _inputs(
        doses,
        toxicity,
        efficacy,
        toxicity_followup,
        efficacy_followup,
        toxicity_window,
        efficacy_window,
        n_doses,
    )
    if not 1 <= int(current_value) <= k:
        raise ValueError("current_dose must be an integer dose index in [1,n_doses]")
    if eliminated is None:
        prior = np.zeros(k, dtype=bool)
    else:
        prior_raw = np.asarray(eliminated)
        if prior_raw.shape != (k,):
            raise ValueError("eliminated must match n_doses")
        if prior_raw.dtype == np.bool_:
            prior = prior_raw
        elif prior_raw.dtype.kind in "iu":
            if np.any((prior_raw != 0) & (prior_raw != 1)):
                raise ValueError("eliminated must match n_doses")
            prior = prior_raw.astype(bool)
        else:
            if not np.all(np.isin(prior_raw, (False, True, 0, 1))):
                raise ValueError("eliminated must match n_doses")
            prior = prior_raw.astype(bool)
    max_pending_toxicity = scalar(max_pending_toxicity, "max_pending_toxicity")
    max_pending_efficacy = scalar(max_pending_efficacy, "max_pending_efficacy")
    if not 0 <= max_pending_toxicity <= 1 or not 0 <= max_pending_efficacy <= 1:
        raise ValueError("pending thresholds must lie in [0,1]")
    action, next_dose, elim_out, pending_out, result = _tite_boin12_decision_core(
        design,
        d,
        t,
        e,
        tf,
        ef,
        tw,
        ew,
        k,
        int(current_value) - 1,
        prior,
        ct,
        ce,
        max_pending_toxicity,
        max_pending_efficacy,
        bool(run_in_3plus3),
        need_result=True,
        pending_imputation=pending_imputation,
    )
    assert pending_out is not None
    return TITEBOIN12Decision(action, next_dose, _readonly(elim_out, np.bool_), pending_out, result)


def tite_boin12_select_obd(
    design: BOIN12Design,
    doses: ArrayLike,
    toxicity: ArrayLike,
    efficacy: ArrayLike,
    toxicity_followup: ArrayLike,
    efficacy_followup: ArrayLike,
    *,
    toxicity_window: float,
    efficacy_window: float,
    n_doses: int,
    eliminated: ArrayLike | None = None,
) -> BOIN12Selection:
    """Select a final OBD after every patient's binary endpoints are resolved.

    TITE-BOIN12's final analysis reduces to BOIN12 once all toxicity and
    efficacy outcomes have been observed. Pending endpoints are rejected; the
    existing BOIN12 two-step selection applies admissibility, estimates the
    MTD from isotonic toxicity rates, and maximizes utility desirability among
    admissible doses not exceeding that MTD.
    """
    if not isinstance(design, BOIN12Design):
        raise ValueError("design must be a BOIN12Design")
    d, t, e, tf, ef, tw, ew, k = _inputs(
        doses,
        toxicity,
        efficacy,
        toxicity_followup,
        efficacy_followup,
        toxicity_window,
        efficacy_window,
        n_doses,
    )
    if d.size == 0:
        raise ValueError("final OBD selection requires at least one patient")
    if np.any(t == -1) or np.any(e == -1):
        raise ValueError("final OBD selection requires fully observed endpoints")
    n = np.bincount(d, minlength=k + 1)[1:].astype(np.int64)
    toxicities = np.bincount(d[t == 1], minlength=k + 1)[1:].astype(np.int64)
    efficacies = np.bincount(d[e == 1], minlength=k + 1)[1:].astype(np.int64)
    efficacy_without_toxicity = np.bincount(d[(t == 0) & (e == 1)], minlength=k + 1)[1:].astype(
        np.int64
    )
    return design.select_obd(
        n,
        toxicities,
        efficacies,
        efficacy_without_toxicity=efficacy_without_toxicity,
        eliminated=eliminated,
    )
