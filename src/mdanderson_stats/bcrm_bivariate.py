"""Bivariate two-outcome bCRM model, two-stage controller, futility, and 4PL fit.

Implements the native workflows recovered from MD Anderson's ``bCRMmodel.exe``
(v0.1.4 / bCRM v1.1.3):

1. **Bivariate toxicity/efficacy model (:class:`BCRMBivariateCurve`,
   :func:`fit_bcrm_bivariate`)**:
   - Averages the toxicity and efficacy transformed dose vectors
     ``x[j] = 0.5 * (x_tox[j] + x_eff[j])`` and uses that shared ``x`` for
     both bounded logistic curves.
   - Fits ``Beta1`` (toxicity) on all subjects and ``Beta2`` (efficacy) on all
     subjects when ``tox_eff_allowed=True`` or exclusively on non-toxic
     subjects (``P(Eff | No Tox)``) when ``tox_eff_allowed=False``, using
     deterministic one-dimensional adaptive quadrature over the uniform slope
     prior ``[0, 3]``.
   - Uses posterior mean dose probabilities ``E[p_j(beta)]`` (verified against
     ``bCRMmodel.exe``) for MTD and MED dose selection.
   - Computes the exact native ``Psi`` joint-event proportion summary:
     ``psi = k / N`` (``0.5`` when ``N == 0``), where ``k`` counts subjects
     with both toxicity and efficacy, and observed-information standard error
     ``psi_sd = 1 / sqrt(1 + k / psi**2 + (N - k) / (1 - psi)**2)``.
2. **Native futility stopping (:func:`bcrm_futility_check`)**:
   - Once both extreme doses (lowest and highest) enroll at least
     ``min_hilow`` subjects, stops for futility strictly when the empirical
     proportion difference ``y[-1]/n[-1] - y[0]/n[0] < min_diff`` (on efficacy
     for ``futility_mode="efficacy"`` or toxicity for
     ``futility_mode="toxicity"``).
3. **Native extreme-dose allocation
   (:func:`bcrm_native_extreme_allocation_probability`)**:
   - Evaluates ``p_T ** (1 + correction * (p_o - p_T))`` clamped to
     ``[0.25 * p_T, min(0.5, 4.0 * p_T)]``.
4. **Two-stage MTD -> MED controller (:func:`bcrm_two_stage_decision`)**:
   - Implements Phase 1 (MTD targeting), transition to Phase 2 once
     ``n[MTD] >= max_subj_at_mtd`` with ``N >= min_size_phase1`` (or
     ``N > max_size_phase1``), Phase 2 (MED targeting constrained to
     ``MED <= MTD`` and ``p_eff[MED] >= target_eff``), Phase 1* fallback at
     ``MTD`` up to ``max_subj_at_mtd2`` when no dose ``<= MTD`` is efficacious,
     and stopping at ``max_subj_at_med`` or ``max_subjects``.
5. **Post-trial four-parameter logistic (Hill/Emax) estimator
   (:func:`fit_bcrm_4pl`)**:
   - Fits ``p(d) = L + (U - L) * d**alpha / (d**alpha + beta**alpha)`` on
     physical dose strengths ``d`` over ``0 <= alpha <= 20``, ``beta > 0``,
     ``0.001 <= L < U <= 0.999`` via Nelder-Mead Simplex MLE and
     Metropolis-Hastings posterior intervals under the native uniform prior
     ``alpha ~ U[0, 20]``, ``beta ~ U[0.5 * d_min, 1.5 * d_max]``, and
     ``(L, U)`` uniform on ``0.001 <= L < U <= 0.999``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import optimize

from ._validation import FloatArray, finite, scalar
from .bcrm_model import BCRMCurve, BCRMPosterior, bcrm_probabilities, fit_bcrm

IntArray = NDArray[np.int64]
SelectionRule = Literal["below", "nearest", "above"]
FutilityMode = Literal["none", "efficacy", "toxicity"]
TwoStagePhase = Literal[
    "first_allocation",
    "futility_stop",
    "all_toxic_allocate_first",
    "all_toxic_stop",
    "phase1_only",
    "reached_max_mtd",
    "phase1",
    "phase1_star",
    "no_efficacious_dose_stop",
    "phase2",
    "reached_max_med",
    "max_subjects_stop",
]


def _readonly_float(values: ArrayLike) -> FloatArray:
    arr = np.array(values, dtype=np.float64, copy=True)
    arr.setflags(write=False)
    return arr


def _readonly_int(values: ArrayLike) -> IntArray:
    arr = np.array(values, dtype=np.int64, copy=True)
    arr.setflags(write=False)
    return arr


def _nonnegative_int_vector(values: ArrayLike, name: str, expected_len: int) -> IntArray:
    raw = np.asarray(values)
    if raw.ndim != 1 or raw.size != expected_len or raw.dtype.kind not in "iu":
        raise ValueError(f"{name} must be a 1-D integer vector of length {expected_len}")
    arr = raw.astype(np.int64, copy=True)
    if np.any(arr < 0):
        raise ValueError(f"{name} counts must be nonnegative")
    arr.setflags(write=False)
    return arr


def _select_dose(
    probabilities: FloatArray,
    target: float,
    selection: SelectionRule,
    max_allowed_index: int,
) -> tuple[int, bool]:
    """Select dose index in ``0..max_allowed_index`` matching ``bCRMmodel.exe``."""
    probs = probabilities[: max_allowed_index + 1]
    if selection == "below":
        qual = np.flatnonzero(probs <= target)
        if qual.size == 0:
            return -1, False
        return int(qual[-1]), True
    if selection == "above":
        qual = np.flatnonzero(probs >= target)
        if qual.size == 0:
            return int(probabilities.size), False
        return int(qual[0]), True
    if selection == "nearest":
        diffs = np.abs(probs - target)
        best = int(np.argmin(diffs))
        return best, True
    raise ValueError("selection must be 'below', 'nearest', or 'above'")


@dataclass(frozen=True)
class BCRMBivariateCurve:
    """Two-outcome bCRM dose mapping with averaged transformed dose vector."""

    toxicity_skeleton: FloatArray
    efficacy_skeleton: FloatArray
    alpha: float
    min_toxicity: float
    max_toxicity: float
    min_efficacy: float
    max_efficacy: float
    x_toxicity: FloatArray
    x_efficacy: FloatArray
    x_averaged: FloatArray
    toxicity_curve: BCRMCurve
    efficacy_curve: BCRMCurve
    doses: FloatArray | None = None

    @classmethod
    def create(
        cls,
        toxicity_skeleton: ArrayLike,
        efficacy_skeleton: ArrayLike,
        *,
        alpha: float = 3.0,
        min_toxicity: float = 0.0,
        max_toxicity: float = 1.0,
        min_efficacy: float = 0.0,
        max_efficacy: float = 1.0,
        doses: ArrayLike | None = None,
    ) -> BCRMBivariateCurve:
        """Construct a bivariate bCRM curve using the native averaged ``x`` vector."""
        tox_raw = BCRMCurve(toxicity_skeleton, alpha=alpha, lower=min_toxicity, upper=max_toxicity)
        eff_raw = BCRMCurve(efficacy_skeleton, alpha=alpha, lower=min_efficacy, upper=max_efficacy)
        if tox_raw.standardized_doses.size != eff_raw.standardized_doses.size:
            raise ValueError("toxicity_skeleton and efficacy_skeleton must have matching lengths")

        x_avg = 0.5 * (tox_raw.standardized_doses + eff_raw.standardized_doses)
        # Reconstruct skeletons corresponding to x_avg at beta=1 for each outcome's asymptotes.
        s_tox_avg = bcrm_probabilities(
            x_avg, 1.0, alpha=tox_raw.alpha, lower=tox_raw.lower, upper=tox_raw.upper
        )
        s_eff_avg = bcrm_probabilities(
            x_avg, 1.0, alpha=eff_raw.alpha, lower=eff_raw.lower, upper=eff_raw.upper
        )
        tox_curve = BCRMCurve(
            s_tox_avg, alpha=tox_raw.alpha, lower=tox_raw.lower, upper=tox_raw.upper
        )
        eff_curve = BCRMCurve(
            s_eff_avg, alpha=eff_raw.alpha, lower=eff_raw.lower, upper=eff_raw.upper
        )

        dose_arr: FloatArray | None = None
        if doses is not None:
            d = finite(doses, "doses")
            if d.ndim != 1 or d.size != tox_raw.standardized_doses.size:
                raise ValueError("doses must be a 1-D vector matching skeleton length")
            if np.any(d <= 0.0) or np.any(np.diff(d) <= 0.0):
                raise ValueError("doses must be strictly positive and strictly increasing")
            dose_arr = _readonly_float(d)

        return cls(
            toxicity_skeleton=_readonly_float(tox_raw.skeleton),
            efficacy_skeleton=_readonly_float(eff_raw.skeleton),
            alpha=tox_raw.alpha,
            min_toxicity=tox_raw.lower,
            max_toxicity=tox_raw.upper,
            min_efficacy=eff_raw.lower,
            max_efficacy=eff_raw.upper,
            x_toxicity=_readonly_float(tox_raw.standardized_doses),
            x_efficacy=_readonly_float(eff_raw.standardized_doses),
            x_averaged=_readonly_float(x_avg),
            toxicity_curve=tox_curve,
            efficacy_curve=eff_curve,
            doses=dose_arr,
        )

    @property
    def num_doses(self) -> int:
        return int(self.x_averaged.size)


@dataclass(frozen=True)
class BCRMBivariatePosterior:
    """Joint summary of native bCRM bivariate estimation (Beta1, Beta2, Psi)."""

    toxicity: BCRMPosterior
    efficacy: BCRMPosterior
    psi: float
    psi_sd: float
    total_subjects: int
    total_toxicities: int
    total_efficacies: int
    total_both: int
    tox_eff_allowed: bool


def bcrm_psi_summary(total_both: int, total_subjects: int) -> tuple[float, float]:
    """Compute exact native ``bCRMmodel.exe`` ``Psi`` and ``s.d.Psi``.

    Verified against ``bCRMmodel.exe`` (``0x403890``, ``0x403ec0``, ``0x403fa0``):
    ``psi = k / N`` (or ``0.5`` when ``N == 0``), and
    ``psi_sd = 1 / sqrt(1 + k / psi**2 + (N - k) / (1 - psi)**2)``.
    """
    if isinstance(total_both, (bool, np.bool_)) or isinstance(total_subjects, (bool, np.bool_)):
        raise ValueError("total_both and total_subjects must be integers")
    k = int(total_both)
    n = int(total_subjects)
    if n < 0 or k < 0 or k > n:
        raise ValueError("require 0 <= total_both <= total_subjects")
    if n == 0:
        return 0.5, 1.0
    psi = k / n
    info = 1.0
    if k > 0:
        info += k / (psi * psi)
    if n - k > 0:
        info += (n - k) / ((1.0 - psi) * (1.0 - psi))
    return psi, 1.0 / math.sqrt(info)


def fit_bcrm_bivariate(
    curve: BCRMBivariateCurve,
    *,
    subjects: ArrayLike,
    tox_events: ArrayLike,
    eff_events: ArrayLike,
    both_events: ArrayLike | None = None,
    tox_eff_allowed: bool = True,
    prior_bounds: tuple[float, float] = (0.0, 3.0),
    probability: float = 0.95,
) -> BCRMBivariatePosterior:
    """Fit native bivariate bCRM posteriors for ``Beta1``, ``Beta2``, and ``Psi``.

    When ``tox_eff_allowed=True`` (default), both toxicity and efficacy are
    fitted on all subjects using the averaged transformed dose vector
    ``curve.x_averaged``. When ``tox_eff_allowed=False``, efficacy is fitted
    only on non-toxic subjects (``subjects - tox_events`` with
    ``eff_events - both_events`` responses), matching ``bCRMmodel.exe``
    (``0x403af0``).
    """
    if not isinstance(curve, BCRMBivariateCurve):
        raise TypeError("curve must be a BCRMBivariateCurve")
    if not isinstance(tox_eff_allowed, bool):
        raise ValueError("tox_eff_allowed must be a bool")

    d = curve.num_doses
    n = _nonnegative_int_vector(subjects, "subjects", d)
    yt = _nonnegative_int_vector(tox_events, "tox_events", d)
    ye = _nonnegative_int_vector(eff_events, "eff_events", d)
    if np.any(yt > n) or np.any(ye > n):
        raise ValueError("event counts cannot exceed subject counts")

    if both_events is None:
        if not tox_eff_allowed:
            yb = np.zeros(d, dtype=np.int64)
            if np.any(yt + ye > n):
                raise ValueError(
                    "when tox_eff_allowed=False and both_events is omitted, "
                    "tox_events + eff_events cannot exceed subjects"
                )
        else:
            yb = np.zeros(d, dtype=np.int64)
    else:
        yb = _nonnegative_int_vector(both_events, "both_events", d)
        if np.any(yb > yt) or np.any(yb > ye) or np.any(yt + ye - yb > n):
            raise ValueError("both_events must satisfy max(0, yt + ye - n) <= yb <= min(yt, ye)")

    post_tox = fit_bcrm(
        curve.toxicity_curve,
        events=yt,
        subjects=n,
        prior_bounds=prior_bounds,
        probability=probability,
    )
    if tox_eff_allowed:
        eff_n = n
        eff_y = ye
    else:
        eff_n = n - yt
        eff_y = ye - yb

    post_eff = fit_bcrm(
        curve.efficacy_curve,
        events=eff_y,
        subjects=eff_n,
        prior_bounds=prior_bounds,
        probability=probability,
    )

    total_n = int(np.sum(n))
    total_t = int(np.sum(yt))
    total_e = int(np.sum(ye))
    total_b = int(np.sum(yb))
    psi, psi_sd = bcrm_psi_summary(total_b, total_n)

    return BCRMBivariatePosterior(
        toxicity=post_tox,
        efficacy=post_eff,
        psi=psi,
        psi_sd=psi_sd,
        total_subjects=total_n,
        total_toxicities=total_t,
        total_efficacies=total_e,
        total_both=total_b,
        tox_eff_allowed=tox_eff_allowed,
    )


@dataclass(frozen=True)
class BCRMFutilityDecision:
    """Result of native ``bCRMmodel.exe`` extreme-dose futility check."""

    stop_for_futility: bool
    eligible: bool
    futility_mode: FutilityMode
    low_subjects: int
    high_subjects: int
    low_rate: float | None
    high_rate: float | None
    observed_difference: float | None
    min_diff: float
    min_hilow: int


def bcrm_futility_check(
    subjects: ArrayLike,
    *,
    eff_events: ArrayLike | None = None,
    tox_events: ArrayLike | None = None,
    futility_mode: FutilityMode = "efficacy",
    min_hilow: int = 6,
    min_diff: float = 0.0,
) -> BCRMFutilityDecision:
    """Evaluate the exact native ``bCRMmodel.exe`` futility stopping rule.

    Verified from ``bCRMmodel.exe`` (``0x4015c0``): when ``futility_mode`` is
    ``"efficacy"`` or ``"toxicity"`` and both the lowest (index 0) and highest
    (index ``D - 1``) doses have at least ``min_hilow`` subjects, stops if and
    only if ``(y[-1] / n[-1]) - (y[0] / n[0]) < min_diff`` (strict inequality).
    """
    if futility_mode not in {"none", "efficacy", "toxicity"}:
        raise ValueError("futility_mode must be 'none', 'efficacy', or 'toxicity'")
    s_raw = np.asarray(subjects)
    if s_raw.ndim != 1 or s_raw.size < 2 or s_raw.dtype.kind not in "iu":
        raise ValueError("subjects must be a 1-D integer vector with at least 2 doses")
    n = _nonnegative_int_vector(s_raw, "subjects", s_raw.size)
    mh = int(scalar(min_hilow, "min_hilow"))
    if mh < 1 or mh != min_hilow or isinstance(min_hilow, (bool, np.bool_)):
        raise ValueError("min_hilow must be a positive integer")
    md = scalar(min_diff, "min_diff")
    if not 0.0 <= md <= 1.0:
        raise ValueError("min_diff must lie in [0, 1]")

    n_lo, n_hi = int(n[0]), int(n[-1])
    if futility_mode == "none" or n_lo < mh or n_hi < mh:
        return BCRMFutilityDecision(
            stop_for_futility=False,
            eligible=False,
            futility_mode=futility_mode,
            low_subjects=n_lo,
            high_subjects=n_hi,
            low_rate=None,
            high_rate=None,
            observed_difference=None,
            min_diff=md,
            min_hilow=mh,
        )

    events_src = eff_events if futility_mode == "efficacy" else tox_events
    if events_src is None:
        raise ValueError(
            f"{futility_mode}_events must be provided for futility_mode={futility_mode!r}"
        )
    y = _nonnegative_int_vector(events_src, f"{futility_mode}_events", n.size)
    if np.any(y > n):
        raise ValueError("event counts cannot exceed subject counts")

    r_lo = float(y[0]) / float(n_lo)
    r_hi = float(y[-1]) / float(n_hi)
    diff = r_hi - r_lo
    return BCRMFutilityDecision(
        stop_for_futility=bool(diff < md),
        eligible=True,
        futility_mode=futility_mode,
        low_subjects=n_lo,
        high_subjects=n_hi,
        low_rate=r_lo,
        high_rate=r_hi,
        observed_difference=diff,
        min_diff=md,
        min_hilow=mh,
    )


def bcrm_native_extreme_allocation_probability(
    target_fraction: float,
    allocated_fraction: float,
    *,
    correction: float = 2.0,
) -> float:
    """Compute native ``bCRMmodel.exe`` extreme-dose allocation probability.

    Verified from ``bCRMmodel.exe`` (``0x401540``):
    ``p = p_T ** (1 + correction * (p_o - p_T))``, clamped to
    ``[0.25 * p_T, min(0.5, 4.0 * p_T)]``. Returns ``0.0`` when
    ``target_fraction == 0``.
    """
    p_t = scalar(target_fraction, "target_fraction")
    p_o = scalar(allocated_fraction, "allocated_fraction")
    gamma = scalar(correction, "correction")
    if not 0.0 <= p_t <= 0.5:
        raise ValueError("target_fraction must lie in [0, 0.5]")
    if not 0.0 <= p_o <= 1.0:
        raise ValueError("allocated_fraction must lie in [0, 1]")
    if gamma < 0.0:
        raise ValueError("correction must be nonnegative")
    if p_t == 0.0:
        return 0.0
    raw = p_t ** (1.0 + gamma * (p_o - p_t))
    lo = 0.25 * p_t
    hi = min(0.5, 4.0 * p_t)
    return float(min(hi, max(lo, raw)))


@dataclass(frozen=True)
class BCRMTwoStageDecision:
    """Result of one allocation step from the native two-stage bCRM controller."""

    next_index: int | None
    stop: bool
    phase: TwoStagePhase
    mtd_index: int | None
    med_index: int | None
    in_phase1: bool
    futility: BCRMFutilityDecision | None = None


def bcrm_two_stage_decision(
    tox_probabilities: ArrayLike,
    eff_probabilities: ArrayLike,
    subjects: ArrayLike,
    *,
    target_tox: float,
    target_eff: float,
    max_subjects: int,
    min_size_phase1: int = 0,
    max_size_phase1: int | None = None,
    enable_second: bool = True,
    max_subj_at_mtd: int = 6,
    max_subj_at_med: int = 6,
    max_subj_at_mtd2: int = 12,
    start_index: int = 0,
    max_increment: int = 1,
    tox_selection: SelectionRule = "below",
    eff_selection: SelectionRule = "above",
    tox_events: ArrayLike | None = None,
    eff_events: ArrayLike | None = None,
    futility_mode: FutilityMode = "none",
    min_hilow: int = 6,
    min_diff: float = 0.0,
) -> BCRMTwoStageDecision:
    """Execute one step of ``bCRMmodel.exe``'s exact two-stage MTD -> MED controller.

    Matches ``bCRMmodel.exe`` (``0x401060..0x4013a2``):
    - Before any subjects are treated, allocates ``start_index``.
    - Checks empirical extreme-dose futility if ``futility_mode != "none"``.
    - Caps dose escalation at ``max_increment`` above the highest tried dose.
    - In single-stage mode (``enable_second=False``), stops at ``MTD`` once
      ``n[MTD] >= max_subj_at_mtd`` and ``N >= min_size_phase1``.
    - In two-stage mode (``enable_second=True``), transitions from Phase 1 to
      Phase 2 once ``(max_subj_at_mtd > 0 and n[MTD] >= max_subj_at_mtd and
      N >= min_size_phase1)`` or ``N > max_size_phase1``.
    - In Phase 2, selects ``MED`` among doses ``0..MTD`` satisfying
      ``eff_probabilities[MED] >= target_eff``; if none qualifies, continues at
      ``MTD`` (Phase 1*) until ``n[MTD] >= max_subj_at_mtd2``, then stops.
      If ``MED`` qualifies, allocates ``MED`` until ``n[MED] >= max_subj_at_med``.
    """
    pt = finite(tox_probabilities, "tox_probabilities")
    pe = finite(eff_probabilities, "eff_probabilities")
    if pt.ndim != 1 or pe.ndim != 1 or pt.size != pe.size or pt.size < 2:
        raise ValueError(
            "tox_probabilities and eff_probabilities must be matching 1-D vectors (len >= 2)"
        )
    if np.any((pt < 0.0) | (pt > 1.0)) or np.any((pe < 0.0) | (pe > 1.0)):
        raise ValueError("probabilities must lie in [0, 1]")
    n = _nonnegative_int_vector(subjects, "subjects", pt.size)
    n_doses = int(pt.size)
    total_n = int(np.sum(n))

    t_tox = scalar(target_tox, "target_tox")
    t_eff = scalar(target_eff, "target_eff")
    if not (0.0 < t_tox < 1.0 and 0.0 < t_eff < 1.0):
        raise ValueError("target_tox and target_eff must lie strictly in (0, 1)")
    max_n = int(scalar(max_subjects, "max_subjects"))
    min_p1 = int(scalar(min_size_phase1, "min_size_phase1"))
    max_p1 = max_n if max_size_phase1 is None else int(scalar(max_size_phase1, "max_size_phase1"))
    if max_n < 1 or min_p1 < 0 or max_p1 < 0:
        raise ValueError("sample-size limits must be valid nonnegative integers")
    if not 0 <= start_index < n_doses:
        raise ValueError("start_index out of range")
    if max_increment < 1:
        raise ValueError("max_increment must be >= 1")

    if total_n == 0:
        return BCRMTwoStageDecision(
            next_index=start_index,
            stop=False,
            phase="first_allocation",
            mtd_index=None,
            med_index=None,
            in_phase1=True,
        )

    if total_n >= max_n:
        return BCRMTwoStageDecision(
            next_index=None,
            stop=True,
            phase="max_subjects_stop",
            mtd_index=None,
            med_index=None,
            in_phase1=False,
        )

    futil: BCRMFutilityDecision | None = None
    if futility_mode != "none":
        futil = bcrm_futility_check(
            n,
            eff_events=eff_events,
            tox_events=tox_events,
            futility_mode=futility_mode,
            min_hilow=min_hilow,
            min_diff=min_diff,
        )
        if futil.stop_for_futility:
            return BCRMTwoStageDecision(
                next_index=None,
                stop=True,
                phase="futility_stop",
                mtd_index=None,
                med_index=None,
                in_phase1=False,
                futility=futil,
            )

    tried = np.flatnonzero(n > 0)
    highest_tried = int(tried[-1])
    max_allowed = min(n_doses - 1, highest_tried + max_increment)

    mtd_raw, _ = _select_dose(pt, t_tox, tox_selection, max_allowed)
    if mtd_raw < 0:
        if total_n < min_p1:
            return BCRMTwoStageDecision(
                next_index=0,
                stop=False,
                phase="all_toxic_allocate_first",
                mtd_index=None,
                med_index=None,
                in_phase1=True,
                futility=futil,
            )
        return BCRMTwoStageDecision(
            next_index=None,
            stop=True,
            phase="all_toxic_stop",
            mtd_index=None,
            med_index=None,
            in_phase1=False,
            futility=futil,
        )

    mtd = min(mtd_raw, max_allowed)

    if not enable_second:
        if max_subj_at_mtd > 0 and int(n[mtd]) >= max_subj_at_mtd and total_n >= min_p1:
            return BCRMTwoStageDecision(
                next_index=None,
                stop=True,
                phase="reached_max_mtd",
                mtd_index=mtd,
                med_index=None,
                in_phase1=False,
                futility=futil,
            )
        return BCRMTwoStageDecision(
            next_index=mtd,
            stop=False,
            phase="phase1_only",
            mtd_index=mtd,
            med_index=None,
            in_phase1=True,
            futility=futil,
        )

    # Two-stage mode (enable_second=True): check Phase 1 -> Phase 2 transition.
    phase1_complete = (
        max_subj_at_mtd > 0 and int(n[mtd]) >= max_subj_at_mtd and total_n >= min_p1
    ) or (total_n > max_p1)

    if not phase1_complete:
        return BCRMTwoStageDecision(
            next_index=mtd,
            stop=False,
            phase="phase1",
            mtd_index=mtd,
            med_index=None,
            in_phase1=True,
            futility=futil,
        )

    # Phase 2: find MED among doses 0..mtd with efficacy >= target_eff.
    med_raw, med_ok = _select_dose(pe, t_eff, eff_selection, max_allowed)
    med: int | None
    if not med_ok or med_raw < 0 or med_raw > mtd or float(pe[med_raw]) < t_eff:
        med = None
    else:
        med = med_raw

    if med is None:
        stop_no_eff = (max_subj_at_mtd > 0 and int(n[mtd]) >= max_subj_at_mtd2) or (
            max_subj_at_mtd <= 0 and total_n >= max_p1 + max_subj_at_mtd2
        )
        if stop_no_eff:
            return BCRMTwoStageDecision(
                next_index=None,
                stop=True,
                phase="no_efficacious_dose_stop",
                mtd_index=mtd,
                med_index=None,
                in_phase1=False,
                futility=futil,
            )
        return BCRMTwoStageDecision(
            next_index=mtd,
            stop=False,
            phase="phase1_star",
            mtd_index=mtd,
            med_index=None,
            in_phase1=False,
            futility=futil,
        )

    if max_subj_at_med > 0 and int(n[med]) >= max_subj_at_med:
        return BCRMTwoStageDecision(
            next_index=None,
            stop=True,
            phase="reached_max_med",
            mtd_index=mtd,
            med_index=med,
            in_phase1=False,
            futility=futil,
        )
    return BCRMTwoStageDecision(
        next_index=med,
        stop=False,
        phase="phase2",
        mtd_index=mtd,
        med_index=med,
        in_phase1=False,
        futility=futil,
    )


def bcrm_4pl_probabilities(
    doses: ArrayLike,
    alpha: float,
    beta: float,
    upper: float,
    lower: float,
) -> FloatArray:
    """Evaluate native ``bCRMmodel.exe`` 4PL Hill/Emax curve on physical doses.

    .. math::
        p(d; \\alpha, \\beta, U, L) = L + (U - L) \\frac{d^\\alpha}{d^\\alpha + \\beta^\\alpha}.
    """
    d = finite(doses, "doses")
    if d.ndim != 1 or d.size < 1 or np.any(d <= 0.0):
        raise ValueError("doses must be a nonempty 1-D vector of positive dose strengths")
    a = scalar(alpha, "alpha")
    b = scalar(beta, "beta")
    u = scalar(upper, "upper")
    l_val = scalar(lower, "lower")
    if not (0.0 <= a <= 20.0 and b > 0.0 and 0.001 <= l_val < u <= 0.999):
        raise ValueError("require 0 <= alpha <= 20, beta > 0, and 0.001 <= lower < upper <= 0.999")
    with np.errstate(over="ignore", under="ignore"):
        log_ratio = a * (np.log(d) - math.log(b))
        # d^a / (d^a + b^a) = expit(a * log(d / b))
        frac = np.where(
            log_ratio >= 0.0,
            1.0 / (1.0 + np.exp(-log_ratio)),
            np.exp(log_ratio) / (1.0 + np.exp(log_ratio)),
        )
    return _readonly_float(l_val + (u - l_val) * frac)


@dataclass(frozen=True)
class BCRM4PLResult:
    """Native post-trial four-parameter logistic (4PL) MLE and Bayesian credible intervals."""

    alpha: float
    beta: float
    upper: float
    lower: float
    alpha_interval: tuple[float, float]
    beta_interval: tuple[float, float]
    upper_interval: tuple[float, float]
    lower_interval: tuple[float, float]
    curve_mean: FloatArray
    curve_lower: FloatArray
    curve_upper: FloatArray
    confidence: float
    log_likelihood_mle: float
    accepted_draws: int


def fit_bcrm_4pl(
    doses: ArrayLike,
    events: ArrayLike,
    subjects: ArrayLike,
    *,
    confidence: float = 0.95,
    mcmc_draws: int = 5000,
    burnin: int = 1000,
    seed: int = 12345,
) -> BCRM4PLResult:
    """Fit native ``bCRMmodel.exe`` post-trial 4PL Hill curve and Bayesian intervals.

    Verified from ``bCRMmodel.exe`` (``0x402d80..0x403310``, ``0x403970``, ``0x404370``):
    - Point estimate ``(alpha, beta, upper, lower)``: Nelder-Mead Simplex MLE on
      the Bernoulli likelihood over ``0 <= alpha <= 20``, ``beta > 0``,
      ``0.001 <= lower < upper <= 0.999``, starting from
      ``(3.0, 0.5 * (d_min + d_max), 0.9, 0.1)``.
    - Credible intervals & posterior mean curve: Metropolis-Hastings over the
      native uniform prior ``alpha ~ U[0, 20]``,
      ``beta ~ U[0.5 * d_min, 1.5 * d_max]``, and ``(lower, upper)`` uniform on
      ``0.001 <= lower < upper <= 0.999`` using alternating global uniform and
      local symmetric random-walk proposals (matching ``0x402f6c..0x40308d``).
    """
    d = finite(doses, "doses")
    if d.ndim != 1 or d.size < 2 or np.any(d <= 0.0) or np.any(np.diff(d) <= 0.0):
        raise ValueError("doses must be a strictly increasing positive 1-D vector (len >= 2)")
    n = _nonnegative_int_vector(subjects, "subjects", d.size)
    y = _nonnegative_int_vector(events, "events", d.size)
    if np.any(y > n):
        raise ValueError("events cannot exceed subjects")
    conf = scalar(confidence, "confidence")
    if not 0.5 <= conf < 1.0:
        raise ValueError("confidence must lie in [0.5, 1.0)")
    n_draws = int(scalar(mcmc_draws, "mcmc_draws"))
    n_burn = int(scalar(burnin, "burnin"))
    if n_draws < 100 or n_draws > 200_000 or n_burn < 0 or n_burn > 100_000:
        raise ValueError("mcmc_draws must be in 100..200000 and burnin in 0..100000")

    log_d = np.log(d)
    b_min = 0.5 * float(d[0])
    b_max = 1.5 * float(d[-1])
    b_span = b_max - b_min
    non_y = n - y

    def log_lik(a: float, b: float, u: float, l_val: float) -> float:
        if not (0.0 <= a <= 20.0 and b > 0.0 and 0.001 <= l_val < u <= 0.999):
            return -np.inf
        lr = a * (log_d - math.log(b))
        with np.errstate(over="ignore", under="ignore"):
            frac = np.where(lr >= 0.0, 1.0 / (1.0 + np.exp(-lr)), np.exp(lr) / (1.0 + np.exp(lr)))
        p = l_val + (u - l_val) * frac
        if np.any((p <= 0.0) | (p >= 1.0)):
            return -np.inf
        return float(np.sum(y * np.log(p) + non_y * np.log1p(-p)))

    def nll_vec(theta: FloatArray) -> float:
        val = log_lik(float(theta[0]), float(theta[1]), float(theta[2]), float(theta[3]))
        return -val if math.isfinite(val) else 1e10

    x0 = np.array([3.0, 0.5 * (float(d[0]) + float(d[-1])), 0.9, 0.1], dtype=np.float64)
    init_simplex = np.vstack(
        [
            x0,
            x0 + np.array([0.1, 0.0, 0.0, 0.0]),
            x0 + np.array([0.0, 0.1 * x0[1], 0.0, 0.0]),
            x0 + np.array([0.0, 0.0, 0.05, 0.0]),
            x0 + np.array([0.0, 0.0, 0.0, 0.05]),
        ]
    )
    res = optimize.minimize(
        nll_vec,
        x0,
        method="Nelder-Mead",
        options={"initial_simplex": init_simplex, "xatol": 1e-10, "fatol": 1e-10, "maxiter": 8000},
    )
    mle = np.asarray(res.x, dtype=np.float64)
    ll_mle = -float(res.fun)

    # Metropolis-Hastings over native uniform prior (alternating global + local symmetric steps)
    rng = np.random.default_rng(int(seed))
    curr = np.array([5.0, 0.5 * (b_min + b_max), 0.9, 0.1], dtype=np.float64)
    curr_ll = log_lik(float(curr[0]), float(curr[1]), float(curr[2]), float(curr[3]))

    total_steps = n_burn + n_draws
    samples = np.empty((n_draws, 4), dtype=np.float64)
    accepted = 0

    for step in range(total_steps):
        if step % 2 == 1:
            # Global uniform jump over prior support (matches 0x402f6c..0x402fa0)
            a_p = 20.0 * float(rng.random())
            b_p = b_min + b_span * float(rng.random())
            l_p = float(rng.random())
            u_p = float(rng.random())
        else:
            # Local symmetric uniform random walk (matches 0x402fa2..0x403013)
            a_p = float(curr[0]) + (float(rng.random()) - 0.5)
            b_p = float(curr[1]) + (float(rng.random()) - 0.5) * b_span * 0.025
            l_p = float(curr[3]) + (0.1 * float(rng.random()) - 0.05) * 0.5
            u_p = float(curr[2]) + (0.1 * float(rng.random()) - 0.05) * 0.5
        if l_p > u_p:
            l_p, u_p = u_p, l_p
        if b_min <= b_p <= b_max:
            prop_ll = log_lik(a_p, b_p, u_p, l_p)
            if math.isfinite(prop_ll):
                diff = prop_ll - curr_ll
                if diff >= 0.0 or math.log(max(float(rng.random()), 1e-300)) < diff:
                    curr = np.array([a_p, b_p, u_p, l_p], dtype=np.float64)
                    curr_ll = prop_ll
                    if step >= n_burn:
                        accepted += 1
        if step >= n_burn:
            samples[step - n_burn] = curr

    lo_q = 0.5 * (1.0 - conf)
    hi_q = 1.0 - lo_q

    a_col = samples[:, 0:1]
    b_col = samples[:, 1:2]
    u_col = samples[:, 2:3]
    l_col = samples[:, 3:4]
    with np.errstate(over="ignore", under="ignore"):
        lr_mat = a_col * (log_d[None, :] - np.log(b_col))
        frac_mat = np.where(
            lr_mat >= 0.0,
            1.0 / (1.0 + np.exp(-lr_mat)),
            np.exp(lr_mat) / (1.0 + np.exp(lr_mat)),
        )
    curves = l_col + (u_col - l_col) * frac_mat

    return BCRM4PLResult(
        alpha=float(mle[0]),
        beta=float(mle[1]),
        upper=float(mle[2]),
        lower=float(mle[3]),
        alpha_interval=(
            float(np.quantile(samples[:, 0], lo_q)),
            float(np.quantile(samples[:, 0], hi_q)),
        ),
        beta_interval=(
            float(np.quantile(samples[:, 1], lo_q)),
            float(np.quantile(samples[:, 1], hi_q)),
        ),
        upper_interval=(
            float(np.quantile(samples[:, 2], lo_q)),
            float(np.quantile(samples[:, 2], hi_q)),
        ),
        lower_interval=(
            float(np.quantile(samples[:, 3], lo_q)),
            float(np.quantile(samples[:, 3], hi_q)),
        ),
        curve_mean=_readonly_float(np.mean(curves, axis=0)),
        curve_lower=_readonly_float(np.quantile(curves, lo_q, axis=0)),
        curve_upper=_readonly_float(np.quantile(curves, hi_q, axis=0)),
        confidence=conf,
        log_likelihood_mle=ll_mle,
        accepted_draws=accepted,
    )


@dataclass(frozen=True)
class BCRMBivariateDesign:
    """Validated two-outcome two-stage bCRM trial design."""

    curve: BCRMBivariateCurve
    target_tox: float = 0.30
    target_eff: float = 0.40
    cohort_size: int = 2
    max_subjects: int = 30
    min_size_phase1: int = 6
    max_size_phase1: int = 30
    enable_second: bool = True
    max_subj_at_mtd: int = 6
    max_subj_at_med: int = 6
    max_subj_at_mtd2: int = 12
    start_index: int = 0
    max_increment: int = 1
    tox_selection: SelectionRule = "below"
    eff_selection: SelectionRule = "above"
    tox_eff_allowed: bool = True
    enable_extra: bool = False
    futility_mode: FutilityMode = "none"
    min_hilow: int = 6
    min_diff: float = 0.0
    prob_min: float = 0.0
    prob_max: float = 0.0
    prob_gamma: float = 2.0
    fit_4pl: bool = False
    fit_4pl_conf: float = 0.95
    prior_bounds: tuple[float, float] = (0.0, 3.0)

    def __post_init__(self) -> None:
        if not isinstance(self.curve, BCRMBivariateCurve):
            raise TypeError("curve must be a BCRMBivariateCurve")
        if not (0.0 < self.target_tox < 1.0 and 0.0 < self.target_eff < 1.0):
            raise ValueError("target_tox and target_eff must lie strictly in (0, 1)")
        if self.cohort_size < 1 or self.max_subjects < self.cohort_size:
            raise ValueError("max_subjects must be >= cohort_size >= 1")
        if self.max_subjects % self.cohort_size != 0:
            raise ValueError("max_subjects must be a multiple of cohort_size")
        if self.fit_4pl and self.curve.doses is None:
            raise ValueError("fit_4pl=True requires physical doses on BCRMBivariateCurve")


@dataclass(frozen=True)
class BCRMBivariateTrialResult:
    """Complete result of one simulated bivariate two-stage bCRM trial."""

    subjects: IntArray
    tox_events: IntArray
    eff_events: IntArray
    both_events: IntArray
    total_subjects: int
    phase1_subjects: int
    mtd_index: int | None
    med_index: int | None
    stop_reason: TwoStagePhase
    posterior: BCRMBivariatePosterior
    four_pl: BCRM4PLResult | None


def simulate_bcrm_bivariate_trial(
    design: BCRMBivariateDesign,
    true_tox: ArrayLike,
    true_eff: ArrayLike,
    *,
    true_both: ArrayLike | None = None,
    seed: int = 0,
    four_pl_draws: int = 3000,
) -> BCRMBivariateTrialResult:
    """Simulate a single bivariate two-stage bCRM cohort trial."""
    if not isinstance(design, BCRMBivariateDesign):
        raise TypeError("design must be a BCRMBivariateDesign")
    d = design.curve.num_doses
    pt_true = finite(true_tox, "true_tox")
    pe_true = finite(true_eff, "true_eff")
    if pt_true.shape != (d,) or pe_true.shape != (d,):
        raise ValueError(f"true_tox and true_eff must be 1-D arrays of length {d}")
    if np.any((pt_true < 0.0) | (pt_true > 1.0)) or np.any((pe_true < 0.0) | (pe_true > 1.0)):
        raise ValueError("true probabilities must lie in [0, 1]")

    if true_both is None:
        pb_true = (pt_true * pe_true) if design.tox_eff_allowed else np.zeros(d, dtype=np.float64)
    else:
        pb_true = finite(true_both, "true_both")
        if pb_true.shape != (d,):
            raise ValueError(f"true_both must be a 1-D array of length {d}")
    p11 = pb_true
    p10 = pt_true - p11
    p01 = pe_true - p11
    p00 = 1.0 - p11 - p10 - p01
    if np.any(p11 < -1e-12) or np.any(p10 < -1e-12) or np.any(p01 < -1e-12) or np.any(p00 < -1e-12):
        raise ValueError("joint (true_tox, true_eff, true_both) probabilities are infeasible")

    rng = np.random.default_rng(int(seed))
    n = np.zeros(d, dtype=np.int64)
    yt = np.zeros(d, dtype=np.int64)
    ye = np.zeros(d, dtype=np.int64)
    yb = np.zeros(d, dtype=np.int64)
    phase1_cohorts = 0
    stop_reason: TwoStagePhase = "max_subjects_stop"
    last_mtd: int | None = None
    last_med: int | None = None

    while int(np.sum(n)) < design.max_subjects:
        total_n = int(np.sum(n))
        if total_n == 0:
            chosen = design.start_index
            phase1_cohorts += 1
        else:
            post = fit_bcrm_bivariate(
                design.curve,
                subjects=n,
                tox_events=yt,
                eff_events=ye,
                both_events=yb,
                tox_eff_allowed=design.tox_eff_allowed,
                prior_bounds=design.prior_bounds,
            )
            # 1. Futility check
            if design.enable_extra and design.futility_mode != "none":
                futil = bcrm_futility_check(
                    n,
                    eff_events=ye,
                    tox_events=yt,
                    futility_mode=design.futility_mode,
                    min_hilow=design.min_hilow,
                    min_diff=design.min_diff,
                )
                if futil.stop_for_futility:
                    stop_reason = "futility_stop"
                    break

            # 2. Extreme-dose extra allocation
            extra_dose: int | None = None
            if design.enable_extra and (design.prob_min > 0.0 or design.prob_max > 0.0):
                p_lo = bcrm_native_extreme_allocation_probability(
                    design.prob_min, float(n[0]) / total_n, correction=design.prob_gamma
                )
                p_hi = bcrm_native_extreme_allocation_probability(
                    design.prob_max, float(n[-1]) / total_n, correction=design.prob_gamma
                )
                u_draw = float(rng.random())
                if u_draw < p_lo:
                    extra_dose = 0
                elif u_draw < p_lo + p_hi:
                    extra_dose = d - 1

            if extra_dose is not None:
                chosen = extra_dose
                phase1_cohorts += 1
            else:
                dec = bcrm_two_stage_decision(
                    post.toxicity.dose_mean,
                    post.efficacy.dose_mean,
                    n,
                    target_tox=design.target_tox,
                    target_eff=design.target_eff,
                    max_subjects=design.max_subjects,
                    min_size_phase1=design.min_size_phase1,
                    max_size_phase1=design.max_size_phase1,
                    enable_second=design.enable_second,
                    max_subj_at_mtd=design.max_subj_at_mtd,
                    max_subj_at_med=design.max_subj_at_med,
                    max_subj_at_mtd2=design.max_subj_at_mtd2,
                    start_index=design.start_index,
                    max_increment=design.max_increment,
                    tox_selection=design.tox_selection,
                    eff_selection=design.eff_selection,
                )
                last_mtd = dec.mtd_index
                last_med = dec.med_index
                if dec.stop or dec.next_index is None:
                    stop_reason = dec.phase
                    break
                chosen = dec.next_index
                if dec.in_phase1:
                    phase1_cohorts += 1

        # Simulate cohort at chosen dose from joint (p11, p10, p01, p00)
        probs4 = np.clip(
            np.array([p11[chosen], p10[chosen], p01[chosen], p00[chosen]], dtype=np.float64),
            0.0,
            1.0,
        )
        probs4 /= float(np.sum(probs4))
        draws = rng.multinomial(design.cohort_size, probs4)
        c11, c10, c01 = int(draws[0]), int(draws[1]), int(draws[2])
        n[chosen] += design.cohort_size
        yt[chosen] += c11 + c10
        ye[chosen] += c11 + c01
        yb[chosen] += c11

    final_post = fit_bcrm_bivariate(
        design.curve,
        subjects=n,
        tox_events=yt,
        eff_events=ye,
        both_events=yb,
        tox_eff_allowed=design.tox_eff_allowed,
        prior_bounds=design.prior_bounds,
    )
    # Final MTD/MED from final posterior
    tried = np.flatnonzero(n > 0)
    max_allowed = min(d - 1, int(tried[-1]) + design.max_increment) if tried.size > 0 else d - 1
    mtd_final, mtd_ok = _select_dose(
        final_post.toxicity.dose_mean, design.target_tox, design.tox_selection, max_allowed
    )
    last_mtd = mtd_final if mtd_ok and mtd_final >= 0 else None
    if last_mtd is not None and design.enable_second:
        med_final, med_ok = _select_dose(
            final_post.efficacy.dose_mean, design.target_eff, design.eff_selection, max_allowed
        )
        if (
            med_ok
            and 0 <= med_final <= last_mtd
            and float(final_post.efficacy.dose_mean[med_final]) >= design.target_eff
        ):
            last_med = med_final
        else:
            last_med = None
    else:
        last_med = None

    four_pl: BCRM4PLResult | None = None
    if design.fit_4pl and design.curve.doses is not None:
        four_pl = fit_bcrm_4pl(
            design.curve.doses,
            yt,
            n,
            confidence=design.fit_4pl_conf,
            mcmc_draws=four_pl_draws,
            seed=int(rng.integers(0, 2**31 - 1)),
        )

    return BCRMBivariateTrialResult(
        subjects=_readonly_int(n),
        tox_events=_readonly_int(yt),
        eff_events=_readonly_int(ye),
        both_events=_readonly_int(yb),
        total_subjects=int(np.sum(n)),
        phase1_subjects=phase1_cohorts * design.cohort_size,
        mtd_index=last_mtd,
        med_index=last_med,
        stop_reason=stop_reason,
        posterior=final_post,
        four_pl=four_pl,
    )


@dataclass(frozen=True)
class BCRMBivariateSimulationResult:
    """Operating characteristics across multiple simulated bivariate bCRM trials."""

    trials: int
    mean_subjects: float
    mean_phase1_subjects: float
    mean_toxicity_rate: float
    mean_efficacy_rate: float
    mean_psi: float
    mtd_selection_rate: FloatArray
    med_selection_rate: FloatArray
    no_mtd_rate: float
    no_med_rate: float
    futility_stop_rate: float
    mean_dose_subjects: FloatArray


def simulate_bcrm_bivariate(
    design: BCRMBivariateDesign,
    true_tox: ArrayLike,
    true_eff: ArrayLike,
    *,
    trials: int = 100,
    true_both: ArrayLike | None = None,
    seed: int = 0,
) -> BCRMBivariateSimulationResult:
    """Run multiple reproducible bivariate two-stage bCRM trial simulations."""
    n_trials = int(scalar(trials, "trials"))
    if n_trials < 1 or n_trials > 50_000:
        raise ValueError("trials must be in 1..50000")
    d = design.curve.num_doses
    ss = np.random.SeedSequence(int(seed))
    child_seeds = [int(s.generate_state(1, dtype=np.uint32)[0]) for s in ss.spawn(n_trials)]

    mtd_counts = np.zeros(d, dtype=np.int64)
    med_counts = np.zeros(d, dtype=np.int64)
    no_mtd = 0
    no_med = 0
    futile = 0
    dose_subj_sum = np.zeros(d, dtype=np.float64)
    total_subj_sum = 0.0
    p1_subj_sum = 0.0
    tox_rate_sum = 0.0
    eff_rate_sum = 0.0
    psi_sum = 0.0

    for s in child_seeds:
        tr = simulate_bcrm_bivariate_trial(design, true_tox, true_eff, true_both=true_both, seed=s)
        dose_subj_sum += tr.subjects
        total_subj_sum += tr.total_subjects
        p1_subj_sum += tr.phase1_subjects
        tox_rate_sum += float(np.sum(tr.tox_events)) / max(1, tr.total_subjects)
        eff_rate_sum += float(np.sum(tr.eff_events)) / max(1, tr.total_subjects)
        psi_sum += tr.posterior.psi
        if tr.mtd_index is None:
            no_mtd += 1
        else:
            mtd_counts[tr.mtd_index] += 1
        if tr.med_index is None:
            no_med += 1
        else:
            med_counts[tr.med_index] += 1
        if tr.stop_reason == "futility_stop":
            futile += 1

    return BCRMBivariateSimulationResult(
        trials=n_trials,
        mean_subjects=total_subj_sum / n_trials,
        mean_phase1_subjects=p1_subj_sum / n_trials,
        mean_toxicity_rate=tox_rate_sum / n_trials,
        mean_efficacy_rate=eff_rate_sum / n_trials,
        mean_psi=psi_sum / n_trials,
        mtd_selection_rate=_readonly_float(mtd_counts / n_trials),
        med_selection_rate=_readonly_float(med_counts / n_trials),
        no_mtd_rate=no_mtd / n_trials,
        no_med_rate=no_med / n_trials,
        futility_stop_rate=futile / n_trials,
        mean_dose_subjects=_readonly_float(dose_subj_sum / n_trials),
    )


__all__ = [
    "BCRM4PLResult",
    "BCRMBivariateCurve",
    "BCRMBivariateDesign",
    "BCRMBivariatePosterior",
    "BCRMBivariateSimulationResult",
    "BCRMBivariateTrialResult",
    "BCRMFutilityDecision",
    "BCRMTwoStageDecision",
    "FutilityMode",
    "TwoStagePhase",
    "bcrm_4pl_probabilities",
    "bcrm_futility_check",
    "bcrm_native_extreme_allocation_probability",
    "bcrm_psi_summary",
    "bcrm_two_stage_decision",
    "fit_bcrm_4pl",
    "fit_bcrm_bivariate",
    "simulate_bcrm_bivariate",
    "simulate_bcrm_bivariate_trial",
]
