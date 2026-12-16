"""Calendar-time TITE-BOIN trial replay."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ._tite_calendar import CalendarStep, CalendarTrial, run_calendar_trial
from ._validation import FloatArray, finite, scalar
from .boin import BOINDesign
from .tite_boin import TITEBOINDecision, _scalar_move, tite_boin_decision
from .tite_keyboard import toxicity_followup_weights


@dataclass(frozen=True)
class TITEBOINStep(CalendarStep[TITEBOINDecision]):
    pass


@dataclass(frozen=True)
class TITEBOINTrial(CalendarTrial[TITEBOINStep]):
    pass


@dataclass(frozen=True)
class _FastTITEBOINDecision:
    action: str
    next_dose: int | None
    eliminated: NDArray[np.bool_]


def _run_tite_boin_trial_fast(
    design: BOINDesign,
    interarrival: FloatArray,
    dlt_delays: FloatArray,
    window: float,
    *,
    cohort_size: int,
    start_dose: int,
    prior_trimester: FloatArray | None,
    minimum_complete_fraction: float,
    minimum_pending_followup: float,
    eliminate_min: NDArray[np.int64],
    lowest_stop_min: NDArray[np.int64],
) -> CalendarTrial[None]:
    """Fast internal trial replay for simulate_tite_boin (no step recording)."""
    trimester_idx = np.arange(3, dtype=np.float64)
    extra_safe = design.extra_safe
    deesc_b = design.deescalation_boundary
    early_stop = design.early_stop_patients
    deesc_2_6 = design.deescalate_at_two_of_six

    def decide(
        n_arr: ArrayLike,
        y_arr: ArrayLike,
        times: list[FloatArray],
        current: int,
        excluded_in: ArrayLike,
    ) -> _FastTITEBOINDecision:
        n = np.asarray(n_arr, dtype=np.int64)
        y = np.asarray(y_arr, dtype=np.int64)
        excluded = np.asarray(excluded_in, dtype=bool).copy()
        levels = n.size
        for k in range(levels):
            nk = int(n[k])
            if nk >= 3 and int(y[k]) >= int(eliminate_min[nk - 1]):
                excluded[k] = True
        n0 = int(n[0])
        if extra_safe and n0 >= 3 and int(y[0]) >= int(lowest_stop_min[n0 - 1]):
            excluded[0] = True
        if np.any(excluded):
            excluded = np.maximum.accumulate(excluded)
        j = current - 1
        nj = int(n[j])
        yj = int(y[j])
        tj = times[j]
        pend_j = tj.size
        if pend_j == 0:
            stft_j = 0.0
            shortest = 1.0
        else:
            if prior_trimester is None:
                stft_j = float(np.sum(tj / window))
            else:
                frac = tj / window
                covered = np.clip(3.0 * frac[:, None] - trimester_idx, 0.0, 1.0)
                stft_j = float(np.sum(covered @ prior_trimester))
            shortest = float(tj.min() / window)
        _, _, _, _, _, move = _scalar_move(design, float(nj), float(yj), float(pend_j), stft_j)
        next_j = max(0, min(j + move, levels - 1))
        if excluded[next_j]:
            next_j = j
        modified_deescalation = deesc_2_6 and nj == 6 and yj == 2
        if excluded[0]:
            action, next_dose = "stop_safety", None
        elif excluded[j]:
            action, next_dose = "deescalate", int(np.flatnonzero(~excluded)[-1]) + 1
        elif (
            (nj - pend_j) / nj < minimum_complete_fraction
            and yj / nj < deesc_b
            and not modified_deescalation
        ):
            action, next_dose = "suspend_pending", None
        elif next_j > j and shortest < minimum_pending_followup:
            action, next_dose = "suspend_followup", None
        elif next_j == j and early_stop is not None and nj >= early_stop:
            action, next_dose = "stop_enrollment", None
        else:
            action = "escalate" if next_j > j else "deescalate" if next_j < j else "stay"
            next_dose = next_j + 1
        return _FastTITEBOINDecision(action, next_dose, excluded)

    return run_calendar_trial(
        design,
        interarrival,
        dlt_delays,
        window,
        cohort_size,
        start_dose,
        decide,
        lambda _t, _c, _d: None,
        minimum_pending_followup,
        record_steps=False,
    )


def _normalize_trimester(trimester_probabilities: ArrayLike | None) -> FloatArray | None:
    if trimester_probabilities is None:
        return None
    prior = finite(trimester_probabilities, "trimester_probabilities")
    if (
        prior.shape != (3,)
        or np.any(prior < 0)
        or not np.isclose(prior.sum(), 1, rtol=0, atol=1e-14)
    ):
        raise ValueError(
            "trimester_probabilities must contain three nonnegative masses summing to 1"
        )
    return prior / prior.sum()


def run_tite_boin_trial(
    design: BOINDesign,
    interarrival: ArrayLike,
    dlt_delays: ArrayLike,
    window: float,
    *,
    cohort_size: int = 3,
    start_dose: int = 1,
    trimester_probabilities: ArrayLike | None = None,
    minimum_complete_fraction: float = 0.51,
    minimum_pending_followup: float = 0.25,
) -> TITEBOINTrial:
    """Conduct one trial from potential outcomes without exposing future events.

    dlt_delays[patient,dose] is time since enrollment to DLT, or +inf for no DLT
    within the window. Arrival gaps restart after suspensions; no queue builds up.
    Cohorts have a fixed dose and staggered enrollment. Decisions occur before
    each new cohort, at outcome ascertainments while waiting, and when the
    minimum pending-follow-up threshold is reached.
    """
    if not isinstance(design, BOINDesign):
        raise ValueError("design must be a BOINDesign")
    toxicity_followup_weights([], window, trimester_probabilities=trimester_probabilities)
    complete = scalar(minimum_complete_fraction, "minimum_complete_fraction")
    minimum = scalar(minimum_pending_followup, "minimum_pending_followup")
    if not 0.25 <= complete <= 1 or not 0 <= minimum <= 1:
        raise ValueError("require completion fraction in [.25,1] and minimum follow-up in [0,1]")

    def decide(
        n: ArrayLike, y: ArrayLike, times: list[FloatArray], current: int, excluded: ArrayLike
    ) -> TITEBOINDecision:
        return tite_boin_decision(
            design,
            n,
            y,
            times,
            current,
            window,
            trimester_probabilities=trimester_probabilities,
            minimum_complete_fraction=complete,
            minimum_pending_followup=minimum,
            eliminated=excluded,
        )

    result = run_calendar_trial(
        design,
        interarrival,
        dlt_delays,
        window,
        cohort_size,
        start_dose,
        decide,
        TITEBOINStep,
        minimum,
    )
    return TITEBOINTrial(
        result.enrollment_times,
        result.assigned_doses,
        result.dlt_times,
        result.patients,
        result.toxicities,
        result.selected_dose,
        result.eliminated,
        result.stop_reason,
        result.final_time,
        result.suspension_time,
        result.steps,
    )
