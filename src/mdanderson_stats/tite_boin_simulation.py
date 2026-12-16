"""Calendar-time TITE-BOIN simulations with calibrated DLT timing scenarios."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from ._tite_calendar import CalendarTrial
from ._tite_simulation import CalendarSimulation, simulate_calendar
from ._validation import FloatArray, scalar
from .boin import BOINDesign
from .tite_boin_trial import (
    TITEBOINTrial,
    _normalize_trimester,
    _run_tite_boin_trial_fast,
    run_tite_boin_trial,
)


@dataclass(frozen=True)
class TITEBOINMTDSummary:
    """MTD-relative selection, patient-allocation and risk summaries.

    ``true_mtd`` is a caller-supplied one-based dose index. Patient fractions
    at, above and below the true MTD are means of per-trial enrolled-patient
    fractions, so they sum to one across every trial. Allocation risks follow
    the published definitions: fewer than six patients treated at the true MTD
    (poor allocation) and strictly more than half of enrolled patients treated
    above the true MTD (overdose). Paper-only continuous-accrual regret timing
    remains unverified and is intentionally omitted.
    """

    true_mtd: int
    correct_selection_count: int
    correct_selection_probability: float
    correct_selection_mcse: float | None
    patient_fraction_at_mtd: float
    patient_fraction_at_mtd_mcse: float | None
    patient_fraction_above_mtd: float
    patient_fraction_above_mtd_mcse: float | None
    patient_fraction_below_mtd: float
    patient_fraction_below_mtd_mcse: float | None
    poor_allocation_count: int
    poor_allocation_probability: float
    poor_allocation_mcse: float | None
    overdose_count: int
    overdose_probability: float
    overdose_mcse: float | None


@dataclass(frozen=True)
class TITEBOINSimulation(CalendarSimulation):
    mtd_summary: TITEBOINMTDSummary | None = None


def _validate_true_mtd(true_mtd: int | None, true_toxicity: ArrayLike) -> int | None:
    if true_mtd is None:
        return None
    if isinstance(true_mtd, (bool, np.bool_)) or not isinstance(true_mtd, (int, np.integer)):
        raise ValueError("true_mtd must be a one-based integer dose index or None")
    mtd = int(true_mtd)
    dose_count = (
        int(true_toxicity.size)
        if isinstance(true_toxicity, np.ndarray) and true_toxicity.ndim == 1
        else len(true_toxicity)
        if isinstance(true_toxicity, (list, tuple))
        else 0
    )
    if not 1 <= mtd <= dose_count:
        raise ValueError("true_mtd must identify a dose in the simulated scenario")
    return mtd


def _fraction_mean_mcse(values: FloatArray) -> tuple[float, float | None]:
    mean = float(np.mean(values))
    if values.size > 1:
        return mean, float(np.std(values, ddof=1) / np.sqrt(values.size))
    return mean, None


def _mtd_summary(
    patients: np.ndarray, selected_dose: np.ndarray, true_mtd: int | None
) -> TITEBOINMTDSummary | None:
    if true_mtd is None:
        return None
    mtd = int(true_mtd)
    trials = int(patients.shape[0])
    correct_count = int(np.count_nonzero(selected_dose == mtd))
    correct_probability = correct_count / trials
    enrolled = patients.sum(axis=1)
    at_mtd = patients[:, mtd - 1]
    above_mtd = patients[:, mtd:].sum(axis=1)
    below_mtd = patients[:, : mtd - 1].sum(axis=1)
    denom = enrolled.astype(np.float64)
    at_frac = np.divide(at_mtd, denom, out=np.zeros(trials, dtype=np.float64), where=denom > 0)
    above_frac = np.divide(
        above_mtd, denom, out=np.zeros(trials, dtype=np.float64), where=denom > 0
    )
    below_frac = np.divide(
        below_mtd, denom, out=np.zeros(trials, dtype=np.float64), where=denom > 0
    )
    at_mean, at_mcse = _fraction_mean_mcse(at_frac)
    above_mean, above_mcse = _fraction_mean_mcse(above_frac)
    below_mean, below_mcse = _fraction_mean_mcse(below_frac)
    poor_count = int(np.count_nonzero(at_mtd < 6))
    overdose_count = int(np.count_nonzero(2 * above_mtd > enrolled))
    poor_probability = poor_count / trials
    overdose_probability = overdose_count / trials
    if trials > 1:
        correct_mcse: float | None = float(
            np.sqrt(correct_probability * (1.0 - correct_probability) / trials)
        )
        poor_mcse: float | None = float(
            np.sqrt(poor_probability * (1.0 - poor_probability) / trials)
        )
        overdose_mcse: float | None = float(
            np.sqrt(overdose_probability * (1.0 - overdose_probability) / trials)
        )
    else:
        correct_mcse = None
        poor_mcse = None
        overdose_mcse = None
    return TITEBOINMTDSummary(
        true_mtd=mtd,
        correct_selection_count=correct_count,
        correct_selection_probability=correct_probability,
        correct_selection_mcse=correct_mcse,
        patient_fraction_at_mtd=at_mean,
        patient_fraction_at_mtd_mcse=at_mcse,
        patient_fraction_above_mtd=above_mean,
        patient_fraction_above_mtd_mcse=above_mcse,
        patient_fraction_below_mtd=below_mean,
        patient_fraction_below_mtd_mcse=below_mcse,
        poor_allocation_count=poor_count,
        poor_allocation_probability=poor_probability,
        poor_allocation_mcse=poor_mcse,
        overdose_count=overdose_count,
        overdose_probability=overdose_probability,
        overdose_mcse=overdose_mcse,
    )


def simulate_tite_boin(
    design: BOINDesign,
    true_toxicity: ArrayLike,
    window: float,
    accrual_rate: float,
    *,
    cohorts: int = 10,
    cohort_size: int = 3,
    trials: int = 1000,
    start_dose: int = 1,
    arrival: str = "fixed",
    event_distribution: str = "uniform",
    late_probability: ArrayLike | None = None,
    event_trimester_probabilities: ArrayLike | None = None,
    trimester_probabilities: ArrayLike | None = None,
    minimum_complete_fraction: float = 0.51,
    minimum_pending_followup: float = 0.25,
    rng: int | np.random.Generator | None = None,
    true_mtd: int | None = None,
) -> TITEBOINSimulation:
    """Simulate binary DLT incidence and conditional DLT time separately.

    accrual_rate is patients per time unit used for window. The first arrival
    also has an interarrival gap. 'fixed' uses gaps 1/rate; 'exponential' draws
    independent exponential gaps. True event timing and analysis weights are
    separate: both default to uniform but can have distinct trimester masses.
    Weibull/log-logistic scenarios use late_probability to calibrate the fraction
    of DLTs in the late half of the window, independently of analysis weights.
    When one-based ``true_mtd`` is supplied, ``mtd_summary`` reports MTD-relative
    correct selection, patient fractions at/above/below the true MTD, and
    poor-allocation/overdose risks without changing the random stream.
    """
    validated_mtd = _validate_true_mtd(true_mtd, true_toxicity)
    use_fast = type(design) is BOINDesign
    if use_fast:
        complete = scalar(minimum_complete_fraction, "minimum_complete_fraction")
        minimum = scalar(minimum_pending_followup, "minimum_pending_followup")
        if not 0.25 <= complete <= 1 or not 0 <= minimum <= 1:
            raise ValueError(
                "require completion fraction in [.25,1] and minimum follow-up in [0,1]"
            )
        prior_trimester = _normalize_trimester(trimester_probabilities)
        _, _, _, eliminate_min, lowest_stop_min = design._boundary_arrays(200)

        def replay(
            gaps: FloatArray, delays: FloatArray, duration: float, size: int, start: int
        ) -> CalendarTrial[None]:
            return _run_tite_boin_trial_fast(
                design,
                gaps,
                delays,
                duration,
                cohort_size=size,
                start_dose=start,
                prior_trimester=prior_trimester,
                minimum_complete_fraction=complete,
                minimum_pending_followup=minimum,
                eliminate_min=eliminate_min,
                lowest_stop_min=lowest_stop_min,
            )

        result = simulate_calendar(
            replay,
            true_toxicity,
            window,
            accrual_rate,
            cohorts,
            cohort_size,
            trials,
            start_dose,
            arrival,
            event_distribution,
            late_probability,
            event_trimester_probabilities,
            rng,
        )
    else:

        def replay_slow(
            gaps: FloatArray, delays: FloatArray, duration: float, size: int, start: int
        ) -> TITEBOINTrial:
            return run_tite_boin_trial(
                design,
                gaps,
                delays,
                duration,
                cohort_size=size,
                start_dose=start,
                trimester_probabilities=trimester_probabilities,
                minimum_complete_fraction=minimum_complete_fraction,
                minimum_pending_followup=minimum_pending_followup,
            )

        result = simulate_calendar(
            replay_slow,
            true_toxicity,
            window,
            accrual_rate,
            cohorts,
            cohort_size,
            trials,
            start_dose,
            arrival,
            event_distribution,
            late_probability,
            event_trimester_probabilities,
            rng,
        )
    return TITEBOINSimulation(
        result.patients,
        result.toxicities,
        result.selected_dose,
        result.selection_probability,
        result.selection_mcse,
        result.duration,
        result.suspension_time,
        result.stop_reason,
        _mtd_summary(result.patients, result.selected_dose, validated_mtd),
    )
