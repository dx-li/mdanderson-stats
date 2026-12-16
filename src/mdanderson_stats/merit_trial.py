"""MERIT trial replay and simulation with persistent arm-specific stopping."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import isotonic_regression
from scipy.special import ndtri

from ._validation import FloatArray, count
from .boin import _owned
from .merit import MERITDesign, _integer, _isotonic
from .merit_interims import MERITInterims
from .merit_simulation import _correlation, _draw, _rates

StoppedArmPooling = Literal["exclude", "weighted_pava"]


def merit_weighted_isotonic_counts(patients: ArrayLike, counts: ArrayLike) -> FloatArray:
    """Sample-size-weighted PAVA transformed counts for unequal arm sizes.

    Matches the live V1.1.3.0 MERIT ``Trial Conduct`` isotonic transformation:
    fits increasing PAVA to observed rates ``counts / patients`` weighted by
    ``patients``, then rescales each arm back by its own enrolled count ``n_j``.
    """
    n = count(patients, "patients")
    y = count(counts, "counts")
    if n.ndim != 1 or n.shape != y.shape or not 2 <= n.size <= 4:
        raise ValueError("patients and counts must be matching 1D vectors for 2..4 doses")
    if np.any(n < 1) or np.any(y > n):
        raise ValueError("patients must be positive and counts must not exceed patients")
    rates = y / n
    pooled_rates = isotonic_regression(rates, weights=n, increasing=True).x
    return _owned(pooled_rates * n)


def _validate_stopped_arm_pooling(policy: object) -> StoppedArmPooling:
    if policy not in ("exclude", "weighted_pava"):
        raise ValueError("stopped_arm_pooling must be 'exclude' or 'weighted_pava'")
    return policy


def _weighted_isotonic_integer_bounds(
    counts: NDArray[np.int64],
    weights: NDArray[np.int64],
    scale: int,
    *,
    ceil: bool,
) -> NDArray[np.int64]:
    """Exact integer ceil or floor of scale * weighted PAVA(counts / weights, weights).

    Because ceil and floor are monotone, applying them inside the min-max PAVA
    characterization avoids floating-point roundoff at integer boundary comparisons
    for ``scale * p_tilde <= m_T`` (ceil) and ``scale * p_tilde >= m_E`` (floor).
    """
    cum_y = np.concatenate(
        [np.zeros((*counts.shape[:-1], 1), dtype=np.int64), counts.cumsum(-1)], axis=-1
    )
    cum_w = np.concatenate(
        [np.zeros((*weights.shape[:-1], 1), dtype=np.int64), weights.cumsum(-1)], axis=-1
    )
    doses = counts.shape[-1]
    result = np.empty_like(counts, dtype=np.int64)
    for j in range(doses):
        lower = np.zeros(counts.shape[:-1], dtype=np.int64)
        for start in range(j + 1):
            upper = np.full(counts.shape[:-1], scale + 1, dtype=np.int64)
            for end in range(j, doses):
                num = scale * (cum_y[..., end + 1] - cum_y[..., start])
                den = cum_w[..., end + 1] - cum_w[..., start]
                val = (num + den - 1) // den if ceil else num // den
                upper = np.minimum(upper, val)
            lower = np.maximum(lower, upper)
        result[..., j] = lower
    return result


@dataclass(frozen=True)
class MERITTrialResult:
    patients: NDArray[np.int64]
    toxicity: NDArray[np.int64]
    efficacy: NDArray[np.int64]
    stopped_toxicity: NDArray[np.bool_]
    stopped_futility: NDArray[np.bool_]
    admissible: NDArray[np.bool_]
    mean_patients: FloatArray
    selection_probability: FloatArray
    selection_mcse: FloatArray
    any_selection_probability: float
    power_one: float | None
    power_two: float | None
    stopped_arm_pooling: StoppedArmPooling = "exclude"


def _run(
    design: MERITDesign,
    interims: MERITInterims,
    trials: int,
    next_outcomes: Callable[[int], tuple[np.ndarray, np.ndarray]],
    truly_admissible: ArrayLike | None,
    *,
    stopped_arm_pooling: StoppedArmPooling = "exclude",
) -> MERITTrialResult:
    pooling = _validate_stopped_arm_pooling(stopped_arm_pooling)
    table = interims.boundaries(design.patients_per_arm)
    truth = None if truly_admissible is None else np.asarray(truly_admissible)
    if truth is not None and (truth.shape != (design.doses,) or truth.dtype != bool):
        raise ValueError("truly_admissible must be a boolean dose vector")
    shape = (trials, design.doses)
    patients, toxicity, efficacy = (np.zeros(shape, dtype=np.int64) for _ in range(3))
    stop_t, stop_e = np.zeros(shape, dtype=bool), np.zeros(shape, dtype=bool)
    active = np.ones(shape, dtype=bool)
    boundary_at = {int(n): i for i, n in enumerate(table.patients)}
    for n in range(1, design.patients_per_arm + 1):
        t, e = next_outcomes(n)
        patients += active
        toxicity += t & active
        efficacy += e & active
        if n in boundary_at:
            k = boundary_at[n]
            stop_t |= active & table.assess_toxicity[k] & (toxicity >= table.toxicity_stop_min[k])
            stop_e |= active & table.assess_efficacy[k] & (efficacy <= table.efficacy_stop_max[k])
            active &= ~(stop_t | stop_e)
        if not active.any():
            break
    selected = np.zeros(shape, dtype=bool)
    if pooling == "exclude":
        # All surviving arms have the same final sample size. Pool only survivors;
        # stopped arms remain excluded and contribute no pseudo/future observations.
        patterns = (active * (1 << np.arange(design.doses))).sum(1)
        for mask in np.unique(patterns):
            if mask == 0:
                continue
            rows = np.flatnonzero(patterns == mask)
            doses = np.flatnonzero(mask & (1 << np.arange(design.doses)))
            cells = np.ix_(rows, doses)
            tx, ex = toxicity[cells].astype(float), efficacy[cells].astype(float)
            if design.isotonic_toxicity:
                tx = _isotonic(tx)
            if design.isotonic_efficacy:
                ex = _isotonic(ex)
            selected[cells] = (tx <= design.toxicity_max) & (ex >= design.efficacy_min)
    else:
        # Weighted PAVA pools observed rates across all arms weighted by actual
        # enrolled counts, scaled to patients_per_arm; stopped arms remain
        # permanently ineligible for selection.
        t_bound = (
            _weighted_isotonic_integer_bounds(
                toxicity, patients, design.patients_per_arm, ceil=True
            )
            if design.isotonic_toxicity
            else toxicity
        )
        e_bound = (
            _weighted_isotonic_integer_bounds(
                efficacy, patients, design.patients_per_arm, ceil=False
            )
            if design.isotonic_efficacy
            else efficacy
        )
        selected = active & (t_bound <= design.toxicity_max) & (e_bound >= design.efficacy_min)
    probability = selected.mean(0)
    any_selection = selected.any(1)
    p1 = p2 = None
    if truth is not None:
        p1 = float((any_selection & ~selected[:, ~truth].any(1)).mean())
        p2 = float(selected[:, truth].any(1).mean())
    return MERITTrialResult(
        _owned(patients),
        _owned(toxicity),
        _owned(efficacy),
        _owned(stop_t),
        _owned(stop_e),
        _owned(selected),
        _owned(patients.mean(0)),
        _owned(probability),
        _owned(np.sqrt(probability * (1 - probability) / trials)),
        float(any_selection.mean()),
        p1,
        p2,
        pooling,
    )


def simulate_merit_interims(
    design: MERITDesign,
    interims: MERITInterims,
    toxicity_rates: ArrayLike,
    efficacy_rates: ArrayLike,
    *,
    correlation: float = 0.5,
    trials: int = 10000,
    truly_admissible: ArrayLike | None = None,
    rng: int | np.random.Generator | None = None,
    stopped_arm_pooling: StoppedArmPooling = "exclude",
) -> MERITTrialResult:
    """Complete-endpoint cohort progression; stop each arm permanently on either rule.

    Interim monitoring uses each arm's raw counts. Final isotonic pooling uses
    either surviving arms only (``stopped_arm_pooling="exclude"``, default) or
    sample-size-weighted PAVA across all arms' observed rates while keeping
    stopped arms ineligible for selection (``stopped_arm_pooling="weighted_pava"``).
    Both policies are explicit Python conventions; native interim parity remains
    unresolved. No calendar-time accrual, pending outcomes or sample-size reallocation.
    """
    pooling = _validate_stopped_arm_pooling(stopped_arm_pooling)
    trials = _integer(trials, "trials", 1, 1000000)
    rho = _correlation(correlation)
    qt = ndtri(_rates(toxicity_rates, design.doses, "toxicity_rates"))
    qe = ndtri(_rates(efficacy_rates, design.doses, "efficacy_rates"))
    generator = np.random.default_rng(rng)

    def draw(n: int) -> tuple[np.ndarray, np.ndarray]:
        zt, ze = _draw(generator, trials, design.doses, rho)
        return zt <= qt, ze <= qe

    return _run(design, interims, trials, draw, truly_admissible, stopped_arm_pooling=pooling)


def run_merit_trial(
    design: MERITDesign,
    interims: MERITInterims,
    toxicity_outcomes: ArrayLike,
    efficacy_outcomes: ArrayLike,
    *,
    stopped_arm_pooling: StoppedArmPooling = "exclude",
) -> MERITTrialResult:
    """Replay a complete trial from outcome matrices (patient position, dose).

    Matrices may end early if every arm has stopped. Entries after an arm stops are
    ignored and may be filled with zeros; they are never included as observations.
    Result arrays have one trial row. Both endpoints must be binary and complete
    for every actually enrolled patient. This is not a pending-outcome API.
    """
    pooling = _validate_stopped_arm_pooling(stopped_arm_pooling)
    t, e = (
        count(toxicity_outcomes, "toxicity_outcomes"),
        count(efficacy_outcomes, "efficacy_outcomes"),
    )
    if (
        t.ndim != 2
        or t.shape != e.shape
        or t.shape[1] != design.doses
        or not 1 <= t.shape[0] <= design.patients_per_arm
        or np.any(t > 1)
        or np.any(e > 1)
    ):
        raise ValueError(
            "outcomes require binary matrices with 1..patients_per_arm rows and doses columns"
        )

    def outcome(n: int) -> tuple[np.ndarray, np.ndarray]:
        if n > t.shape[0]:
            raise ValueError("outcomes ended before all arms stopped or completed")
        return t[None, n - 1, :].astype(bool), e[None, n - 1, :].astype(bool)

    return _run(design, interims, 1, outcome, None, stopped_arm_pooling=pooling)
