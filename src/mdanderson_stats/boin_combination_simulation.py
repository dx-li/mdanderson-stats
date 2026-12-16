"""Complete-outcome operating characteristics for ordinary BOIN combinations."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ._validation import FloatArray, count, finite
from .boin import _owned
from .boin_combination import BOINCombDesign
from .keyboard_combination import _biviso

Pair = tuple[int, int]


@dataclass(frozen=True)
class BOINCombinationSimulation:
    """Trial-level counts and replicated single-MTD operating characteristics."""

    patients: NDArray[np.int64]
    toxicities: NDArray[np.int64]
    eliminated: NDArray[np.bool_]
    selected_dose: NDArray[np.int64]
    selection_probability: FloatArray
    selection_mcse: FloatArray
    mean_patients: FloatArray
    mean_toxicities: FloatArray
    stop_reason: tuple[str, ...]
    titration_patients: NDArray[np.int64]
    titration_endpoint: NDArray[np.int64]
    titration_end_reason: tuple[str, ...]
    titration_moderate_toxicities: NDArray[np.int64]


def _pair(value: object, name: str, rows: int, columns: int) -> Pair:
    array = np.asarray(value)
    if array.ndim != 1 or array.size != 2:
        raise ValueError(f"{name} must contain two one-based dose levels")
    try:
        first, second = (float(x) for x in array)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must contain two one-based dose levels") from exc
    if not np.isfinite(first + second) or first != int(first) or second != int(second):
        raise ValueError(f"{name} must contain two one-based dose levels")
    result = (int(first), int(second))
    if not (1 <= result[0] <= rows and 1 <= result[1] <= columns):
        raise ValueError(f"{name} must identify a dose pair on the supplied grid")
    return result


def simulate_boin_combination(
    design: BOINCombDesign,
    true_toxicity: ArrayLike,
    *,
    cohorts: int = 20,
    cohort_size: int = 3,
    trials: int = 1000,
    start_dose: Sequence[int] = (1, 1),
    titration: bool = False,
    titration_cap: int | None = None,
    moderate_toxicity: ArrayLike | None = None,
    bound_mtd: bool = False,
    rng: int | np.random.Generator | None = None,
) -> BOINCombinationSimulation:
    """Simulate BOIN combination trials, optionally using accelerated titration.

    With ``titration=True`` and cohorts larger than one, the trial starts with
    one patient at each visited cell. It moves one row or column upward with
    equal probability when both moves are available, and stops titrating at:
    (i) the first DLT, (ii) the second moderate (grade 2) toxicity when
    ``moderate_toxicity`` is supplied, (iii) reaching ``titration_cap`` dose
    escalations, or (iv) the upper-right cell. ``moderate_toxicity`` gives
    unconditional grade-2 probabilities mutually exclusive with DLTs
    (``0 <= moderate_toxicity <= 1 - true_toxicity``). The first ordinary
    cohort tops the titration endpoint up to ``cohort_size``; ``cohorts``
    still counts ordinary cohorts. Cohort size one disables titration,
    matching the CRAN simulator. ``bound_mtd=True`` requires the selected
    MTD's isotonic estimate to be at or below the de-escalation boundary.
    """
    if not isinstance(design, BOINCombDesign):
        raise ValueError("design must be a BOINCombDesign")
    raw_probability = np.asarray(true_toxicity)
    if np.iscomplexobj(raw_probability):
        raise ValueError("true_toxicity must be real-valued")
    probability = finite(raw_probability, "true_toxicity")
    if (
        probability.ndim != 2
        or not all(2 <= size <= 100 for size in probability.shape)
        or probability.shape[0] > probability.shape[1]
    ):
        raise ValueError(
            "true_toxicity must be a 2..100 rows-by-columns matrix with rows <= columns"
        )
    if np.any((probability < 0) | (probability > 1)):
        raise ValueError("true_toxicity probabilities must be in [0,1]")
    settings = count([cohorts, cohort_size, trials], "simulation settings")
    if settings.shape != (3,) or np.any(settings < 1):
        raise ValueError("cohorts, cohort_size and trials must be positive integers")
    ncohort, size, repetitions = (int(value) for value in settings)
    if not isinstance(titration, (bool, np.bool_)):
        raise ValueError("titration must be boolean")
    if not isinstance(bound_mtd, (bool, np.bool_)):
        raise ValueError("bound_mtd must be boolean")
    bound = bool(bound_mtd)
    if design.three_plus_three_run_in and bool(titration):
        raise ValueError("titration and three_plus_three_run_in cannot both be enabled")
    if not titration and (titration_cap is not None or moderate_toxicity is not None):
        raise ValueError("titration options require titration=True")
    cap: int | None = None
    if titration_cap is not None:
        if isinstance(titration_cap, (bool, np.bool_)) or not isinstance(
            titration_cap, (int, np.integer)
        ):
            raise ValueError("titration_cap must be a positive integer")
        cap = int(titration_cap)
        if cap < 1:
            raise ValueError("titration_cap must be a positive integer")
    moderate: FloatArray | None = None
    if moderate_toxicity is not None:
        raw_moderate = np.asarray(moderate_toxicity)
        if np.iscomplexobj(raw_moderate) or raw_moderate.dtype.kind == "b":
            raise ValueError("moderate_toxicity must be a real-valued probability matrix")
        moderate = finite(raw_moderate, "moderate_toxicity")
        if moderate.shape != probability.shape or np.any(
            (moderate < 0) | (moderate + probability > 1)
        ):
            raise ValueError(
                "moderate_toxicity must match true_toxicity and satisfy 0 <= grade2 <= 1 - DLT"
            )
    use_titration = bool(titration) and size > 1
    start = _pair(start_dose, "start_dose", *probability.shape)
    max_escalations = probability.shape[0] - start[0] + probability.shape[1] - start[1]
    extra_staircase = (
        (min(cap, max_escalations) if cap is not None else max_escalations) if use_titration else 0
    )
    if ncohort * size + extra_staircase > 1000:
        raise ValueError("the trial may enroll at most 1000 patients")
    if repetitions > 1_000_000 or repetitions * probability.size > 2_000_000:
        raise ValueError("require at most 1000000 trials and 2000000 trial-dose cells")
    estimated_bytes = repetitions * (72 * probability.size + 768)
    if estimated_bytes > 128 * 1024 * 1024:
        raise ValueError("simulation retained and working arrays exceed the 128 MiB budget")
    generator = np.random.default_rng(rng)
    shape = probability.shape
    patients = np.zeros((repetitions, *shape), dtype=np.int64)
    toxicities = np.zeros_like(patients)
    eliminated = np.zeros_like(patients, dtype=bool)
    selected = np.zeros((repetitions, 2), dtype=np.int64)
    reasons = np.full(repetitions, "max_cohorts", dtype="U32")
    current = [start] * repetitions
    titration_patients = np.zeros_like(patients)
    titration_moderate = np.zeros_like(patients)
    titration_endpoint = np.zeros((repetitions, 2), dtype=np.int64)
    default_titration_reason = (
        "cohort_size_one" if bool(titration) and size == 1 else "not_requested"
    )
    titration_reasons = np.full(repetitions, default_titration_reason, dtype="U32")
    if use_titration:
        for trial_index in range(repetitions):
            dose = start
            escalations = 0
            moderate_total = 0
            while True:
                i, j = dose[0] - 1, dose[1] - 1
                if moderate is None:
                    event = int(generator.binomial(1, probability[i, j]))
                    mod_event = 0
                else:
                    outcome = float(generator.random())
                    event = int(outcome < probability[i, j])
                    mod_event = int(not event and outcome < probability[i, j] + moderate[i, j])
                patients[trial_index, i, j] += 1
                toxicities[trial_index, i, j] += event
                titration_patients[trial_index, i, j] += 1
                titration_moderate[trial_index, i, j] += mod_event
                moderate_total += mod_event
                titration_endpoint[trial_index] = dose
                if event:
                    titration_reasons[trial_index] = "first_dlt"
                    break
                if moderate_total >= 2:
                    titration_reasons[trial_index] = "second_moderate_toxicity"
                    break
                if i == shape[0] - 1 and j == shape[1] - 1:
                    titration_reasons[trial_index] = "upper_right"
                    break
                if cap is not None and escalations >= cap:
                    titration_reasons[trial_index] = "titration_cap"
                    break
                if i < shape[0] - 1 and j < shape[1] - 1:
                    if generator.integers(2) == 0:
                        dose = (dose[0] + 1, dose[1])
                    else:
                        dose = (dose[0], dose[1] + 1)
                elif i == shape[0] - 1:
                    dose = (dose[0], dose[1] + 1)
                else:
                    dose = (dose[0] + 1, dose[1])
                escalations += 1
            current[trial_index] = dose
    active = np.ones(repetitions, dtype=bool)
    max_n = ncohort * size + extra_staircase
    _, escalate_max, deescalate_min, eliminate_min, lowest_stop_min = design._boundary_arrays(
        max(1, max_n)
    )
    rows_n, cols_n = shape
    early_stop = design.early_stop_patients
    extra_safe = design.extra_safe
    interval_prob = design._cached_interval_probability
    use_fast = type(design) is BOINCombDesign

    for cohort_index in range(ncohort):
        rows = np.flatnonzero(active)
        if rows.size == 0:
            break
        coordinates = np.asarray([current[index] for index in rows], dtype=np.int64) - 1
        event_probability = probability[coordinates[:, 0], coordinates[:, 1]]
        if use_titration and cohort_index == 0:
            enrolled = size - patients[rows, coordinates[:, 0], coordinates[:, 1]]
            events = generator.binomial(enrolled, event_probability)
            patients[rows, coordinates[:, 0], coordinates[:, 1]] += enrolled
        else:
            events = generator.binomial(size, event_probability)
            patients[rows, coordinates[:, 0], coordinates[:, 1]] += size
        toxicities[rows, coordinates[:, 0], coordinates[:, 1]] += events
        for trial_index_value in rows:
            trial_index = int(trial_index_value)
            current_pair = current[trial_index]
            i, j = current_pair[0] - 1, current_pair[1] - 1
            current_n = int(patients[trial_index, i, j])
            current_y = int(toxicities[trial_index, i, j])
            if use_fast:
                state = eliminated[trial_index]
                idx_n = current_n - 1
                if current_n >= 3:
                    if current_y >= int(eliminate_min[idx_n]):
                        state[i:, j:] = True
                    if (
                        extra_safe
                        and i == 0
                        and j == 0
                        and current_y >= int(lowest_stop_min[idx_n])
                    ):
                        state[:, :] = True
                if state[0, 0]:
                    reasons[trial_index] = "stop_safety"
                    active[trial_index] = False
                    continue
                if early_stop is not None and current_n >= early_stop:
                    at_top = i == rows_n - 1 and j == cols_n - 1
                    blocked_up = i == rows_n - 1 or bool(state[i + 1, j])
                    blocked_right = j == cols_n - 1 or bool(state[i, j + 1])
                    converged = (
                        current_y > int(escalate_max[idx_n])
                        or at_top
                        or (i == rows_n - 1 and blocked_right)
                        or (j == cols_n - 1 and blocked_up)
                        or (i < rows_n - 1 and j < cols_n - 1 and blocked_up and blocked_right)
                    ) and (current_y < int(deescalate_min[idx_n]) or (i == 0 and j == 0))
                    if converged:
                        reasons[trial_index] = "stop_precision"
                        active[trial_index] = False
                        continue
                p_mat = patients[trial_index]
                y_mat = toxicities[trial_index]
                if current_y <= int(escalate_max[idx_n]):
                    candidates: list[tuple[float, tuple[int, int]]] = []
                    if i + 1 < rows_n and not state[i + 1, j]:
                        nab = int(p_mat[i + 1, j])
                        candidates.append(
                            (interval_prob(nab, int(y_mat[i + 1, j])) + nab * 0.0005, (i + 1, j))
                        )
                    if j + 1 < cols_n and not state[i, j + 1]:
                        nab = int(p_mat[i, j + 1])
                        candidates.append(
                            (interval_prob(nab, int(y_mat[i, j + 1])) + nab * 0.0005, (i, j + 1))
                        )
                elif current_y >= int(deescalate_min[idx_n]):
                    candidates = []
                    if i > 0 and not state[i - 1, j]:
                        nab = int(p_mat[i - 1, j])
                        candidates.append(
                            (interval_prob(nab, int(y_mat[i - 1, j])) + nab * 0.0005, (i - 1, j))
                        )
                    if j > 0 and not state[i, j - 1]:
                        nab = int(p_mat[i, j - 1])
                        candidates.append(
                            (interval_prob(nab, int(y_mat[i, j - 1])) + nab * 0.0005, (i, j - 1))
                        )
                else:
                    if state[i, j]:
                        reasons[trial_index] = "stop_safety"
                        active[trial_index] = False
                    continue
                if not candidates:
                    if state[i, j]:
                        reasons[trial_index] = "stop_safety"
                        active[trial_index] = False
                    continue
                if len(candidates) == 1:
                    generator.integers(1)
                    chosen = candidates[0][1]
                else:
                    s0, c0 = candidates[0]
                    s1, c1 = candidates[1]
                    if s0 > s1:
                        generator.integers(1)
                        chosen = c0
                    elif s1 > s0:
                        generator.integers(1)
                        chosen = c1
                    else:
                        chosen = c0 if int(generator.integers(2)) == 0 else c1
                current[trial_index] = (chosen[0] + 1, chosen[1] + 1)
                continue
            if early_stop is not None and current_n >= early_stop:
                state, _ = design._state(
                    patients[trial_index], toxicities[trial_index], eliminated[trial_index]
                )
                if not state[0, 0]:
                    boundary = design.boundary_table(current_n)
                    index = current_n - 1
                    at_top = i == rows_n - 1 and j == cols_n - 1
                    blocked_up = i == rows_n - 1 or state[i + 1, j]
                    blocked_right = j == cols_n - 1 or state[i, j + 1]
                    converged = (
                        current_y > boundary.escalate_max[index]
                        or at_top
                        or (i == rows_n - 1 and blocked_right)
                        or (j == cols_n - 1 and blocked_up)
                        or (i < rows_n - 1 and j < cols_n - 1 and blocked_up and blocked_right)
                    ) and (current_y < boundary.deescalate_min[index] or (i == 0 and j == 0))
                    if converged:
                        reasons[trial_index] = "stop_precision"
                        active[trial_index] = False
                        eliminated[trial_index] = state
                        continue
            decision = design.next_dose(
                patients[trial_index],
                toxicities[trial_index],
                current[trial_index],
                eliminated=eliminated[trial_index],
                rng=generator,
                source_simulation=True,
            )
            if decision.next_dose is None:
                reasons[trial_index] = decision.action
                active[trial_index] = False
            else:
                current[trial_index] = decision.next_dose
            eliminated[trial_index] = decision.eliminated

    tie_offset = 1e-5 * (np.indices(shape).sum(0) + 2)
    target_val = design.target
    for final_index in range(repetitions):
        if use_fast:
            n_mat = patients[final_index]
            y_mat = toxicities[final_index]
            state_f = eliminated[final_index].copy()
            for r in range(rows_n):
                for c in range(cols_n):
                    nrc = int(n_mat[r, c])
                    if nrc >= 3 and int(y_mat[r, c]) >= int(eliminate_min[nrc - 1]):
                        state_f[r:, c] = True
                        state_f[r, c:] = True
                        break
            n00 = int(n_mat[0, 0])
            if extra_safe and n00 >= 3 and int(y_mat[0, 0]) >= int(lowest_stop_min[n00 - 1]):
                state_f[:, :] = True
            if state_f[0, 0]:
                continue
            admissible = (n_mat > 0) & ~state_f
            if not np.any(admissible):
                continue
            n_float = n_mat.astype(np.float64)
            fitted = _biviso((y_mat + 0.05) / (n_float + 0.1), n_float + 0.1)
            ranked_fit = fitted + tie_offset
            if bound:
                admissible &= ranked_fit <= design.deescalation_boundary
                if not np.any(admissible):
                    continue
            rank = np.where(admissible, np.abs(ranked_fit - target_val), np.inf)
            col, row = np.unravel_index(np.argmin(rank.T), rank.T.shape)
            selected[final_index] = (int(row + 1), int(col + 1))
            continue
        result = design.select_mtd(
            patients[final_index],
            toxicities[final_index],
            eliminated=eliminated[final_index],
            bound_mtd=bound,
            round_selection=False,
        )
        if result.dose is not None:
            selected[final_index] = result.dose
    frequency = np.zeros((shape[0] + 1, shape[1] + 1), dtype=float)
    np.add.at(frequency, (selected[:, 0], selected[:, 1]), 1)
    frequency /= repetitions
    return BOINCombinationSimulation(
        _owned(patients),
        _owned(toxicities),
        _owned(eliminated),
        _owned(selected),
        _owned(frequency),
        _owned(np.sqrt(frequency * (1 - frequency) / repetitions)),
        _owned(patients.mean(axis=0)),
        _owned(toxicities.mean(axis=0)),
        tuple(str(reason) for reason in reasons),
        _owned(titration_patients),
        _owned(titration_endpoint),
        tuple(str(reason) for reason in titration_reasons),
        _owned(titration_moderate),
    )
