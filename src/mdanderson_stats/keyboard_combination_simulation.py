"""Complete-outcome KeyboardComb trial simulation and operating characteristics.

The simulator enrolls complete cohorts, draws independent binary DLT outcomes,
delegates safety and neighboring-dose transitions to ``KeyboardCombDesign``,
and delegates final MTD selection to its matrix-isotonic selector. Results
retain trial-level counts, stopping reasons, selection probabilities, and
Monte Carlo standard errors.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ._validation import FloatArray, count, finite
from .boin import _owned
from .keyboard_combination import KeyboardCombDesign, _biviso

Pair = tuple[int, int]


@dataclass(frozen=True)
class KeyboardCombinationSimulation:
    """Trial-level dose counts and replicated operating characteristics.

    Dose pairs use one-based labels.  ``(0, 0)`` denotes no selected MTD, so
    ``selection_probability`` and ``selection_mcse`` have shape
    ``(rows + 1, columns + 1)`` with the zero row/column reserved for no
    selection.  Count arrays have shape ``(trials, rows, columns)``.
    """

    patients: NDArray[np.int64]
    toxicities: NDArray[np.int64]
    eliminated: NDArray[np.bool_]
    selected_dose: NDArray[np.int64]
    selection_probability: FloatArray
    selection_mcse: FloatArray
    mean_patients: FloatArray
    mean_toxicities: FloatArray
    stop_reason: tuple[str, ...]


def _pair(value: object, name: str, rows: int, columns: int) -> Pair:
    a = np.asarray(value)
    if a.ndim != 1 or a.size != 2:
        raise ValueError(f"{name} must contain two one-based dose levels")
    try:
        first, second = (float(x) for x in a)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must contain two one-based dose levels") from exc
    if not np.isfinite(first + second) or first != int(first) or second != int(second):
        raise ValueError(f"{name} must contain two one-based dose levels")
    result = (int(first), int(second))
    if not 1 <= result[0] <= rows or not 1 <= result[1] <= columns:
        raise ValueError(f"{name} must identify a dose pair on the supplied grid")
    return result


def _decision_pair(value: Pair | None, rows: int, columns: int) -> Pair | None:
    """Validate a one-based pair returned by the concrete core API."""

    if value is None:
        return None
    result = np.asarray(value)
    if result.ndim == 0 or result.size != 2:
        raise ArithmeticError("Keyboard combination decision did not return a dose pair")
    first, second = (float(x) for x in result.reshape(-1))
    if not np.isfinite(first + second) or first != int(first) or second != int(second):
        raise ArithmeticError("Keyboard combination decision did not return integer dose labels")
    pair = (int(first), int(second))
    if not 1 <= pair[0] <= rows or not 1 <= pair[1] <= columns:
        raise ArithmeticError("Keyboard combination decision returned an invalid dose pair")
    return pair


def simulate_keyboard_combination(
    design: KeyboardCombDesign,
    true_toxicity: ArrayLike,
    *,
    cohorts: int = 20,
    cohort_size: int = 3,
    trials: int = 1000,
    start_dose: Sequence[int] = (1, 1),
    rng: int | np.random.Generator | None = None,
) -> KeyboardCombinationSimulation:
    """Simulate independent binary DLT outcomes for KeyboardComb.

    Each active replicate receives one complete cohort at its current dose
    pair.  The supplied design then decides safety, stopping, and the next pair;
    all outcomes are observed before that transition.  The final MTD is chosen
    by ``design.select_mtd`` using all observed counts.  NumPy's seeded
    generator is intentionally used; this function does not promise R RNG
    parity.

    The design is evaluated for every replicate and cohort.  In particular,
    this preserves the core design's random tie resolution among equally good
    neighboring combinations.
    """

    p = finite(true_toxicity, "true_toxicity")
    if p.ndim != 2 or not all(2 <= d <= 100 for d in p.shape) or p.shape[0] > p.shape[1]:
        raise ValueError(
            "true_toxicity must be a 2..100 rows-by-columns matrix with rows <= columns"
        )
    if np.any((p < 0) | (p > 1)):
        raise ValueError("true_toxicity probabilities must be in [0,1]")
    settings = count([cohorts, cohort_size, trials], "simulation settings")
    if settings.shape != (3,) or np.any(settings < 1):
        raise ValueError("cohorts, cohort_size and trials must be positive integers")
    nc, size, repetitions = (int(x) for x in settings)
    if nc * size > 200:
        raise ValueError("the trial may enroll at most 200 patients")
    if repetitions > 1_000_000 or repetitions * p.size > 2_000_000:
        raise ValueError("require at most 1000000 trials and 2000000 trial-dose cells")
    start = _pair(start_dose, "start_dose", *p.shape)

    generator = np.random.default_rng(rng)
    shape = (p.shape[0], p.shape[1])
    patients = np.zeros((repetitions, *shape), dtype=np.int64)
    toxicities = np.zeros_like(patients)
    eliminated = np.zeros_like(patients, dtype=bool)
    selected = np.zeros((repetitions, 2), dtype=np.int64)
    reasons = np.full(repetitions, "max_cohorts", dtype="U32")
    current = [start] * repetitions
    active = np.ones(repetitions, dtype=bool)
    use_fast = type(design) is KeyboardCombDesign
    rows_n, cols_n = shape
    if use_fast:
        max_n = nc * size
        # Precompute 1..max_n cutoffs and safety thresholds once for the simulation.
        esc_arr = np.empty(max_n + 1, dtype=np.int64)
        deesc_arr = np.empty(max_n + 1, dtype=np.int64)
        elim_arr = np.empty(max_n + 1, dtype=np.int64)
        stop_arr = np.empty(max_n + 1, dtype=np.int64)
        for n_val in range(1, max_n + 1):
            e_c, d_c, el_c = design._cutoffs(n_val)
            esc_arr[n_val] = e_c
            deesc_arr[n_val] = d_c
            elim_arr[n_val] = el_c
            if design.extra_safe and n_val >= 3:
                ov = design._overdose_lookup(
                    np.full(n_val + 1, float(n_val)), np.arange(n_val + 1, dtype=float), prior=1.0
                )
                unsafe = np.flatnonzero(ov > design.cutoff_eli - design.safety_offset)
                stop_arr[n_val] = int(unsafe[0]) if unsafe.size else n_val + 1
            else:
                stop_arr[n_val] = el_c
        algo = design.movement_algorithm
        early_stop = design.early_stop_patients
        extra_safe = design.extra_safe
        lo_key = design.target - design.margin_left
        hi_key = design.target + design.margin_right
        from scipy.special import betainc as _betainc
        from scipy.special import betaincc as _betaincc

        score_cache = design._neighbor_score_cache
        paper_cache = design._paper_mass_cache

        def _score_key1(nij: int, yij: int) -> float:
            key = (nij, yij)
            val = score_cache.get(key)
            if val is None:
                a, b = yij + 0.5, nij - yij + 0.5
                cdf_hi = _betainc(a, b, hi_key)
                val = float(
                    cdf_hi - _betainc(a, b, lo_key)
                    if cdf_hi <= 0.5
                    else _betaincc(a, b, lo_key) - _betaincc(a, b, hi_key)
                )
                score_cache[key] = val
            return val + nij * 0.0005

        def _mass_paper(nij: int, yij: int) -> float:
            key = (nij, yij)
            val = paper_cache.get(key)
            if val is None:
                a, b = yij + 1.0, nij - yij + 1.0
                cdf_hi = float(_betainc(a, b, hi_key))
                cdf_lo = float(_betainc(a, b, lo_key))
                val = (
                    cdf_hi - cdf_lo
                    if cdf_hi <= 0.5
                    else float(_betaincc(a, b, lo_key) - _betaincc(a, b, hi_key))
                )
                if not np.isfinite(val):
                    raise ArithmeticError("paper Keyboard neighbor posterior mass is not finite")
                val = max(0.0, val)
                paper_cache[key] = val
            return val

    for _ in range(nc):
        rows = np.flatnonzero(active)
        if rows.size == 0:
            break
        coords = np.asarray([current[i] for i in rows], dtype=np.int64) - 1
        probability = p[coords[:, 0], coords[:, 1]]
        events = generator.binomial(size, probability)
        patients[rows, coords[:, 0], coords[:, 1]] += size
        toxicities[rows, coords[:, 0], coords[:, 1]] += events
        for trial_index_val in rows:
            trial_index = int(trial_index_val)
            if use_fast:
                cur_pair = current[trial_index]
                i, j = cur_pair[0] - 1, cur_pair[1] - 1
                p_mat = patients[trial_index]
                y_mat = toxicities[trial_index]
                state = eliminated[trial_index]
                nij = int(p_mat[i, j])
                yij = int(y_mat[i, j])
                elim_here = int(elim_arr[nij])
                if nij >= 3:
                    if yij >= elim_here:
                        state[i:, j:] = True
                    if extra_safe and i == 0 and j == 0 and yij >= int(stop_arr[nij]):
                        state[:, :] = True
                if state[0, 0]:
                    reasons[trial_index] = "stop_safety"
                    active[trial_index] = False
                    continue
                if early_stop is not None and nij >= early_stop:
                    reasons[trial_index] = "stop_precision"
                    active[trial_index] = False
                    continue
                move = 1 if yij <= int(esc_arr[nij]) else -1 if yij >= int(deesc_arr[nij]) else 0
                if state[i, j] or yij >= elim_here:
                    move = -1
                if algo == "key1":
                    scored: list[tuple[float, tuple[int, int]]] = []
                    if move > 0:
                        if i + 1 < rows_n and not state[i + 1, j]:
                            scored.append(
                                (
                                    _score_key1(int(p_mat[i + 1, j]), int(y_mat[i + 1, j])),
                                    (i + 1, j),
                                )
                            )
                        if j + 1 < cols_n and not state[i, j + 1]:
                            scored.append(
                                (
                                    _score_key1(int(p_mat[i, j + 1]), int(y_mat[i, j + 1])),
                                    (i, j + 1),
                                )
                            )
                    elif move < 0:
                        if i > 0 and not state[i - 1, j]:
                            scored.append(
                                (
                                    _score_key1(int(p_mat[i - 1, j]), int(y_mat[i - 1, j])),
                                    (i - 1, j),
                                )
                            )
                        if j > 0 and not state[i, j - 1]:
                            scored.append(
                                (
                                    _score_key1(int(p_mat[i, j - 1]), int(y_mat[i, j - 1])),
                                    (i, j - 1),
                                )
                            )
                    if scored:
                        if len(scored) == 1:
                            generator.integers(1)
                            nz = scored[0][1]
                        else:
                            s0, c0 = scored[0]
                            s1, c1 = scored[1]
                            if s0 > s1:
                                generator.integers(1)
                                nz = c0
                            elif s1 > s0:
                                generator.integers(1)
                                nz = c1
                            else:
                                nz = c0 if int(generator.integers(2)) == 0 else c1
                        current[trial_index] = (nz[0] + 1, nz[1] + 1)
                    elif state[i, j]:
                        reasons[trial_index] = "stop_safety"
                        active[trial_index] = False
                    continue
                # key2, key3, key4
                cand_coords: tuple[tuple[int, int], ...]
                if move > 0:
                    cand_coords = (
                        ((i + 1, j), (i, j + 1), (i + 1, j + 1))
                        if algo == "key3"
                        else ((i + 1, j), (i, j + 1))
                    )
                elif move < 0:
                    cand_coords = (
                        ((i - 1, j), (i, j - 1))
                        if algo == "key4"
                        else ((i - 1, j), (i, j - 1), (i - 1, j - 1))
                    )
                else:
                    cand_coords = ()
                c_doses: list[Pair] = []
                c_masses: list[float] = []
                for a_c, b_c in cand_coords:
                    if 0 <= a_c < rows_n and 0 <= b_c < cols_n and not state[a_c, b_c]:
                        c_doses.append((a_c + 1, b_c + 1))
                        c_masses.append(_mass_paper(int(p_mat[a_c, b_c]), int(y_mat[a_c, b_c])))
                if c_masses:
                    masses_arr = np.asarray(c_masses, dtype=np.float64)
                    if algo == "key4":
                        probs = design._normalized_candidate_weights(masses_arr)
                        sel = int(generator.choice(len(c_doses), p=probs))
                    else:
                        max_m = float(np.max(masses_arr))
                        if max_m <= 0.0:
                            raise ArithmeticError(
                                "paper Keyboard candidate posterior masses have zero total"
                            )
                        top = np.flatnonzero(masses_arr == max_m)
                        sel = int(generator.choice(top))
                    current[trial_index] = c_doses[sel]
                elif state[i, j]:
                    reasons[trial_index] = "stop_safety"
                    active[trial_index] = False
                continue

            decision = design.next_dose(
                patients[trial_index],
                toxicities[trial_index],
                current[trial_index],
                eliminated=eliminated[trial_index],
                rng=generator,
            )
            next_pair = _decision_pair(decision.next_dose, *shape)
            updated = np.asarray(decision.eliminated, dtype=bool)
            if updated.shape != shape:
                raise ArithmeticError(
                    "Keyboard combination decision returned invalid elimination mask"
                )
            eliminated[trial_index] = updated
            if next_pair is None:
                reasons[trial_index] = decision.action
                active[trial_index] = False
            else:
                current[trial_index] = next_pair

    tie_break = 1e-5 * (np.indices(shape).sum(axis=0) + 2)
    target_val = design.target
    for trial in range(repetitions):
        if use_fast:
            n_mat = patients[trial]
            y_mat = toxicities[trial]
            state_f = eliminated[trial].copy()
            for r in range(rows_n):
                for c in range(cols_n):
                    nrc = int(n_mat[r, c])
                    if nrc >= 3 and int(y_mat[r, c]) >= int(elim_arr[nrc]):
                        state_f[r:, c] = True
                        state_f[r, c:] = True
                        break
            n00 = int(n_mat[0, 0])
            if extra_safe and n00 >= 3 and int(y_mat[0, 0]) >= int(stop_arr[n00]):
                state_f[:, :] = True
            if state_f[0, 0]:
                continue
            admissible = (n_mat > 0) & ~state_f
            if not np.any(admissible):
                continue
            n_float = n_mat.astype(np.float64)
            fitted = _biviso((y_mat + 0.05) / (n_float + 0.1), n_float + 0.1)
            ranking = np.where(admissible, np.abs(fitted + tie_break - target_val), np.inf)
            col, row = np.unravel_index(np.argmin(ranking.T), ranking.T.shape)
            selected[trial] = (int(row + 1), int(col + 1))
            continue
        result = design.select_mtd(patients[trial], toxicities[trial], eliminated=eliminated[trial])
        chosen = _decision_pair(result.dose, *shape)
        if chosen is not None:
            selected[trial] = chosen

    frequency = np.zeros((shape[0] + 1, shape[1] + 1), dtype=float)
    np.add.at(frequency, (selected[:, 0], selected[:, 1]), 1)
    frequency /= repetitions
    return KeyboardCombinationSimulation(
        _owned(patients),
        _owned(toxicities),
        _owned(eliminated),
        _owned(selected),
        _owned(frequency),
        _owned(np.sqrt(frequency * (1 - frequency) / repetitions)),
        _owned(patients.mean(axis=0)),
        _owned(toxicities.mean(axis=0)),
        tuple(str(x) for x in reasons),
    )
