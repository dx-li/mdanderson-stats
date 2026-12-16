"""Keyboard design decisions for two-agent dose-combination trials.

This module follows the public CRAN ``Keyboard`` implementation of
``next.comb.kb`` and ``select.mtd.comb.kb``.  Dose indices are one-based and
are represented as ``(drug-A, drug-B)`` tuples.  The final estimator uses the
weighted bivariate isotonic regression used by the R package's ``Iso::biviso``.
"""

from collections.abc import Iterable
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.special import betainc, betaincc

from ._validation import FloatArray, scalar
from .boin import _owned

DoseCombination = tuple[int, int]
BoolMatrix = NDArray[np.bool_]


@dataclass(frozen=True)
class KeyboardCombBoundaryTable:
    """One-dimensional cutoffs used for the current combination's outcome."""

    patients: NDArray[np.int64]
    escalate_max: NDArray[np.int64]
    deescalate_min: NDArray[np.int64]
    eliminate_min: NDArray[np.int64]
    lowest_stop_min: NDArray[np.int64]


@dataclass(frozen=True)
class KeyboardCombDecision:
    """Dose-combination recommendation and sticky safety state."""

    action: str
    next_dose: DoseCombination | None
    eliminated: BoolMatrix
    overdose_probability: FloatArray
    candidate_doses: tuple[DoseCombination, ...] = ()
    candidate_probabilities: FloatArray | None = None


@dataclass(frozen=True)
class KeyboardCombSelection:
    """Final combination MTD estimate and the matrix isotonic fit."""

    dose: DoseCombination | None
    eliminated: BoolMatrix
    isotonic_mean: FloatArray
    report_overdose_probability: FloatArray
    safety_overdose_probability: FloatArray


def _counts(value: ArrayLike, name: str) -> FloatArray:
    """Validate a rectangular matrix of nonnegative integer counts."""

    result = np.asarray(value, dtype=float)
    if result.ndim != 2 or result.shape[0] < 2 or result.shape[1] < 2:
        raise ValueError(f"{name} must be a matrix with at least 2 rows and 2 columns")
    if not np.all(np.isfinite(result)) or np.any(result < 0):
        raise ValueError(f"{name} must contain finite nonnegative counts")
    if np.any(result != np.floor(result)):
        raise ValueError(f"{name} must contain integer counts")
    return result


def _validate_counts(patients: ArrayLike, toxicities: ArrayLike) -> tuple[FloatArray, FloatArray]:
    n = _counts(patients, "patients")
    y = _counts(toxicities, "toxicities")
    if n.shape[0] > n.shape[1] or y.shape != n.shape:
        raise ValueError(
            "patients and toxicities must have matching dimensions with rows <= columns"
        )
    if np.any(y > n) or n.sum() > 200:
        raise ValueError("require toxicities <= patients and total patients <= 200")
    return n, y


def _validate_dose(dose: Iterable[int], shape: tuple[int, int]) -> tuple[int, int]:
    try:
        values = tuple(dose)
    except TypeError as exc:
        raise ValueError("current_dose must be a two-element one-based tuple") from exc
    if len(values) != 2:
        raise ValueError("current_dose must be a two-element one-based tuple")
    if any(isinstance(v, (bool, np.bool_)) or int(v) != v for v in values):
        raise ValueError("current_dose must contain integer indices")
    result = (int(values[0]), int(values[1]))
    if not (1 <= result[0] <= shape[0] and 1 <= result[1] <= shape[1]):
        raise ValueError("current_dose must be within the dose matrix")
    return result


def _pava(values: FloatArray, weights: FloatArray) -> FloatArray:
    """Weighted increasing PAVA, returning one value per original position."""

    block_values: list[float] = []
    block_weights: list[float] = []
    block_sizes: list[int] = []
    for value, weight in zip(values, weights, strict=True):
        block_values.append(float(value))
        block_weights.append(float(weight))
        block_sizes.append(1)
        while len(block_values) >= 2 and block_values[-2] > block_values[-1]:
            weight_sum = block_weights[-2] + block_weights[-1]
            block_values[-2] = (
                block_values[-2] * block_weights[-2] + block_values[-1] * block_weights[-1]
            ) / weight_sum
            block_weights[-2] = weight_sum
            block_sizes[-2] += block_sizes[-1]
            block_values.pop()
            block_weights.pop()
            block_sizes.pop()
    return np.repeat(np.asarray(block_values), block_sizes)


def _pava_list(values: list[float], weights: list[float], n: int) -> list[float]:
    """Fast pure-Python weighted increasing PAVA returning a list of length n."""
    monotone = True
    for k in range(n - 1):
        if values[k] > values[k + 1]:
            monotone = False
            break
    if monotone:
        return values
    bv = [values[0]]
    bw = [weights[0]]
    bs = [1]
    for k in range(1, n):
        bv.append(values[k])
        bw.append(weights[k])
        bs.append(1)
        while len(bv) >= 2 and bv[-2] > bv[-1]:
            w1 = bw[-2]
            w2 = bw[-1]
            ws = w1 + w2
            bv[-2] = (bv[-2] * w1 + bv[-1] * w2) / ws
            bw[-2] = ws
            bs[-2] += bs[-1]
            bv.pop()
            bw.pop()
            bs.pop()
    out: list[float] = []
    for val, sz in zip(bv, bs, strict=True):
        out.extend([val] * sz)
    return out


def _biviso(values: FloatArray, weights: FloatArray) -> FloatArray:
    """Weighted bivariate isotonic regression for increasing rows and columns.

    This is the Dykstra--Robertson row/column cycling scheme used by
    Algorithm AS 206 (the algorithm behind ``Iso::biviso``).  The correction
    arrays are essential: repeatedly applying ordinary row and column PAVA
    without them is not, in general, the weighted least-squares solution.
    """

    result = np.asarray(values, dtype=float)
    weight = np.asarray(weights, dtype=float)
    if result.shape != weight.shape or np.any(weight <= 0):
        raise ValueError(
            "bivariate isotonic values and weights must have matching positive entries"
        )
    rows, cols = result.shape
    size = rows * cols
    res: list[float] = result.ravel().tolist()
    wt: list[float] = weight.ravel().tolist()
    rc = [0.0] * size
    cc = [0.0] * size
    row_wt = [wt[i * cols : (i + 1) * cols] for i in range(rows)]
    col_wt = [[wt[i * cols + j] for i in range(rows)] for j in range(cols)]
    # AS 206 uses sqrt(machine epsilon); the tighter tolerance improves the
    # reproducibility of the final dose tie comparisons in Python.
    tolerance = 2e-12
    row_buf = [0.0] * cols
    col_buf = [0.0] * rows
    for _ in range(50_000):
        prev = res.copy()
        for i in range(rows):
            base = i * cols
            for j in range(cols):
                idx = base + j
                row_buf[j] = res[idx] - rc[idx]
            ordered = _pava_list(row_buf, row_wt[i], cols)
            if ordered is row_buf:
                for j in range(cols):
                    idx = base + j
                    rc[idx] = 0.0
                    res[idx] = row_buf[j]
            else:
                for j in range(cols):
                    idx = base + j
                    oj = ordered[j]
                    rc[idx] = oj - row_buf[j]
                    res[idx] = oj
        for j in range(cols):
            for i in range(rows):
                idx = i * cols + j
                col_buf[i] = res[idx] - cc[idx]
            ordered = _pava_list(col_buf, col_wt[j], rows)
            if ordered is col_buf:
                for i in range(rows):
                    idx = i * cols + j
                    cc[idx] = 0.0
                    res[idx] = col_buf[i]
            else:
                for i in range(rows):
                    idx = i * cols + j
                    oi = ordered[i]
                    cc[idx] = oi - col_buf[i]
                    res[idx] = oi
        max_diff = 0.0
        for idx in range(size):
            diff = abs(res[idx] - prev[idx])
            if diff > max_diff:
                max_diff = diff
        if max_diff <= tolerance:
            viol = 0.0
            for i in range(rows):
                base = i * cols
                for j in range(cols - 1):
                    d = res[base + j] - res[base + j + 1]
                    if d > viol:
                        viol = d
            for i in range(rows - 1):
                base = i * cols
                next_base = base + cols
                for j in range(cols):
                    d = res[base + j] - res[next_base + j]
                    if d > viol:
                        viol = d
            if viol <= tolerance:
                return np.array(res, dtype=float).reshape(rows, cols)
    raise ArithmeticError("bivariate isotonic regression did not converge")


@dataclass(frozen=True)
class KeyboardCombDesign:
    """Keyboard dose-finding design for a rectangular two-agent grid.

    ``target`` is constrained to the range supported by the public R
    implementation.  ``margin_left`` and ``margin_right`` define the target key.  The
    implementation accepts complete, evaluable binomial outcomes; delayed or
    fractional outcomes require a separate TITE extension.
    """

    target: float = 0.3
    margin_left: float = 0.05
    margin_right: float = 0.05
    cutoff_eli: float = 0.95
    extra_safe: bool = False
    safety_offset: float = 0.05
    early_stop_patients: int | None = 100
    movement_algorithm: str = "key1"
    intervals: FloatArray = field(init=False, repr=False)
    target_key: int = field(init=False)
    _cutoff_cache: dict[int, tuple[int, int, int]] = field(init=False, repr=False, compare=False)
    _overdose_cache: dict[int, FloatArray] = field(init=False, repr=False, compare=False)
    _report_overdose_cache: dict[int, FloatArray] = field(init=False, repr=False, compare=False)
    _neighbor_score_cache: dict[tuple[int, int], float] = field(
        init=False, repr=False, compare=False
    )
    _paper_mass_cache: dict[tuple[int, int], float] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        target = scalar(self.target, "target")
        margin_l = scalar(self.margin_left, "margin_left")
        margin_r = scalar(self.margin_right, "margin_right")
        cutoff = scalar(self.cutoff_eli, "cutoff_eli")
        offset = scalar(self.safety_offset, "safety_offset")
        if not 0.05 <= target <= 0.6:
            raise ValueError("target must be in [0.05, 0.6]")
        if not (0 < margin_l and 0 < margin_r):
            raise ValueError("margin_left and margin_right must be positive")
        lower, upper = target - margin_l, target + margin_r
        if not 0 <= lower < target < upper <= 1:
            raise ValueError(
                "target key must satisfy "
                "0 <= target-margin_left < target < target+margin_right <= 1"
            )
        if not 0 < cutoff < 1 or not 0 <= offset < cutoff:
            raise ValueError("require cutoff_eli in (0,1) and 0 <= safety_offset < cutoff_eli")
        if not isinstance(self.extra_safe, (bool, np.bool_)):
            raise ValueError("extra_safe must be boolean")
        if not isinstance(self.movement_algorithm, str) or self.movement_algorithm not in (
            "key1",
            "key2",
            "key3",
            "key4",
        ):
            raise ValueError("movement_algorithm must be one of 'key1', 'key2', 'key3', or 'key4'")
        if self.early_stop_patients is not None:
            stop = scalar(self.early_stop_patients, "early_stop_patients")
            if stop != int(stop) or stop < 1:
                raise ValueError("early_stop_patients must be a positive integer")

        delta = upper - lower
        if delta < 0.001:
            raise ValueError("target key width must be at least .001")
        left_count = int(np.ceil(lower / delta - 32 * np.finfo(float).eps))
        right_count = int(np.ceil((1 - upper) / delta - 32 * np.finfo(float).eps))
        left = [max(0.0, lower - k * delta) for k in range(left_count, -1, -1)]
        right = [min(1.0, upper + k * delta) for k in range(right_count + 1)]
        edges = np.asarray(left + right, dtype=float)
        # Avoid the duplicate endpoint produced when a target key touches 0 or 1.
        edges = np.unique(np.round(edges, 15))
        target_key = int(np.flatnonzero(np.isclose(edges[:-1], lower, atol=1e-14))[0])
        object.__setattr__(self, "target", float(target))
        object.__setattr__(self, "margin_left", float(margin_l))
        object.__setattr__(self, "margin_right", float(margin_r))
        object.__setattr__(self, "cutoff_eli", float(cutoff))
        object.__setattr__(self, "safety_offset", float(offset))
        object.__setattr__(self, "intervals", _owned(np.column_stack((edges[:-1], edges[1:]))))
        object.__setattr__(self, "target_key", target_key)
        object.__setattr__(self, "_cutoff_cache", {})
        object.__setattr__(self, "_overdose_cache", {})
        object.__setattr__(self, "_report_overdose_cache", {})
        object.__setattr__(self, "_neighbor_score_cache", {})
        object.__setattr__(self, "_paper_mass_cache", {})

    @property
    def keys(self) -> FloatArray:
        """The key edges used by the posterior interval decisions."""

        return _owned(np.r_[self.intervals[:, 0], self.intervals[-1, 1]])

    def _key_scores(self, n: float, y: float) -> FloatArray:
        a, b = y + 1.0, n - y + 1.0
        lo, hi = self.intervals.T
        mass = np.where(
            betainc(a, b, hi) <= 0.5,
            betainc(a, b, hi) - betainc(a, b, lo),
            betaincc(a, b, lo) - betaincc(a, b, hi),
        )
        full_width = self.margin_left + self.margin_right
        edge_width = np.where(np.arange(len(mass)) == 0, hi - lo, full_width)
        edge_width = np.where(np.arange(len(mass)) == len(mass) - 1, hi - lo, edge_width)
        return np.maximum(mass * full_width / edge_width, 0.0)

    def _move(self, n: float, y: float) -> int:
        scores = self._key_scores(n, y)
        strongest = len(scores) - 1 - int(np.argmax(scores[::-1]))
        return int(np.sign(self.target_key - strongest))

    def _cutoffs(self, n: int) -> tuple[int, int, int]:
        cached = self._cutoff_cache.get(n)
        if cached is not None:
            return cached
        scores = np.asarray([self._move(n, y) for y in range(n + 1)])
        posterior = betaincc(np.arange(n + 1) + 1, n - np.arange(n + 1) + 1, self.target)
        # Safety requires at least three evaluated patients, rather than three
        # observed DLTs; this matters for low targets (e.g. n=3, y=1).
        elimination = (
            np.flatnonzero(posterior > self.cutoff_eli) if n >= 3 else np.array([], dtype=int)
        )
        elim = int(elimination[0]) if elimination.size else n + 1
        escalate = np.flatnonzero((scores == 1) & (np.arange(n + 1) < elim))
        deescalate = np.flatnonzero((scores == -1) | (np.arange(n + 1) >= elim))
        result = (
            int(escalate[-1]) if escalate.size else -1,
            int(deescalate[0]) if deescalate.size else n + 1,
            elim,
        )
        self._cutoff_cache[n] = result
        return result

    def boundary_table(self, max_patients: int = 150) -> KeyboardCombBoundaryTable:
        """Return scalar patient/DLT cutoffs for all current-cell sample sizes."""

        maximum = scalar(max_patients, "max_patients")
        if maximum != int(maximum) or not 1 <= maximum <= 150:
            raise ValueError("max_patients must be an integer in [1,150]")
        n = np.arange(1, int(maximum) + 1)
        e = np.empty_like(n)
        d = np.empty_like(n)
        elim = np.empty_like(n)
        for i, total in enumerate(n):
            e[i], d[i], elim[i] = self._cutoffs(int(total))
        stop = np.full_like(n, n + 1)
        for i, total in enumerate(n):
            if total >= 3:
                values = np.arange(1, total + 1)
                posterior = betaincc(values + 1, total - values + 1, self.target)
                unsafe = np.flatnonzero(posterior > self.cutoff_eli - self.safety_offset)
                if unsafe.size:
                    stop[i] = unsafe[0] + 1
        if not self.extra_safe:
            stop = elim.copy()
        return KeyboardCombBoundaryTable(
            _owned(n), _owned(e), _owned(d), _owned(elim), _owned(stop)
        )

    def _overdose_lookup(self, n: FloatArray, y: FloatArray, *, prior: float = 1.0) -> FloatArray:
        cache = self._overdose_cache if prior == 1.0 else self._report_overdose_cache
        n_int = n.astype(np.int64)
        y_int = y.astype(np.int64)
        out = np.empty(n.shape, dtype=np.float64)
        flat_n = n_int.ravel()
        flat_y = y_int.ravel()
        flat_out = out.ravel()
        target = self.target
        for idx in range(flat_n.size):
            ni = int(flat_n[idx])
            row = cache.get(ni)
            if row is None:
                ys = np.arange(ni + 1, dtype=np.float64)
                row = np.asarray(betaincc(ys + prior, ni - ys + prior, target), dtype=np.float64)
                cache[ni] = row
            flat_out[idx] = row[int(flat_y[idx])]
        return out

    def _elimination_state(
        self,
        n: FloatArray,
        y: FloatArray,
        eliminated: ArrayLike | None,
        *,
        closure: str = "rectangle",
        extra_safe_stop: bool = True,
    ) -> tuple[BoolMatrix, FloatArray]:
        posterior = self._overdose_lookup(n, y, prior=1.0)
        state = np.zeros(n.shape, dtype=bool)
        if eliminated is not None:
            prior = np.asarray(eliminated)
            if prior.shape != n.shape or prior.dtype != np.bool_:
                raise ValueError("eliminated must be a matching boolean matrix")
            state |= prior
        if closure not in ("rectangle", "cross"):
            raise ValueError("closure must be 'rectangle' or 'cross'")
        if closure == "rectangle":
            for i, j in zip(*np.where((n >= 3) & (posterior > self.cutoff_eli)), strict=True):
                # next.comb.kb closes the currently unsafe cell to the
                # southeast, which is the reachable higher-dose region.
                state[i:, j:] = True
        else:
            # select.mtd.comb.kb scans columns within each row and breaks at
            # the first unsafe column, retaining the source's cross closure.
            for i in range(n.shape[0]):
                for j in range(n.shape[1]):
                    if n[i, j] >= 3 and posterior[i, j] > self.cutoff_eli:
                        state[i:, j] = True
                        state[i, j:] = True
                        break
        if (
            self.extra_safe
            and extra_safe_stop
            and n[0, 0] >= 3
            and posterior[0, 0] > self.cutoff_eli - self.safety_offset
        ):
            state[:, :] = True
        return _owned(state), _owned(posterior)

    def _neighbor_scores(
        self, n: FloatArray, y: FloatArray, candidates: list[tuple[int, int]], state: BoolMatrix
    ) -> list[tuple[float, tuple[int, int]]]:
        values: list[tuple[float, tuple[int, int]]] = []
        cache = self._neighbor_score_cache
        lo = self.target - self.margin_left
        hi = self.target + self.margin_right
        for i, j in candidates:
            if state[i, j]:
                continue
            nij, yij = int(n[i, j]), int(y[i, j])
            key = (nij, yij)
            score = cache.get(key)
            if score is None:
                a, b = yij + 0.5, nij - yij + 0.5
                cdf_hi = betainc(a, b, hi)
                score = float(
                    cdf_hi - betainc(a, b, lo)
                    if cdf_hi <= 0.5
                    else betaincc(a, b, lo) - betaincc(a, b, hi)
                )
                cache[key] = score
            # The R implementation adds nn * .0005 before comparing; this
            # deterministic equivalent retains its preference for informative cells.
            values.append((score + nij * 0.0005, (i, j)))
        return values

    def _paper_neighbor_masses(
        self,
        n: FloatArray,
        y: FloatArray,
        candidates: list[tuple[int, int]],
        state: BoolMatrix,
    ) -> tuple[tuple[DoseCombination, ...], FloatArray]:
        """Return safe neighbors and Beta(1,1)-prior posterior target-key masses."""
        lower = self.target - self.margin_left
        upper = self.target + self.margin_right
        cache = self._paper_mass_cache
        doses: list[DoseCombination] = []
        masses: list[float] = []
        for i, j in candidates:
            if state[i, j]:
                continue
            nij, yij = int(n[i, j]), int(y[i, j])
            key = (nij, yij)
            mass = cache.get(key)
            if mass is None:
                a, b = yij + 1.0, nij - yij + 1.0
                cdf_upper = float(betainc(a, b, upper))
                cdf_lower = float(betainc(a, b, lower))
                if cdf_upper <= 0.5:
                    mass = cdf_upper - cdf_lower
                else:
                    mass = float(betaincc(a, b, lower) - betaincc(a, b, upper))
                if not np.isfinite(mass):
                    raise ArithmeticError("paper Keyboard neighbor posterior mass is not finite")
                mass = max(0.0, mass)
                cache[key] = mass
            doses.append((i + 1, j + 1))
            masses.append(mass)
        return tuple(doses), np.asarray(masses, dtype=np.float64)

    @staticmethod
    def _normalized_candidate_weights(masses: FloatArray) -> FloatArray:
        """Scale before summing to avoid overflow and preserve small ratios."""
        if masses.size == 0:
            return _owned(masses)
        maximum = float(np.max(masses))
        if not np.isfinite(maximum) or maximum <= 0:
            raise ArithmeticError("paper Keyboard candidate posterior masses have zero total")
        scaled = masses / maximum
        total = float(np.sum(scaled))
        if not np.isfinite(total) or total <= 0:
            raise ArithmeticError("paper Keyboard candidate posterior weights are unresolved")
        return _owned(scaled / total)

    def next_dose(
        self,
        patients: ArrayLike,
        toxicities: ArrayLike,
        current_dose: Iterable[int],
        *,
        eliminated: ArrayLike | None = None,
        rng: np.random.Generator | int | None = None,
    ) -> KeyboardCombDecision:
        """Recommend the next combination after a completed cohort.

        Equal-score neighboring moves are sampled uniformly.  ``rng=None``
        creates a fresh NumPy generator for the call; callers needing a
        reproducible trial should pass one persistent ``Generator``.  This is
        deliberate rather than reproducing the R function's ``set.seed(1)``
        on every invocation, which would reset a simulation's random stream.
        """

        n, y = _validate_counts(patients, toxicities)
        dose = _validate_dose(current_dose, n.shape)
        i, j = dose[0] - 1, dose[1] - 1
        if n[i, j] < 1:
            raise ValueError("current_dose must have evaluated patients")
        state, overdose = self._elimination_state(
            n,
            y,
            eliminated,
            extra_safe_stop=(i == 0 and j == 0),
        )
        candidate_doses: tuple[DoseCombination, ...] = ()
        candidate_probabilities: FloatArray | None = None
        if state[0, 0]:
            action, next_dose = "stop_safety", None
        elif self.early_stop_patients is not None and n[i, j] >= self.early_stop_patients:
            action, next_dose = "stop_precision", None
        else:
            escalate, deescalate, eliminate_here = self._cutoffs(int(n[i, j]))
            move = 1 if y[i, j] <= escalate else -1 if y[i, j] >= deescalate else 0
            if state[i, j] or int(y[i, j]) >= eliminate_here:
                move = -1
            if self.movement_algorithm == "key1":
                # Keep the audited CRAN-compatible behavior and RNG calls intact.
                candidates = (
                    [(i + 1, j), (i, j + 1)]
                    if move > 0
                    else [(i - 1, j), (i, j - 1)]
                    if move < 0
                    else []
                )
                candidates = [
                    (a, b) for a, b in candidates if 0 <= a < n.shape[0] and 0 <= b < n.shape[1]
                ]
                scored = self._neighbor_scores(n, y, candidates, state)
                if scored:
                    generator = np.random.default_rng(rng)
                    maximum = max(score for score, _ in scored)
                    tied = [candidate for score, candidate in scored if score == maximum]
                    next_zero = tied[int(generator.integers(len(tied)))]
                    next_dose = (next_zero[0] + 1, next_zero[1] + 1)
                    action = "escalate" if move > 0 else "deescalate"
                elif state[i, j]:
                    # The R code can fall through to the current cell when
                    # both lower neighbors are unavailable. Re-enrolling at
                    # an eliminated cell violates the safety invariant.
                    next_dose, action = None, "stop_safety"
                else:
                    next_dose, action = dose, "stay"
            else:
                if self.movement_algorithm == "key2":
                    up, down = [(i + 1, j), (i, j + 1)], [(i - 1, j), (i, j - 1), (i - 1, j - 1)]
                elif self.movement_algorithm == "key3":
                    up, down = (
                        [(i + 1, j), (i, j + 1), (i + 1, j + 1)],
                        [(i - 1, j), (i, j - 1), (i - 1, j - 1)],
                    )
                else:
                    up, down = [(i + 1, j), (i, j + 1)], [(i - 1, j), (i, j - 1)]
                candidates = up if move > 0 else down if move < 0 else []
                candidates = [
                    (a, b) for a, b in candidates if 0 <= a < n.shape[0] and 0 <= b < n.shape[1]
                ]
                candidate_doses, masses = self._paper_neighbor_masses(n, y, candidates, state)
                candidate_probabilities = None
                if masses.size:
                    generator = np.random.default_rng(rng)
                    if self.movement_algorithm == "key4":
                        candidate_probabilities = self._normalized_candidate_weights(masses)
                        selected = int(
                            generator.choice(len(candidate_doses), p=candidate_probabilities)
                        )
                    else:
                        if float(np.max(masses)) <= 0:
                            raise ArithmeticError(
                                "paper Keyboard candidate posterior masses have zero total"
                            )
                        top = np.flatnonzero(masses == np.max(masses))
                        candidate_probabilities = np.zeros(masses.size, dtype=np.float64)
                        candidate_probabilities[top] = 1.0 / top.size
                        selected = int(generator.choice(top))
                    next_dose = candidate_doses[selected]
                    action = "escalate" if move > 0 else "deescalate"
                elif state[i, j]:
                    # Re-enrolling at an eliminated cell would violate safety.
                    next_dose, action = None, "stop_safety"
                else:
                    next_dose, action = dose, "stay"
        if self.movement_algorithm == "key1":
            return KeyboardCombDecision(action, next_dose, state, overdose)
        return KeyboardCombDecision(
            action,
            next_dose,
            state,
            overdose,
            candidate_doses,
            None if candidate_probabilities is None else _owned(candidate_probabilities),
        )

    def select_mtd(
        self,
        patients: ArrayLike,
        toxicities: ArrayLike,
        *,
        eliminated: ArrayLike | None = None,
    ) -> KeyboardCombSelection:
        """Select the treated, noneliminated combination closest to the target."""

        n, y = _validate_counts(patients, toxicities)
        state, safety = self._elimination_state(n, y, eliminated, closure="cross")
        if state[0, 0]:
            return KeyboardCombSelection(
                None,
                state,
                _owned(np.full(n.shape, np.nan)),
                _owned(np.full(n.shape, np.nan)),
                safety,
            )
        values = (y + 0.05) / (n + 0.1)
        fitted = _biviso(values, n + 0.1)
        report = self._overdose_lookup(n, y, prior=0.05)
        report[state] = np.nan
        output = fitted.copy()
        output[n == 0] = np.nan
        admissible = (n > 0) & ~state
        if not np.any(admissible):
            # Untreated and fully excluded grids have no admissible MTD.
            chosen = None
        else:
            tie_break = np.indices(n.shape).sum(axis=0) + 2
            ranking = np.where(
                admissible,
                np.abs(fitted + 1e-5 * tie_break - self.target),
                np.inf,
            )
            # R's which(..., arr.ind=TRUE) scans matrix columns first.
            col, row = np.unravel_index(np.argmin(ranking.T), ranking.T.shape)
            chosen = (int(row + 1), int(col + 1))
        return KeyboardCombSelection(chosen, state, _owned(output), _owned(report), safety)
