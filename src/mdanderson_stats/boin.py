"""BOIN single-agent dose decisions, safety boundaries and isotonic MTD selection."""

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import isotonic_regression
from scipy.special import betaincc, betaincinv

from ._validation import FloatArray, count, scalar


def _owned(value: ArrayLike) -> np.ndarray:
    result = np.array(value, copy=True)
    result.setflags(write=False)
    return result


def _crossing(target: float, alternative: float) -> float:
    """Bernoulli likelihood crossing, with a continuous limit at the target."""
    if alternative == target:
        return target
    if alternative < target:
        numerator = np.log1p((target - alternative) / (1 - target))
        denominator_term = (
            np.log(target) - np.log(alternative)
            if alternative < target / 2
            else np.log1p((target - alternative) / alternative)
        )
    else:
        numerator = np.log1p((alternative - target) / (1 - alternative))
        denominator_term = np.log1p((alternative - target) / target)
    return float(numerator / (numerator + denominator_term))


def _alternative(target: float, boundary: float) -> float:
    lower = boundary < target
    # Log probability resolves tiny safe alternatives; the upper side instead
    # searches representable probabilities, including the float just below one.
    left, right = (
        (np.log(np.nextafter(0.0, 1.0)), np.log(target))
        if lower
        else (target, np.nextafter(1.0, 0.0))
    )
    for _ in range(100):
        middle = left + (right - left) / 2
        probability = float(np.exp(middle) if lower else middle)
        if _crossing(target, probability) < boundary:
            left = middle
        else:
            right = middle
    candidates = [float(np.exp(v) if lower else v) for v in (left, right)]
    result = min(candidates, key=lambda p: abs(_crossing(target, p) - boundary))
    if abs(_crossing(target, result) - boundary) > 64 * np.finfo(float).eps * boundary:
        raise ArithmeticError("boundary requires an alternative beyond floating-point resolution")
    return result


@dataclass(frozen=True)
class BOINBoundaryTable:
    patients: NDArray[np.int64]
    escalate_max: NDArray[np.int64]
    deescalate_min: NDArray[np.int64]
    eliminate_min: NDArray[np.int64]
    lowest_stop_min: NDArray[np.int64]


@dataclass(frozen=True)
class BOINDecision:
    action: str
    next_dose: int | None
    eliminated: NDArray[np.bool_]
    overdose_probability: FloatArray


@dataclass(frozen=True)
class BOINSelection:
    dose: int | None
    eliminated: NDArray[np.bool_]
    isotonic_mean: FloatArray
    selection_mean: FloatArray
    isotonic_interval: FloatArray
    report_overdose_probability: FloatArray
    safety_overdose_probability: FloatArray


@dataclass(frozen=True)
class BOINDesign:
    """Local BOIN design. Dose indices are one-based; safety elimination is sticky.

    Uniform Beta(1,1) priors govern safety. Final estimation follows BOIN's
    Beta(.05,.05) working prior with inverse-variance weighted isotonic regression.
    All records accept complete, evaluable outcomes; pending outcomes are not DLTs.
    """

    target: float = 0.25
    safe_probability: float | None = None
    toxic_probability: float | None = None
    elimination_probability: float = 0.95
    extra_safe: bool = False
    safety_offset: float = 0.05
    stay_at_one_of_three: bool = False
    deescalate_at_two_of_six: bool = False
    bound_mtd: bool = False
    early_stop_patients: int | None = None
    escalation_boundary: float = field(init=False)
    deescalation_boundary: float = field(init=False)
    _overdose_cache: dict[int, FloatArray] = field(init=False, repr=False, compare=False)
    _boundary_cache: dict[int, tuple[NDArray[np.int64], ...]] = field(
        init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        target = scalar(self.target, "target")
        safe = (
            0.6 * target
            if self.safe_probability is None
            else scalar(self.safe_probability, "safe_probability")
        )
        toxic = (
            1.4 * target
            if self.toxic_probability is None
            else scalar(self.toxic_probability, "toxic_probability")
        )
        cutoff = scalar(self.elimination_probability, "elimination_probability")
        offset = scalar(self.safety_offset, "safety_offset")
        if not 0.05 <= target <= 0.6 or not 0 < safe < target < toxic < 1:
            raise ValueError("require target in [.05, .6] and 0 < safe < target < toxic < 1")
        if not 0 < cutoff < 1 or not 0 <= offset < cutoff:
            raise ValueError("require elimination_probability in (0,1) and 0 <= offset < cutoff")
        for name in ("extra_safe", "stay_at_one_of_three", "deescalate_at_two_of_six", "bound_mtd"):
            if not isinstance(getattr(self, name), (bool, np.bool_)):
                raise ValueError(f"{name} must be boolean")
        if self.stay_at_one_of_three and not 0.25 <= target <= 0.279:
            raise ValueError("the 1/3 modification requires target in [.25,.279]")
        if self.deescalate_at_two_of_six and not 0.28 <= target <= 0.33:
            raise ValueError("the 2/6 modification requires target in [.28,.33]")
        if self.early_stop_patients is not None:
            stop = scalar(self.early_stop_patients, "early_stop_patients")
            if stop != int(stop) or not 3 <= stop <= 100_000:
                raise ValueError("early_stop_patients must be an integer in [3,100000]")
        le = _crossing(target, safe)
        ld = _crossing(target, toxic)
        if not safe < le < target < ld < toxic:
            raise ArithmeticError("BOIN boundaries are not distinguishable at floating precision")
        for name, value in (
            ("target", target),
            ("safe_probability", safe),
            ("toxic_probability", toxic),
            ("elimination_probability", cutoff),
            ("safety_offset", offset),
            ("escalation_boundary", le),
            ("deescalation_boundary", ld),
        ):
            object.__setattr__(self, name, float(value))
        object.__setattr__(self, "_overdose_cache", {})
        object.__setattr__(self, "_boundary_cache", {})

    @classmethod
    def from_boundaries(
        cls,
        target: float,
        escalation_boundary: float,
        deescalation_boundary: float,
        *,
        elimination_probability: float = 0.95,
        extra_safe: bool = False,
        safety_offset: float = 0.05,
        stay_at_one_of_three: bool = False,
        deescalate_at_two_of_six: bool = False,
        bound_mtd: bool = False,
        early_stop_patients: int | None = None,
    ) -> "BOINDesign":
        """Recover indifference probabilities from directly specified rate cutoffs.

        Retain the requested cutoffs exactly after checking the forward mapping.
        Unrepresentable alternatives raise ArithmeticError rather than clipping.
        """
        phi = scalar(target, "target")
        le = scalar(escalation_boundary, "escalation_boundary")
        ld = scalar(deescalation_boundary, "deescalation_boundary")
        if not 0.05 <= phi <= 0.6 or not 0 < le < phi < ld < 1:
            raise ValueError(
                "require target in [.05,.6] and 0 < escalation < target < deescalation < 1"
            )
        result = cls(
            phi,
            _alternative(phi, le),
            _alternative(phi, ld),
            elimination_probability=elimination_probability,
            extra_safe=extra_safe,
            safety_offset=safety_offset,
            stay_at_one_of_three=stay_at_one_of_three,
            deescalate_at_two_of_six=deescalate_at_two_of_six,
            bound_mtd=bound_mtd,
            early_stop_patients=early_stop_patients,
        )
        object.__setattr__(result, "escalation_boundary", le)
        object.__setattr__(result, "deescalation_boundary", ld)
        return result

    def _safety_boundary(self, n: NDArray[np.int64], cutoff: float) -> NDArray[np.int64]:
        low, high = np.full(n.shape, -1), n + 1
        while np.any(high - low > 1):
            middle = (low + high) // 2
            valid_middle = np.maximum(middle, 0)
            unsafe = betaincc(valid_middle + 1, n - valid_middle + 1, self.target) > cutoff
            active = high - low > 1
            high = np.where(active & unsafe, middle, high)
            low = np.where(active & ~unsafe, middle, low)
        return np.where(n >= 3, high, n + 1)

    def _overdose_lookup(self, n: FloatArray, y: FloatArray) -> FloatArray:
        """Cached exact Beta(y+1, n-y+1) overdose probability Pr(p > target | n, y)."""
        cache = self._overdose_cache
        n_int = n.astype(np.int64)
        y_int = y.astype(np.int64)
        if np.any(n_int > 1000):
            return np.asarray(betaincc(y + 1, n - y + 1, self.target), dtype=np.float64)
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
                row = np.asarray(betaincc(ys + 1.0, ni - ys + 1.0, target), dtype=np.float64)
                cache[ni] = row
            flat_out[idx] = row[int(flat_y[idx])]
        return out

    def _boundary_arrays(self, maximum: int) -> tuple[NDArray[np.int64], ...]:
        """Return cached read-only (n, escalate, deescalate, eliminate, stop) up to maximum."""
        cache = self._boundary_cache
        if cache:
            cached_max = next(iter(cache))
            if cached_max >= maximum:
                arrays = cache[cached_max]
                if cached_max == maximum:
                    return arrays
                return tuple(arr[:maximum] for arr in arrays)
        grow = max(maximum, 30) if maximum <= 200 else maximum
        n = np.arange(1, grow + 1, dtype=np.int64)
        escalate = np.floor(n * self.escalation_boundary).astype(np.int64)
        deescalate = np.ceil(n * self.deescalation_boundary).astype(np.int64)
        # Multiplication can cross an integer by one ulp (e.g. .58 * 50).
        # Match conduct's inclusive comparison of the actual observed rate.
        escalate += (escalate + 1) / n <= self.escalation_boundary
        escalate -= escalate / n > self.escalation_boundary
        deescalate -= (deescalate - 1) / n >= self.deescalation_boundary
        deescalate += deescalate / n < self.deescalation_boundary
        if self.stay_at_one_of_three:
            deescalate = np.where(n == 3, 2, deescalate)
        if self.deescalate_at_two_of_six:
            deescalate = np.where(n == 6, 2, deescalate)
        eliminate = self._safety_boundary(n, self.elimination_probability)
        stop = (
            self._safety_boundary(n, self.elimination_probability - self.safety_offset)
            if self.extra_safe
            else eliminate
        )
        frozen = tuple(_owned(v) for v in (n, escalate, deescalate, eliminate, stop))
        cache.clear()
        cache[grow] = frozen
        if grow == maximum:
            return frozen
        return tuple(arr[:maximum] for arr in frozen)

    def boundary_table(self, max_patients: int = 30) -> BOINBoundaryTable:
        """Rows 1..max_patients. A safety cutoff n+1 means no possible elimination."""
        maximum = scalar(max_patients, "max_patients")
        if maximum != int(maximum) or not 1 <= maximum <= 100_000:
            raise ValueError("max_patients must be an integer in [1,100000]")
        arrays = self._boundary_arrays(int(maximum))
        return BOINBoundaryTable(*[_owned(v) for v in arrays])

    def _state(
        self, patients: ArrayLike, toxicities: ArrayLike, eliminated: ArrayLike | None
    ) -> tuple[FloatArray, FloatArray, NDArray[np.bool_], FloatArray]:
        n, y = count(patients, "patients"), count(toxicities, "toxicities")
        if (
            n.ndim != 1
            or n.shape != y.shape
            or not 2 <= n.size <= 100
            or np.any(y > n)
            or n.sum() >= 2**53
        ):
            raise ValueError("require matching 1D counts for 2..100 doses, y<=n and total<2**53")
        excluded = np.zeros(n.shape, dtype=bool)
        if eliminated is not None:
            prior = np.asarray(eliminated)
            if prior.shape != n.shape or prior.dtype != np.bool_:
                raise ValueError("eliminated must be a matching boolean vector")
            excluded |= prior
        posterior = self._overdose_lookup(n, y)
        excluded |= (n >= 3) & (posterior > self.elimination_probability)
        if (
            self.extra_safe
            and n[0] >= 3
            and posterior[0] > self.elimination_probability - self.safety_offset
        ):
            excluded[0] = True
        excluded = np.maximum.accumulate(excluded)
        return n, y, excluded, posterior

    def next_dose(
        self,
        patients: ArrayLike,
        toxicities: ArrayLike,
        current_dose: int,
        *,
        eliminated: ArrayLike | None = None,
    ) -> BOINDecision:
        """Decision after an evaluated cohort, including inherited safety exclusions.

        At a dose-range boundary, an unavailable escalation/de-escalation becomes
        stay. Precision stopping applies when the resulting assignment stays at
        the current dose, including a move clipped by the dose range or safety.
        """
        n, y, excluded, posterior = self._state(patients, toxicities, eliminated)
        dose = scalar(current_dose, "current_dose")
        if dose != int(dose) or not 1 <= dose <= len(n):
            raise ValueError("current_dose must be a valid one-based dose index")
        j = int(dose) - 1
        if n[j] == 0:
            raise ValueError("the current dose must have evaluated patients")
        if excluded[0]:
            action, next_dose = "stop_safety", None
        else:
            rate = y[j] / n[j]
            move = (
                1
                if rate <= self.escalation_boundary
                else -1
                if rate >= self.deescalation_boundary
                else 0
            )
            if self.stay_at_one_of_three and n[j] == 3 and y[j] == 1:
                move = 0
            if self.deescalate_at_two_of_six and n[j] == 6 and y[j] == 2:
                move = -1
            if excluded[j]:
                next_j = int(np.flatnonzero(~excluded)[-1])
                action, next_dose = "deescalate", next_j + 1
            else:
                next_j = max(0, min(j + move, len(n) - 1))
                if excluded[next_j]:
                    next_j = j
                action = "escalate" if next_j > j else "deescalate" if next_j < j else "stay"
                next_dose = next_j + 1
                if (
                    next_j == j
                    and self.early_stop_patients is not None
                    and n[j] >= self.early_stop_patients
                ):
                    action, next_dose = "stop_precision", None
        return BOINDecision(action, next_dose, _owned(excluded), _owned(posterior))

    def select_mtd(
        self, patients: ArrayLike, toxicities: ArrayLike, *, eliminated: ArrayLike | None = None
    ) -> BOINSelection:
        """Select only treated, noneliminated doses; None means no admissible MTD.

        Reporting fits include all treated doses, as in BOIN; selection refits only
        admissible doses. The isotonic interval transforms marginal beta quantiles
        and is a source reporting convention, not a joint posterior credible band.
        """
        n, y, excluded, safety = self._state(patients, toxicities, eliminated)
        treated = n > 0
        mean = (y + 0.05) / (n + 0.1)
        variance = (y + 0.05) * (n - y + 0.05) / ((n + 0.1) ** 2 * (n + 1.1))
        fitted = np.full(n.shape, np.nan)
        selection = fitted.copy()
        interval = np.full((len(n), 2), np.nan)
        report_overdose = fitted.copy()
        if np.any(treated):
            weights = 1 / variance[treated]
            fitted[treated] = isotonic_regression(mean[treated], weights=weights).x
            for side, probability in enumerate((0.025, 0.975)):
                quantiles = betaincinv(
                    y[treated] + 0.05, n[treated] - y[treated] + 0.05, probability
                )
                interval[treated, side] = isotonic_regression(quantiles, weights=weights).x
            report_overdose[treated] = isotonic_regression(
                betaincc(y[treated] + 0.05, n[treated] - y[treated] + 0.05, self.target)
            ).x
        admissible = treated & ~excluded
        chosen = None
        if np.any(admissible):
            selection[admissible] = isotonic_regression(
                mean[admissible], weights=1 / variance[admissible]
            ).x
            if self.bound_mtd:
                admissible &= selection <= self.deescalation_boundary
            indices = np.flatnonzero(admissible)
            if indices.size:
                distance = np.abs(selection[indices] - self.target)
                tied = indices[np.isclose(distance, distance.min(), rtol=0, atol=1e-14)]
                chosen = int(tied[-1] if np.all(selection[tied] < self.target) else tied[0]) + 1
        return BOINSelection(
            chosen,
            _owned(excluded),
            _owned(fitted),
            _owned(selection),
            _owned(interval),
            _owned(report_overdose),
            _owned(safety),
        )

    def _select_mtd_dose_only(
        self, patients: ArrayLike, toxicities: ArrayLike, *, eliminated: ArrayLike | None = None
    ) -> tuple[int | None, NDArray[np.bool_]]:
        """Fast selection returning only (dose, eliminated) for calendar simulations."""
        n, y, excluded, _ = self._state(patients, toxicities, eliminated)
        admissible = (n > 0) & ~excluded
        chosen = None
        if np.any(admissible):
            na = n[admissible]
            ya = y[admissible]
            mean_a = (ya + 0.05) / (na + 0.1)
            var_a = (ya + 0.05) * (na - ya + 0.05) / ((na + 0.1) ** 2 * (na + 1.1))
            sel_a = isotonic_regression(mean_a, weights=1.0 / var_a).x
            indices = np.flatnonzero(admissible)
            if self.bound_mtd:
                keep = sel_a <= self.deescalation_boundary
                indices = indices[keep]
                sel_a = sel_a[keep]
            if indices.size:
                distance = np.abs(sel_a - self.target)
                tied_mask = np.isclose(distance, distance.min(), rtol=0, atol=1e-14)
                tied_sel = sel_a[tied_mask]
                tied_idx = indices[tied_mask]
                chosen = int(tied_idx[-1] if np.all(tied_sel < self.target) else tied_idx[0]) + 1
        return chosen, _owned(excluded)
