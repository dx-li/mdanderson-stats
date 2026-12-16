"""Complete-outcome 1+2+3 rare-disease dose assignment from the public protocol."""

from dataclasses import dataclass
from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.special import betainc, betaincc

from ._validation import FloatArray, count, finite, scalar
from .bayesian_monitoring import _integer
from .boin import BOINDesign, _owned


@dataclass(frozen=True)
class RareDisease123Decision:
    action: str
    next_dose: int | None
    selected_dose: int | None
    cohort_size: int
    admissible: NDArray[np.bool_]
    eliminated: NDArray[np.bool_]
    efficacy_probability: FloatArray


@dataclass(frozen=True)
class RareDisease123Design:
    """Generalized 1+a+b with explicit efficacy Beta prior; one-based doses.

    The native protocol omits the prior. Beta(1,1) reproduces its default decision
    tables, but it is deliberately not an implicit default. Full outcomes only.
    """

    efficacy_prior: tuple[float, float]
    target_toxicity: float = 0.28
    minimum_efficacy: float = 0.6
    efficacy_cutoff: float = 0.9
    escalation_cutoff: float = 0.5
    second_cohort_size: int = 2
    third_cohort_size: int = 3
    admissibility_min_patients: int | None = None

    def __post_init__(self) -> None:
        prior = finite(self.efficacy_prior, "efficacy_prior")
        if prior.shape != (2,) or np.any(prior < 1e-6) or prior.sum() > 1e6:
            raise ValueError("efficacy_prior must contain two shapes >=1e-6 with sum <=1e6")
        object.__setattr__(self, "efficacy_prior", tuple(map(float, prior)))
        for name in ["target_toxicity", "minimum_efficacy", "efficacy_cutoff", "escalation_cutoff"]:
            object.__setattr__(self, name, scalar(getattr(self, name), name))
        second = _integer(self.second_cohort_size, "second_cohort_size")
        third = _integer(self.third_cohort_size, "third_cohort_size")
        if not 1 <= second <= 3 or not 1 <= third <= 5:
            raise ValueError("second_cohort_size must be 1..3 and third_cohort_size must be 1..5")
        object.__setattr__(self, "second_cohort_size", second)
        object.__setattr__(self, "third_cohort_size", third)
        threshold = self.admissibility_min_patients
        if threshold is None:
            if (second, third) != (2, 3):
                raise ValueError(
                    "nondefault cohort sizes require an explicit admissibility_min_patients"
                )
            threshold = 3
        threshold = _integer(threshold, "admissibility_min_patients")
        if not 1 <= threshold <= 1 + second + third:
            raise ValueError("admissibility_min_patients must be within the per-dose maximum")
        object.__setattr__(self, "admissibility_min_patients", threshold)
        if not 0.05 <= self.target_toxicity <= 0.6 or not 0.1 <= self.minimum_efficacy <= 0.9:
            raise ValueError("target_toxicity must be in [.05,.6], minimum_efficacy in [.1,.9]")
        if not 0 < self.efficacy_cutoff < 1 or not (
            self.efficacy_cutoff + self.escalation_cutoff > 1.0
            and 1.0 - self.efficacy_cutoff < self.escalation_cutoff < 1.0
        ):
            raise ValueError(
                "require 0<efficacy_cutoff<1 and 1-efficacy_cutoff<escalation_cutoff<1"
            )

    @classmethod
    def native(
        cls,
        *,
        target_toxicity: float = 0.28,
        minimum_efficacy: float = 0.6,
        efficacy_cutoff: float = 0.9,
        escalation_cutoff: float = 0.5,
        second_cohort_size: int = 2,
        third_cohort_size: int = 3,
    ) -> Self:
        """Build a design using the live V1.1.0.0 verified defaults.

        Uses the verified ``Beta(1, 1)`` efficacy prior, minimum admissibility
        count ``n = 3`` for all generalized ``1+a+b`` cohort schedules, and
        validates the live app's ``efficacy_cutoff in [0.7, 0.99]`` range.
        """
        c_e = scalar(efficacy_cutoff, "efficacy_cutoff")
        if not 0.7 <= c_e <= 0.99:
            raise ValueError("native 1+2+3 efficacy_cutoff must lie in [0.7, 0.99]")
        return cls(
            efficacy_prior=(1.0, 1.0),
            target_toxicity=target_toxicity,
            minimum_efficacy=minimum_efficacy,
            efficacy_cutoff=c_e,
            escalation_cutoff=escalation_cutoff,
            second_cohort_size=second_cohort_size,
            third_cohort_size=third_cohort_size,
            admissibility_min_patients=3,
        )

    def efficacy_admissibility_min_responses(
        self, sample_sizes: ArrayLike | None = None
    ) -> NDArray[np.int64]:
        """Minimum responses required for efficacy admissibility at each sample size.

        Returns ``0`` for counts strictly below ``admissibility_min_patients``
        (never checked for futility), and ``n + 1`` if no response count passes.
        """
        sizes = (
            np.asarray(self.cumulative_cohort_sizes[1:], dtype=np.int64)
            if sample_sizes is None
            else count(sample_sizes, "sample_sizes").astype(np.int64)
        )
        if sizes.ndim != 1 or sizes.size == 0 or np.any(sizes < 1):
            raise ValueError("sample_sizes must be a nonempty 1D vector of positive counts")
        a, b = self.efficacy_prior
        threshold = self.admissibility_min_patients
        assert threshold is not None
        result = np.empty(sizes.size, dtype=np.int64)
        for idx, n_val in enumerate(sizes):
            n_int = int(n_val)
            if n_int < threshold:
                result[idx] = 0
                continue
            responses = np.arange(n_int + 1, dtype=np.float64)
            futile = betainc(responses + a, n_int - responses + b, self.minimum_efficacy) >= (
                self.efficacy_cutoff
            )
            passing = np.flatnonzero(~futile)
            result[idx] = int(passing[0]) if passing.size else n_int + 1
        return _owned(result)

    @property
    def toxicity_boundaries(self) -> tuple[float, float]:
        """Unrounded BOIN boundaries using the package's standard BOIN alternatives."""
        design = BOINDesign(self.target_toxicity)
        return design.escalation_boundary, design.deescalation_boundary

    @property
    def cumulative_cohort_sizes(self) -> tuple[int, int, int, int]:
        """Allowed cumulative counts after zero, one, two and three cohorts."""
        return (
            0,
            1,
            1 + self.second_cohort_size,
            1 + self.second_cohort_size + self.third_cohort_size,
        )

    @property
    def maximum_patients_per_dose(self) -> int:
        return self.cumulative_cohort_sizes[-1]

    def next_cohort_size(self, cumulative_count: int) -> int:
        """Return the next cohort increment for an allowed cumulative count."""
        count_at_dose = _integer(cumulative_count, "cumulative_count")
        if count_at_dose == 0:
            return 1
        if count_at_dose == 1:
            return self.second_cohort_size
        if count_at_dose == 1 + self.second_cohort_size:
            return self.third_cohort_size
        if count_at_dose == self.maximum_patients_per_dose:
            raise ValueError("dose has already received all three cohorts")
        raise ValueError("cumulative_count is not an allowed cohort boundary")

    def next_dose(
        self,
        patients: ArrayLike,
        toxicities: ArrayLike,
        responses: ArrayLike,
        current_dose: int,
        *,
        eliminated: ArrayLike | None = None,
    ) -> RareDisease123Decision:
        """Apply protocol dose rules and select OBD upon assignment to a full dose.

        Counts per dose must match the configured cumulative cohort totals.
        First assignment treats one patient; later assignments add the configured
        second and third cohort sizes. Assignment to an admissible full dose
        terminates with that dose selected. Carry eliminated between decisions.
        """
        n, t, r = (
            count(patients, "patients"),
            count(toxicities, "toxicities"),
            count(responses, "responses"),
        )
        if (
            n.ndim != 1
            or not 2 <= n.size <= 20
            or t.shape != n.shape
            or r.shape != n.shape
            or not np.isin(n, self.cumulative_cohort_sizes).all()
            or np.any(t > n)
            or np.any(r > n)
        ):
            raise ValueError(
                "require matching dose vectors, allowed cumulative cohort counts, "
                "and endpoint counts <=n"
            )
        j = _integer(current_dose, "current_dose") - 1
        if not 0 <= j < n.size or n[j] == 0:
            raise ValueError("current_dose must identify a treated dose")
        excluded = np.zeros(n.shape, dtype=bool)
        if eliminated is not None:
            given = np.asarray(eliminated)
            if given.shape != n.shape or given.dtype != bool:
                raise ValueError("eliminated must be a matching boolean vector")
            excluded |= given
        candidates, masks, probabilities = _next_batch(
            self, n[None, :], t[None, :], r[None, :], np.array([j]), excluded[None, :]
        )
        proposed = None if candidates[0] < 0 else int(candidates[0])
        excluded, acceptable = masks[0], probabilities[0]
        admissible = ~excluded
        selected = None
        size = 0
        if proposed is None:
            action, next_dose = "stop_no_obd", None
        elif n[proposed] == self.maximum_patients_per_dose:
            action, next_dose, selected = "select_obd", None, proposed + 1
        else:
            action = "escalate" if proposed > j else "deescalate" if proposed < j else "stay"
            next_dose = proposed + 1
            size = self.next_cohort_size(int(n[proposed]))
        return RareDisease123Decision(
            action,
            next_dose,
            selected,
            size,
            _owned(admissible),
            _owned(excluded),
            _owned(acceptable),
        )


def _next_batch(
    design: RareDisease123Design,
    n: FloatArray | NDArray[np.int64],
    t: FloatArray | NDArray[np.int64],
    r: FloatArray | NDArray[np.int64],
    current: NDArray[np.int64],
    excluded: NDArray[np.bool_],
) -> tuple[NDArray[np.int64], NDArray[np.bool_], FloatArray]:
    """Apply identical rules to validated trial rows; -1 denotes no next dose."""
    le, ld = design.toxicity_boundaries
    rate = np.divide(t, n, out=np.zeros(n.shape), where=n > 0)
    a, b = design.efficacy_prior
    acceptable = betaincc(r + a, n - r + b, design.minimum_efficacy)
    threshold = design.admissibility_min_patients
    assert threshold is not None
    evaluated = n >= threshold
    excluded = excluded | np.maximum.accumulate(evaluated & (rate >= ld), axis=1)
    excluded |= evaluated & (
        betainc(r + a, n - r + b, design.minimum_efficacy) >= design.efficacy_cutoff
    )
    rows = np.arange(n.shape[0])
    lo, hi = np.maximum(current - 1, 0), np.minimum(current + 1, n.shape[1] - 1)
    lower = (current > 0) & ~excluded[rows, lo]
    higher = (current + 1 < n.shape[1]) & ~excluded[rows, hi] & (n[rows, hi] <= 1)
    stay = np.where(~excluded[rows, current], current, -1)
    proposed = np.where(
        rate[rows, current] >= ld,
        np.where(lower, lo, stay),
        np.where(
            rate[rows, current] > le,
            np.where(stay >= 0, stay, np.where(higher, hi, -1)),
            np.where((acceptable[rows, current] < design.escalation_cutoff) & higher, hi, stay),
        ),
    )
    return proposed, excluded, acceptable
