"""Final MTD estimation for iBOIN complete-outcome counts."""

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import isotonic_regression
from scipy.special import betaincinv

from ._validation import FloatArray, finite, scalar
from .iboin import IBOINDesign
from .iboin_trial import IBOINTrialReplay


@dataclass(frozen=True)
class IBOINSelection:
    """Auditable raw rates, isotonic fit, exclusions and final selected dose."""

    selected_dose: int | None
    raw_rate: FloatArray
    isotonic_rate: FloatArray
    isotonic_weights: FloatArray
    prior_ess_used: NDArray[np.int64]
    fit_mask: NDArray[np.bool_]
    candidate_mask: NDArray[np.bool_]
    eligible: NDArray[np.bool_]
    eliminated: NDArray[np.bool_]
    deescalation_boundary: FloatArray
    safety_stopped: bool
    reason: str
    prior_mode: str
    weight_mode: str
    isotonic_interval: FloatArray


def _readonly(value: np.ndarray) -> np.ndarray:
    result = np.array(value, copy=True)
    result.setflags(write=False)
    return result


def _validate_selection_options(
    design: IBOINDesign,
    *,
    prior_mode: Literal["none", "original", "effective"],
    isotonic_weights: Literal["patients", "effective", "equal", "inverse_variance"] | ArrayLike,
    eligible_doses: ArrayLike | None,
    tie_policy: Literal["lowest", "highest", "boin"] | None,
    enforce_deescalation_boundary: bool,
    beta_prior: float | None = None,
    boundary_mode: Literal["dose_specific", "boin"] | None = None,
    require_all_custom_weights: bool = False,
) -> tuple[str, FloatArray | None, NDArray[np.bool_], str, float, str]:
    """Validate reusable selector policy before data generation or fitting."""
    if not isinstance(design, IBOINDesign):
        raise TypeError("design must be an IBOINDesign")
    if prior_mode not in ("none", "original", "effective"):
        raise ValueError("prior_mode must be none, original, or effective")
    if not isinstance(enforce_deescalation_boundary, (bool, np.bool_)):
        raise ValueError("enforce_deescalation_boundary must be boolean")
    n_doses = np.asarray(design.skeleton).size
    if eligible_doses is None:
        requested = np.ones(n_doses, dtype=bool)
    else:
        requested = np.asarray(eligible_doses)
        if requested.shape != (n_doses,) or requested.dtype != np.bool_:
            raise ValueError("eligible_doses must be a matching boolean vector")
        requested = np.array(requested, copy=True)
    if isinstance(isotonic_weights, str):
        if isotonic_weights not in ("patients", "effective", "equal", "inverse_variance"):
            raise ValueError(
                "isotonic_weights must be patients, effective, equal, inverse_variance, or a vector"
            )
        weight_mode = isotonic_weights
        caller_weights = None
    else:
        weight_mode = "caller"
        if np.iscomplexobj(isotonic_weights):
            raise ValueError("custom isotonic_weights must be real")
        caller_weights = finite(isotonic_weights, "isotonic_weights")
        if caller_weights.shape != (n_doses,) or np.any(caller_weights < 0):
            raise ValueError("custom isotonic_weights must be a nonnegative vector matching doses")
        if require_all_custom_weights and np.any(caller_weights <= 0):
            raise ValueError("simulation custom isotonic_weights must be positive at every dose")
    resolved_tie = (
        ("boin" if weight_mode == "inverse_variance" else "lowest")
        if tie_policy is None
        else tie_policy
    )
    if resolved_tie not in ("lowest", "highest", "boin"):
        raise ValueError("tie_policy must be lowest, highest, or boin")
    if beta_prior is None:
        resolved_beta_prior = 0.05 if weight_mode == "inverse_variance" else 0.0
    else:
        resolved_beta_prior = scalar(beta_prior, "beta_prior")
        if resolved_beta_prior < 0:
            raise ValueError("beta_prior must be nonnegative")
    resolved_boundary = (
        ("boin" if weight_mode == "inverse_variance" else "dose_specific")
        if boundary_mode is None
        else boundary_mode
    )
    if resolved_boundary not in ("dose_specific", "boin"):
        raise ValueError("boundary_mode must be dose_specific or boin")
    return (
        weight_mode,
        caller_weights,
        requested,
        resolved_tie,
        resolved_beta_prior,
        resolved_boundary,
    )


def _select(
    design: IBOINDesign,
    patients: ArrayLike,
    toxicities: ArrayLike,
    *,
    prior_mode: Literal["none", "original", "effective"],
    isotonic_weights: Literal["patients", "effective", "equal", "inverse_variance"] | ArrayLike,
    eliminated: ArrayLike | None,
    eligible_doses: ArrayLike | None,
    tie_policy: Literal["lowest", "highest", "boin"] | None,
    enforce_deescalation_boundary: bool,
    terminal_safety_stop: bool,
    beta_prior: float | None = None,
    boundary_mode: Literal["dose_specific", "boin"] | None = None,
) -> IBOINSelection:
    (
        weight_mode,
        caller_weights,
        requested,
        resolved_tie,
        resolved_beta_prior,
        resolved_boundary,
    ) = _validate_selection_options(
        design,
        prior_mode=prior_mode,
        isotonic_weights=isotonic_weights,
        eligible_doses=eligible_doses,
        tie_policy=tie_policy,
        enforce_deescalation_boundary=enforce_deescalation_boundary,
        beta_prior=beta_prior,
        boundary_mode=boundary_mode,
    )
    if np.iscomplexobj(patients) or np.iscomplexobj(toxicities):
        raise ValueError("patient and toxicity counts must be real")
    if not isinstance(design, IBOINDesign):
        raise TypeError("design must be an IBOINDesign")
    n_float, y_float, _, posterior = design._boin._state(patients, toxicities, eliminated)
    n_doses = np.asarray(design.skeleton).size
    if n_float.shape != (n_doses,):
        raise ValueError("patient/toxicity counts must match the design skeleton")
    n, y = n_float.astype(np.int64), y_float.astype(np.int64)
    if eliminated is None:
        inherited = np.zeros(n_doses, dtype=bool)
    else:
        inherited = np.asarray(eliminated)
        if inherited.shape != (n_doses,) or inherited.dtype != np.bool_:
            raise ValueError("eliminated must be a matching boolean vector")

    if prior_mode == "none":
        used_ess = np.zeros(n_doses, dtype=np.int64)
    elif prior_mode == "original":
        used_ess = np.asarray(design.prior_ess, dtype=np.int64)
    else:
        used_ess = np.asarray(design.effective_prior_ess, dtype=np.int64)
    fit_mask = n > 0
    skeleton = np.asarray(design.skeleton, dtype=np.float64)
    alpha = y.astype(np.float64) + used_ess * skeleton + resolved_beta_prior
    beta = (n - y).astype(np.float64) + used_ess * (1.0 - skeleton) + resolved_beta_prior
    raw_rate = np.full(n_doses, np.nan)
    raw_rate[fit_mask] = alpha[fit_mask] / (alpha[fit_mask] + beta[fit_mask])

    if caller_weights is not None:
        weights = caller_weights
        if np.any(weights[fit_mask] <= 0):
            raise ValueError("custom isotonic_weights must be positive at treated doses")
    elif weight_mode == "equal":
        weights = np.ones(n_doses)
    elif weight_mode == "patients":
        weights = n.astype(np.float64)
    elif weight_mode == "effective":
        weights = n.astype(np.float64) + used_ess
    else:
        weights = np.full(n_doses, np.nan)
        if np.any(fit_mask):
            a_fit = alpha[fit_mask]
            b_fit = beta[fit_mask]
            if np.any((a_fit <= 0) | (b_fit <= 0)):
                raise ValueError(
                    "inverse_variance weights require positive Beta posterior parameters"
                )
            total = a_fit + b_fit
            weights[fit_mask] = (total**2 * (total + 1.0)) / (a_fit * b_fit)
    if np.any(weights[fit_mask] <= 0) or not np.all(np.isfinite(weights[fit_mask])):
        raise ValueError("all treated-dose isotonic weights must be finite and positive")

    fitted = np.full(n_doses, np.nan)
    interval = np.full((n_doses, 2), np.nan)
    if np.any(fit_mask):
        fit_weights = weights[fit_mask] / np.max(weights[fit_mask])
        if np.any(fit_weights <= 0):
            raise ArithmeticError("relative isotonic weights are not representable")
        fitted[fit_mask] = isotonic_regression(
            raw_rate[fit_mask], weights=fit_weights, increasing=True
        ).x
        if np.all((alpha[fit_mask] > 0) & (beta[fit_mask] > 0)):
            for side, probability in enumerate((0.025, 0.975)):
                quantiles = betaincinv(alpha[fit_mask], beta[fit_mask], probability)
                interval[fit_mask, side] = isotonic_regression(
                    quantiles, weights=fit_weights, increasing=True
                ).x

    current_safety = (n >= 3) & (posterior > design.elimination_probability)
    excluded = np.maximum.accumulate(inherited | current_safety)
    extra_safe = bool(
        design.extra_safe
        and n[0] > 3
        and posterior[0] > design.elimination_probability - design.safety_offset
    )
    safety_stopped = bool(terminal_safety_stop or excluded[0] or extra_safe)
    candidates = fit_mask & ~excluded & requested
    eligible = candidates.copy()
    boundary = np.full(n_doses, np.nan)
    if enforce_deescalation_boundary:
        if resolved_boundary == "boin":
            boundary[fit_mask] = design._boin.deescalation_boundary
        else:
            for dose_index in np.flatnonzero(fit_mask):
                table = design.boundaries([int(n[dose_index])])
                boundary[dose_index] = table.deescalation[dose_index, 0]
        eligible &= fitted <= boundary

    chosen: int | None = None
    if safety_stopped:
        eligible[:] = False
        reason = "safety_stop"
    elif not np.any(candidates):
        reason = "no_eligible_dose"
    elif enforce_deescalation_boundary and not np.any(eligible):
        reason = "no_boundary_eligible"
    else:
        index = np.flatnonzero(eligible)
        distance = np.abs(fitted[index] - design.target)
        tied = index[np.isclose(distance, distance.min(), rtol=0, atol=1e-14)]
        if resolved_tie == "boin":
            below = tied[fitted[tied] < design.target]
            chosen = int(below[-1] if below.size else tied[0]) + 1
        elif resolved_tie == "lowest":
            chosen = int(tied[0]) + 1
        else:
            chosen = int(tied[-1]) + 1
        reason = "selected"
    return IBOINSelection(
        chosen,
        _readonly(raw_rate),
        _readonly(fitted),
        _readonly(weights),
        _readonly(used_ess),
        _readonly(fit_mask),
        _readonly(candidates),
        _readonly(eligible),
        _readonly(excluded),
        _readonly(boundary),
        safety_stopped,
        reason,
        prior_mode,
        weight_mode,
        _readonly(interval),
    )


def select_iboin_mtd(
    design: IBOINDesign,
    patients: ArrayLike,
    toxicities: ArrayLike,
    *,
    prior_mode: Literal["none", "original", "effective"] = "original",
    isotonic_weights: Literal["patients", "effective", "equal", "inverse_variance"]
    | ArrayLike = "inverse_variance",
    eliminated: ArrayLike | None = None,
    eligible_doses: ArrayLike | None = None,
    tie_policy: Literal["lowest", "highest", "boin"] | None = None,
    enforce_deescalation_boundary: bool = False,
    beta_prior: float | None = None,
    boundary_mode: Literal["dose_specific", "boin"] | None = None,
) -> IBOINSelection:
    """Fit final toxicity rates and select the treated dose closest to target.

    Defaults match the live V1.6.3.0 iBOIN ``Select MTD`` tab: posterior
    ``Beta(p0_j * n0_j + 0.05 + y_j, (1 - p0_j) * n0_j + 0.05 + n_j - y_j)``
    using original ``prior_ess`` (invariant to ``robust_prior``), inverse
    posterior-variance PAVA weights, BOIN tie-breaking (highest tied dose when
    below target, lowest tied dose when at/above target, safer lower dose on
    symmetric ties), and BOIN de-escalation boundary filtering when
    ``enforce_deescalation_boundary=True``.

    Explicit legacy policies (``isotonic_weights`` in ``"patients"``,
    ``"effective"``, ``"equal"``, or a custom vector) default to
    ``beta_prior=0.0``, ``tie_policy="lowest"``, and dose-specific boundary
    lookup, preserving backwards compatibility.
    """
    return _select(
        design,
        patients,
        toxicities,
        prior_mode=prior_mode,
        isotonic_weights=isotonic_weights,
        eliminated=eliminated,
        eligible_doses=eligible_doses,
        tie_policy=tie_policy,
        enforce_deescalation_boundary=enforce_deescalation_boundary,
        terminal_safety_stop=False,
        beta_prior=beta_prior,
        boundary_mode=boundary_mode,
    )


def select_iboin_mtd_native(
    design: IBOINDesign,
    patients: ArrayLike,
    toxicities: ArrayLike,
    *,
    incorporate_prior: bool = True,
    eliminated: ArrayLike | None = None,
    eligible_doses: ArrayLike | None = None,
    bound_mtd: bool = False,
) -> IBOINSelection:
    """Native-verified iBOIN V1.6.3.0 ``Select MTD`` preset.

    Uses ``Beta(p0_j * n0_j + 0.05 + y_j, (1 - p0_j) * n0_j + 0.05 + n_j - y_j)``
    when ``incorporate_prior=True`` (ignoring ``design.robust_prior``) or
    ``Beta(0.05 + y_j, 0.05 + n_j - y_j)`` when ``incorporate_prior=False``,
    inverse posterior-variance PAVA weights, BOIN tie-breaking, and optional
    ``bound_mtd`` filtering against ``design._boin.deescalation_boundary``.
    """
    if not isinstance(incorporate_prior, (bool, np.bool_)):
        raise ValueError("incorporate_prior must be boolean")
    return _select(
        design,
        patients,
        toxicities,
        prior_mode="original" if incorporate_prior else "none",
        isotonic_weights="inverse_variance",
        eliminated=eliminated,
        eligible_doses=eligible_doses,
        tie_policy="boin",
        enforce_deescalation_boundary=bound_mtd,
        terminal_safety_stop=False,
        beta_prior=0.05,
        boundary_mode="boin",
    )


def select_iboin_trial_mtd(
    design: IBOINDesign,
    trial: IBOINTrialReplay,
    *,
    prior_mode: Literal["none", "original", "effective"] = "original",
    isotonic_weights: Literal["patients", "effective", "equal", "inverse_variance"]
    | ArrayLike = "inverse_variance",
    eligible_doses: ArrayLike | None = None,
    tie_policy: Literal["lowest", "highest", "boin"] | None = None,
    enforce_deescalation_boundary: bool = False,
    beta_prior: float | None = None,
    boundary_mode: Literal["dose_specific", "boin"] | None = None,
) -> IBOINSelection:
    """Apply final selection to a terminal patient-level iBOIN replay."""
    if not isinstance(trial, IBOINTrialReplay):
        raise TypeError("trial must be an IBOINTrialReplay")
    if trial.stop_reason is None or trial.phase != "stopped":
        raise ValueError("final MTD selection requires a terminal trial replay")
    return _select(
        design,
        trial.patients,
        trial.toxicities,
        prior_mode=prior_mode,
        isotonic_weights=isotonic_weights,
        eliminated=np.asarray(trial.eliminated, dtype=bool),
        eligible_doses=eligible_doses,
        tie_policy=tie_policy,
        enforce_deescalation_boundary=enforce_deescalation_boundary,
        terminal_safety_stop=trial.stop_reason == "stop_safety",
        beta_prior=beta_prior,
        boundary_mode=boundary_mode,
    )
