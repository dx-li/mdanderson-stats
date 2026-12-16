"""Calendar-based U2OET trial simulation with auditable pending outcomes."""

import json
from dataclasses import asdict, dataclass

import numpy as np
from numpy.typing import ArrayLike

from ._cdflib import _freeze
from ._validation import FloatArray
from .hierarchical_binomial import summarize_chains
from .u2oet import _real, u2oet_standardize
from .u2oet_adaptive_precision import (
    _MAX_LIVE_CELLS as _MAX_ADAPTIVE_LIVE_CELLS,
)
from .u2oet_adaptive_precision import (
    _MAX_RETAINED_JOINT_CELLS as _MAX_ADAPTIVE_RETAINED_CELLS,
)
from .u2oet_adaptive_precision import (
    _MAX_WORK as _MAX_ADAPTIVE_FIT_WORK,
)
from .u2oet_adaptive_precision import (
    _adaptive_resource_plan,
    fit_u2oet_adaptive_precision,
)
from .u2oet_decision import U2OETCriteria, U2OETPosterior, _integer, u2oet_posterior
from .u2oet_fit import fit_u2oet, u2oet_parameter_names
from .u2oet_patients import U2OETPatients, u2oet_next_patient, u2oet_patients
from .u2oet_scenario import U2OETScenario

_MAX_ADAPTIVE_TRIAL_WORK = 500_000_000_000


@dataclass(frozen=True)
class U2OETAdaptiveSettings:
    """Explicit adaptive MCMC precision target, draw limits and trial work cap."""

    target_mcse_ratio: float
    initial_draws: int
    max_draws_per_chain: int
    batch_draws: int = 256
    max_total_work: int = 100_000_000_000


@dataclass(frozen=True)
class U2OETTrialDecision:
    time: float
    complete_patients: int
    toxicity_only_patients: int
    ignored_patients: int
    probabilities: FloatArray
    posterior: U2OETPosterior
    max_split_rhat: float
    continuing_cohort: bool
    reason: str
    precision_target_met: bool | None = None
    precision_draws_per_chain: int | None = None
    corner_mcse_ratio: FloatArray | None = None


@dataclass(frozen=True)
class U2OETTrial:
    """True records and outcome times allow reconstruction of every interim snapshot."""

    patients: U2OETPatients
    arrival_times: FloatArray
    outcome_times: FloatArray
    decisions: tuple[U2OETTrialDecision, ...]
    final_posterior: U2OETPosterior
    final_max_split_rhat: float
    selected: tuple[int, int] | None
    stopped_early: bool
    stop_time: float
    analysis_time: float
    posterior_fits: int
    data_seed: int
    posterior_seed: int
    final_scope: str
    design_json: str = ""
    final_precision_target_met: bool | None = None
    final_precision_draws_per_chain: int | None = None
    final_corner_mcse_ratio: FloatArray | None = None


def _adaptive_settings(
    settings: U2OETAdaptiveSettings | None,
    *,
    warmup: int,
) -> U2OETAdaptiveSettings | None:
    if settings is None:
        return None
    if not isinstance(settings, U2OETAdaptiveSettings):
        raise ValueError("adaptive_precision must be U2OETAdaptiveSettings or None")
    target = _real(settings.target_mcse_ratio, "adaptive target_mcse_ratio")
    if target.ndim != 0 or not 0.001 <= float(target) <= 0.05:
        raise ValueError("adaptive target_mcse_ratio must lie in [.001, .05]")
    initial = _integer(settings.initial_draws, "adaptive initial_draws", 8, 100_000)
    maximum = _integer(settings.max_draws_per_chain, "adaptive max_draws_per_chain", 8, 100_000)
    batch = _integer(settings.batch_draws, "adaptive batch_draws", 8, 100_000)
    total_work = _integer(
        settings.max_total_work, "adaptive max_total_work", 1, _MAX_ADAPTIVE_TRIAL_WORK
    )
    if warmup > 10_000:
        raise ValueError("adaptive warmup must not exceed 10000")
    if initial < warmup:
        raise ValueError("adaptive initial_draws must be at least warmup")
    if initial > maximum:
        raise ValueError("adaptive initial_draws must not exceed max_draws_per_chain")
    return U2OETAdaptiveSettings(float(target), initial, maximum, batch, total_work)


def _window(value: ArrayLike, name: str) -> FloatArray:
    x = _real(value, name)
    if x.shape != (2,) or x[0] < 0 or x[1] < x[0]:
        raise ValueError(f"{name} must be a nonnegative [minimum,maximum] pair")
    return x


def simulate_u2oet_trial(
    doses1: ArrayLike,
    doses2: ArrayLike,
    scenario: U2OETScenario,
    utility: ArrayLike,
    *,
    prior_mean: ArrayLike,
    prior_sd: ArrayLike,
    initial: tuple[int, int],
    criteria: U2OETCriteria = U2OETCriteria(),
    max_patients: int = 60,
    cohort_size: int = 3,
    cohort_sizes: tuple[int, int, int] | None = None,
    surplus: int | None = None,
    top: int | None = 2,
    greedy: bool = False,
    efficacy_window: ArrayLike = (42.0, 42.0),
    toxicity_window: ArrayLike = (42.0, 42.0),
    mean_interarrival: float = 20.0,
    final_scope: str = "acceptable",
    model: str = "pds",
    centering: str = "log",
    draws: int = 1000,
    warmup: int = 500,
    chains: int = 4,
    coordinate_updates: bool = True,
    adaptive_precision: U2OETAdaptiveSettings | None = None,
    rng: np.random.Generator,
) -> U2OETTrial:
    """Simulate arrivals, outcomes, cohort decisions and complete final follow-up.

    Initial enrollment is at time zero. Outcomes at time <= arrival are available.
    No further enrollment follows an unacceptable-dose stop. ``final_scope``
    selects final-recommendation eligibility:
    - ``"acceptable"``: any posterior-acceptable dose pair on the grid.
    - ``"tried"``: posterior-acceptable dose pairs with at least one treated patient.
    - ``"native"``: verified ``U2OET.exe`` v1.8 ``MakeFinalDecision`` rule —
      posterior-acceptable pairs within the no-skip envelope
      ``[0..min(max_tried_1+1, m1-1)] x [0..min(max_tried_2+1, m2-1)]``.
    """
    if not isinstance(rng, np.random.Generator) or not isinstance(scenario, U2OETScenario):
        raise ValueError("require an explicit Generator and U2OETScenario")
    d1, d2 = _real(doses1, "doses1"), _real(doses2, "doses2")
    u2oet_standardize(d1)
    u2oet_standardize(d2)
    shape = scenario.joint.shape
    if shape[:2] != (d1.size, d2.size):
        raise ValueError("dose arrays and scenario grid must match")
    u = _real(utility, "utility")
    if u.shape != shape[2:] or np.any(u < 0):
        raise ValueError("utility must be a nonnegative efficacy-by-toxicity matrix")
    if (
        not isinstance(criteria, U2OETCriteria)
        or criteria.efficacy_level >= shape[2]
        or criteria.toxicity_level >= shape[3]
    ):
        raise ValueError("criteria must match outcome categories")
    names = u2oet_parameter_names(shape[2], shape[3], model=model)
    mu, sd = _real(prior_mean, "prior_mean"), _real(prior_sd, "prior_sd")
    if mu.shape != (len(names) - 1,) or sd.shape != mu.shape or np.any(sd <= 0):
        raise ValueError("prior arrays must match named coordinates and SDs must be positive")
    maximum = _integer(max_patients, "max_patients", 1, 2500)
    cohort = _integer(cohort_size, "cohort_size", 1, 2500)
    resolved_cohort_sizes: tuple[int, int, int] | None = None
    if cohort_sizes is not None:
        if len(cohort_sizes) != 3:
            raise ValueError("cohort_sizes must be a (first, new_dose, old_dose) 3-tuple")
        resolved_cohort_sizes = (
            _integer(cohort_sizes[0], "cohort_sizes[0]", 1, 2500),
            _integer(cohort_sizes[1], "cohort_sizes[1]", 1, 2500),
            _integer(cohort_sizes[2], "cohort_sizes[2]", 1, 2500),
        )
    surplus = (
        (cohort if resolved_cohort_sizes is None else resolved_cohort_sizes[0])
        if surplus is None
        else _integer(surplus, "surplus", 0, 2500)
    )
    if top is not None:
        top = _integer(top, "top", 1, d1.size * d2.size)
    if len(initial) != 2:
        raise ValueError("initial must contain two dose indices")
    first = (
        _integer(initial[0], "initial", 0, shape[0] - 1),
        _integer(initial[1], "initial", 0, shape[1] - 1),
    )
    if final_scope not in ("acceptable", "tried", "native"):
        raise ValueError("final_scope must be acceptable, tried, or native")
    if centering not in ("log", "linear") or (model == "cmi" and centering != "log"):
        raise ValueError("invalid model centering")
    if not isinstance(greedy, (bool, np.bool_)) or not isinstance(
        coordinate_updates, (bool, np.bool_)
    ):
        raise ValueError("greedy and coordinate_updates must be booleans")
    draws = _integer(draws, "draws", 8, 100_000)
    warmup = _integer(warmup, "warmup", 0, 100_000)
    chains = _integer(chains, "chains", 2, 16)
    adaptive = _adaptive_settings(adaptive_precision, warmup=warmup)
    if adaptive is None and draws * chains * scenario.joint.size > 20_000_000:
        raise ValueError("retained joint draws per posterior exceed 20 million cells")
    ew, tw = (
        _window(efficacy_window, "efficacy_window"),
        _window(toxicity_window, "toxicity_window"),
    )
    adaptive_plan = None
    adaptive_fit_work_cap = None
    if adaptive is not None:
        adaptive_plan = _adaptive_resource_plan(
            joint_shape=shape,
            dimension=len(names) - 1,
            coordinate_updates=bool(coordinate_updates),
            warmup=warmup,
            chains=chains,
            initial_draws=adaptive.initial_draws,
            max_draws_per_chain=adaptive.max_draws_per_chain,
            batch_draws=adaptive.batch_draws,
        )
        if adaptive_plan.work > _MAX_ADAPTIVE_FIT_WORK:
            raise ValueError("one adaptive fit exceeds the standalone sampler work cap")
        if adaptive_plan.retained_joint_cells > _MAX_ADAPTIVE_RETAINED_CELLS:
            raise ValueError("one adaptive fit exceeds the retained posterior cell cap")
        if adaptive_plan.live_cells > _MAX_ADAPTIVE_LIVE_CELLS:
            raise ValueError("one adaptive fit exceeds the live posterior cell cap")
        whole_trial_work = maximum * adaptive_plan.work
        if whole_trial_work > adaptive.max_total_work:
            raise ValueError(
                "maximum adaptive fit count exceeds adaptive max_total_work before sampling"
            )
        adaptive_fit_work_cap = min(_MAX_ADAPTIVE_FIT_WORK, adaptive.max_total_work // maximum)
        if adaptive_plan.work > adaptive_fit_work_cap:
            raise ValueError("per-fit adaptive work exceeds the divided whole-trial work cap")
    gap = _real(mean_interarrival, "mean_interarrival")
    if gap.ndim or gap <= 0:
        raise ValueError("mean_interarrival must be a positive scalar")
    design = {
        "format_version": 1,
        "doses1": d1.tolist(),
        "doses2": d2.tolist(),
        "scenario_joint": scenario.joint.tolist(),
        "utility": u.tolist(),
        "criteria": asdict(criteria),
        "prior_mean": mu.tolist(),
        "prior_sd": sd.tolist(),
        "initial": first,
        "max_patients": maximum,
        "cohort_size": cohort,
        "surplus": surplus,
        "top": top,
        "greedy": bool(greedy),
        "efficacy_window": ew.tolist(),
        "toxicity_window": tw.tolist(),
        "mean_interarrival": float(gap),
        "final_scope": final_scope,
        "model": model,
        "centering": centering,
        "draws": draws,
        "warmup": warmup,
        "chains": chains,
        "coordinate_updates": bool(coordinate_updates),
    }
    if resolved_cohort_sizes is not None:
        design["cohort_sizes"] = list(resolved_cohort_sizes)
    if adaptive is not None:
        design["adaptive_precision"] = asdict(adaptive)
    design_json = json.dumps(
        design,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    # Posterior workload must not change the data-generating RNG stream.
    seeds = rng.integers(0, 2**63, size=2, dtype=np.int64)
    data_rng, fit_rng = (np.random.default_rng(int(s)) for s in seeds)
    records: list[list[int]] = []
    arrivals: list[float] = []
    times: list[tuple[float, float]] = []
    history: list[U2OETTrialDecision] = []
    cached_counts: tuple[FloatArray, FloatArray] | None = None
    posterior: U2OETPosterior | None = None
    rhat = np.nan
    fits = 0
    precision_record: tuple[bool, int, FloatArray] | None = None

    def snapshot(now: float) -> U2OETPatients:
        rows = np.array(records, dtype=float).reshape(-1, 5)
        if len(rows):
            available = np.array(times) <= now
            rows[:, 3:] = np.where(available, rows[:, 3:], -1)
        return u2oet_patients(
            rows, dose_counts=(d1.size, d2.size), efficacy_levels=shape[2], toxicity_levels=shape[3]
        )

    def update(
        data: U2OETPatients,
    ) -> tuple[U2OETPosterior, float, tuple[bool, int, FloatArray] | None]:
        nonlocal posterior, cached_counts, fits, rhat, precision_record
        if cached_counts is None or not (
            np.array_equal(data.complete, cached_counts[0])
            and np.array_equal(data.toxicity_only, cached_counts[1])
        ):
            if adaptive is None:
                fit = fit_u2oet(
                    d1,
                    d2,
                    data.complete,
                    toxicity_only=data.toxicity_only,
                    prior_mean=mu,
                    prior_sd=sd,
                    model=model,
                    centering=centering,
                    draws=draws,
                    warmup=warmup,
                    chains=chains,
                    coordinate_updates=coordinate_updates,
                    rng=fit_rng,
                )
                precision_record = None
            else:
                assert adaptive_plan is not None and adaptive_fit_work_cap is not None
                adaptive_fit = fit_u2oet_adaptive_precision(
                    d1,
                    d2,
                    data.complete,
                    toxicity_only=data.toxicity_only,
                    prior_mean=mu,
                    prior_sd=sd,
                    utility=u,
                    target_mcse_ratio=adaptive.target_mcse_ratio,
                    initial_draws=adaptive.initial_draws,
                    max_draws_per_chain=adaptive.max_draws_per_chain,
                    batch_draws=adaptive.batch_draws,
                    model=model,
                    centering=centering,
                    warmup=warmup,
                    chains=chains,
                    coordinate_updates=coordinate_updates,
                    max_work=adaptive_fit_work_cap,
                    rng=fit_rng,
                )
                if not adaptive_fit.target_met:
                    raise ArithmeticError(
                        "adaptive posterior reached its draw cap without meeting "
                        "the corner utility precision target; no decision was made"
                    )
                fit = adaptive_fit.fit
                precision_record = (
                    True,
                    adaptive_fit.draws_per_chain,
                    _freeze(adaptive_fit.mcse_ratio),
                )
            posterior = u2oet_posterior(fit.joint.reshape(-1, *shape), u, criteria=criteria)
            diagnostics = summarize_chains(fit.parameters)
            rhat = float(np.max(diagnostics.split_rhat))
            cached_counts = (data.complete, data.toxicity_only)
            fits += 1
        assert posterior is not None
        return posterior, rhat, precision_record

    now = 0.0
    early = False
    for patient in range(maximum):
        if patient == 0:
            pair = first
        else:
            next_time = now + float(data_rng.exponential(float(gap)))
            if not np.isfinite(next_time) or next_time <= now:
                raise ArithmeticError("arrival times are not representable as strictly increasing")
            now = next_time
            data = snapshot(now)
            current, diagnostic, decision_precision = update(data)
            decision = u2oet_next_patient(
                current,
                data,
                cohort_size=cohort,
                cohort_sizes=resolved_cohort_sizes,
                max_patients=maximum,
                surplus=surplus,
                top=top,
                initial=first,
                greedy=greedy,
            )
            history.append(
                U2OETTrialDecision(
                    now,
                    int(data.complete.sum()),
                    int(data.toxicity_only.sum()),
                    data.ignored_outcomes,
                    decision.probabilities,
                    current,
                    diagnostic,
                    decision.continuing_cohort,
                    decision.reason,
                    None if decision_precision is None else decision_precision[0],
                    None if decision_precision is None else decision_precision[1],
                    None if decision_precision is None else decision_precision[2],
                )
            )
            if not np.any(decision.probabilities):
                early = True
                break
            chosen = int(data_rng.choice(d1.size * d2.size, p=decision.probabilities.ravel()))
            pair = (chosen // d2.size, chosen % d2.size)
        outcome = int(data_rng.choice(shape[2] * shape[3], p=scenario.joint[pair].ravel()))
        records.append(
            [patient + 1, pair[0] + 1, pair[1] + 1, outcome // shape[3], outcome % shape[3]]
        )
        arrivals.append(now)
        observed = (now + float(data_rng.uniform(*ew)), now + float(data_rng.uniform(*tw)))
        if not np.all(np.isfinite(observed)):
            raise ArithmeticError("outcome observation times exceed floating-point range")
        times.append(observed)
    analysis_time = max(now, float(np.max(times)))
    final_data = snapshot(analysis_time)
    final, final_rhat, final_precision = update(final_data)
    acceptable = final.acceptable.copy()
    if final_scope == "tried":
        acceptable &= final_data.treated > 0
    elif final_scope == "native" and np.any(final_data.treated > 0):
        tried1, tried2 = np.nonzero(final_data.treated > 0)
        acceptable[int(tried1.max()) + 2 :, :] = False
        acceptable[:, int(tried2.max()) + 2 :] = False
    selected = None
    if not early and np.any(acceptable):
        best = int(np.argmax(np.where(acceptable, final.mean_utility, -np.inf)))
        selected = (best // d2.size, best % d2.size)
    return U2OETTrial(
        final_data,
        _freeze(arrivals),
        _freeze(times),
        tuple(history),
        final,
        final_rhat,
        selected,
        early,
        now,
        analysis_time,
        fits,
        int(seeds[0]),
        int(seeds[1]),
        final_scope,
        design_json,
        None if final_precision is None else final_precision[0],
        None if final_precision is None else final_precision[1],
        None if final_precision is None else final_precision[2],
    )
