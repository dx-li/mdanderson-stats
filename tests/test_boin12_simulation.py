import numpy as np

from mdanderson_stats.boin12 import BOIN12Design
from mdanderson_stats.boin12_simulation import simulate_boin12


def test_joint_multinomial_simulation_is_reproducible_and_conserves_counts() -> None:
    design = BOIN12Design(toxicity_limit=0.35, efficacy_limit=0.25)
    grid = np.array(
        [
            [0.70, 0.20, 0.05, 0.05],
            [0.45, 0.20, 0.25, 0.10],
            [0.20, 0.15, 0.40, 0.25],
        ]
    )
    first = simulate_boin12(design, grid, cohorts=5, cohort_size=3, trials=24, rng=11)
    second = simulate_boin12(design, grid, cohorts=5, cohort_size=3, trials=24, rng=11)

    assert np.array_equal(first.patients, second.patients)
    assert np.array_equal(first.toxicities, second.toxicities)
    assert np.array_equal(first.efficacies, second.efficacies)
    assert np.array_equal(first.efficacy_without_toxicity, second.efficacy_without_toxicity)
    assert np.array_equal(first.selected_obd, second.selected_obd)
    assert np.all(first.toxicities <= first.patients)
    assert np.all(first.efficacies <= first.patients)
    assert np.all(first.efficacy_without_toxicity <= first.efficacies)
    assert np.all(first.efficacy_without_toxicity <= first.patients - first.toxicities)
    assert np.all(first.patients.sum(axis=1) <= 15)
    assert np.isclose(first.obd_probability.sum(), 1.0)
    assert np.isclose(first.mtd_probability.sum(), 1.0)


def test_joint_rows_are_validated_and_all_toxic_trials_stop_without_selection() -> None:
    design = BOIN12Design(toxicity_limit=0.35, efficacy_limit=0.25)
    with np.testing.assert_raises(ValueError):
        simulate_boin12(design, [[0.5, 0.5, 0.0, 0.1]])

    result = simulate_boin12(
        design,
        [[0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 1.0, 0.0]],
        cohorts=4,
        cohort_size=3,
        trials=12,
        rng=3,
    )
    assert np.all(result.selected_obd == 0)
    assert np.all(result.selected_mtd == 0)
    assert set(result.stop_reason) == {"stop_no_admissible_neighbor"}


def test_inadmissible_upper_current_dose_deescalates_to_admissible_lower_dose() -> None:
    design = BOIN12Design(toxicity_limit=0.35, efficacy_limit=0.25)
    patients = np.array([3, 3, 0])
    toxicities = np.array([0, 3, 0])
    efficacies = np.array([1, 1, 0])
    efficacy_without_toxicity = np.array([1, 0, 0])

    decision = design.next_dose(
        patients,
        toxicities,
        efficacies,
        2,
        efficacy_without_toxicity=efficacy_without_toxicity,
        eliminated=np.array([False, True, False]),
    )

    assert decision.action == "deescalate"
    assert decision.next_dose == 1


def test_three_plus_three_run_in_simulation_matches_live_v2_2_0_0_scenarios() -> None:
    # Live V2.2.0.0 Simulation verification (ncohort=3, stop=9, ntrial=1000,
    # DLT=[1e-4, 1/3, 1/3, 1/3, 1/3]):
    # - Scenario 1 (low eff): D1 shifts 5.1 -> 3.8, D3 shifts 0.9 -> 2.2, D2 stays 3.0.
    # - Scenario 3 (high eff at D2 only): D1 shifts 5.1 -> 3.8, D2 shifts 3.9 -> 5.2.
    def indep_grid(p_t: list[float], p_e: list[float]) -> np.ndarray:
        return np.array(
            [[(1.0 - t) * e, (1.0 - t) * (1.0 - e), t * e, t * (1.0 - e)] for t, e in zip(p_t, p_e)]
        )

    p_t = [1e-4, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]
    scen1 = indep_grid(p_t, [1e-4, 1e-4, 1e-4, 1e-4, 1e-4])
    scen3 = indep_grid(p_t, [1e-4, 1.0 - 1e-4, 1e-4, 1e-4, 1e-4])

    plain = BOIN12Design(0.25, 0.25, early_stop_patients=9, three_plus_three_run_in=False)
    run_in = BOIN12Design(0.25, 0.25, early_stop_patients=9, three_plus_three_run_in=True)

    s1_off = simulate_boin12(plain, scen1, cohorts=3, cohort_size=3, trials=1000, rng=148)
    s1_on = simulate_boin12(run_in, scen1, cohorts=3, cohort_size=3, trials=1000, rng=148)
    m1_off = s1_off.patients.mean(axis=0)
    m1_on = s1_on.patients.mean(axis=0)
    # Exact analytical expectations: off=[5.111, 3.0, 0.889], on=[3.778, 3.0, 2.222].
    np.testing.assert_allclose(m1_off[:3], [5.11, 3.0, 0.89], atol=0.15)
    np.testing.assert_allclose(m1_on[:3], [3.78, 3.0, 2.22], atol=0.15)

    s3_off = simulate_boin12(plain, scen3, cohorts=3, cohort_size=3, trials=1000, rng=148)
    s3_on = simulate_boin12(run_in, scen3, cohorts=3, cohort_size=3, trials=1000, rng=148)
    m3_off = s3_off.patients.mean(axis=0)
    m3_on = s3_on.patients.mean(axis=0)
    # Exact analytical expectations: off=[5.111, 3.889, 0.0], on=[3.778, 5.222, 0.0].
    np.testing.assert_allclose(m3_off[:3], [5.11, 3.89, 0.0], atol=0.15)
    np.testing.assert_allclose(m3_on[:3], [3.78, 5.22, 0.0], atol=0.15)
