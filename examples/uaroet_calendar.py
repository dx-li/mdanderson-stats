"""Portable calendar jobs and reports; deliberately short demo fits, not design validation."""

from mdanderson_stats import (
    UAROETDesktopScenario,
    UAROETDesktopStudy,
    merge_uaroet_desktop_batches,
    read_uaroet_desktop_batch,
    simulate_uaroet_desktop,
)

study = UAROETDesktopStudy(
    dose_count=2,
    efficacy_levels=2,
    toxicity_levels=2,
    prior_mean=[0.0, 0.3, -1.0, 0.3],
    prior_sd=[0.7, 0.4, 0.7, 0.4],
    utility=[[30.0, 0.0], [100.0, 50.0]],
    trial_parameters={
        "NumPatients": 1.0,
        "CohortSize_First": 1.0,
        "CohortSize_NewDose": 1.0,
        "CohortSize_OldDose": 1.0,
        "DoseStart": 1.0,
        "LowestUnacceptableToxLevel": 1.0,
        "MaxProbTox": 0.2,
        "UpperAcceptablePiToxCutoff": 0.8,
        "LowestAcceptableEffLevel": 1.0,
        "MinProbEff": 0.2,
        "UpperAcceptablePiEffCutoff": 1.0,
        "MinProbUtilityIsHighest": 0.1,
        "MinUtilityGoodSet": 50.0,
        "UseHybridGreedyArandAssignment": 1.0,
        "NumPatientSurplusBeforeRandomize": 1.0,
        "RandomizeByMeanUtility": 1.0,
        "InitialUtilityCutoffToRandomize": 100.0,
        "FinalUtilityCutoffToRandomize": 0.0,
        "NumTimesToShrinkUtilityCutoff": 1.0,
        "MinDaysToEfficacy": 1.0,
        "MaxDaysToEfficacy": 42.0,
        "MinDaysToToxicity": 1.0,
        "MaxDaysToToxicity": 42.0,
        "MeanDaysBetweenArrivals": 45.0,
    },
    simulation_parameters={"NumChains": 2.0, "BurnInSamples": 0.0},
)
scenario = UAROETDesktopScenario(1, [[0.7, 0.3], [0.5, 0.5]], [[0.9, 0.1], [0.7, 0.3]], 0.2)
options = dict(repetitions=1, seed=12, target=0.99, maximum_rhat=1000, chunk_draws=32, max_draws=32)
a = simulate_uaroet_desktop(study, scenario, first_trial=0, **options)
b = simulate_uaroet_desktop(study, scenario, first_trial=1, **options)
combined = merge_uaroet_desktop_batches(a, b)
assert read_uaroet_desktop_batch(combined.to_json()) == combined
assert combined.trials == 2
print(combined.to_csv())
