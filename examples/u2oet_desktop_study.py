"""Self-contained U2OET desktop study, section 4.3 histograms, OC batch merge, and report."""

from __future__ import annotations

import numpy as np

from mdanderson_stats.u2oet_decision import u2oet_posterior
from mdanderson_stats.u2oet_desktop_study import (
    merge_u2oet_desktop_batches,
    read_u2oet_desktop_bundle,
    read_u2oet_desktop_study,
    simulate_u2oet_desktop,
)
from mdanderson_stats.u2oet_fit import fit_u2oet, u2oet_parameter_names
from mdanderson_stats.u2oet_patients import u2oet_next_patient
from mdanderson_stats.u2oet_report import (
    u2oet_posterior_histograms,
    u2oet_study_report_html,
    u2oet_study_report_json,
)

# Synthetic U2OET desktop text bundle (guide section 1 / 2.1 format).
bundle = {
    "U2OET_ModelParams.txt": (
        "ModelType 4\nNumDoses_1 2\nNumDoses_2 2\nNumEffLevels 2\nNumToxLevels 2\n"
    ),
    "U2OET_RawDoses.txt": "1 2\n10 20\n",
    "U2OET_DefaultUtility.txt": "1\n",
    "U2OET_Utility_1.txt": "0 0 25\n0 1 0\n1 0 100\n1 1 50\n",
    "U2OET_TrialParams.txt": (
        "NumPatients 9\n"
        "CohortSize 3\n"
        "DoseStart_1 1\n"
        "DoseStart_2 1\n"
        "LowestUnacceptableToxLevel 1\n"
        "MaxProbTox 0.45\n"
        "UpperAcceptablePiToxCutoff 0.90\n"
        "LowestAcceptableEffLevel 1\n"
        "MinProbEff 0.40\n"
        "UpperAcceptablePiEffCutoff 0.90\n"
        "UseHybridGreedyArandAssignment 1\n"
        "NumPatientSurplusBeforeRandomize 3\n"
        "RandomizeAmongOnlyTop2Doses 1\n"
        "MinDaysToEfficacy 42\n"
        "MaxDaysToEfficacy 42\n"
        "MinDaysToToxicity 42\n"
        "MaxDaysToToxicity 42\n"
        "MeanDaysBetweenArrivals 20\n"
    ),
    "U2OET_SimulationParams.txt": (
        "OutputLevel 0\n"
        "DetailLevel 3\n"
        "TargetMCSERatio 0.03\n"
        "TargetMCSERatio_Treat 0.005\n"
        "NumChains 2\n"
        "BurnInSamples 64\n"
        "DistributionSave 1\n"
    ),
    "U2OET_Scenario_1.txt": (
        "0.1\n"
        "1 1 0.60 0.40 0.85 0.15\n"
        "1 2 0.40 0.60 0.80 0.20\n"
        "2 1 0.35 0.65 0.70 0.30\n"
        "2 2 0.20 0.80 0.40 0.60\n"
    ),
}

# Explicit illustrative priors in Python u2oet_parameter_names order
# (native prior-vector ordering is unverified without executing U2OET.exe).
names = u2oet_parameter_names(2, 2, model="pds")[:-1]
prior_mean = np.array([0.5 if ".slope." in name else 0.0 for name in names])
prior_sd = np.full(prior_mean.size, 0.35)

design = read_u2oet_desktop_bundle(bundle, prior_mean=prior_mean, prior_sd=prior_sd)
design = read_u2oet_desktop_study(design.to_json())

# Split OC simulation into two disjoint batches and merge.
scenario = design.scenario(1)
batch_1 = simulate_u2oet_desktop(
    design,
    scenario,
    repetitions=2,
    seed=7701,
    first_trial=0,
    final_scope="acceptable",
    draws=16,
    warmup=8,
    chains=2,
    coordinate_updates=False,
)
batch_2 = simulate_u2oet_desktop(
    design,
    scenario,
    repetitions=2,
    seed=7701,
    first_trial=2,
    final_scope="acceptable",
    draws=16,
    warmup=8,
    chains=2,
    coordinate_updates=False,
)
merged = merge_u2oet_desktop_batches(batch_1, batch_2)

# Conduct snapshot with 3 patients (complete, toxicity-only, pending toxicity).
conduct = read_u2oet_desktop_bundle(
    bundle,
    patient_text="1 1 1 1 0\n2 1 1 -1 0\n3 1 1 1 -1\n",
    prior_mean=prior_mean,
    prior_sd=prior_sd,
)
pts = conduct.patients_summary()
fit = fit_u2oet(
    conduct.doses1,
    conduct.doses2,
    pts.complete,
    toxicity_only=pts.toxicity_only,
    prior_mean=prior_mean,
    prior_sd=prior_sd,
    draws=24,
    warmup=12,
    chains=2,
    rng=np.random.default_rng(7702),
)
posterior = u2oet_posterior(
    fit.joint.reshape(-1, 2, 2, 2, 2), conduct.utility, criteria=conduct.criteria()
)
decision = u2oet_next_patient(
    posterior,
    pts,
    cohort_size=conduct.fixed_cohort_size or 3,
    max_patients=int(conduct.trial_parameters["NumPatients"]),
    initial=conduct.initial_dose_pair,
)
histograms = u2oet_posterior_histograms(
    fit.joint, conduct.utility, criteria=conduct.criteria(), patient_count=len(conduct.patients)
)

report_json = u2oet_study_report_json(
    conduct, posterior=posterior, decision=decision, batch=merged, histograms=histograms
)
report_html = u2oet_study_report_html(
    conduct, posterior=posterior, decision=decision, batch=merged, histograms=histograms
)

print("Merged OC trials:", merged.trials, "| config SHA-256:", merged.configuration_sha256[:12])
print("Mean enrollment:", merged.summary()["enrollment"])
print("Histogram files:", list(histograms.to_files()))
print("Next-patient decision:", decision.reason)
print("Report sizes (bytes): JSON =", len(report_json), "| HTML =", len(report_html))
