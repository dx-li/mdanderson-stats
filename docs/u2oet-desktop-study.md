# U2OET 1.8 desktop inputs, section 4.3 histograms, OC batches and reports

`mdanderson_stats.u2oet_desktop_study` and `mdanderson_stats.u2oet_report`
provide source-backed desktop file parsers, exact guide section 4.3 100-bin
posterior histogram export, mergeable multi-batch operating-characteristic (OC)
simulation jobs, and captured-input JSON/HTML study reports.

Entry 77 remains **partial** because two native executable contracts cannot be
verified without executing `U2OET.exe`:

1. **Native prior-vector ordering:** `U2OET_PriorMeans.txt` and
   `U2OET_PriorStdDeviations.txt` store raw numerical vectors whose coordinate
   permutation depends on `ModelType` (and in the archive, `PriorStdDeviations`
   contains 35 entries regardless of model dimension). The desktop parsers
   retain those files only as opaque unmapped metadata (`raw_native_prior_means`,
   `raw_native_prior_sds`) and never silently map them into Python coordinates.
   Fitting and simulation require explicit `prior_mean` and `prior_sd` arrays in
   `u2oet_parameter_names(LE, LT, model=...)[:-1]` order.
2. **Native `MakeFinalDecision` eligibility:** The exact final-selection
   eligibility and follow-up convention inside `U2OET.exe` has not been
   verified. Python OC jobs require an explicit `final_scope` policy
   (`"acceptable"` or `"tried"`).

## Parsing official U2OET desktop files

`read_u2oet_desktop_bundle(files, ...)` and `read_u2oet_desktop_directory(path, ...)`
validate the official text files documented in User's Guide section 1 and shipped
across the eight example configurations (`Model_PDS/{2E_2T,3E_3T_Lower2,3E_3T_Upper2,4E_4T}`,
`Model_GAO/{3E_3T_Upper2,4E_4T}`, `Model_CMI/4E_4T`, and `Model_PDS+CMI/4E_4T`):

- `U2OET_ModelParams.txt`: `NumDoses_1`/`NumDoses_Agent1`,
  `NumDoses_2`/`NumDoses_Agent2`, `NumEffLevels`, `NumToxLevels`, optional
  `ModelType` (`4=pds`, `2=gao`, `12=cmi`, `7=pds+cmi`), optional `TrialType=2`.
- `U2OET_RawDoses.txt`: two strictly increasing positive raw-dose lines.
- `U2OET_DefaultUtility.txt` and `U2OET_Utility_<id>.txt`: utility identifier
  in `1..99` and complete monotone `[0, 100]` efficacy-by-toxicity utility grid.
- `U2OET_TrialParams.txt`: guide keywords (`CohortSize`, `DoseStart_1/2`,
  `UseHybridGreedyArandAssignment`) and bundled example keywords
  (`CohortSize_First/NewDose/OldDose`, `DoseStart_Agent1/2`,
  `UseHybridGreedyArandAlgorithm`, `RandomizeByMeanUtility`, and optional
  auxiliary CMI thresholds). Canonicalizations and unverified split-cohort or
  auxiliary keys are recorded in `study.input_notes`.
- `U2OET_SimulationParams.txt`: `OutputLevel`, `DetailLevel`,
  `TargetMCSERatio`, `TargetMCSERatio_Treat`, `NumChains`, `BurnInSamples`, and
  `DistributionSave` (or `DistributionSaveOption`).
- `U2OET_Scenario_<id>.txt`: Gaussian-copula marginal scenarios with optional
  single-line latent-normal association header in `(-1, 1)`.

Studies serialize to and reopen from a versioned JSON schema
(`mdanderson-stats.u2oet-desktop-study`, version `1`) via `study.to_json()` and
`read_u2oet_desktop_study(text)`.

## Section 4.3 posterior histograms (`PiE_PiT_U_Dx_Pn.txt`)

`u2oet_posterior_histograms(joint_draws, utility, criteria=..., patient_count=...)`
implements User's Guide section 4.3:

- 100 lower-edge bins `0, 1, ..., 99` representing `[0, 1), ..., [99, 100]` with
  probabilities expressed as percentages (`100 * p`) alongside `[0, 100]`
  utilities.
- Columns: `<Bin> <PE0> ... <PE{LE-1}> <PT0> ... <PT{LT-1}> <PUtil> <PEff> <PTox>`.
- `PEff` and `PTox` are summed within each posterior draw before binning, not
  computed by summing category histogram columns.
- Filenames follow `PiE_PiT_U_Dx_Pn.txt`, where `x = i * M2 + j + 1` is the
  1-based row-major dose-pair index and `n = patient_count`.
- Export via `hist.to_text(i, j)`, `hist.to_files()`, or `hist.write_files(dir)`.

## Mergeable multi-batch OC jobs

`simulate_u2oet_desktop(study, scenario, repetitions=..., seed=..., first_trial=...)`
runs independently indexed trial replicates using
`PCG64(SeedSequence([seed, zero_based_trial_index]))` and returns an immutable
`U2OETDesktopBatch` containing online sums, squared sums, conditional `rselect`
moments, stream segments, and a canonical configuration SHA-256 digest.

- `merge_u2oet_desktop_batches(*batches)` combines disjoint stream segments with
  identical configurations and rejects overlapping segments or mismatched
  settings.
- `batch.to_json()`, `read_u2oet_desktop_batch(text)`, and `batch.to_csv()`
  provide portable job persistence and tabular summaries with Monte Carlo
  standard errors.
- Requires explicit Python-ordered `prior_mean` and `prior_sd`, a PDS/CMI/PDS+CMI
  model, and an unambiguous `fixed_cohort_size`. Unequal split cohort sizes are
  rejected because their native executable semantics are unverified.

## Saved JSON and self-contained HTML study reports

`u2oet_study_report_json(study, ...)` and `u2oet_study_report_html(study, ...)`
assemble a captured-input study report combining configuration, patient
accounting, optional posterior and assignment decisions, multi-batch or
replicate OC summaries, and section 4.3 histogram inventories. Every report
explicitly records that native prior-vector ordering and `MakeFinalDecision`
eligibility remain unverified without executing `U2OET.exe`.

See [`examples/u2oet_desktop_study.py`](../examples/u2oet_desktop_study.py) for
a self-contained runnable workflow.
