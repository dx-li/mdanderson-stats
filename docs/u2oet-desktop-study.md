# U2OET 1.8 desktop inputs, section 4.3 histograms, OC batches and reports

`mdanderson_stats.u2oet_desktop_study` and `mdanderson_stats.u2oet_report`
provide verified desktop file parsers, exact native prior-vector mapping,
split-cohort and `MakeFinalDecision` rules, section 4.3 100-bin posterior
histogram export, mergeable multi-batch operating-characteristic (OC)
simulation jobs, and captured-input JSON/HTML study reports.

## Verified native `U2OET.exe` v1.8 contracts

Direct execution of the official `U2OET.exe` v1.8 binary (archive SHA-256
`b40a200f9e93aadbf8b247251a7e548ed6f8fb59a6157a7bafcd819a3c11ec9c`) under
Docker+Wine (`scottyhardy/docker-wine:latest`, `linux/amd64`, `WINEARCH=win32`)
verified the remaining executable contracts (captured in
`tests/fixtures/u2oet-native-reference.json`):

1. **Exact native prior-vector ordering (`U2OET_PriorMeans.txt` /
   `U2OET_PriorStdDeviations.txt`):** Recovered live via menu option 4 across
   all eight bundled example folders covering all four `ModelType`s (`PDS=4`,
   `CMI=12`, `PDS+CMI=7`, `GAO=2`). Exposed via `u2oet_native_parameter_names`,
   `map_u2oet_native_priors`, and `unmap_u2oet_native_priors`. For `PDS`,
   `CMI`, and `PDS+CMI`, `read_u2oet_desktop_bundle` automatically maps native
   prior files into `u2oet_parameter_names[:-1]` order by default (pass
   `map_native_priors=False` to disable, or supply explicit overrides); trailing
   padding in `U2OET_PriorStdDeviations.txt` (35 entries in archive) is ignored
   past the active model dimension, matching `U2OET.exe`. On `Model_PDS/2E_2T`
   `Example_Data_2E_2T.txt` (60 patients), Python `u2oet_probabilities` matches
   `U2OET.exe`'s live `LogLikelihoodAtMean` (`-78.0641`), `LogPriorAtMean`
   (`-58.6709`), and top-3 utility-proportional randomization weights
   (`0.32929`, `0.34168`, `0.32903`).
2. **Exact split-cohort state replay (`CohortSize_First`,
   `CohortSize_NewDose`, `CohortSize_OldDose`):** Implemented in
   `u2oet_native_cohort_state` and wired into `u2oet_next_patient`,
   `simulate_u2oet_trial`, and `simulate_u2oet_desktop`. Replays the 1-based
   first-patient index per dose pair and trailing run length to reproduce
   `CTBOO_Selector::InitializeFromCurrentTreatments`.
3. **Exact `MakeFinalDecision` eligibility (`final_scope="native"`):** After
   complete follow-up (`max_outcome_time`), `U2OET.exe` retains the interim
   no-skip envelope `[0..min(max_tried_1+1, M1-1)] x [0..min(max_tried_2+1, M2-1)]`
   without restricting to `treated > 0` and picks the highest posterior mean
   utility among acceptable pairs.
4. **Acceptability profiles (`safe` vs `legacy_1_8`):** `u2oet_native_acceptability`
   exposes both `"safe"` (pure posterior equations (6)-(7) + no-skip envelope)
   and `"legacy_1_8"` (verified `U2OET.exe` v1.8 observed-event gates, lower-dose
   toxicity propagation, downward inefficacy propagation, optional `-3`/`-4`
   utility filters, and lowest-dose `D(1,1)` restoration when `total_bad_tox < 3`).
5. **Section 4.3 histogram conventions:** Live `PiE_PiT_U_D5_P60.txt` confirmed
   that `U2OET.exe` rounds to nearest integer clamped to `0..99` and zero-pads
   `PE`/`PT` to 4 levels; Python's `u2oet_posterior_histograms` retains the
   guide's lower-edge `[0,1),...,[99,100]` binning over exact configured levels.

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
- Supports both fixed `CohortSize` and unequal split cohort sizes
  `(CohortSize_First, CohortSize_NewDose, CohortSize_OldDose)` via the verified
  native state replay, plus `final_scope="native"` (alongside `"acceptable"` and
  `"tried"`) for PDS/CMI/PDS+CMI models using either auto-mapped native priors
  or explicit Python-ordered prior overrides.

## Saved JSON and self-contained HTML study reports

`u2oet_study_report_json(study, ...)` and `u2oet_study_report_html(study, ...)`
assemble a captured-input study report combining configuration, patient
accounting, optional posterior and assignment decisions, multi-batch or
replicate OC summaries, and section 4.3 histogram inventories. Reports record
the verified `U2OET.exe` v1.8 contract provenance while keeping
`native_rng_or_report_byte_identity: false` and `clinical_validation: false`
explicit.

See [`examples/u2oet_desktop_study.py`](../examples/u2oet_desktop_study.py) for
a self-contained runnable workflow.
