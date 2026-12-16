# Per-application continuation checkpoint — October 12, 2026

Catalog membership was rechecked against both official API lists: 80 desktop +
58 online entries, with identical response hashes to the preserved inventory.
No entry was added or dropped. See [membership evidence](catalog-membership-2026-10-12.json).

Current counts are **125 implemented / 9 partial / 4 pending**. Following the
desktop promotions of ARAND (#62), PRT (#69), UAROET (#92), CRM81/132, and
ToxFinder (#14), the partial additions of ComPAS (#140) and BLESS (#149), and
the workflow completion wave for KeyboardComb (#121), U-BOIN (#142), BFMonitor
(#143), rBOP2 (#150), and CondiS (#157), the `v0.2.0` reconciliation promotes
17 additional entries: 11 newly recovered from official binaries, archives, and
live MD Anderson Shiny probes—PerfectMatch (#7), bCRM (#15), BCSTTE (#66),
U2OET (#77), CiBolus (#86), BOINComb (#128), iBOIN (#145), BOIN12 (#148),
TITE-BOIN12 (#152), MERIT (#160), and 1+2+3 (#172)—and 6 public/valid-scope
completions whose upstream paper/package defects or private server defaults are
explicitly excluded—Proportional density (#78), TITE-BOIN (#129), BMA-CRM
(#133), BaCIS (#153), BayesESS (#154), and SurvivalContour (#166). It also
records the 2026-12-16 live BARPO V2.0.3.0 confirmation (#130 stays partial).
It does not re-certify every historical numerical reference or installed
example; each validation manifest identifies exactly which checks were rerun.

“Implemented” means the cataloged recovered workflow, subject to its guide’s
numerical and compatibility limits. It does not mean native GUI/RNG/file identity,
clinical validity, or an unrestricted license. “Partial” entries below retain the specific statistical, source-contract or
workflow gaps listed in their rows. License scope is tracked separately in the
[community licensing path](community-license-path-2026-10-12.md).

| ID | Application | Status | Remaining boundary / evidence |
| ---: | --- | --- | --- |
| 2 | EffTox | implemented | Current 5.2.3 saved-prior/calibration, bounded pending conduct, patient edits/deletion, simulation and reports are integrated. Source references total 738 cases, including 81 complete native posterior-integrand cases; negative-slope summary inconsistency is an explicit legacy option. All-scenario/batch, original saved-file and qualified precision acceptance are complete; [declared current-binary scope](efftox-current-scope-2026-10-12.md). Historical trinary/legacy scopes remain separate. [Current contracts](efftox-current-workflow-contracts-2026-10-12.md); [recovered fitter](../docs/efftox-native-contour.md); [trinary audit](efftox-trinary-calibration-audit.md). |
| 3 | Multc99 | implemented | Declared recovered workflow implemented; [Catalog](../src/mdanderson_stats/catalog.json) retains scope and compatibility limits. |
| 6 | ParameterSolver | implemented | Declared recovered workflow implemented; [Guide](../docs/parameter-solver.md) retains scope and compatibility limits. |
| 7 | PerfectMatch | implemented | Core PDNN model (2003 equations 1–5, quantile normalization, five-quantile profiles, array-mean-500 scaling, L-BFGS-B fitting, Pearson correlations) and official PerfectMatch 2.1 (`PerfectMatchv2.1.zip`) native file parsers (`PDNN-energy-parameter_*.txt`, `*_probe_tab`, `Gene-info-*.txt`, version-3 text `.CEL`), `.pdn` QC (`err_T`, `corr`, `P_size`, `crossPM`, `avg_Affynity`), `PDNN.log` fitness, and §1.3 fold-change formula (`perfectmatch_files.py`) are complete; binary `.CEL`/`.binCEL` and Windows GUI displays remain outside Python scope. [PerfectMatch guide](../docs/perfectmatch.md); [quantile profile](../docs/perfectmatch-quantile-profile.md); [source records](../docs/perfectmatch-sources.json) |
| 9 | Inequality Calculator | implemented | Declared recovered workflow implemented; [Guide](../docs/inequality-calculator.md) retains scope and compatibility limits. |
| 10 | Predictive Probabilities | implemented | Declared recovered workflow implemented; [Guide](../docs/predictive-binary.md) retains scope and compatibility limits. |
| 12 | Multc Lean | implemented | Declared recovered workflow implemented; [Catalog](../src/mdanderson_stats/catalog.json) retains scope and compatibility limits. |
| 14 | ToxFinder | implemented | Physician-input calibration, TMML, native allocation, patient CSV edit/reopen, simulation and diagnostic reports are complete under explicit profiles. Final refit is the study default; legacy final posterior is opt-in. [Scope/evidence](toxfinder-saved-study-2026-10-12.md); [guide](../docs/toxfinder-saved-study.md). |
| 15 | bCRM | implemented | Single-outcome CRM, Goodman (1995) presets, JSON/HTML study reports (`bcrm_simulation.py`), and Wine-verified `bCRMmodel.exe` v0.1.4 (bCRM 1.1.3) bivariate `Beta1`/`Beta2` model, `Psi`/`s.d.Psi` summary, empirical extreme-dose futility, native extreme-dose allocation, two-stage MTD→MED control, and post-trial 4PL Hill MLE/MH estimation (`bcrm_bivariate.py`) are complete; deterministic quadrature replaces native MCMC without claiming RNG parity. [bCRM guide](../docs/bcrm.md); [source records](../docs/bcrm-sources.json) |
| 16 | ACCFLF | implemented | Declared recovered workflow implemented; [Guide](../docs/accflf.md) retains scope and compatibility limits. |
| 18 | SYNERGY | partial | All four original parametric models, semiparametric surface/departure plots (`synergy_surface_plot.py`), and combined JSON/HTML study reports (`synergy_study.py`) are available. The semiparametric wild-bootstrap pointwise CI centering/denominator convention remains unresolved. [parametric audit](synergy-parametric-audit.md); [bootstrap audit](synergy-wild-bootstrap-audit.md) |
| 19 | MULTINOMPOW | implemented | Declared recovered workflow implemented; [Guide](../docs/multinomial-power.md) retains scope and compatibility limits. |
| 20 | TDTASP | implemented | Declared recovered workflow implemented; [Guide](../docs/tdtasp.md) retains scope and compatibility limits. |
| 21 | CDFLIB90 | implemented | Declared recovered workflow implemented; [Guide](../docs/cdflib90.md) retains scope and compatibility limits. |
| 22 | ONESAMPLE | implemented | Declared recovered workflow implemented; [Guide](../docs/onesample.md) retains scope and compatibility limits. |
| 23 | STATTAB | implemented | Declared recovered workflow implemented; [Guide](../docs/stattab-research.md) retains scope and compatibility limits. |
| 24 | KSBIN2 | implemented | Declared recovered workflow implemented; [Guide](../docs/ksbin2.md) retains scope and compatibility limits. |
| 25 | KSBIN1 | implemented | Declared recovered workflow implemented; [Guide](../docs/ksbin1.md) retains scope and compatibility limits. |
| 26 | SPPCR | implemented | Declared recovered workflow implemented; [Guide](../docs/sppcr-research.md) retains scope and compatibility limits. |
| 27 | RANDLIB | implemented | Declared recovered workflow implemented; [Guide](../docs/randlib.md) retains scope and compatibility limits. |
| 28 | EXPSURV | implemented | Declared recovered workflow implemented; [Guide](../docs/expsurv.md) retains scope and compatibility limits. |
| 29 | RANLIST | implemented | Declared recovered workflow implemented; [Guide](../docs/ranlist.md) retains scope and compatibility limits. |
| 30 | CTA | implemented | Declared recovered workflow implemented; [Guide](../docs/cta.md) retains scope and compatibility limits. |
| 31 | DRDIST | implemented | Declared recovered workflow implemented; [Guide](../docs/drdist.md) retains scope and compatibility limits. |
| 32 | EVENTCHART | implemented | Declared recovered workflow implemented; [Guide](../docs/eventchart.md) retains scope and compatibility limits. |
| 33 | ASYPOW | implemented | Declared recovered workflow implemented; [Guide](../docs/asypow.md) retains scope and compatibility limits. |
| 35 | BERDS | implemented | Declared recovered workflow implemented; [Guide](../docs/berds.md) retains scope and compatibility limits. |
| 36 | BLIP | implemented | Declared recovered workflow implemented; [Guide](../docs/blip.md) retains scope and compatibility limits. |
| 38 | CID2BP | implemented | Declared recovered workflow implemented; [Guide](../docs/cid2bp.md) retains scope and compatibility limits. |
| 39 | CUMINC | implemented | Declared recovered workflow implemented; [Guide](../docs/cuminc.md) retains scope and compatibility limits. |
| 40 | CUMNOR | implemented | Declared recovered workflow implemented; [Guide](../docs/numerical-methods.md) retains scope and compatibility limits. |
| 41 | STPLAN | implemented | Declared recovered workflow implemented; [Guide](../docs/stplan.md) retains scope and compatibility limits. |
| 42 | EXTSIG | implemented | Declared recovered workflow implemented; [Guide](../docs/extsig.md) retains scope and compatibility limits. |
| 43 | FLECS90 | implemented | Declared recovered workflow implemented; [Catalog](../src/mdanderson_stats/catalog.json) retains scope and compatibility limits. |
| 44 | GOFCHI | implemented | Declared recovered workflow implemented; [Guide](../docs/numerical-methods.md) retains scope and compatibility limits. |
| 46 | INVMF | implemented | Declared recovered workflow implemented; [Guide](../docs/numerical-methods.md) retains scope and compatibility limits. |
| 47 | KSB1CI | implemented | Declared recovered workflow implemented; [Guide](../docs/ksb1ci.md) retains scope and compatibility limits. |
| 48 | KWRANGE | implemented | Declared recovered workflow implemented; [Guide](../docs/range-tests.md) retains scope and compatibility limits. |
| 49 | MUHAZ | implemented | Declared recovered workflow implemented; [Guide](../docs/muhaz.md) retains scope and compatibility limits. |
| 50 | MULTI | implemented | Declared recovered workflow implemented; [Guide](../docs/multi-session.md) retains scope and compatibility limits. |
| 53 | RANGE2 | implemented | Declared recovered workflow implemented; [Guide](../docs/range-tests.md) retains scope and compatibility limits. |
| 54 | SEQBIN | implemented | Declared recovered workflow implemented; [Guide](../docs/seqbin-coverage.md) retains scope and compatibility limits. |
| 55 | SINGLE | implemented | Declared recovered workflow implemented; [Guide](../docs/single-coverage.md) retains scope and compatibility limits. |
| 56 | SOGS | implemented | Declared recovered workflow implemented; [Guide](../docs/sogs.md) retains scope and compatibility limits. |
| 57 | SORTF90 | implemented | Declared recovered workflow implemented; [Guide](../docs/sortf90.md) retains scope and compatibility limits. |
| 58 | STUKEL | implemented | Declared recovered workflow implemented; [Guide](../docs/stukel.md) retains scope and compatibility limits. |
| 59 | SURVAN | implemented | Declared recovered workflow implemented; [Guide](../docs/survan.md) retains scope and compatibility limits. |
| 60 | TRAX | implemented | Declared recovered workflow implemented; [Guide](../docs/trax.md) retains scope and compatibility limits. |
| 61 | WINDOWS | implemented | Declared recovered workflow implemented; [Guide](../docs/windows.md) retains scope and compatibility limits. |
| 62 | Adaptive Randomization | implemented | Guide-defined Binary/TTE simulation, original simulation XML/Python studies, native monitoring/stopping, independently seeded scenarios and all required per-arm reports are complete. Original RNG identity, GUI styling and latent clinical-history conduct are explicit boundaries. [Scope/evidence crosswalk](arand-simulation-scope-2026-10-12.md); [native workflow](../docs/arand-native-workflow.md); [integration checkpoint](arand-native-integration-2026-10-12.md) |
| 63 | TTEConduct | implemented | Declared recovered workflow implemented; [Guide](../docs/tteconduct.md) retains scope and compatibility limits. |
| 64 | CONFINT | implemented | Declared recovered workflow implemented; [Guide](../docs/confint.md) retains scope and compatibility limits. |
| 65 | CI of Interaction Index | implemented | Declared recovered workflow implemented; [Catalog](../src/mdanderson_stats/catalog.json) retains scope and compatibility limits. |
| 66 | Bayesian Chi Square TTE fit | implemented | Exact-prior complete and rounded interval-likelihood fitting across all seven families, sorted JSON/HTML comparison reports (`bcstte_report.py`), and Wine-verified `BCSTTE.exe` v1.0 right-censored randomized CDF diagnostics, seven-family MLE/Laplace posteriors, `Beta(5, 5)` fallback draws, fixed-quantile Rychlik bounds, and BIC/DIC (`bcstte_native.py`) are complete. [Bayesian chi-square guide](../docs/bayesian-chi-square.md); [rounded-time guide](../docs/rounded-tte-bayesian-gof.md) |
| 67 | ANOVA DDP | implemented | Declared recovered workflow implemented; [Guide](../docs/anovaddp.md) retains scope and compatibility limits. |
| 69 | PRT | implemented | Original saved conduct/simulation settings, separate paper/native controllers, generated calendar, numerical holds, saved replay and unconditional batch reports are integrated. 21 native fixture files, 72 composed enrollment steps and qualified real posterior trials support the [scope crosswalk](prt-simulation-complete-checkpoint-2026-10-12.md). Native RNG/GUI identity and clinical validity are separate claims. |
| 70 | WFMM | partial | Validated initialization, conditional sampling, PCA/named extended transforms, bounded 2D/3D, thinning, explicit optional pi/tau hyperpriors, numerical file interchange, and saved reports/prediction are integrated. Interval/reduced boundaries, rectangular spatial pass filtering and imputed-data likelihood contracts remain open. Native initialization/report failures and integer defects are qualified separately. [remaining gates](wfmm-remaining-gates-2026-10-12.md); [study guide](../docs/wfmm-studies.md); [file guide](../docs/wfmm-files.md) |
| 72 | Toxicity Probability Intervals | implemented | Current version 2.1 monitoring and all-scenario simulation/report workflow is integrated with bounded XLSM/JSON input, paper-default and explicit legacy controller/final ranking, native uniform replay and captured profile/seed. Original 2007 TPI tuning and informative-prior recalibration remain separate extension limits. [Acceptance](mtpi-desktop-complete-checkpoint-2026-10-12.md). |
| 74 | BP1CI | implemented | Declared recovered workflow implemented; [Guide](../docs/bp1ci.md) retains scope and compatibility limits. |
| 75 | Dose Schedule Finder | implemented | Current 2.2.0 guide-defined calibration, saved studies, actual-history conduct, generated low-grade simulation, all-scenario reports and distribution/trial-detail export are integrated. Safe and explicit legacy rules remain separate; independent posterior integration and native fixtures validate distinct claims. [Acceptance](dose-schedule-desktop-complete-checkpoint-2026-10-12.md); [guide](../docs/dose-schedule-desktop.md). |
| 77 | U2OET | implemented | Explicit PDS/CMI/hybrid/GAO models, fitting, calibration, trial workflows, desktop text bundle parsers, section 4.3 100-bin histograms, mergeable multi-batch OC jobs, JSON/HTML study reports (`u2oet_desktop_study.py`, `u2oet_report.py`), and Wine-verified `U2OET.exe` v1.8 prior-vector ordering across all 4 model types, split-cohort replay, `MakeFinalDecision` (`final_scope="native"`), and `safe`/`legacy_1_8` acceptability profiles are complete; native RNG/report byte identity and clinical validity remain explicit boundaries. [U2OET guide](../docs/u2oet.md); [GAO guide](../docs/u2oet-gao.md); [GAO trials](../docs/u2oet-gao-trials.md); [desktop study guide](../docs/u2oet-desktop-study.md); [source records](../docs/u2oet-sources.json) |
| 78 | Proportional density | implemented | Complete public/valid scope: density-ratio treatment-effect estimation, incidence and disease-conditional survival curves, goodness-of-fit statistic, failure-only and full-data bootstraps, and equal-censoring LR inference; unequal-censoring null calibration is explicitly excluded because no restricted-fit procedure was published or supplied in the archive. [Proportional density guide](../docs/proportional-density.md); [full-bootstrap audit](proportional-density-full-bootstrap-audit.md) |
| 80 | ESS Regresssion | implemented | Declared recovered workflow implemented; [Guide](../docs/regression-ess.md) retains scope and compatibility limits. |
| 81 | BMA CRM | implemented | Saved studies, explicit-date patient conduct, original cohort replay, simulation and captured reports are complete under independent inference. [Scope](crm-guide-scope-2026-10-12.md); [validation](crm-conduct-validation-2026-10-12.json). Native RNG/GUI identity and clinical validity are not claimed. |
| 82 | Response and Survival | implemented | Declared recovered workflow implemented; [Guide](../docs/response-survival.md) retains scope and compatibility limits. |
| 84 | Phase II Predictive Probability | implemented | Declared recovered workflow implemented; [Guide](../docs/phase2-predictive.md) retains scope and compatibility limits. |
| 85 | Parallel phase I and II design | implemented | Declared recovered workflow implemented; [Guide](../docs/parallel-phase12.md) retains scope and compatibility limits. |
| 86 | CiBolus | implemented | Mathematical model, supplied joint-truth simulation, IA tPA Table 1/2a/4 presets, prior calibration, sequential conduct, versioned JSON/HTML study reports (`cibolus_study.py`), and Wine-verified `CiBolus.exe` v1.1 (`CIBOLUS_V1.1.zip`) desktop bundle parsers, no-response-only `beta4` confirmation, 3-decimal native manuscript prior, and `safe`/`legacy_1_1` selector profiles are complete; v1.1 itself has no calendar/pending conduct or automatic variance search. [CiBolus guide](../docs/cibolus.md); [prior calibration](../docs/cibolus-calibration.md) |
| 87 | Misclib | implemented | Declared recovered workflow implemented; [Guide](../docs/misclib.md) retains scope and compatibility limits. |
| 89 | Bayes Factor TTE | implemented | Declared recovered workflow implemented; [Guide](../docs/bayes-factor-survival.md) retains scope and compatibility limits. |
| 90 | BlockARAND | implemented | Declared recovered workflow implemented; [Guide](../docs/blockarand.md) retains scope and compatibility limits. |
| 92 | UAROET | implemented | Current 1.8 saved study, calibration/ESS, continuous precision, explicit safe/legacy conduct, delayed calendar trials, compatible job aggregation and portable reports/histograms are complete within declared contracts. [Acceptance](uaroet-desktop-complete-checkpoint-2026-10-12.md); [guide](../docs/uaroet-desktop-study.md). |
| 94 | Bayes Factor Binary | implemented | Declared recovered workflow implemented; [Guide](../docs/bayes-factor-binary.md) retains scope and compatibility limits. |
| 95 | Pinnacle | implemented | Declared recovered workflow implemented; [Guide](../docs/pinnacle.md) retains scope and compatibility limits. |
| 96 | Beta Binomial Distribution Demo | implemented | Declared recovered workflow implemented; [Guide](../docs/beta-binomial-demo.md) retains scope and compatibility limits. |
| 97 | CATBUB Design | implemented | Declared recovered workflow implemented; [Guide](../docs/catbub.md) retains scope and compatibility limits. |
| 98 | One Arm Time to Event Simulator | implemented | Declared recovered workflow implemented; [Guide](../docs/one-arm-tte.md) retains scope and compatibility limits. |
| 99 | BOIN Design Desktop Program | implemented | Current 1.1.0 four-mode saved design, conduct, simulation/comparators, pending and score tables, STFT/WSTFT, standalone final analyses and captured-input bilingual methods/results are complete under documented safe/legacy profiles. Source compatibility, numerical identity and clinical validity remain separate. [Complete crosswalk/evidence](boin-desktop-complete-checkpoint-2026-10-12.md). |
| 100 | Bayesian Toxicity Monitoring | implemented | Declared recovered workflow implemented; [Guide](../docs/bayesian-monitoring.md) retains scope and compatibility limits. |
| 101 | Bayesian Update for a Beta-Binomial Distribution | implemented | Declared recovered workflow implemented; [Guide](../docs/beta-updating.md) retains scope and compatibility limits. |
| 102 | Bayesian Update for Two Beta-Binomial Distributions | implemented | Declared recovered workflow implemented; [Guide](../docs/beta-updating.md) retains scope and compatibility limits. |
| 103 | Bayesian Update for a Normal Distribution with Known and Unknown Variance | implemented | Declared recovered workflow implemented; [Guide](../docs/normal-updating.md) retains scope and compatibility limits. |
| 104 | Parameter Estimation for A Diagnostic Test | implemented | Declared recovered workflow implemented; [Guide](../docs/diagnostic-and-roc.md) retains scope and compatibility limits. |
| 105 | Varying Cut-Point and Parameter Estimation of the ROC Curve Analysis | implemented | Declared recovered workflow implemented; [Guide](../docs/diagnostic-and-roc.md) retains scope and compatibility limits. |
| 106 | Bayesian Hierarchical Model - Binomial Data | implemented | Declared recovered workflow implemented; [Guide](../docs/hierarchical-binomial.md) retains scope and compatibility limits. |
| 107 | Bayesian Hierarchical Model - Normal Data | implemented | Declared recovered workflow implemented; [Guide](../docs/hierarchical-normal.md) retains scope and compatibility limits. |
| 109 | Bayesian Efficacy Monitoring Via Posterior Probability | implemented | Declared recovered workflow implemented; [Guide](../docs/bayesian-monitoring.md) retains scope and compatibility limits. |
| 110 | Bayesian Efficacy Monitoring Via Predictive Probability | implemented | Declared recovered workflow implemented; [Guide](../docs/bayesian-monitoring.md) retains scope and compatibility limits. |
| 112 | BOP2: Bayesian Optimal Phase II Design with Simple and Complex Endpoints | implemented | Declared recovered workflow implemented; [Guide](../docs/bop2-binary.md) retains scope and compatibility limits. |
| 113 | Simon's Two-Stage Design | implemented | Declared recovered workflow implemented; [Guide](../docs/simon-two-stage.md) retains scope and compatibility limits. |
| 114 | A Phase I/II Design to Identify Optimal Biological Dose for Molecularly Targeted Agents | implemented | Declared recovered workflow implemented; [Catalog](../src/mdanderson_stats/catalog.json) retains scope and compatibility limits. |
| 119 | Sample Size Calculation - Continuous Endpoint | implemented | Declared recovered workflow implemented; [Guide](../docs/continuous-sample-size.md) retains scope and compatibility limits. |
| 120 | Bayesian Optimal Interval (BOIN) Design for Phase I Clinical Trials | implemented | Declared recovered workflow implemented; [Guide](../docs/boin.md) retains scope and compatibility limits. |
| 121 | KeyboardComb: the Keyboard Design for Drug Combination Trials | implemented | All four live V1.2.3.0 calculation tabs (`key1` plus Pan et al. 2020 `key2`–`key4`), conduct/MTD selection snapshots, and bounded JSON/HTML protocol reports (`keyboard_combination_report.py`) are complete; contradictory paper-only `key5`, degenerate random-matrix generator, native `.docx` templates, and R RNG parity are explicit documented limits. [Keyboard combination guide](../docs/keyboard-combination.md); [protocol report guide](../docs/keyboard-combination-report.md); [source audit](../docs/keyboard-combination-source.md) |
| 127 | Keyboard: a novel Bayesian toxicity probability interval design for phase I clinical trial | implemented | Declared recovered workflow implemented; [Guide](../docs/keyboard.md) retains scope and compatibility limits. |
| 128 | Bayesian Optimal Interval Design (BOIN) for Drug Combination Trials | implemented | Standard/waterfall decisions, CRAN + BOINComb V2.6.4.0 accelerated titration (`titration_cap`, second-grade-2 stopping), 3+3 run-in (`target=0.25`), `bound_mtd` selection, base-R validated `(n, y)` desirability tables, and captured-input JSON/HTML protocol/OC reports (`boin_combination_report.py`) are complete; native Shiny Word/Chinese templates, R RNG parity, and waterfall titration caps/grade-2 stopping remain outside Python scope. [BOIN combination guide](../docs/boin-combination.md); [source guide](../docs/boin-combination-source.md); [titration guide](../docs/boin-combination-titration.md) |
| 129 | Time-to-event Bayesian Optimal Interval (TITE-BOIN) Design for Phase I Clinical Trials | implemented | Complete public/valid scope: conduct, timing, calendar simulation, Rolling Six comparison, optional `true_mtd` allocation/overdose summaries (`TITEBOINMTDSummary`), and saved protocol reports; the paper's unspecified continuous-accrual regret evaluation timing is explicitly excluded. [TITE-BOIN guide](../docs/tite-boin.md); [protocol report](../docs/tite-boin-protocol-report.md); [report crosswalk](tite-boin-protocol-report-audit.md) |
| 130 | Bayesian Adaptive Randomization and Efficacy Monitoring with Posterior Probability | partial | Live BARPO V2.0.3.0 interface confirmed on 2026-12-16; DBCD desired-target vector construction remains unexposed server logic, and simultaneous-floor parity and reporting remain unresolved. [BARPO guide](../docs/barpo.md); [trial guide](../docs/barpo-trials.md); [source guide](../docs/barpo-source.md) |
| 132 | CRM Suite | implemented | Saved studies, explicit-date patient conduct, original cohort replay, simulation and captured reports are complete under independent inference. [Scope](crm-guide-scope-2026-10-12.md); [validation](crm-conduct-validation-2026-10-12.json). Native RNG/GUI identity and clinical validity are not claimed. |
| 133 | Bayesian Model Averaging Continuous Reassessment Method | implemented | Complete public/valid scope: BMA-CRM/power-model quadrature, source-backed indifference-interval skeleton generation (`dfcrm::getprior` parity), nonequivalence `Q` with explicit intercept option, two-stage skeleton calibration with JSON/HTML reports, Yin & Yuan (2009 JASA) one-level conduct (`bmacrm_calibration.py`), and Bayesian model selection/Occam's window; unexposed online Shiny server defaults (`prior_sd`, intercept choice, RNG) remain explicit boundaries. [BMA-CRM guide](../docs/bmacrm.md); [calibration guide](../docs/bmacrm-calibration.md); [CRM model-selection guide](../docs/crm-model-selection.md); [source records](../docs/bmacrm-sources.json) |
| 134 | TOP: Time-to-Event Bayesian Optimal Phase II Trial Design | implemented | Declared recovered workflow implemented; [Guide](../docs/top-endpoints.md) retains scope and compatibility limits. |
| 135 | Time-to-Event Keyboard Design for Phase I Clinical Trials | implemented | Declared recovered workflow implemented; [Guide](../docs/tite-keyboard.md) retains scope and compatibility limits. |
| 137 | Platform Design of Bayesian Adaptive Randomization with Posterior Probability | partial | Complete-outcome platform conduct is covered, but no sufficiently complete delayed-response controller contract was found. [BARPO trials](../docs/plbarpo-trials.md); [BARPO control](../docs/plbarpo-control.md) |
| 138 | Sample Size Calculation - Time-to-event Endpoint | implemented | Declared recovered workflow implemented; [Guide](../docs/survival-sample-size.md) retains scope and compatibility limits. |
| 139 | Sample Size Calculation - Binary Endpoint | implemented | Declared recovered workflow implemented; [Guide](../docs/binary-sample-size.md) retains scope and compatibility limits. |
| 140 | A Bayesian Phase II Platform Trial Design for Drug Combinations | partial | Recovered five-model hierarchy (ComPAS), explicit groups/model priors, evidence/MAP inference, strict decisions, numerical holds and saved reports. Original defaults and dynamic platform retention/replacement/final/allocation contracts remain unresolved. [Guide](../docs/compas.md); [source and scope](compas-published-core-2026-10-12.md). |
| 141 | Bayesian Phase 2 Design with Delayed Outcomes | partial | Native priors, sampler, calibration and continuous-monitoring rules are unknown. [Phase2Delay guide](../docs/phase2delay.md) |
| 142 | Find optimal biological dose (OBD) for targeted and immune therapies | implemented | Joint Dirichlet utility, two-stage conduct, accelerated titration, recovered PMC7927960 §2.5 scaled-logistic delayed-efficacy prediction and exact Student-t immune admissibility (`uboin_imputation.py`), multiple-imputation evaluation, and captured-input JSON/HTML protocol reports (`uboin_report.py`) are complete; native Shiny templates/RNG and under-development categorical controls remain documented limits. [U-BOIN guide](../docs/uboin.md); [imputation guide](../docs/uboin-multiple-imputation.md) |
| 143 | Single arm phase II monitoring using Bayes factor with iMOM prior for binary outcome | implemented | Recovered PMC9308506 §3.4 Morita ESS and shape calibration (`bfmonitor_calibration.py`, reproducing Zhou et al. 2021 Table 1), inclusive iMOM monitoring, audited one-sided final-decision conventions, and saved JSON/CSV/HTML protocol reports (`bfmonitor_report.py`) are complete; live Shiny `k=1.25` rounding rule and Word/Excel/PDF templates remain documented limits. [BFMonitor guide](../docs/bfmonitor.md) |
| 144 | BOP2 Desktop - Bayesian Optimal Phase II Design | implemented | Declared recovered workflow implemented; [Catalog](../src/mdanderson_stats/catalog.json) retains scope and compatibility limits. |
| 145 | Bayesian Optimal Interval Design with Informative Prior (iBOIN) for Phase I Clinical Trials | implemented | Historical-prior boundaries, conduct, serial simulation, captured-input HTML/JSON reports, and live-verified V1.6.3.0 `Select MTD` defaults (`Beta(..., 0.05)` borrowing, inverse-posterior-variance PAVA weights, BOIN tie-breaking, `robust_prior` invariance, `boundMTD`, via `select_iboin_mtd` / `select_iboin_mtd_native`) are complete with backwards-compatible explicit legacy options. [iBOIN guide](../docs/iboin.md); [saved reports](../docs/iboin-report.md); [final selection and simulation](../docs/iboin-final-simulation.md); [selection audit](iboin-selection-audit.md) |
| 146 | Bayesian Survival Function Posterior Estimates | pending | Fitted oropharyngeal regression/posterior, prediction and uncertainty model. [Evidence](source-recovery-2026-10-10.md#six-pending-software-contracts). |
| 147 | aPCoA: Covariate Adjusted Principal Coordinates Analysis | implemented | Declared recovered workflow implemented; [Guide](../docs/apcoa.md) retains scope and compatibility limits. |
| 148 | BOIN12: Bayesian Optimal Interval Phase I/II Trial Design for Utility-Based Dose Finding | implemented | Single-/two-stage conduct, utility desirability and explicit-policy nonadditive four-cell tables (`rank_desirability_joint`), saved reports, and live-verified V2.2.0.0 3+3 run-in (`toxicity_limit == 0.25`, with documented `Trial Conduct` UI quirk) are complete; under-development multilevel endpoints and native nonadditive UI formatting remain outside Python scope. [BOIN12 guide](../docs/boin12.md); [saved reports](../docs/boin12-report.md); [two-stage conduct](../docs/boin12-two-stage.md); [two-stage audit](boin12-two-stage-audit.md) |
| 149 | Predicting survival for patients with malignant pleural effusions using the BLESS models | partial | Four published rounded BLESS models, exact seven-day grid, saved inputs and audited reports. Deployed daily baseline, full-precision fit and additional uncertainty contracts remain unknown. [Guide](../docs/bless.md); [recovery](bless-published-recovery-2026-10-12.md). |
| 150 | Two-arm BOP2: Bayesian Optimal Phase II two-arm Design | implemented | Recovered from official Figshare `rBOP2_v1.1.1.0` (`10.6084/m9.figshare.19329384`): all four active endpoints (binary efficacy/toxicity, co-primary efficacy, efficacy-toxicity), exact integer allocation-ratio look splitting, automatic parametric `(lambda, gamma)` calibration, exact DP/MC operating characteristics, and captured-input JSON/HTML reports (`rbop2_parametric.py`, `rbop2_paired.py`, `rbop2_report.py`), base-R validated. [Binary guide](../docs/rbop2-binary.md); [calibration guide](../docs/rbop2-calibration.md); [paired guide](../docs/rbop2-paired.md); [source audit](../docs/rbop2-binary-source.md) |
| 151 | IPDfromKM: Reconstruct Individual Patient Data (IPD) From Kaplan-Meier Survival Curve | implemented | Declared recovered workflow implemented; [Guide](../docs/ipdfromkm.md) retains scope and compatibility limits. |
| 152 | TITE-BOIN12: extension of BOIN12 for late-onset toxicity and efficacy | implemented | AL/BDA conduct, calendar replay, OC simulation, captured-input JSON/HTML reports (`tite_boin12_report.py`), and live-verified V1.4.3.0 Day-315 cross-check (confirming AL de-escalation agreement and exposing both `pending_imputation="conditional"` and live-app `"unconditional"`) are complete; under-development categorical endpoints remain outside Python scope. [TITE-BOIN12 guide](../docs/tite-boin12.md); [BDA guide](../docs/tite-boin12-bda.md); [calendar guide](../docs/tite-boin12-calendar.md) |
| 153 | Bayesian hierarchical classification and information sharing for clinical trials with subgroups and binary outcomes | implemented | Complete public/valid scope: deterministic classification, hierarchical borrowing, ESS with corrected zero-response root selection, DIC, `BaCIS_InputTemplate.csv` study/JSON/CSV/HTML workflow (`bacis_study.py`), Stage-2 posterior plots (`bacis_stage2_plot.py`), and explicit-cutoff OC simulation; upstream paper/package fixed-cutoff OC conflict is documented and automatic cutoff fabrication is explicitly excluded. [BaCIS guide](../docs/bacis.md); [plots](../docs/bacis-plot.md); [simulation guide](../docs/bacis-simulation.md) |
| 154 | Bayesian Effective Sample Size Calculator | implemented | Complete public/valid scope: seven conjugate families, normal/logistic regression ESS, analytic censored-exponential survival ESS, CRM/TITE-CRM prior ESS, and immutable `BayesESSStudy` JSON/HTML reports with 2D/3D prior-sensitivity surfaces (`bayes_ess_study.py`); unknown-mean variance ESS is explicitly excluded due to upstream Hessian-sign, prior-df, and scale conflicts. [Conjugate ESS guide](../docs/conjugate-ess.md); [regression ESS](../docs/regression-ess.md); [survival ESS](../docs/survival-ess.md); [CRM prior ESS](../docs/crm-prior-ess.md); [TITE-CRM prior ESS](../docs/tite-crm-prior-ess.md); [variance ESS audit](normal-variance-ess-audit.md) |
| 156 | BOP2 design with decision making on dual criteria | implemented | Declared recovered workflow implemented; [Catalog](../src/mdanderson_stats/catalog.json) retains scope and compatibility limits. |
| 157 | CondiS: Imputation of Censored Lifetimes for Machine Learning-Based Survival Analysis | implemented | Base imputation, all eight CondiS-X learners, survival comparison, versioned JSON/CSV/HTML saved studies, and leakage-free covariate-only downstream survival prediction/evaluation (`condis_study.py`, explicitly correcting `introduction.Rmd` leakage defects) are complete; uninspected Shiny UI layouts/downloads remain documented limits. [CondiS guide](../docs/condis.md); [saved study guide](../docs/condis-study.md); [workflow audit](condis-workflow-audit.md) |
| 158 | Bayesian Cluster Hierarchical Model for Subgroup Borrowing | implemented | Declared recovered workflow implemented; [Guide](../docs/bchm.md) retains scope and compatibility limits. |
| 159 | EasyCellType: Automatic annotation tool designed for Sing-cell RNA sequencing data | implemented | Declared recovered workflow implemented; [Catalog](../src/mdanderson_stats/catalog.json) retains scope and compatibility limits. |
| 160 | MERIT: Multiple-dose Randomized Phase II Trial Design for Dose Optimization and Sample Size Determination | implemented | Fixed/interim design, sample-size/boundary search, captured-input JSON/HTML protocol/scenario reports (`merit_report.py`), and live-verified V1.1.3.0 `math.ceil(n * fraction)` interim-look rounding (`merit_interim_looks`) and sample-size-weighted PAVA stopped-arm pooling (`merit_weighted_isotonic_counts`, `stopped_arm_pooling="weighted_pava"`, with backwards-compatible `"exclude"`) are complete; native RNG parity and Word/Excel templates remain outside Python scope. [MERIT guide](../docs/merit.md); [interim search](../docs/merit-interim-search.md); [interim audit](merit-interim-search-audit.md) |
| 161 | Risk of CNS Metastasis in Clinically Localized Melanoma | pending | Exact competing-risk model and baseline functions. [Evidence](source-recovery-2026-10-10.md#six-pending-software-contracts). |
| 162 | Backfill Bayesian Optimal Interval (BF-BOIN) Design for Phase I Clinical Trials | implemented | Declared recovered workflow implemented; [Guide](../docs/bf-boin.md) retains scope and compatibility limits. |
| 164 | Sample Size Determination for Decentralized Clinical Trials (DCTs) | implemented | Declared recovered workflow implemented; [Guide](../docs/dct-normal.md) retains scope and compatibility limits. |
| 165 | Dose Optimization with Backfill and Adaptive Randomization (BARD) | implemented | Declared recovered workflow implemented; [Catalog](../src/mdanderson_stats/catalog.json) retains scope and compatibility limits. |
| 166 | SurvivalContour: Show Survival Prediction in Contour Plot | implemented | Complete public/valid scope: all 10 survival/competing-risk/forest/neural/interval families, unified `SurvivalContourStudy` dispatcher with native modal categorical defaults, marginal covariate histograms (`draw_histogram=True`), and JSON/HTML reports (`survival_contour_study.py`); unsupported interval-censored baseline confidence surfaces and iterative forest imputation remain explicitly excluded limits. [SurvivalContour guide](../docs/survival-contour.md); [forest rank splits](../docs/random-survival-forest-logrankscore.md); [Brier splits](../docs/random-survival-forest-brier.md); [source coverage audit](survival-contour-coverage-audit.md) |
| 168 | ROSE: randomized optimal selection design for dose optimization | implemented | Declared recovered workflow implemented; [Guide](../docs/rose.md) retains scope and compatibility limits. |
| 169 | K-COMPASS: Estimate systemic-therapy free survival following MDT for oligometastatic clear cell RCC | pending | Six-variable fit, transformations, Weibull intercept/shape and uncertainty. [Evidence](source-recovery-2026-10-10.md#six-pending-software-contracts). |
| 170 | MDS-DPSS: An Interactive Dynamic Prognostic Scoring System Tool for MDS | pending | Dynamic fitted score, calibration and output contract (ASH 2026 abstract `10.1182/blood-2026-3829` describes landmark SuperLearner at 0/6/12/18/24 months, fitted ensemble unpublished). [Source status](mds-dpss-source-status.md); [evidence](source-recovery-2026-10-10.md#six-pending-software-contracts). |
| 171 | MDS-HOPE: An interactive risk assessment tool for patients treated with HMA | partial | Cytogenetics handling, standardization and baseline are absent from recovered sources. [source status](mds-hope-source-status.md) |
| 172 | 1+2+3: to find the optimal biological dose for rare diseases | implemented | Live-verified V1.1.0.0 `Beta(1, 1)` efficacy prior, `n = 3` admissibility minimum across all generalized `1+a+b` schedules, `c_E in [0.7, 0.99]`, zero within-cohort staggering (`RareDisease123Design.native(...)`), batched correlated-endpoint simulation, and captured-input JSON/HTML protocol reports (`rare_disease_123_report.py`) are complete; native RNG parity and Word/PDF templates remain outside Python scope. [1+2+3 guide](../docs/rare-disease-123.md); [generalization audit](rare-disease-123-generalization-audit.md) |
| 173 | Calibration of Bayesian Success Criteria for Clinical Trials | implemented | Declared recovered workflow implemented; [Guide](../docs/success-calibration.md) retains scope and compatibility limits. |
| 174 | RMC-COMPASS: Renal Medullary Carcinoma - Clinical and Outcomes Model for Prognostic Assessment and Survival Stratification | partial | Rounded public coefficients support approximate point predictions and explicit rounding envelopes; peer-reviewed paper (`10.1016/j.euo.2026.10.006`) is currently publisher-gated so exact parameters, covariance, uncertainty, raw-input rules and output workflows remain unavailable. [Guide](../docs/rmc-compass.md); [live-model audit](rmc-compass-audit.md) |
| 175 | Posterior Predictive Design for Phase I Clinical Trials | implemented | Declared recovered workflow implemented; [Catalog](../src/mdanderson_stats/catalog.json) retains scope and compatibility limits. |

WFMM70 initialization update: bounded iterative MOM and explicit native EB are
implemented with independent original-executable references (166 MOM systems,
20 EB calls); 4 proposal and 4 bound matrices resolve native scaling/fallbacks.
Default MOM uses complete trace equations and absolute convergence. Legacy
profile retains omitted residual-column cross terms, zero-component omission
and signed stopping. Native EB reports signed stops separately from convergence.
Automatic conditional optimization/bounds, transforms and complete saved
MCMC/postprocessing/prediction integration remain open. Entry 70 stays partial.

WFMM70: automatic initializer integration now closes MOM→shrinkage→conditional
covariance fit→final shrinkage→prior/proposal handoff, with explicit quality holds.
Nine original full initializations and analytic covariance optima validate the
composition; native Brent rounding is not claimed. Next contracts remain native
frozen-component sampling, PCA/hybrid/remaining transforms and saved full studies,
postprocessing/prediction/reports. Status remains partial.

WFMM70 conditional sampling: zero proposal scales can now be frozen explicitly
with proposal-count diagnostics; the default still rejects zeros. Four original
WFMM2 cases verify unchanged floor components, while independent conditional
posterior tests check the Python sampler. Native RNG/full-chain equivalence is
not claimed. See wfmm-frozen-sampling-checkpoint-2026-10-12.md. Status stays partial.

WFMM70 adds uncentered PCA/hybrid bases, source pass filtering before compression,
and versioned Python saved studies with qualified initialization, MCMC, curve/
covariance summaries and population prediction reports. Native boundaries,
multidimensional transforms, original file/report interoperability and remaining
sampling/hyperparameter contracts are still open. Entry 70 stays partial.


WFMM70 extended 1D db1–db10 transforms now include periodic, zero and
endpoint-repeating reflection with original-length cropped synthesis, including
odd lengths. Sixty original WFMM1/3 impulse maps and independent reconstruction
checks document conventions and filter precision. Saved Python workflows compose
these pairs with selection, covariance and prediction summaries. See
wfmm-boundary-checkpoint-2026-10-12.md and its acceptance manifest. Status remains partial.


WFMM70 saved studies now compose contrasts, regional summaries, effect
probabilities, optional fitted-random/full covariance reports and existing/new
random-level prediction designs. Historical version-1 studies retain defaults.
76,760 full tests / 368.02s, 628 focused and 656 fresh-wheel checks plus four
examples passed; see wfmm-reporting-validation-2026-10-12.json. The guide does
not advertise a native predicted-curve file, so that is not a promotion gate.
Native quantile/zero-SD defects and an unresolved conditional-U variance
discrepancy are documented in wfmm-report-edges-audit-2026-10-12.md. Remaining
advertised families/boundaries/dimensions and hyperparameter contracts keep
WFMM partial. No changes to notices, permissions or distribution restrictions.


WFMM70 named sym2–sym8 and coif1–coif5 extended 1D families now have 72
checksum-pinned native analysis/synthesis references, independently regenerated
filter facts, moment/orthogonality checks and short/deep reconstruction tests.
Native coif5 precision is explicitly bounded, not described as machine exact.
76,983 full tests / 471.17s, 851 focused and 879 installed-wheel checks plus four
examples pass; 777 production Python files, 1,604 test/fixture files and the
filter table stayed unchanged. See wfmm-family-validation-2026-10-12.json.
The prior conditional-U discrepancy is resolved: the native integer Abs
negligibility check skips normal draws for 472 of 640 conditional vectors.
The remaining innovations and covariance factor agree; Python retains correct
conditional sampling. See the revised wfmm-report-edges audit. WFMM remains
partial; interval/reduced boundaries, multidimensional transforms and remaining
hyperparameter/sampler contracts still need closure. Catalog remains 103/31/4.


WFMM70 bounded extended 2D/3D pyramids and rectangular 2D wavelets now compose
with saved studies, fitting, prediction and reports. 52 native analysis-only
references regenerate identically; independent reconstruction and spatial Haar
identities pass. Native initialization/report failures remain separately
qualified. 77,064 full tests / 485.98s, 932 focused and 960 installed-wheel checks
plus five examples passed; 778 production Python files, five data files and
1,606 test/fixture files stayed unchanged. See wfmm-spatial-validation-2026-10-12.json.
A separate 28-case native interval audit records inverse assertions or lossless
reconstruction discrepancies; two maps have subnormal replay differences. These
are not passing interval references. Public interval-wavelet paper recovery is
under way; the accessible NASA follow-up distinguishes scaling coefficients
from sampled values, requiring a convention audit. Interval/reduced boundaries,
spatial pass filtering and remaining hyperparameter/sampler controls remain open.
The guide's optional pi/tau updates, thinning and imputed Vstar need explicit
scope closure. Catalog remains 103 implemented / 31 partial / 4 pending.


WFMM70 thinning and pyramid spatial pass controls passed 77,132 full
tests / 464.43s, 1,000 focused checks and 1,028 fresh-wheel tests plus five
examples. Source/data/tests stayed unchanged. See `wfmm-controls-validation-2026-10-12.json`.
40 native pass configurations and the earlier 52 spatial maps regenerate
identically; rectangular nonzero pass flags still fail and remain rejected.
Thinning preserves dense-run subsequences and RNG consumption, including random
effects, and accounts for all transitions in work limits. A 16-case native
hyperprior audit exposes requested-variance/centering discrepancies; no flawed
conversion is copied.

Explicit optional WFMM partition-level pi/tau priors and Gibbs
updates passed 77,167 full tests / 490.23s, 1,035 focused checks and 1,063 fresh-wheel
checks, plus six installed examples. Frozen source/data/tests are unchanged.
See `wfmm-hyperprior-validation-2026-10-12.json` and `wfmm-hyperprior-checkpoint-2026-10-12.md`.
Independent enumeration/integration checks posterior inclusion and hyperparameter
means; zero-information checks recover prior marginals. Mode/variance calibration
is an explicitly independent policy, not native conversion identity. Saved studies
retain historical defaults and report pi/tau diagnostics.

WFMM numerical file interchange was validated with 77,187 full tests / 496.2s,
1,055 focused and 1,083 installed-wheel checks, plus six examples. See
`wfmm-files-validation-2026-10-12.json` and `wfmm-remaining-gates-2026-10-12.md`.
WFMM remains partial at a qualified interval/reduced/imputed-likelihood evidence
boundary.

Workflow completion wave reconciliation: KeyboardComb (#121), U-BOIN (#142),
BFMonitor (#143), rBOP2 (#150), and CondiS (#157) advance to **implemented**,
and fourteen partial entries (#15, #18, #66, #77, #86, #128, #129, #133, #148,
#152, #153, #154, #160, #166) add documented study, calibration, plotting, and
report workflows while keeping unrecovered upstream contracts explicit. Historical
checkpoint totals at that milestone were **108 implemented / 26 partial / 4 pending**.

`v0.2.0` binary, archive, and live-probe reconciliation (December 16, 2026):
seventeen additional entries advance from **partial** to **implemented**—eleven
via official archive inspection, Wine reference execution, or live MD Anderson
Shiny probing (#7 PerfectMatch, #15 bCRM, #66 BCSTTE, #77 U2OET, #86 CiBolus,
#128 BOINComb, #145 iBOIN, #148 BOIN12, #152 TITE-BOIN12, #160 MERIT, and #172
1+2+3) and six via Group A public/valid-scope completion with upstream
paper/package defects or unexposed server defaults explicitly excluded (#78
Proportional density, #129 TITE-BOIN, #133 BMA-CRM, #153 BaCIS, #154 BayesESS,
and #166 SurvivalContour). Live BARPO V2.0.3.0 interface confirmation is
recorded for #130, which remains partial alongside #18, #70, #137, #140, #141,
#149, #171, and #174; four entries remain pending (#146, #161, #169, #170).
Current catalog totals are **125 implemented / 9 partial / 4 pending**.
