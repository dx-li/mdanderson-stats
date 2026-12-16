"""Calibrate iMOM priors via Morita (2008) ESS and generate a BFMonitor protocol report."""

from mdanderson_stats.bfmonitor_calibration import calibrate_imom_shape, imom_morita_ess
from mdanderson_stats.bfmonitor_report import (
    BFMonitorStudy,
    bfmonitor_report,
    read_bfmonitor_study,
    read_bfmonitor_study_from_html,
)
from mdanderson_stats.imom_prior import IMOMBinaryPrior

# 1. Zhou, Lin, & Lee (2021) Table 1 benchmarks (reference_ess=1e-4, 0.01 rounding):
cal_ess5 = calibrate_imom_shape(0.2, 0.4, target_ess=5.0, rounding="nearest_0.01")
cal_ess20 = calibrate_imom_shape(0.2, 0.4, target_ess=20.0, rounding="nearest_0.01")
print(
    f"ESS=5  (Table 1): exact k={cal_ess5.exact_shape:.6f} -> "
    f"k={cal_ess5.shape:.2f}, nu={cal_ess5.nu:.2f}, tau={cal_ess5.tau:.4f}, "
    f"mean={cal_ess5.prior_mean:.4f}, achieved ESS={cal_ess5.ess:.4f}"
)
print(
    f"ESS=20 (Table 1): exact k={cal_ess20.exact_shape:.6f} -> "
    f"k={cal_ess20.shape:.2f}, nu={cal_ess20.nu:.2f}, tau={cal_ess20.tau:.4f}, "
    f"mean={cal_ess20.prior_mean:.4f}, achieved ESS={cal_ess20.ess:.4f}"
)

# Live Shiny app V2.0.1.0 displays k=1.25 at ESS=5 (unverified native convention).
live_ess = imom_morita_ess(IMOMBinaryPrior(0.2, 0.4, 1.25))
print(
    f"Live app display k=1.25: achieved Morita ESS={live_ess.ess:.4f}, tau={live_ess.prior.tau:.4f}"
)

# 2. Captured-input superiority-only study (matching BFMonitor Guide Figures 2-4):
study = BFMonitorStudy(
    max_subjects=50,
    null_rate=0.2,
    alternative_mode=0.4,
    purpose="superiority_only",
    superiority_bf_cutoff=9.0,
    min_subjects=10,
    cohort_size=5,
    target_ess=5.0,
    shape_rounding="nearest_0.01",
    strict_thresholds=False,
    scenarios=(0.2, 0.3, 0.4),
    n_trials=1000,
    seed=2026,
)
assert read_bfmonitor_study(study.to_json()) == study

report = bfmonitor_report(study)
html = report.to_html()
assert read_bfmonitor_study_from_html(html) == study

print("\nStopping boundaries (CSV):")
print(report.boundary_csv().strip())

print("\nExact operating characteristics (superiority_only):")
for s in report.scenario_summaries:
    print(
        f"  p={s.true_rate:.2f}: P(claim efficacy)={s.exact_final_efficacy_claim:.4f}, "
        f"E[N]={s.exact_expected_sample_size:.2f}, Q={s.exact_sample_size_quantiles}"
    )

# 3. One-sided futility-only reporting policies (three_outcome vs complement_efficacy):
fut_three = BFMonitorStudy(
    max_subjects=50,
    null_rate=0.2,
    alternative_mode=0.4,
    purpose="futility_only",
    futility_bf_cutoff=9.0,
    min_subjects=10,
    cohort_size=5,
    target_ess=5.0,
    shape_rounding="nearest_0.01",
    final_decision_policy="three_outcome",
    scenarios=(0.2, 0.4),
    n_trials=500,
    seed=2026,
).run()
fut_comp = BFMonitorStudy(
    max_subjects=50,
    null_rate=0.2,
    alternative_mode=0.4,
    purpose="futility_only",
    futility_bf_cutoff=9.0,
    min_subjects=10,
    cohort_size=5,
    target_ess=5.0,
    shape_rounding="nearest_0.01",
    final_decision_policy="complement_efficacy",
    scenarios=(0.2, 0.4),
    n_trials=500,
    seed=2026,
).run()
print("\nFutility-only final-decision comparison at p=0.4:")
print(
    f"  three_outcome:       P(fut)={fut_three.scenario_summaries[1].exact_futility:.4f}, "
    f"P(inc)={fut_three.scenario_summaries[1].exact_inconclusive:.4f}, "
    f"P(final efficacy)={fut_three.scenario_summaries[1].exact_final_efficacy_claim:.4f}"
)
print(
    f"  complement_efficacy: P(fut)={fut_comp.scenario_summaries[1].exact_futility:.4f}, "
    f"P(inc)={fut_comp.scenario_summaries[1].exact_inconclusive:.4f}, "
    f"P(final efficacy)={fut_comp.scenario_summaries[1].exact_final_efficacy_claim:.4f}"
)
