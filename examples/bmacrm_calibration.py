"""BMA-CRM skeleton generation, nonequivalence Q, calibration, and JASA conduct example.

Uses a compact candidate grid and small Monte Carlo replication count so the
example completes quickly while demonstrating the full workflow and JSON/HTML
report round-trip. Increase ``trials`` (e.g., 1000) and ``top_n`` (e.g., 20)
for formal trial design calibration.
"""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from mdanderson_stats.bmacrm import fit_bmacrm
from mdanderson_stats.bmacrm_calibration import (
    bmacrm_jasa_decision,
    bmacrm_skeleton_nonequivalence,
    calibrate_bmacrm_skeletons,
    crm_indifference_skeleton,
    load_bmacrm_calibration_json,
    save_bmacrm_calibration_report,
)

# 1. Lee & Cheung (2009) indifference-interval skeleton (dfcrm::getprior parity)
single_skeleton = crm_indifference_skeleton(0.05, target=0.30, prior_mtd=4, n_doses=8)
print("Single CRM skeleton (delta=0.05, prior_mtd=4):", np.round(single_skeleton, 4))

# 2. Pan & Yuan (2017) nonequivalence measure Q on three empirical skeletons
empirical = [
    [0.30, 0.39, 0.48, 0.57, 0.64, 0.71, 0.76, 0.81],
    [0.15, 0.19, 0.22, 0.26, 0.30, 0.34, 0.38, 0.42],
    [0.0001, 0.002, 0.01, 0.038, 0.095, 0.19, 0.30, 0.42],
]
neq_int = bmacrm_skeleton_nonequivalence(empirical, include_intercept=True)
neq_origin = bmacrm_skeleton_nonequivalence(empirical, include_intercept=False)
print(
    f"Empirical skeletons Q: {neq_int.nonequivalence:.5f} (with intercept), "
    f"{neq_origin.nonequivalence:.5f} (zero-intercept)"
)

# 3. Two-stage Pan & Yuan (2017) skeleton calibration across representative scenarios
scenarios = [
    [0.06, 0.15, 0.30, 0.55, 0.60, 0.65, 0.68, 0.70],
    [0.02, 0.03, 0.05, 0.07, 0.30, 0.50, 0.70, 0.80],
    [0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80],
]
calibration = calibrate_bmacrm_skeletons(
    scenarios,
    target=0.30,
    n_skeletons=3,
    halfwidths=[0.02, 0.06, 0.10, 0.14],
    top_n=3,
    cohorts=6,
    cohort_size=3,
    trials=25,
    rng=2026,
)
rec = calibration.recommended
print(
    f"Recommended Q-rank #{rec.rank} halfwidths={rec.halfwidths.tolist()} "
    f"Q={rec.nonequivalence:.5f} avg_pcs={100.0 * rec.average_pcs:.1f}% "
    f"+/- {100.0 * rec.average_pcs_mcse:.1f}%"
)

# 4. Yin & Yuan (2009 JASA) one-level conduct decision using the calibrated skeletons
posterior = fit_bmacrm(
    rec.skeletons,
    events=[0, 0, 1, 0, 0, 0, 0, 0],
    subjects=[3, 3, 3, 0, 0, 0, 0, 0],
    target=0.30,
)
decision = bmacrm_jasa_decision(posterior, current_dose=2)
print(
    f"JASA decision: action={decision.action} dose={decision.dose} "
    f"direction={decision.direction} step_limited={decision.step_limited}"
)

# 5. Save and reload JSON/HTML calibration reports
with TemporaryDirectory() as tmpdir:
    tmp = Path(tmpdir)
    json_path = save_bmacrm_calibration_report(calibration, tmp / "calibration.json")
    html_path = save_bmacrm_calibration_report(calibration, tmp / "calibration.html")
    reloaded = load_bmacrm_calibration_json(json_path)
    assert reloaded.to_json() == calibration.to_json()
    assert "BMA-CRM Skeleton Calibration Report" in html_path.read_text(encoding="utf-8")
    print(f"Verified JSON ({json_path.stat().st_size} B) and HTML ({html_path.stat().st_size} B)")
