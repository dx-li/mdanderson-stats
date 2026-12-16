"""Self-contained combined SYNERGY parametric + semiparametric study and report."""

from __future__ import annotations

import numpy as np
from scipy.special import expit, logit

from mdanderson_stats.synergy_parametric import synergy_parametric_response
from mdanderson_stats.synergy_study import (
    build_synergy_study,
    read_synergy_study_report_json,
    synergy_study_report_html,
    synergy_study_report_json,
)

# Synthetic two-drug dataset covering single-drug and combination doses.
single = np.array([0.2, 0.5, 1.0, 2.0, 4.0], dtype=float)
combo = np.array([0.4, 1.0, 2.0], dtype=float)
dose1 = np.r_[single, np.zeros(5), np.tile(combo, 3), 1.0]
dose2 = np.r_[np.zeros(5), single, np.repeat(combo, 3), 1.0]

expected = synergy_parametric_response("machado", [-0.9, -1.1, 1.2, 1.4, 0.75], dose1, dose2)
rng = np.random.default_rng(1801)
y_logit = logit(expected) + rng.normal(0.0, 0.04, size=dose1.size)
surviving = expit(y_logit)

# Fit all 4 parametric surfaces on fraction surviving and Kong & Lee (2008)
# semiparametric surface + wild bootstrap on logit(fraction surviving).
study = build_synergy_study(
    dose1,
    dose2,
    parametric_response=surviving,
    parametric_models=("greco", "machado", "plummer", "carter"),
    surface_response=y_logit,
    surface_baseline="log",
    surface_response_transform="logit(fraction surviving)",
    bootstrap_replicates=5,
    bootstrap_rng=1802,
    label="Illustrative Combined SYNERGY Study",
    notes=(
        "Small bootstrap replicate count (B=5) for demonstration only; "
        "wild-bootstrap SDs are descriptive sample SDs (ddof=1), not CIs.",
    ),
)

report_json = synergy_study_report_json(study)
parsed = read_synergy_study_report_json(report_json)
report_html = synergy_study_report_html(study)

print("Parametric models fitted:", list(study.parametric_fits))
for row in parsed["parametric_comparison"]:  # type: ignore[attr-defined]
    print(
        f"  {row['model']:8s}: RSE={row['residual_standard_error']:.4f}, "
        f"{row['interaction_parameter']}={row['interaction_estimate']:.4f} "
        f"(null={row['additive_null_value']:g})"
    )
assert study.surface_fit is not None and study.surface_bootstrap is not None
print(
    f"Semiparametric surface ({study.surface_fit.baseline}): "
    f"lambda={study.surface_fit.smoothing_parameter:.4g}, "
    f"boundary={study.surface_fit.smoothing_at_boundary}"
)
print(
    "Wild bootstrap (B="
    f"{study.surface_bootstrap.replicates}): max |departure|="
    f"{float(np.max(np.abs(study.surface_bootstrap.original_departure))):.4f}, "
    "CI verified=",
    parsed["unresolved_source_contracts"]["kong_lee_2008_wild_bootstrap_ci_convention_verified"],  # type: ignore[index]
)
print("Report sizes (bytes): JSON =", len(report_json), "| HTML =", len(report_html))
