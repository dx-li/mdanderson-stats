"""End-to-end two-arm BOP2 (rBOP2) workflow: binary, paired, and replayable reports.

Demonstrates:
1. Exact allocation-ratio arm splitting and parametric (lambda, gamma) binary
   calibration for a non-inferiority design (Zhao et al. 2022, Table S2).
2. Compact stopping-boundary tables matching the Shiny rBOP2 display.
3. Paired efficacy-toxicity Dirichlet-multinomial calibration, monitoring, and
   operating characteristics.
4. Captured-input JSON and self-contained HTML protocol report generation and
   deterministic replay.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

from mdanderson_stats.rbop2_paired import (
    rbop2_dirichlet_prior,
    rbop2_paired_probabilities,
)
from mdanderson_stats.rbop2_parametric import (
    rbop2_arm_looks,
    rbop2_beta_prior,
    rbop2_compact_boundary_table,
)
from mdanderson_stats.rbop2_report import (
    rbop2_binary_report,
    rbop2_paired_report,
    replay_rbop2_report,
)


def main() -> None:
    # 1. Binary non-inferiority design with unequal 3:2 allocation ([5, 10, 15]).
    bin_looks = rbop2_arm_looks([5, 10, 15], allocation_ratio=1.5)
    bin_prior = rbop2_beta_prior(0.25, 0.25, experimental_ess=1.0, control_ess=1.0)
    bin_report = rbop2_binary_report(
        bin_looks,
        calibration_prior=bin_prior,
        endpoint="efficacy",
        control_rate=0.25,
        alternative_experimental_rate=0.55,
        margin=-0.05,
        alpha=0.10,
        monitoring="superiority_and_futility",
        scenarios=[
            ("Null (NI boundary)", 0.20, 0.25),
            ("Equal rates", 0.25, 0.25),
            ("Alternative", 0.55, 0.25),
        ],
        grid_preset="script",
        title="Two-arm BOP2 Binary Non-Inferiority Example",
    )
    assert bin_report.design is not None
    assert bin_report.operating_characteristics is not None
    compact = rbop2_compact_boundary_table(bin_report.design, monitoring="superiority_and_futility")
    print(
        f"Binary NI calibrated: lambda={bin_report.calibration.selected_lam:.4f}, "
        f"gamma={bin_report.calibration.selected_gamma:.4f}, "
        f"compact_rows={len(compact)}"
    )
    print(
        "  Overall positive:",
        [round(float(x), 4) for x in bin_report.operating_characteristics.overall_positive],
    )

    # 2. Paired Efficacy & Toxicity design with Dirichlet-multinomial model.
    paired_looks = rbop2_arm_looks([10, 20], allocation_ratio=1.0)
    pc = rbop2_paired_probabilities(0.20, 0.30, 0.10)
    pe_alt = rbop2_paired_probabilities(0.45, 0.15, 0.10)
    paired_prior = rbop2_dirichlet_prior(pc, pc, experimental_ess=1.0, control_ess=1.0)
    paired_report = rbop2_paired_report(
        paired_looks,
        calibration_prior=paired_prior,
        endpoint="efficacy_toxicity",
        control_probs=pc,
        alternative_experimental_probs=pe_alt,
        alpha=0.10,
        monitoring="superiority_and_futility",
        method="monte_carlo",
        calibration_repetitions=2_000,
        calibration_seed=1024,
        simulation_repetitions=2_000,
        simulation_seed=1024,
        grid_preset="script",
        title="Two-arm BOP2 Efficacy-Toxicity Example",
    )
    assert paired_report.design is not None
    assert paired_report.operating_characteristics is not None
    mon = paired_report.design.monitor([4, 1], [1, 3], [5, 5])
    print(
        f"Paired EffTox calibrated: lambda={paired_report.calibration.selected_lam:.4f}, "
        f"gamma={paired_report.calibration.selected_gamma:.4f}, "
        f"interim_monitor={mon.decision}"
    )
    print(
        "  Overall positive:",
        [round(float(x), 4) for x in paired_report.operating_characteristics.overall_positive],
    )

    # 3. Save HTML + JSON inputs and verify exact deterministic replay.
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        json_path = paired_report.write_inputs(tmp / "rbop2_efftox.json")
        html_path = paired_report.write_html(tmp / "rbop2_efftox.html")
        replayed = replay_rbop2_report(json_path.read_text(encoding="utf-8"))
        assert replayed.to_html() == html_path.read_text(encoding="utf-8")
        print(f"Verified replayable JSON/HTML report ({len(replayed.to_html())} bytes HTML).")


if __name__ == "__main__":
    main()
