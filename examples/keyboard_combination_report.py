"""Generate, save, and reload a bounded KeyboardComb protocol/simulation report."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np

from mdanderson_stats.keyboard_combination import KeyboardCombDesign
from mdanderson_stats.keyboard_combination_report import (
    KeyboardCombConductInput,
    KeyboardCombProtocolReport,
    KeyboardCombReportScenario,
    KeyboardCombSelectionInput,
    keyboard_combination_report,
)


def main() -> None:
    design = KeyboardCombDesign(
        target=0.30,
        margin_left=0.05,
        margin_right=0.05,
        cutoff_eli=0.95,
        extra_safe=True,
        safety_offset=0.05,
        early_stop_patients=12,
        movement_algorithm="key1",
    )
    scenarios = (
        KeyboardCombReportScenario(
            label="Scenario 1: MTD at (2, 2)",
            true_toxicity=[
                [0.05, 0.12, 0.20],
                [0.10, 0.30, 0.45],
            ],
        ),
        KeyboardCombReportScenario(
            label="Scenario 2: Steep toxicity",
            true_toxicity=[
                [0.15, 0.30, 0.50],
                [0.35, 0.55, 0.75],
            ],
        ),
    )
    conduct = KeyboardCombConductInput(
        patients=np.array([[3, 3, 0], [0, 0, 0]]),
        toxicities=np.array([[0, 0, 0], [0, 0, 0]]),
        current_dose=(1, 2),
        seed=6,
        label="After cohort 2",
    )
    selection = KeyboardCombSelectionInput(
        patients=np.array([[3, 6, 3], [3, 9, 0]]),
        toxicities=np.array([[0, 1, 2], [0, 3, 0]]),
        label="End-of-trial MTD selection",
    )

    report = keyboard_combination_report(
        design,
        scenarios,
        cohort_size=3,
        cohorts=6,
        start_dose=(1, 1),
        trials=100,
        seed=2026,
        conduct=conduct,
        selection=selection,
        title="KeyboardComb 2x3 example protocol report",
    )

    with tempfile.TemporaryDirectory() as directory:
        out_dir = Path(directory)
        json_path = report.write_json(out_dir / "keyboard-combination-report.json")
        html_path = report.write_html(out_dir / "keyboard-combination-report.html")
        reopened = KeyboardCombProtocolReport.read_json(json_path)
        assert reopened == report
        html_size = len(html_path.read_text(encoding="utf-8"))

    print(f"Movement algorithm: {report.design.movement_algorithm}")
    print(f"Boundary table sample sizes: 1..{int(report.boundaries.patients[-1])}")
    for summary in report.scenarios:
        print(
            f"  {summary.label}: target-key sel={summary.target_key_selection_probability:.3f} "
            f"(SE {summary.target_key_selection_mcse:.3f}), "
            f"no-MTD={summary.no_mtd_probability:.3f}, "
            f"mean N={summary.mean_total_patients:.1f}"
        )
    assert report.conduct is not None
    assert report.selection is not None
    print(f"Conduct decision: {report.conduct.action} -> {report.conduct.next_dose}")
    print(f"Selected MTD: {report.selection.dose}")
    print(f"Wrote and verified JSON round-trip + {html_size}-char HTML report.")


if __name__ == "__main__":
    main()
