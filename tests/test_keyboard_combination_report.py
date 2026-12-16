"""Tests for KeyboardComb protocol, simulation, conduct, and selection reports."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest

from mdanderson_stats.keyboard_combination import KeyboardCombDesign
from mdanderson_stats.keyboard_combination_report import (
    KEYBOARD_COMB_REPORT_SCHEMA,
    KEYBOARD_COMB_REPORT_VERSION,
    KeyboardCombConductInput,
    KeyboardCombProtocolReport,
    KeyboardCombReportScenario,
    KeyboardCombSelectionInput,
    keyboard_combination_conduct_snapshot,
    keyboard_combination_report,
    keyboard_combination_selection_snapshot,
)
from mdanderson_stats.keyboard_combination_simulation import simulate_keyboard_combination


def _sample_scenarios() -> tuple[KeyboardCombReportScenario, ...]:
    return (
        KeyboardCombReportScenario(
            label="Flat safe <low & clean>",
            true_toxicity=[
                [0.05, 0.12, 0.20],
                [0.10, 0.25, 0.30],
            ],
        ),
        KeyboardCombReportScenario(
            label="Steep toxicity",
            true_toxicity=[
                [0.20, 0.35, 0.55],
                [0.45, 0.65, 0.80],
            ],
        ),
    )


def test_report_exact_serial_seed_replay_and_all_four_tabs(tmp_path: Path) -> None:
    design = KeyboardCombDesign(
        target=0.3,
        margin_left=0.05,
        margin_right=0.05,
        cutoff_eli=0.95,
        extra_safe=True,
        safety_offset=0.05,
        early_stop_patients=12,
    )
    scenarios = _sample_scenarios()
    conduct_patients = np.array([[3, 3, 0], [0, 0, 0]], dtype=int)
    conduct_toxicities = np.array([[0, 0, 0], [0, 0, 0]], dtype=int)
    conduct_input = KeyboardCombConductInput(
        patients=conduct_patients,
        toxicities=conduct_toxicities,
        current_dose=(1, 2),
        seed=17,
        label="Cohort 2 <check & tie>",
    )
    selection_patients = np.array([[3, 6, 3], [3, 9, 0]], dtype=int)
    selection_toxicities = np.array([[0, 1, 2], [0, 3, 0]], dtype=int)
    selection_input = KeyboardCombSelectionInput(
        patients=selection_patients,
        toxicities=selection_toxicities,
        label="End-of-trial <MTD & fit>",
    )

    report = keyboard_combination_report(
        design,
        scenarios,
        cohort_size=3,
        cohorts=6,
        start_dose=(1, 1),
        trials=60,
        seed=2026,
        conduct=conduct_input,
        selection=selection_input,
        title="Combination Phase I <A & B>",
    )

    # Exact serial RNG replay against direct simulate_keyboard_combination calls.
    generator = np.random.default_rng(2026)
    for scenario, summary in zip(scenarios, report.scenarios, strict=True):
        expected = simulate_keyboard_combination(
            report.design,
            scenario.true_toxicity,
            cohorts=6,
            cohort_size=3,
            trials=60,
            start_dose=(1, 1),
            rng=generator,
        )
        np.testing.assert_allclose(summary.selection_probability, expected.selection_probability)
        np.testing.assert_allclose(summary.selection_mcse, expected.selection_mcse)
        assert summary.no_mtd_probability == pytest.approx(expected.selection_probability[0, 0])
        assert summary.no_mtd_mcse == pytest.approx(expected.selection_mcse[0, 0])
        np.testing.assert_allclose(summary.mean_patients, expected.mean_patients)
        np.testing.assert_allclose(summary.mean_toxicities, expected.mean_toxicities)
        assert summary.mean_total_patients == pytest.approx(
            expected.patients.sum(axis=(1, 2)).mean()
        )
        assert summary.mean_total_toxicities == pytest.approx(
            expected.toxicities.sum(axis=(1, 2)).mean()
        )
        assert sum(freq for _, freq in summary.stop_frequency) == pytest.approx(1.0)

        truth = np.asarray(scenario.true_toxicity)
        in_target = (truth >= 0.25 - 1e-12) & (truth <= 0.35 + 1e-12)
        expected_tk = sum(
            float(expected.selection_probability[r + 1, c + 1])
            for r in range(2)
            for c in range(3)
            if in_target[r, c]
        )
        assert summary.target_key_selection_probability == pytest.approx(expected_tk)
        assert summary.target_key_selection_mcse == pytest.approx(
            np.sqrt(expected_tk * (1.0 - expected_tk) / 60)
        )

    # Boundary table matches direct design.boundary_table(18).
    expected_boundaries = design.boundary_table(18)
    np.testing.assert_array_equal(report.boundaries.patients, expected_boundaries.patients)
    np.testing.assert_array_equal(report.boundaries.escalate_max, expected_boundaries.escalate_max)
    np.testing.assert_array_equal(
        report.boundaries.deescalate_min, expected_boundaries.deescalate_min
    )
    np.testing.assert_array_equal(
        report.boundaries.eliminate_min, expected_boundaries.eliminate_min
    )
    np.testing.assert_array_equal(
        report.boundaries.lowest_stop_min, expected_boundaries.lowest_stop_min
    )

    # Conduct and selection snapshots match direct calls.
    assert report.conduct is not None
    expected_step = design.next_dose(conduct_patients, conduct_toxicities, (1, 2), rng=17)
    assert report.conduct.action == expected_step.action
    assert report.conduct.next_dose == expected_step.next_dose
    np.testing.assert_array_equal(report.conduct.eliminated, expected_step.eliminated)
    np.testing.assert_allclose(
        report.conduct.overdose_probability, expected_step.overdose_probability
    )

    assert report.selection is not None
    expected_sel = design.select_mtd(selection_patients, selection_toxicities)
    assert report.selection.dose == expected_sel.dose
    np.testing.assert_array_equal(report.selection.eliminated, expected_sel.eliminated)
    assert report.selection.isotonic_mean[1][2] is None  # untreated cell
    np.testing.assert_allclose(
        report.selection.safety_overdose_probability, expected_sel.safety_overdose_probability
    )

    # HTML output escapes user text, covers all 4 tabs, and stays offline self-contained.
    html_path = tmp_path / "keyboard-comb.html"
    assert report.write_html(html_path) == html_path
    html_text = html_path.read_text(encoding="utf-8")
    assert "Combination Phase I &lt;A &amp; B&gt;" in html_text
    assert "Flat safe &lt;low &amp; clean&gt;" in html_text
    assert "Cohort 2 &lt;check &amp; tie&gt;" in html_text
    assert "End-of-trial &lt;MTD &amp; fit&gt;" in html_text
    assert "Trial Setting and Decision Boundary Table" in html_text
    assert "Simulation Operating Characteristics" in html_text
    assert "Get Next Dose (Conduct Snapshot)" in html_text
    assert "Select MTD (Final Selection Snapshot)" in html_text
    assert "key5" in html_text and "Var = mu*(1-mu)" in html_text and ".docx" in html_text
    assert "https://" not in html_text and "http://" not in html_text


@pytest.mark.parametrize("algorithm", ["key1", "key2", "key3", "key4"])
def test_movement_algorithm_replay_and_candidates_across_key1_to_key4(algorithm: str) -> None:
    base_design = KeyboardCombDesign(target=0.3, early_stop_patients=15)
    scenario = KeyboardCombReportScenario(
        label="3x3 grid",
        true_toxicity=[
            [0.08, 0.15, 0.25],
            [0.15, 0.30, 0.45],
            [0.30, 0.50, 0.65],
        ],
    )
    patients = np.zeros((3, 3), dtype=int)
    toxicities = np.zeros((3, 3), dtype=int)
    patients[0, 0] = 3
    conduct = KeyboardCombConductInput(
        patients=patients,
        toxicities=toxicities,
        current_dose=(1, 1),
        seed=99,
    )
    report = keyboard_combination_report(
        base_design,
        [scenario],
        cohort_size=3,
        cohorts=5,
        trials=25,
        seed=121,
        movement_algorithm=algorithm,
        conduct=conduct,
    )
    assert report.design.movement_algorithm == algorithm

    direct_design = KeyboardCombDesign(
        target=0.3, early_stop_patients=15, movement_algorithm=algorithm
    )
    expected_sim = simulate_keyboard_combination(
        direct_design,
        scenario.true_toxicity,
        cohorts=5,
        cohort_size=3,
        trials=25,
        start_dose=(1, 1),
        rng=121,
    )
    np.testing.assert_allclose(
        report.scenarios[0].selection_probability, expected_sim.selection_probability
    )
    np.testing.assert_allclose(report.scenarios[0].mean_patients, expected_sim.mean_patients)

    expected_step = direct_design.next_dose(patients, toxicities, (1, 1), rng=99)
    assert report.conduct is not None
    assert report.conduct.action == expected_step.action
    assert report.conduct.next_dose == expected_step.next_dose
    assert report.conduct.candidate_doses == expected_step.candidate_doses
    if algorithm == "key1":
        assert report.conduct.candidate_doses == ()
        assert report.conduct.candidate_probabilities is None
    else:
        assert report.conduct.candidate_probabilities is not None
        assert sum(report.conduct.candidate_probabilities) == pytest.approx(1.0)
        assert expected_step.candidate_probabilities is not None
        np.testing.assert_allclose(
            report.conduct.candidate_probabilities, expected_step.candidate_probabilities
        )


def test_standalone_conduct_and_selection_helpers_match_design() -> None:
    design = KeyboardCombDesign(target=0.25, movement_algorithm="key4", extra_safe=True)
    patients = np.array([[3, 3, 0], [3, 0, 0]], dtype=int)
    toxicities = np.array([[0, 1, 0], [0, 0, 0]], dtype=int)
    eliminated = np.array([[False, False, True], [False, False, True]], dtype=bool)

    conduct = keyboard_combination_conduct_snapshot(
        design,
        patients,
        toxicities,
        (1, 1),
        eliminated=eliminated,
        seed=42,
        label="Mid-trial check",
    )
    expected_step = design.next_dose(patients, toxicities, (1, 1), eliminated=eliminated, rng=42)
    assert conduct.action == expected_step.action
    assert conduct.next_dose == expected_step.next_dose
    assert conduct.candidate_doses == expected_step.candidate_doses
    assert conduct.input_eliminated == ((False, False, True), (False, False, True))

    selection = keyboard_combination_selection_snapshot(
        design,
        patients,
        toxicities,
        eliminated=eliminated,
        label="Final MTD",
    )
    expected_sel = design.select_mtd(patients, toxicities, eliminated=eliminated)
    assert selection.dose == expected_sel.dose
    assert selection.isotonic_mean[0][2] is None
    assert selection.report_overdose_probability[0][2] is None

    # All-untreated selection returns dose=None and all-None isotonic_mean.
    empty_selection = keyboard_combination_selection_snapshot(
        design,
        np.zeros((2, 2), dtype=int),
        np.zeros((2, 2), dtype=int),
    )
    assert empty_selection.dose is None
    assert empty_selection.isotonic_mean == ((None, None), (None, None))


def test_immutability_and_owned_snapshots_resist_caller_mutation() -> None:
    truth_arr = np.array([[0.10, 0.20, 0.30], [0.20, 0.35, 0.50]], dtype=float)
    patients_arr = np.array([[3, 3, 0], [0, 0, 0]], dtype=int)
    toxicities_arr = np.array([[0, 1, 0], [0, 0, 0]], dtype=int)
    elim_arr = np.array([[False, False, False], [False, False, False]], dtype=bool)

    scenario = KeyboardCombReportScenario(label="Owned truth", true_toxicity=truth_arr)
    conduct_in = KeyboardCombConductInput(
        patients=patients_arr,
        toxicities=toxicities_arr,
        current_dose=(1, 2),
        seed=5,
        eliminated=elim_arr,
    )
    selection_in = KeyboardCombSelectionInput(
        patients=patients_arr,
        toxicities=toxicities_arr,
        eliminated=elim_arr,
    )

    # Mutate all caller arrays immediately after creating input objects.
    truth_arr[:, :] = 0.99
    patients_arr[:, :] = 99
    toxicities_arr[:, :] = 99
    elim_arr[:, :] = True

    assert scenario.true_toxicity[0, 0] == pytest.approx(0.10)  # type: ignore[index]
    assert conduct_in.patients[0, 0] == 3  # type: ignore[index]
    assert conduct_in.toxicities[0, 1] == 1  # type: ignore[index]
    assert conduct_in.eliminated is not None and bool(conduct_in.eliminated[0, 0]) is False  # type: ignore[index]
    assert selection_in.patients[0, 0] == 3  # type: ignore[index]

    # Stored ndarray snapshots must be read-only.
    with pytest.raises(ValueError, match="read-only"):
        scenario.true_toxicity[0, 0] = 0.5  # type: ignore[index]
    with pytest.raises(ValueError, match="read-only"):
        conduct_in.patients[0, 0] = 0  # type: ignore[index]

    report = keyboard_combination_report(
        KeyboardCombDesign(),
        [scenario],
        cohort_size=3,
        cohorts=4,
        trials=20,
        seed=11,
        conduct=conduct_in,
        selection=selection_in,
    )
    assert report.scenarios[0].true_toxicity == ((0.10, 0.20, 0.30), (0.20, 0.35, 0.50))
    assert report.conduct is not None and report.conduct.patients == ((3, 3, 0), (0, 0, 0))
    assert report.selection is not None and report.selection.toxicities == ((0, 1, 0), (0, 0, 0))
    with pytest.raises(ValueError, match="read-only"):
        report.boundaries.patients[0] = 999


def test_preflight_workload_limits_block_before_rng_or_simulation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_sim(*args: object, **kwargs: object) -> object:
        raise AssertionError("simulate_keyboard_combination was called before preflight finished")

    def fail_rng(*args: object, **kwargs: object) -> object:
        raise AssertionError("default_rng was called before preflight finished")

    import importlib

    kb_report_mod = importlib.import_module("mdanderson_stats.keyboard_combination_report")
    monkeypatch.setattr(kb_report_mod, "simulate_keyboard_combination", fail_sim)
    monkeypatch.setattr(np.random, "default_rng", fail_rng)

    scenarios_20 = [
        KeyboardCombReportScenario(label=f"S{i}", true_toxicity=[[0.1, 0.2], [0.2, 0.4]])
        for i in range(20)
    ]
    # Exceeds aggregate patient replications (20 * 1000 * 150 = 3,000,000 > 2,000,000).
    with pytest.raises(ValueError, match="aggregate simulated patient replications"):
        keyboard_combination_report(
            KeyboardCombDesign(),
            scenarios_20,
            cohort_size=5,
            cohorts=30,
            trials=1000,
            seed=1,
        )

    # Exceeds per-scenario trial-dose cells (200,000 * 6 = 1,200,000 > 1,000,000).
    one_2x3 = [
        KeyboardCombReportScenario(label="2x3", true_toxicity=[[0.1, 0.2, 0.3], [0.2, 0.3, 0.4]])
    ]
    with pytest.raises(ValueError, match="per-scenario work limit"):
        keyboard_combination_report(
            KeyboardCombDesign(),
            one_2x3,
            cohort_size=1,
            cohorts=1,
            trials=200_000,
            seed=1,
        )

    # Exceeds planned patients cap (151 > 150).
    with pytest.raises(ValueError, match="must not exceed 150 patients"):
        keyboard_combination_report(
            KeyboardCombDesign(),
            one_2x3,
            cohort_size=3,
            cohorts=51,
            trials=10,
            seed=1,
        )

    # Invalid movement_algorithm key5 fails before RNG.
    with pytest.raises(ValueError, match="movement_algorithm"):
        keyboard_combination_report(
            KeyboardCombDesign(),
            one_2x3,
            cohort_size=3,
            cohorts=4,
            trials=10,
            seed=1,
            movement_algorithm="key5",
        )


def test_input_validation_rejects_malformed_inputs() -> None:
    with pytest.raises(ValueError, match="drug A rows <= drug B columns"):
        KeyboardCombReportScenario(label="bad", true_toxicity=[[0.1, 0.2], [0.2, 0.3], [0.3, 0.4]])
    with pytest.raises(ValueError, match="booleans"):
        KeyboardCombReportScenario(
            label="bools", true_toxicity=np.array([[True, False], [False, True]])
        )
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        KeyboardCombReportScenario(label="oob", true_toxicity=[[0.1, 1.2], [0.2, 0.3]])
    with pytest.raises(ValueError, match="control characters"):
        KeyboardCombReportScenario(label="bad\nlabel", true_toxicity=[[0.1, 0.2], [0.2, 0.3]])

    s1 = KeyboardCombReportScenario(label="dup", true_toxicity=[[0.1, 0.2], [0.2, 0.3]])
    s2 = KeyboardCombReportScenario(label="dup", true_toxicity=[[0.1, 0.3], [0.2, 0.4]])
    with pytest.raises(ValueError, match="unique"):
        keyboard_combination_report(KeyboardCombDesign(), [s1, s2], trials=5, seed=1)

    s_wide = KeyboardCombReportScenario(
        label="wide", true_toxicity=[[0.1, 0.2, 0.3], [0.2, 0.3, 0.4]]
    )
    with pytest.raises(ValueError, match="same dose grid dimensions"):
        keyboard_combination_report(KeyboardCombDesign(), [s1, s_wide], trials=5, seed=1)

    with pytest.raises(ValueError, match="seed"):
        keyboard_combination_report(KeyboardCombDesign(), [s1], trials=5, seed=True)

    with pytest.raises(ValueError, match="at least one evaluated patient"):
        KeyboardCombConductInput(
            patients=[[3, 0], [0, 0]],
            toxicities=[[0, 0], [0, 0]],
            current_dose=(1, 2),
            seed=1,
        )

    with pytest.raises(ValueError, match="toxicities must not exceed patients"):
        KeyboardCombSelectionInput(patients=[[3, 0], [0, 0]], toxicities=[[4, 0], [0, 0]])

    with pytest.raises(ValueError, match="boolean"):
        KeyboardCombSelectionInput(
            patients=[[3, 0], [0, 0]],
            toxicities=[[0, 0], [0, 0]],
            eliminated=[[0, 0], [0, 0]],
        )

    wrong_shape_conduct = KeyboardCombConductInput(
        patients=[[3, 0, 0], [0, 0, 0]],
        toxicities=[[0, 0, 0], [0, 0, 0]],
        current_dose=(1, 1),
        seed=1,
    )
    with pytest.raises(ValueError, match="conduct count matrices must match"):
        keyboard_combination_report(
            KeyboardCombDesign(), [s1], trials=5, seed=1, conduct=wrong_shape_conduct
        )


def test_json_round_trip_and_strict_schema_validation(tmp_path: Path) -> None:
    design = KeyboardCombDesign(
        target=0.25,
        margin_left=0.04,
        margin_right=0.06,
        cutoff_eli=0.92,
        extra_safe=True,
        safety_offset=0.04,
        early_stop_patients=None,
        movement_algorithm="key4",
    )
    scenarios = _sample_scenarios()
    conduct = KeyboardCombConductInput(
        patients=[[3, 0, 0], [0, 0, 0]],
        toxicities=[[0, 0, 0], [0, 0, 0]],
        current_dose=(1, 1),
        seed=7,
    )
    selection = KeyboardCombSelectionInput(
        patients=[[3, 6, 0], [3, 3, 0]],
        toxicities=[[0, 1, 0], [1, 3, 0]],
    )
    report = keyboard_combination_report(
        design,
        scenarios,
        cohort_size=3,
        cohorts=4,
        start_dose=(1, 1),
        trials=25,
        seed=1234,
        conduct=conduct,
        selection=selection,
        title="Saved JSON round-trip",
    )

    json_text = report.to_json()
    payload = json.loads(json_text)
    assert payload["schema"] == KEYBOARD_COMB_REPORT_SCHEMA
    assert payload["version"] == KEYBOARD_COMB_REPORT_VERSION
    assert payload["conventions"]["native_rng_parity"] is False
    assert payload["conventions"]["native_docx_template_parity"] is False

    reopened = KeyboardCombProtocolReport.from_json(json_text)
    assert reopened == report

    json_path = tmp_path / "report.json"
    assert report.write_json(json_path) == json_path
    assert KeyboardCombProtocolReport.read_json(json_path) == report

    # Also test report with conduct=None and selection=None.
    minimal = keyboard_combination_report(
        KeyboardCombDesign(),
        [scenarios[0]],
        cohort_size=3,
        cohorts=3,
        trials=15,
        seed=42,
    )
    assert KeyboardCombProtocolReport.from_json(minimal.to_json()) == minimal
    assert "No interim conduct snapshot was supplied" in minimal.to_html()
    assert "No end-of-trial MTD selection snapshot was supplied" in minimal.to_html()

    # Reject duplicate keys, wrong version, tampered boundaries, and NaN.
    with pytest.raises(ValueError, match="duplicate JSON key"):
        KeyboardCombProtocolReport.from_json('{"version": 1, "version": 1}')

    bad_version = json.loads(json_text)
    bad_version["version"] = 99
    with pytest.raises(ValueError, match="unsupported report version"):
        KeyboardCombProtocolReport.from_json(json.dumps(bad_version))

    tampered = json.loads(json_text)
    tampered["boundaries"]["escalate_max"][0] = 999
    with pytest.raises(ValueError, match="does not match the captured design"):
        KeyboardCombProtocolReport.from_json(json.dumps(tampered))

    bad_no_mtd = json.loads(json_text)
    bad_no_mtd["scenarios"][0]["no_mtd_probability"] = 0.5
    with pytest.raises(ValueError, match="must match selection_probability"):
        KeyboardCombProtocolReport.from_json(json.dumps(bad_no_mtd))

    with pytest.raises(ValueError, match="non-standard JSON numeric constant"):
        KeyboardCombProtocolReport.from_json(json_text.replace("0.25", "NaN", 1))


def test_atomic_write_cleans_temporary_file_and_preserves_target_on_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    report = keyboard_combination_report(
        KeyboardCombDesign(),
        [_sample_scenarios()[0]],
        cohort_size=3,
        cohorts=3,
        trials=10,
        seed=7,
    )
    target = tmp_path / "existing.html"
    target.write_text("original content", encoding="utf-8")

    def boom(src: object, dst: object) -> None:
        raise OSError("simulated replace failure")

    monkeypatch.setattr(os, "replace", boom)
    with pytest.raises(OSError, match="simulated replace failure"):
        report.write_html(target)

    assert target.read_text(encoding="utf-8") == "original content"
    assert [p.name for p in tmp_path.iterdir()] == ["existing.html"]
