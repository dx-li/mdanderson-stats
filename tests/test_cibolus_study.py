"""Tests for CiBolus IA tPA presets, patient-by-patient conduct, and study reports."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import numpy as np
import pytest

from mdanderson_stats.cibolus import (
    CiBolusObservation,
    CiBolusPrior,
    cibolus_native_prior,
    cibolus_parameter_names,
    cibolus_predict,
    cibolus_published_prior,
)
from mdanderson_stats.cibolus_decision import cibolus_decision
from mdanderson_stats.cibolus_fit import fit_cibolus
from mdanderson_stats.cibolus_scenarios import cibolus_interpolated_truth
from mdanderson_stats.cibolus_study import (
    CiBolusReportScenario,
    CiBolusStudyReport,
    CiBolusStudySpec,
    build_cibolus_study_report,
    cibolus_conduct_sequence,
    cibolus_iatpa_table1_spec,
    cibolus_iatpa_table2a_elicitation,
    cibolus_iatpa_table4_first12_observations,
    cibolus_next_decision,
    load_cibolus_study_report,
    load_cibolus_study_spec,
    parse_cibolus_default_utility,
    parse_cibolus_dose_levels,
    parse_cibolus_patient_data,
    parse_cibolus_prior_means,
    parse_cibolus_prior_sd,
    parse_cibolus_scenario_text,
    parse_cibolus_trial_params,
    parse_cibolus_utility_text,
    read_cibolus_desktop_bundle,
    read_cibolus_desktop_directory,
)


def test_published_iatpa_table1_and_table2a_presets() -> None:
    """IA tPA Table 1 and Table 2a presets match Thall et al. (2011) verbatim."""
    spec = cibolus_iatpa_table1_spec()
    np.testing.assert_allclose(spec.concentrations, [0.20, 0.30, 0.40, 0.50])
    np.testing.assert_allclose(spec.bolus_fractions, [0.10, 0.20])
    np.testing.assert_allclose(
        spec.endpoints, [0.125, 0.250, 0.375, 0.500, 0.625, 0.750, 0.875, 1.000]
    )
    assert spec.utility.shape == (10, 2)
    np.testing.assert_allclose(
        spec.utility[:, 0], [100.0, 95.0, 90.0, 85.0, 80.0, 75.0, 70.0, 60.0, 50.0, 30.0]
    )
    np.testing.assert_allclose(
        spec.utility[:, 1], [7.0, 6.5, 6.0, 5.0, 4.5, 4.0, 2.0, 1.0, 0.0, 0.0]
    )
    assert spec.n_patients == 36
    assert spec.cohort_size == 1
    assert spec.starting == (0, 0)
    assert spec.toxicity_limit == 0.15
    assert spec.toxicity_cutoff == 0.95
    assert spec.efficacy_limit == 0.50
    assert spec.efficacy_cutoff == 0.95
    np.testing.assert_allclose(spec.prior.mean, cibolus_published_prior().mean)
    np.testing.assert_allclose(spec.prior.sd, np.full(11, 9.0))
    assert not spec.utility.flags.writeable

    t2a = cibolus_iatpa_table2a_elicitation()
    assert t2a.response_zero.shape == (4, 2)
    np.testing.assert_allclose(t2a.response_zero[:, 0], [0.10, 0.15, 0.15, 0.25])
    np.testing.assert_allclose(t2a.response_zero[:, 1], [0.15, 0.20, 0.25, 0.30])
    np.testing.assert_allclose(t2a.response_half[:, 0], [0.25, 0.30, 0.45, 0.50])
    np.testing.assert_allclose(t2a.response_half[:, 1], [0.40, 0.45, 0.50, 0.60])
    np.testing.assert_allclose(t2a.response_one[:, 0], [0.35, 0.45, 0.60, 0.70])
    np.testing.assert_allclose(t2a.response_one[:, 1], [0.50, 0.60, 0.70, 0.80])
    np.testing.assert_allclose(t2a.toxicity_zero[:, 0], [0.02, 0.03, 0.03, 0.03])
    np.testing.assert_allclose(t2a.toxicity_one[:, 1], [0.04, 0.06, 0.08, 0.12])
    assert t2a.toxicity_failure_at_max_c == 0.15
    assert np.all(t2a.response_zero <= t2a.response_half)
    assert np.all(t2a.response_half <= t2a.response_one)
    assert not t2a.response_one.flags.writeable

    first12 = cibolus_iatpa_table4_first12_observations()
    assert len(first12) == 12
    assert first12[8].kind == "bolus"
    assert first12[9].toxicity is True
    assert first12[11].kind == "failure" and first12[11].toxicity is True


def test_sequential_conduct_workflow_and_replay() -> None:
    """Patient-by-patient conduct starts at prior, updates per patient, and replays identically."""
    spec = cibolus_iatpa_table1_spec(
        prior=CiBolusPrior(cibolus_published_prior().mean, np.full(11, 0.8))
    )
    obs = cibolus_iatpa_table4_first12_observations()[:3]

    prior_step = cibolus_next_decision(spec, (), draws=16, warmup=0, chains=2, seed=86)
    assert prior_step.patients_enrolled == 0
    assert prior_step.latest_observation is None
    assert prior_step.recommended_pair == (0, 0)
    assert prior_step.action == "start"
    assert not prior_step.mean_utility.flags.writeable

    seq_a = cibolus_conduct_sequence(
        spec,
        obs,
        draws=16,
        warmup=16,
        chains=2,
        seed=86,
        include_prior=True,
        final_at_end=True,
    )
    seq_b = cibolus_conduct_sequence(
        spec,
        obs,
        draws=16,
        warmup=16,
        chains=2,
        seed=86,
        include_prior=True,
        final_at_end=True,
    )
    assert len(seq_a.steps) == 4
    assert [s.patients_enrolled for s in seq_a.steps] == [0, 1, 2, 3]
    for sa, sb in zip(seq_a.steps, seq_b.steps, strict=True):
        assert sa.action == sb.action
        assert sa.recommended_pair == sb.recommended_pair
        np.testing.assert_array_equal(sa.mean_utility, sb.mean_utility)

    # Off-grid observation rejected cleanly.
    bad_obs = [CiBolusObservation(0.99, 0.10, "bolus", False)]
    with pytest.raises(ValueError, match="not on the study concentration/bolus grid"):
        cibolus_next_decision(spec, bad_obs, draws=16, warmup=16, chains=2, seed=1)


def test_study_spec_and_report_json_roundtrip_and_html(tmp_path: Path) -> None:
    """Study spec and full OC+conduct report round-trip through JSON and render escaped HTML."""
    base_params = np.log([0.5, 0.7, 0.8, 0.08, 1.4, 1.6, 0.135, 0.9, 0.12, 0.25, 0.2])
    spec = CiBolusStudySpec(
        title="CiBolus <Study> Spec",
        concentrations=np.array([0.20, 0.40]),
        bolus_fractions=np.array([0.10, 0.20]),
        endpoints=np.array([0.5, 1.0]),
        utility=np.array([[100.0, 10.0], [80.0, 5.0], [50.0, 0.0], [20.0, 0.0]]),
        prior=CiBolusPrior(base_params, np.full(11, 0.5)),
        n_patients=4,
        cohort_size=2,
        toxicity_limit=0.35,
        toxicity_cutoff=0.90,
        efficacy_limit=0.30,
        efficacy_cutoff=0.90,
        starting=(0, 0),
    )

    spec_path = spec.save_json(tmp_path / "cibolus_spec.json")
    loaded_spec = load_cibolus_study_spec(spec_path)
    assert loaded_spec.to_dict() == spec.to_dict()

    joint_truth = cibolus_interpolated_truth(
        spec.concentrations,
        spec.bolus_fractions,
        spec.endpoints,
        response_zero=[[0.15, 0.20], [0.25, 0.30]],
        response_one=[[0.45, 0.55], [0.65, 0.75]],
        toxicity_zero=0.05,
        toxicity_one=0.12,
        toxicity_failure=0.18,
    )
    obs = [
        CiBolusObservation(0.20, 0.10, "bolus", False),
        CiBolusObservation(0.20, 0.10, "interval", False, lower=0.0, upper=0.5),
    ]
    conduct = cibolus_conduct_sequence(
        spec,
        obs,
        draws=12,
        warmup=12,
        chains=2,
        seed=7,
        step_indices=[0, 2],
    )
    report = build_cibolus_study_report(
        spec,
        scenarios=(
            CiBolusReportScenario("Parametric <Base>", truth_log_parameters=base_params),
            CiBolusReportScenario("Interpolated Joint", truth_joint_probabilities=joint_truth),
        ),
        trials=2,
        draws=12,
        warmup=12,
        chains=2,
        seed=42,
        conduct=conduct,
    )

    rep_path = report.save_json(tmp_path / "cibolus_report.json")
    loaded_rep = load_cibolus_study_report(rep_path)
    assert loaded_rep.spec.to_dict() == report.spec.to_dict()
    assert len(loaded_rep.scenarios) == 2
    assert loaded_rep.conduct is not None and len(loaded_rep.conduct.steps) == 2
    np.testing.assert_allclose(
        loaded_rep.scenarios[0].selection_probability,
        report.scenarios[0].selection_probability,
    )

    html_path = report.save_html(tmp_path / "cibolus_report.html")
    html = html_path.read_text(encoding="utf-8")
    assert "CiBolus &lt;Study&gt; Spec" in html
    assert "Parametric &lt;Base&gt;" in html
    assert "Sequential Conduct Trace" in html
    assert "elliptical slice sampling" in html

    # Strict validation on malformed JSON.
    bad = json.loads(rep_path.read_text(encoding="utf-8"))
    bad["extra"] = 123
    with pytest.raises(ValueError, match="missing or unexpected"):
        CiBolusStudyReport.from_dict(bad)

    dup = tmp_path / "dup.json"
    dup.write_text('{"format": "a", "format": "b"}', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate JSON key"):
        load_cibolus_study_spec(dup)


def test_cibolus_native_reference_fixture_and_desktop_bundle_parsers() -> None:
    fixture_path = Path(__file__).resolve().parent / "fixtures" / "cibolus-native-reference.json"
    ref = json.loads(fixture_path.read_text(encoding="utf-8"))

    # Parameter order and native 3-decimal prior match CiBolus.exe v1.1
    assert [n.removeprefix("log_") for n in cibolus_parameter_names()] == ref[
        "model_parameter_indices"
    ]
    nat_prior = cibolus_native_prior()
    np.testing.assert_allclose(nat_prior.mean, ref["native_prior"]["mean"])
    np.testing.assert_allclose(nat_prior.sd, np.full(11, ref["native_prior"]["sd"]))

    # Verify beta4 affects ONLY failure (>120 min) toxicity and NEVER t <= 1.0 response toxicity
    spec = cibolus_iatpa_table1_spec()
    theta_lo = np.array(ref["native_prior"]["mean"], dtype=float)
    theta_hi = theta_lo.copy()
    theta_hi[-1] += 4.0  # perturb beta4
    endpoints = np.linspace(0.125, 1.0, 8)
    pred_lo = cibolus_predict(
        theta_lo, ref["concentrations"], ref["bolus_fractions"], endpoints, utility=spec.utility
    )
    pred_hi = cibolus_predict(
        theta_hi, ref["concentrations"], ref["bolus_fractions"], endpoints, utility=spec.utility
    )
    np.testing.assert_allclose(
        pred_lo.toxicity_at_one_response, pred_hi.toxicity_at_one_response, rtol=1e-14, atol=1e-14
    )
    np.testing.assert_allclose(pred_lo.joint[:, :, :9, :], pred_hi.joint[:, :, :9, :], atol=1e-14)
    assert np.all(pred_hi.toxicity_at_one_failure > pred_lo.toxicity_at_one_failure)

    # Verify Scenario 1 live CiBolus.exe true utilities and failure toxicity
    sc1_ref = ref["scenario_1_live_linear"]
    sc1 = parse_cibolus_scenario_text(sc1_ref["scenario_text"], identifier=1)
    joint = sc1.to_joint()
    true_u = np.einsum("ijrt,rt->ij", joint, spec.utility)
    np.testing.assert_allclose(true_u, np.asarray(sc1_ref["true_utilities"]), atol=5e-4)
    assert np.isclose(float(true_u.min()), float(sc1_ref["true_utility_range"][0]), atol=5e-4)
    assert np.isclose(float(true_u.max()), float(sc1_ref["true_utility_range"][1]), atol=5e-4)
    assert np.isclose(float(true_u.mean()), float(sc1_ref["true_mean_utility"]), atol=5e-4)
    fail_tox = joint[:, 0, 9, 1] / joint[:, 0, 9, :].sum(axis=-1)
    np.testing.assert_allclose(fail_tox, sc1_ref["true_failure_tox_prob_by_conc"], atol=5e-4)

    # Standalone desktop parsers
    assert parse_cibolus_dose_levels("4\n2\n") == (4, 2)
    assert parse_cibolus_default_utility("1\n") == 1
    util_lines = "\n".join(
        f"{e} {t} {float(spec.utility[e, t]):g}" for t in (0, 1) for e in range(10)
    )
    np.testing.assert_allclose(parse_cibolus_utility_text(util_lines), spec.utility)
    pm_txt = "\n".join(str(x) for x in ref["native_prior"]["mean"]) + "\n"
    np.testing.assert_allclose(parse_cibolus_prior_means(pm_txt), ref["native_prior"]["mean"])
    np.testing.assert_allclose(parse_cibolus_prior_sd("9\n"), np.full(11, 9.0))
    tp = parse_cibolus_trial_params("36\n1\n0.5 0.95\n0.15 0.95\n")
    assert tp["n_patients"] == 36.0 and tp["cohort_size"] == 1.0
    assert tp["efficacy_limit"] == 0.5 and tp["toxicity_limit"] == 0.15
    parsed_pts = parse_cibolus_patient_data("1 1 1 3 0\n2 1 1 9 1\n3 2 2 0 0\n")
    assert len(parsed_pts) == 3

    # Synthetic desktop bundle round-trip + invalid scenario rejection (Scenario 2 defect)
    bad_sc2 = (
        "1 1 0.1 0.3 0.02 0.04\n"
        "1 2 0.1 0.3 0.02 0.04\n"
        "1 3 0.1 0.3 0.02 0.04\n"
        "1 4 0.1 0.3 0.02 0.04\n"
        "2 1 0.1 0.3 0.02 0.04\n"
        "2 2 0.1 0.3 0.02 0.04\n"
        "2 3 0.1 0.3 0.02 0.04\n"
        "2 4 0.1 0.3 0.02 0.04\n"
    )
    bundle_files = {
        "CiBolus_DoseLevels_Manuscript.txt": "4\n2\n",
        "CiBolus_DefaultUtility_Manuscript.txt": "1\n",
        "CiBolus_Utility_1_Manuscript.txt": util_lines,
        "CiBolus_PriorMeans_Manuscript.txt": pm_txt,
        "CiBolus_PriorStdDev_Manuscript.txt": "9\n",
        "CiBolus_TrialParams_Manuscript.txt": "36\n1\n0.5 0.95\n0.15 0.95\n",
        "CiBolus_Scenario_1.txt": sc1_ref["scenario_text"],
        "CiBolus_Scenario_2.txt": bad_sc2,
    }
    with pytest.raises(ValueError, match="line 3"):
        read_cibolus_desktop_bundle(bundle_files, strict_scenarios=True)
    bundle = read_cibolus_desktop_bundle(
        bundle_files,
        patient_text="1 1 1 3 0\n2 1 1 9 1\n3 2 2 0 0\n",
        strict_scenarios=False,
    )
    assert len(bundle.scenarios) == 1 and bundle.scenario(1).identifier == 1
    assert len(bundle.skipped_scenarios) == 1 and bundle.skipped_scenarios[0][0] == 2
    assert len(bundle.observations) == 3
    assert bundle.observations[0].kind == "interval" and bundle.observations[0].upper == 3 / 8.0
    assert bundle.observations[1].kind == "failure" and bundle.observations[1].toxicity is True
    assert bundle.observations[2].kind == "bolus" and bundle.observations[2].bolus_fraction == 0.20


def test_cibolus_legacy_1_1_selector_gates_envelope_and_tiebreak() -> None:
    spec = cibolus_iatpa_table1_spec()
    base_fit = fit_cibolus(
        [],
        cibolus_native_prior(),
        spec.concentrations,
        spec.bolus_fractions,
        spec.endpoints,
        utility=spec.utility,
        draws=8,
        warmup=0,
        chains=2,
        rng=np.random.default_rng(86),
    )
    shape = base_fit.expected_utility.shape
    u = np.broadcast_to(
        np.array([[50.0, 60.0], [60.0, 55.0], [70.0, 75.0], [80.0, 85.0]]), shape
    ).copy()
    tox = np.full(shape, 0.50)
    eff = np.full(shape, 0.80)
    fit = dataclasses.replace(
        base_fit,
        expected_utility=u,
        toxicity_at_one_response=tox,
        response_at_one=eff,
    )
    treated = np.zeros((4, 2), dtype=int)
    treated[0, 0] = 6

    safe_dec = cibolus_decision(
        fit,
        treated,
        toxicity_limit=0.15,
        toxicity_cutoff=0.95,
        efficacy_limit=0.50,
        efficacy_cutoff=0.95,
        final=True,
        profile="safe",
    )
    assert safe_dec.action == "stop" and safe_dec.pair is None

    leg_dec = cibolus_decision(
        fit,
        treated,
        toxicity_limit=0.15,
        toxicity_cutoff=0.95,
        efficacy_limit=0.50,
        efficacy_cutoff=0.95,
        final=True,
        profile="legacy_1_1",
        total_failures=0,
        total_toxicities=2,
    )
    assert leg_dec.action == "select" and leg_dec.pair == (1, 0)

    leg_stop = cibolus_decision(
        fit,
        treated,
        toxicity_limit=0.15,
        toxicity_cutoff=0.95,
        efficacy_limit=0.50,
        efficacy_cutoff=0.95,
        final=True,
        profile="legacy_1_1",
        total_failures=0,
        total_toxicities=4,
    )
    assert leg_stop.action == "stop" and leg_stop.pair is None


@pytest.mark.skipif(
    not (
        Path(__file__).resolve().parent.parent / "research" / "raw" / "CiBolus" / "extracted"
    ).is_dir(),
    reason="local cached CiBolus extracted archive not present",
)
def test_cached_cibolus_v1_1_directory_and_36p_data() -> None:
    folder = Path(__file__).resolve().parent.parent / "research" / "raw" / "CiBolus" / "extracted"
    bundle = read_cibolus_desktop_directory(
        folder,
        patient_path=folder / "CiBolus_ExampleTrialData_36P.txt",
        strict_scenarios=False,
    )
    assert bundle.utility_identifier == 1
    assert len(bundle.scenarios) == 5
    assert len(bundle.skipped_scenarios) == 1 and bundle.skipped_scenarios[0][0] == 2
    assert len(bundle.observations) == 36
    assert bundle.observations[:12] == cibolus_iatpa_table4_first12_observations()
    assert sum(1 for obs in bundle.observations if obs.kind == "failure") == 12
    assert sum(1 for obs in bundle.observations if obs.toxicity) == 4
    np.testing.assert_allclose(bundle.spec.prior.mean, cibolus_native_prior().mean)
    np.testing.assert_allclose(bundle.spec.utility, cibolus_iatpa_table1_spec().utility)
