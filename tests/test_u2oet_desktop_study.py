"""Tests for U2OET desktop bundle parsing, section 4.3 histograms, OC batches, and reports."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from mdanderson_stats.u2oet import U2OETMarginal, u2oet_probabilities
from mdanderson_stats.u2oet_decision import (
    U2OETCriteria,
    U2OETPosterior,
    u2oet_allocation,
    u2oet_posterior,
)
from mdanderson_stats.u2oet_desktop_study import (
    map_u2oet_native_priors,
    merge_u2oet_desktop_batches,
    parse_u2oet_default_utility,
    parse_u2oet_model_params,
    parse_u2oet_raw_doses,
    parse_u2oet_scenario_text,
    parse_u2oet_simulation_params,
    parse_u2oet_trial_params,
    parse_u2oet_utility_text,
    read_u2oet_desktop_batch,
    read_u2oet_desktop_bundle,
    read_u2oet_desktop_directory,
    read_u2oet_desktop_study,
    simulate_u2oet_desktop,
    u2oet_native_acceptability,
    u2oet_native_parameter_names,
    unmap_u2oet_native_priors,
)
from mdanderson_stats.u2oet_fit import fit_u2oet, u2oet_parameter_names
from mdanderson_stats.u2oet_patients import (
    u2oet_native_cohort_state,
    u2oet_next_patient,
    u2oet_patients,
)
from mdanderson_stats.u2oet_report import (
    read_u2oet_study_report_json,
    u2oet_posterior_histograms,
    u2oet_study_report_html,
    u2oet_study_report_json,
)
from mdanderson_stats.u2oet_simulation import U2OETTrial
from mdanderson_stats.u2oet_summary import summarize_u2oet_trials

_EXTRACTED_DIR = Path(__file__).resolve().parent.parent / "research" / "raw" / "U2OET" / "extracted"
_EXAMPLE_FOLDERS = [
    ("Model_CMI/4E_4T", "cmi", 4, 4, None),
    ("Model_GAO/3E_3T_Upper2", "gao", 3, 3, None),
    ("Model_GAO/4E_4T", "gao", 4, 4, None),
    ("Model_PDS/2E_2T", "pds", 2, 2, "Example_Data_2E_2T.txt"),
    ("Model_PDS/3E_3T_Lower2", "pds", 3, 3, None),
    ("Model_PDS/3E_3T_Upper2", "pds", 3, 3, None),
    ("Model_PDS/4E_4T", "pds", 4, 4, "Example_Data_E4T4.txt"),
    ("Model_PDS+CMI/4E_4T", "pds+cmi", 4, 4, "Example_Data_E4T4.txt"),
]


def _synthetic_bundle(*, use_guide_keys: bool = True) -> dict[str, str]:
    if use_guide_keys:
        model_txt = "NumDoses_1 2\nNumDoses_2 2\nNumEffLevels 2\nNumToxLevels 2\nModelType 4\n"
        trial_txt = (
            "NumPatients 9\n"
            "CohortSize 3\n"
            "DoseStart_1 1\n"
            "DoseStart_2 1\n"
            "LowestUnacceptableToxLevel 1\n"
            "MaxProbTox 0.45\n"
            "UpperAcceptablePiToxCutoff 0.90\n"
            "LowestAcceptableEffLevel 1\n"
            "MinProbEff 0.40\n"
            "UpperAcceptablePiEffCutoff 0.90\n"
            "UseHybridGreedyArandAssignment 1\n"
            "NumPatientSurplusBeforeRandomize 3\n"
            "RandomizeAmongOnlyTop2Doses 1\n"
            "RandomizeAmongOnlyTop3Doses 0\n"
            "RandomizeAmongOnlyTop4Doses 0\n"
            "MinDaysToEfficacy 42\n"
            "MaxDaysToEfficacy 42\n"
            "MinDaysToToxicity 42\n"
            "MaxDaysToToxicity 42\n"
            "MeanDaysBetweenArrivals 20\n"
        )
    else:
        model_txt = (
            "TrialType 2\n"
            "ModelType 4\n"
            "NumDoses_Agent1 2\n"
            "NumDoses_Agent2 2\n"
            "NumEffLevels 2\n"
            "NumToxLevels 2\n"
        )
        trial_txt = (
            "NumPatients 9\n"
            "CohortSize_First 3\n"
            "CohortSize_NewDose 3\n"
            "CohortSize_OldDose 3\n"
            "DoseStart_Agent1 1\n"
            "DoseStart_Agent2 1\n"
            "LowestUnacceptableToxLevel 1\n"
            "MaxProbTox 0.45\n"
            "UpperAcceptablePiToxCutoff 0.90\n"
            "LowestAcceptableEffLevel 1\n"
            "MinProbEff 0.40\n"
            "UpperAcceptablePiEffCutoff 0.90\n"
            "UseHybridGreedyArandAlgorithm 1\n"
            "NumPatientSurplusBeforeRandomize 3\n"
            "RandomizeByMeanUtility 1\n"
            "RandomizeAmongOnlyTop2Doses 1\n"
            "RandomizeAmongOnlyTop3Doses 0\n"
            "RandomizeAmongOnlyTop4Doses 0\n"
            "MinDaysToEfficacy 42\n"
            "MaxDaysToEfficacy 42\n"
            "MinDaysToToxicity 42\n"
            "MaxDaysToToxicity 42\n"
            "MeanDaysBetweenArrivals 20\n"
        )
    return {
        "U2OET_ModelParams.txt": model_txt,
        "U2OET_RawDoses.txt": "1 2\n10 20\n",
        "U2OET_DefaultUtility.txt": "1\n",
        "U2OET_Utility_1.txt": "0 0 25\n0 1 0\n1 0 100\n1 1 50\n",
        "U2OET_TrialParams.txt": trial_txt,
        "U2OET_SimulationParams.txt": (
            "OutputLevel 0\n"
            "DetailLevel 3\n"
            "TargetMCSERatio 0.03\n"
            "TargetMCSERatio_Treat 0.005\n"
            "NumChains 2\n"
            "BurnInSamples 64\n"
            "DistributionSave 1\n"
        ),
        "U2OET_Scenario_1.txt": (
            "0.1\n"
            "1 1 0.60 0.40 0.85 0.15\n"
            "1 2 0.40 0.60 0.80 0.20\n"
            "2 1 0.35 0.65 0.70 0.30\n"
            "2 2 0.20 0.80 0.40 0.60\n"
        ),
        "U2OET_PriorMeans.txt": "\n".join(str(0.1 * i) for i in range(13)) + "\n",
        "U2OET_PriorStdDeviations.txt": "\n".join("20" for _ in range(35)) + "\n",
    }


def _illustrative_binary_priors(model: str = "pds") -> tuple[np.ndarray, np.ndarray]:
    names = u2oet_parameter_names(2, 2, model=model)[:-1]
    mean = np.array([0.5 if ".slope." in name else 0.0 for name in names], dtype=float)
    sd = np.full(mean.size, 0.35, dtype=float)
    return mean, sd


@pytest.mark.skipif(
    not _EXTRACTED_DIR.is_dir(),
    reason="local cached U2OET extracted archive not present",
)
@pytest.mark.parametrize(("rel_path", "model", "le", "lt", "data_name"), _EXAMPLE_FOLDERS)
def test_cached_u2oet_example_folders_parse_and_roundtrip(rel_path, model, le, lt, data_name):
    folder = _EXTRACTED_DIR / rel_path
    patient_path = None if data_name is None else folder / data_name
    study = read_u2oet_desktop_directory(folder, patient_path=patient_path)
    assert study.model == model
    assert study.dose_counts == (3, 3)
    assert study.efficacy_levels == le
    assert study.toxicity_levels == lt
    assert study.fixed_cohort_size == 3
    assert study.cohort_sizes == (3, 3, 3)
    assert study.initial_dose_pair == (0, 1)
    assert len(study.scenarios) == 12
    assert study.raw_native_prior_means is not None
    assert study.raw_native_prior_sds is not None
    if model == "gao":
        assert study.prior_mean is None
        assert study.prior_sd is None
        gao_m, gao_s = map_u2oet_native_priors(
            study.raw_native_prior_means,
            study.raw_native_prior_sds,
            efficacy_levels=le,
            toxicity_levels=lt,
            model="gao",
        )
        assert gao_m.size == len(u2oet_native_parameter_names(le, lt, model="gao")) - 1
        assert gao_s.shape == gao_m.shape
    else:
        expected_dim = len(u2oet_parameter_names(le, lt, model=model)) - 1
        assert study.prior_mean is not None and study.prior_mean.shape == (expected_dim,)
        assert study.prior_sd is not None and study.prior_sd.shape == (expected_dim,)
        assert any("verified u2oet.exe v1.8" in note.lower() for note in study.input_notes)
    if data_name is not None:
        pts = study.patients_summary()
        assert int(pts.treated.sum()) == 60
        assert int(pts.complete.sum()) == 60
    saved = study.to_json()
    reopened = read_u2oet_desktop_study(saved)
    assert reopened.to_json() == saved


def test_parsers_cover_guide_and_bundled_keywords_and_reject_invalid():
    guide_study = read_u2oet_desktop_bundle(_synthetic_bundle(use_guide_keys=True))
    bundled_study = read_u2oet_desktop_bundle(_synthetic_bundle(use_guide_keys=False))
    assert guide_study.model == bundled_study.model == "pds"
    assert guide_study.dose_counts == bundled_study.dose_counts == (2, 2)
    assert guide_study.fixed_cohort_size == bundled_study.fixed_cohort_size == 3
    assert guide_study.cohort_sizes == bundled_study.cohort_sizes == (3, 3, 3)
    assert guide_study.initial_dose_pair == bundled_study.initial_dose_pair == (0, 0)
    assert guide_study.top_randomization == bundled_study.top_randomization == 2
    assert guide_study.greedy is False
    assert guide_study.prior_mean is not None and guide_study.prior_mean.shape == (12,)
    assert bundled_study.raw_native_prior_means is not None
    assert len(bundled_study.raw_native_prior_means) == 13
    assert len(bundled_study.raw_native_prior_sds or ()) == 35
    unmapped = read_u2oet_desktop_bundle(
        _synthetic_bundle(use_guide_keys=True), map_native_priors=False
    )
    assert unmapped.prior_mean is None
    assert read_u2oet_desktop_study(guide_study.to_json()).to_json() == guide_study.to_json()

    # Direct standalone parser checks
    mp = parse_u2oet_model_params("NumDoses_1 3\nNumDoses_2 4\nNumEffLevels 3\nNumToxLevels 2\n")
    assert mp.model == "pds" and mp.model_type_id == 4 and mp.dose_counts == (3, 4)
    d1, d2 = parse_u2oet_raw_doses("1 2 3\n5 10 15 20\n", dose_counts=(3, 4))
    assert d1.shape == (3,) and d2.shape == (4,)
    assert parse_u2oet_default_utility("2\n") == 2
    u = parse_u2oet_utility_text(
        "0 0 20\n0 1 0\n1 0 100\n1 1 50\n", efficacy_levels=2, toxicity_levels=2
    )
    assert u.shape == (2, 2) and not u.flags.writeable
    sim = parse_u2oet_simulation_params("DistributionSaveOption 1\nNumChains 4\n")
    assert sim["DistributionSave"] == 1.0
    scen = parse_u2oet_scenario_text(
        "1 1 0.5 0.5 0.8 0.2\n1 2 0.4 0.6 0.7 0.3\n2 1 0.3 0.7 0.6 0.4\n2 2 0.2 0.8 0.5 0.5\n",
        identifier=5,
        dose_counts=(2, 2),
        efficacy_levels=2,
        toxicity_levels=2,
    )
    assert scen.association == 0.0 and scen.identifier == 5

    # Rejections
    with pytest.raises(ValueError, match="exactly one"):
        parse_u2oet_model_params(
            "NumDoses_1 2\nNumDoses_Agent1 2\nNumDoses_2 2\nNumEffLevels 2\nNumToxLevels 2\n"
        )
    with pytest.raises(ValueError, match="unsupported ModelType"):
        parse_u2oet_model_params(
            "ModelType 99\nNumDoses_1 2\nNumDoses_2 2\nNumEffLevels 2\nNumToxLevels 2\n"
        )
    with pytest.raises(ValueError, match="cannot mix CohortSize"):
        parse_u2oet_trial_params(
            _synthetic_bundle(use_guide_keys=True)["U2OET_TrialParams.txt"]
            + "CohortSize_First 3\n",
            dose_counts=(2, 2),
            efficacy_levels=2,
            toxicity_levels=2,
        )
    with pytest.raises(ValueError, match="at most one"):
        parse_u2oet_trial_params(
            _synthetic_bundle(use_guide_keys=True)["U2OET_TrialParams.txt"].replace(
                "RandomizeAmongOnlyTop3Doses 0", "RandomizeAmongOnlyTop3Doses 1"
            ),
            dose_counts=(2, 2),
            efficacy_levels=2,
            toxicity_levels=2,
        )
    with pytest.raises(ValueError, match="duplicate saved-study key"):
        read_u2oet_desktop_study('{"schema":"mdanderson-stats.u2oet-desktop-study","schema":"x"}')


def test_section_4_3_posterior_histograms_exact_bins_and_draw_level_sums(tmp_path):
    # Construct 3 hand-verified draws on a 3x3 dose grid with 4E x 4T.
    # At D(1,2) -> zero-based (0,1) -> file D2:
    #   Draw 0: PE=[0.20, 0.20, 0.30, 0.30] -> PEff=0.60 (bin 60), whereas PE2=30 & PE3=30!
    #           PT=[0.70, 0.10, 0.15, 0.05] -> PTox=0.20 (bin 20), whereas PT2=15 & PT3=5!
    #   Draw 1: PE=[0.00, 0.00, 0.00, 1.00] -> PE3=100 -> bin 99, PEff=100 -> bin 99, PE0=0 -> bin 0
    #           PT=[1.00, 0.00, 0.00, 0.00] -> PT0=100 -> bin 99, PTox=0 -> bin 0
    #   Draw 2: PE=[0.10, 0.10, 0.405, 0.395] -> PE2=40, PE3=39, PEff=80.0->bin 80
    #           PT=[0.10, 0.10, 0.40, 0.40] -> PT2=40->bin 40, PT3=40->bin 40, PTox=80->bin 80
    draws = np.zeros((3, 3, 3, 4, 4), dtype=float)
    # Default uniform independent marginals everywhere
    base_e = np.array([0.25, 0.25, 0.25, 0.25])
    base_t = np.array([0.25, 0.25, 0.25, 0.25])
    draws[...] = base_e[:, None] * base_t[None, :]

    e0, t0 = np.array([0.20, 0.20, 0.30, 0.30]), np.array([0.70, 0.10, 0.15, 0.05])
    e1, t1 = np.array([0.00, 0.00, 0.00, 1.00]), np.array([1.00, 0.00, 0.00, 0.00])
    e2, t2 = np.array([0.10, 0.10, 0.405, 0.395]), np.array([0.10, 0.10, 0.40, 0.40])
    draws[0, 0, 1] = np.outer(e0, t0)
    draws[1, 0, 1] = np.outer(e1, t1)
    draws[2, 0, 1] = np.outer(e2, t2)

    utility = np.array(
        [
            [25.0, 20.0, 10.0, 0.0],
            [55.0, 35.0, 25.0, 10.0],
            [80.0, 70.0, 50.0, 25.0],
            [100.0, 90.0, 70.0, 40.0],
        ]
    )
    criteria = U2OETCriteria(efficacy_level=2, toxicity_level=2)
    hist = u2oet_posterior_histograms(draws, utility, criteria=criteria, patient_count=18)

    assert not hist.counts.flags.writeable
    assert hist.quantities == (
        "PE0",
        "PE1",
        "PE2",
        "PE3",
        "PT0",
        "PT1",
        "PT2",
        "PT3",
        "PUtil",
        "PEff",
        "PTox",
    )
    # Row-major 1-based filename mapping per guide section 4.3
    assert hist.filename(0, 0) == "PiE_PiT_U_D1_P18.txt"
    assert hist.filename(0, 1) == "PiE_PiT_U_D2_P18.txt"
    assert hist.filename(0, 2) == "PiE_PiT_U_D3_P18.txt"
    assert hist.filename(1, 0) == "PiE_PiT_U_D4_P18.txt"
    assert hist.filename(2, 2) == "PiE_PiT_U_D9_P18.txt"
    assert np.all(hist.counts.sum(axis=2) == 3)

    q_idx = {name: idx for idx, name in enumerate(hist.quantities)}
    c = hist.counts[0, 1]
    # PEff bins: 60 (draw 0), 99 (draw 1 at 100%), 80 (draw 2)
    assert c[60, q_idx["PEff"]] == 1
    assert c[99, q_idx["PEff"]] == 1
    assert c[80, q_idx["PEff"]] == 1
    # Confirm PEff is NOT the sum of PE2 + PE3 histogram counts (bin 30 has PE2=1, PE3=1, PEff=0)
    assert c[30, q_idx["PE2"]] == 1
    assert c[30, q_idx["PE3"]] == 1
    assert c[30, q_idx["PEff"]] == 0
    # PTox bins: 20 (draw 0), 0 (draw 1), 80 (draw 2)
    assert c[20, q_idx["PTox"]] == 1
    assert c[0, q_idx["PTox"]] == 1
    assert c[80, q_idx["PTox"]] == 1
    assert c[40, q_idx["PT2"]] == 1 and c[40, q_idx["PT3"]] == 1 and c[40, q_idx["PTox"]] == 0
    # Draw 1 utility is 100.0 -> bin 99
    assert c[99, q_idx["PUtil"]] == 1

    text = hist.to_text(0, 1)
    lines = text.strip().splitlines()
    assert len(lines) == 100
    assert lines[0].startswith("0 ")
    assert lines[99].startswith("99 ")
    assert len(lines[0].split()) == 1 + len(hist.quantities)

    written = hist.write_files(tmp_path)
    assert len(written) == 9
    assert (tmp_path / "PiE_PiT_U_D2_P18.txt").read_text(encoding="utf-8") == text

    # Also accepts 6D (chain, draw, m1, m2, le, lt)
    hist_6d = u2oet_posterior_histograms(
        draws.reshape(1, 3, 3, 3, 4, 4), utility, criteria=criteria, patient_count=18
    )
    assert np.array_equal(hist_6d.counts, hist.counts)


def test_multibatch_oc_simulation_merge_exact_equivalence_and_reports():
    mean, sd = _illustrative_binary_priors("pds")
    study = read_u2oet_desktop_bundle(
        _synthetic_bundle(use_guide_keys=True), prior_mean=mean, prior_sd=sd
    )
    scenario = study.scenario(1)
    common = dict(
        seed=77001,
        final_scope="acceptable",
        draws=16,
        warmup=8,
        chains=2,
        coordinate_updates=False,
    )
    trials_captured: list[U2OETTrial] = []
    combined_direct = simulate_u2oet_desktop(
        study,
        scenario,
        repetitions=4,
        first_trial=0,
        on_trial=lambda _idx, trial: trials_captured.append(trial),
        **common,
    )
    part_a = simulate_u2oet_desktop(study, scenario, repetitions=2, first_trial=0, **common)
    part_b = simulate_u2oet_desktop(study, scenario, repetitions=2, first_trial=2, **common)
    merged = merge_u2oet_desktop_batches(part_a, part_b)

    assert merged.trials == 4
    assert merged.configuration_sha256 == combined_direct.configuration_sha256
    assert np.allclose(merged.totals, combined_direct.totals, rtol=1e-14, atol=1e-12)
    assert np.allclose(
        merged.squared_totals, combined_direct.squared_totals, rtol=1e-14, atol=1e-12
    )
    assert np.isclose(merged.rselect_total, combined_direct.rselect_total, rtol=1e-14, atol=1e-12)
    assert np.isclose(
        merged.rselect_squared_total, combined_direct.rselect_squared_total, rtol=1e-14, atol=1e-12
    )
    m_sum, d_sum = merged.summary(), combined_direct.summary()
    assert set(m_sum) == set(d_sum)
    for key in m_sum:
        for stat in ("mean", "mcse"):
            if m_sum[key][stat] is None:
                assert d_sum[key][stat] is None
            else:
                assert np.isclose(
                    float(m_sum[key][stat]),  # type: ignore[arg-type]
                    float(d_sum[key][stat]),  # type: ignore[arg-type]
                    rtol=1e-13,
                    atol=1e-12,
                )

    # Batch JSON round-trip and CSV export
    reopened_batch = read_u2oet_desktop_batch(merged.to_json())
    assert reopened_batch.configuration_sha256 == merged.configuration_sha256
    assert reopened_batch.trials == 4
    csv_text = reopened_batch.to_csv()
    assert "configuration_sha256" in csv_text and "rselect" in csv_text

    # Reject overlapping segments and mismatched configs
    with pytest.raises(ValueError, match="overlapping"):
        merge_u2oet_desktop_batches(part_a, part_a)
    other_scope = simulate_u2oet_desktop(
        study,
        scenario,
        repetitions=1,
        first_trial=10,
        seed=77001,
        final_scope="tried",
        draws=16,
        warmup=8,
        chains=2,
        coordinate_updates=False,
    )
    with pytest.raises(ValueError, match="identical"):
        merge_u2oet_desktop_batches(part_a, other_scope)

    # Full study JSON & HTML report with conduct posterior + decision + batch + OC + histograms
    study_with_pts = read_u2oet_desktop_bundle(
        _synthetic_bundle(use_guide_keys=True),
        patient_text="1 1 1 1 0\n2 1 1 -1 0\n3 1 1 1 -1\n",
        prior_mean=mean,
        prior_sd=sd,
    )
    pts = study_with_pts.patients_summary()
    fit = fit_u2oet(
        study_with_pts.doses1,
        study_with_pts.doses2,
        pts.complete,
        toxicity_only=pts.toxicity_only,
        prior_mean=mean,
        prior_sd=sd,
        draws=16,
        warmup=8,
        chains=2,
        rng=np.random.default_rng(77002),
    )
    post = u2oet_posterior(
        fit.joint.reshape(-1, 2, 2, 2, 2),
        study_with_pts.utility,
        criteria=study_with_pts.criteria(),
    )
    next_dec = u2oet_next_patient(
        post,
        pts,
        cohort_size=study_with_pts.fixed_cohort_size or 3,
        max_patients=int(study_with_pts.trial_parameters["NumPatients"]),
        initial=study_with_pts.initial_dose_pair,
    )
    alloc_dec = u2oet_allocation(post, pts.treated, initial=study_with_pts.initial_dose_pair)
    hist = u2oet_posterior_histograms(
        fit.joint, study_with_pts.utility, criteria=study_with_pts.criteria(), patient_count=3
    )
    oc = summarize_u2oet_trials(trials_captured)

    report_json = u2oet_study_report_json(
        study_with_pts,
        posterior=post,
        decision=next_dec,
        batch=merged,
        operating_characteristics=oc,
        histograms=hist,
        title="U2OET <Test> Report",
    )
    parsed = read_u2oet_study_report_json(report_json)
    assert parsed["schema"] == "mdanderson-stats.u2oet-study-report"
    contracts = parsed["unverified_native_contracts"]
    assert isinstance(contracts, dict)
    assert contracts["native_prior_vector_ordering_verified"] is True
    assert contracts["native_make_final_decision_verified"] is True
    assert contracts["native_rng_or_report_byte_identity"] is False
    assert contracts["clinical_validation"] is False

    # Also check U2OETAllocation branch
    alloc_json = u2oet_study_report_json(study_with_pts, posterior=post, decision=alloc_dec)
    assert json.loads(alloc_json)["decision"]["kind"] == "new_cohort_allocation"

    report_html = u2oet_study_report_html(
        study_with_pts,
        posterior=post,
        decision=next_dec,
        batch=merged,
        operating_characteristics=oc,
        histograms=hist,
        title="U2OET <script> Report",
    )
    assert "<!doctype html>" in report_html
    assert "<script>" not in report_html
    assert "&lt;script&gt;" in report_html
    assert "U2OET.exe" in report_html
    assert "MakeFinalDecision" in report_html
    assert "U2OET_PriorMeans.txt" in report_html
    assert "PiE_PiT_U_D1_P3.txt" in report_html


def test_batch_supports_verified_split_cohorts_and_rejects_missing_priors():
    bundle = _synthetic_bundle(use_guide_keys=False)
    bundle["U2OET_TrialParams.txt"] = bundle["U2OET_TrialParams.txt"].replace(
        "CohortSize_NewDose 3", "CohortSize_NewDose 2"
    )
    mean, sd = _illustrative_binary_priors("pds")
    study = read_u2oet_desktop_bundle(bundle, prior_mean=mean, prior_sd=sd)
    assert study.fixed_cohort_size is None
    assert study.cohort_sizes == (3, 2, 3)
    assert any("split-cohort" in note.lower() for note in study.input_notes)
    batch = simulate_u2oet_desktop(
        study,
        study.scenario(1),
        repetitions=2,
        seed=77009,
        final_scope="native",
        draws=12,
        warmup=6,
        chains=2,
        coordinate_updates=False,
    )
    assert batch.trials == 2
    reopened = read_u2oet_desktop_batch(batch.to_json())
    assert reopened.configuration_sha256 == batch.configuration_sha256

    no_prior = read_u2oet_desktop_bundle(
        _synthetic_bundle(use_guide_keys=True), map_native_priors=False
    )
    with pytest.raises(ValueError, match="prior_mean and prior_sd are required"):
        simulate_u2oet_desktop(
            no_prior, no_prior.scenario(1), repetitions=1, seed=1, draws=8, warmup=0, chains=2
        )


def test_native_reference_fixture_parameter_indices_likelihood_and_allocation():
    fixture_path = Path(__file__).resolve().parent / "fixtures" / "u2oet-native-reference.json"
    ref = json.loads(fixture_path.read_text(encoding="utf-8"))

    # 1. Verified native parameter ordering across all 4 ModelTypes
    idx_ref = ref["native_parameter_indices"]
    assert list(u2oet_native_parameter_names(2, 2, model="pds")) == idx_ref["pds_2e_2t"]
    assert list(u2oet_native_parameter_names(4, 4, model="pds")) == idx_ref["pds_4e_4t"]
    assert list(u2oet_native_parameter_names(4, 4, model="cmi")) == idx_ref["cmi_4e_4t"]
    assert list(u2oet_native_parameter_names(4, 4, model="pds+cmi")) == idx_ref["pds_cmi_4e_4t"]
    assert list(u2oet_native_parameter_names(4, 4, model="gao")) == idx_ref["gao_4e_4t"]

    # Round-trip map / unmap for every model
    for model, le, lt in (
        ("pds", 2, 2),
        ("pds", 4, 4),
        ("cmi", 4, 4),
        ("pds+cmi", 4, 4),
        ("gao", 4, 4),
    ):
        native_names = u2oet_native_parameter_names(le, lt, model=model)
        raw_m = np.arange(1.0, len(native_names) + 1.0)
        raw_s = np.full(35, 10.0)
        py_m, py_s = map_u2oet_native_priors(
            raw_m, raw_s, efficacy_levels=le, toxicity_levels=lt, model=model
        )
        back_m, back_s = unmap_u2oet_native_priors(
            py_m,
            py_s,
            efficacy_levels=le,
            toxicity_levels=lt,
            model=model,
            association_mean=float(raw_m[-1]),
            association_sd=10.0,
        )
        np.testing.assert_allclose(back_m, raw_m)
        np.testing.assert_allclose(back_s, raw_s[: len(native_names)])

    # 2. Live U2OET.exe Model_PDS/2E_2T 60P LogLikelihoodAtMean, LogPriorAtMean & top-3 ARand
    live = ref["live_pds_2e_2t_60p"]
    doses1 = np.asarray(live["doses1"], dtype=float)
    doses2 = np.asarray(live["doses2"], dtype=float)
    counts = np.asarray(live["complete_counts_e_t"], dtype=float)
    post_native = np.asarray(live["native_posterior_mean_params"], dtype=float)
    prior_native = np.asarray(live["native_prior_means"], dtype=float)
    sd_val = float(live["native_prior_sd_scalar"])

    py_post_m, _ = map_u2oet_native_priors(
        post_native, np.full(13, sd_val), efficacy_levels=2, toxicity_levels=2, model="pds"
    )
    py_prior_m, py_prior_s = map_u2oet_native_priors(
        prior_native, np.full(35, sd_val), efficacy_levels=2, toxicity_levels=2, model="pds"
    )
    eff_m = U2OETMarginal(
        intercepts=np.array([py_post_m[0]]),
        slopes=np.array([[py_post_m[1], py_post_m[2]]]),
        powers=np.exp(np.array([py_post_m[3], py_post_m[4]])),
        link=float(np.exp(py_post_m[5])),
    )
    tox_m = U2OETMarginal(
        intercepts=np.array([py_post_m[6]]),
        slopes=np.array([[py_post_m[7], py_post_m[8]]]),
        powers=np.exp(np.array([py_post_m[9], py_post_m[10]])),
        link=float(np.exp(py_post_m[11])),
    )
    probs = u2oet_probabilities(
        doses1, doses2, efficacy=eff_m, toxicity=tox_m, association=float(post_native[-1])
    )
    ll_at_mean = float(np.sum(counts * probs.log_joint))
    assert np.isclose(ll_at_mean, float(live["log_likelihood_at_mean"]), atol=2e-3)

    lp_at_mean = float(
        np.sum(
            -0.5 * np.log(2.0 * np.pi)
            - np.log(py_prior_s)
            - 0.5 * ((py_post_m - py_prior_m) / py_prior_s) ** 2
        )
    )
    assert np.isclose(lp_at_mean, float(live["log_prior_at_mean"]), atol=2e-3)

    # Exact top-3 utility-proportional randomization probabilities match U2OET.exe to 5 decimals
    u_grid = np.asarray(live["posterior_mean_utility"], dtype=float)
    pe_grid = np.asarray(live["prob_inefficacious"], dtype=float)
    pt_grid = np.asarray(live["prob_toxic"], dtype=float)
    post_ref = U2OETPosterior(
        mean_utility=u_grid,
        inefficacy_probability=pe_grid,
        toxicity_probability=pt_grid,
        acceptable=np.ones((3, 3), dtype=bool),
        draws=int(live["mcmc_samples_kept"]),
    )
    alloc = u2oet_allocation(
        post_ref,
        np.asarray(live["treated_counts"], dtype=float),
        surplus=3,
        top=3,
        initial=(0, 1),
        greedy=False,
    )
    assert alloc.best == (1, 1)  # 1-based (2, 2)
    np.testing.assert_allclose(
        alloc.probabilities,
        np.asarray(live["randomization_probabilities_top3"], dtype=float),
        atol=2e-5,
    )


def test_native_split_cohort_state_and_legacy_1_8_acceptability_profiles():
    # Split cohort (First=3, NewDose=2, OldDose=4):
    # Patients 1-3 at (1,1): first cohort closes at 3.
    recs_3 = np.array([[1, 1, 1, 1, 0], [2, 1, 1, 1, 0], [3, 1, 1, 1, 0]], dtype=float)
    st3 = u2oet_native_cohort_state(
        u2oet_patients(recs_3, dose_counts=(3, 3), efficacy_levels=2, toxicity_levels=2),
        cohort_sizes=(3, 2, 4),
    )
    assert st3.stage == "first" and st3.cohort_size == 3 and not st3.in_open_cohort

    # Patient 4 moves to new dose (1,2): new-dose cohort of size 2 opens (position 1).
    recs_4 = np.vstack([recs_3, [4, 1, 2, 1, 0]])
    st4 = u2oet_native_cohort_state(
        u2oet_patients(recs_4, dose_counts=(3, 3), efficacy_levels=2, toxicity_levels=2),
        cohort_sizes=(3, 2, 4),
    )
    assert st4.stage == "new_dose" and st4.cohort_size == 2 and st4.in_open_cohort
    assert st4.cohort_position == 1

    # Patient 5 at (1,2): new-dose cohort closes (trailing=2 == c_new).
    recs_5 = np.vstack([recs_4, [5, 1, 2, 1, 0]])
    st5 = u2oet_native_cohort_state(
        u2oet_patients(recs_5, dose_counts=(3, 3), efficacy_levels=2, toxicity_levels=2),
        cohort_sizes=(3, 2, 4),
    )
    assert st5.stage == "new_dose" and not st5.in_open_cohort

    # Patient 6 returns to old dose (1,1): old-dose cohort of size 4 opens!
    recs_6 = np.vstack([recs_5, [6, 1, 1, 1, 0]])
    st6 = u2oet_native_cohort_state(
        u2oet_patients(recs_6, dose_counts=(3, 3), efficacy_levels=2, toxicity_levels=2),
        cohort_sizes=(3, 2, 4),
    )
    assert st6.stage == "old_dose" and st6.cohort_size == 4 and st6.in_open_cohort
    assert st6.cohort_position == 1

    # Legacy v1.8 acceptability: lowest-dose D(1,1) restoration when total_bad_tox < 3
    pts_2tox = u2oet_patients(
        np.array([[1, 1, 1, 0, 1], [2, 1, 1, 0, 1]], dtype=float),
        dose_counts=(2, 2),
        efficacy_levels=2,
        toxicity_levels=2,
    )
    high_tox_post = U2OETPosterior(
        mean_utility=np.array([[30.0, 25.0], [20.0, 15.0]]),
        inefficacy_probability=np.zeros((2, 2)),
        toxicity_probability=np.full((2, 2), 0.99),
        acceptable=np.zeros((2, 2), dtype=bool),
        draws=100,
    )
    crit = U2OETCriteria(
        efficacy_level=1,
        toxicity_level=1,
        min_efficacy=0.40,
        max_toxicity=0.45,
        inefficacy_cutoff=0.90,
        toxicity_cutoff=0.90,
    )
    safe_res = u2oet_native_acceptability(high_tox_post, pts_2tox, criteria=crit, profile="safe")
    assert (
        safe_res.n_acceptable == 0 and safe_res.best is None and not safe_res.lowest_dose_restored
    )
    leg_res = u2oet_native_acceptability(
        high_tox_post, pts_2tox, criteria=crit, profile="legacy_1_8"
    )
    assert leg_res.lowest_dose_restored is True
    assert leg_res.n_acceptable == 1 and leg_res.best == (0, 0)
    assert int(leg_res.status[0, 0]) == 1 and int(leg_res.status[0, 1]) == -2

    # Downward inefficacy propagation in legacy_1_8: (1,2) inefficacious marks (1,1) too
    pts_ineff = u2oet_patients(
        np.array(
            [
                [1, 1, 1, 1, 0],
                [2, 1, 2, 0, 0],
                [3, 1, 2, 0, 0],
                [4, 1, 2, 0, 0],
                [5, 1, 2, 0, 0],
            ],
            dtype=float,
        ),
        dose_counts=(2, 2),
        efficacy_levels=2,
        toxicity_levels=2,
    )
    ineff_post = U2OETPosterior(
        mean_utility=np.array([[40.0, 45.0], [50.0, 55.0]]),
        inefficacy_probability=np.array([[0.50, 0.95], [0.10, 0.05]]),
        toxicity_probability=np.zeros((2, 2)),
        acceptable=np.array([[True, False], [True, True]]),
        draws=100,
    )
    leg_ineff = u2oet_native_acceptability(
        ineff_post, pts_ineff, criteria=crit, profile="legacy_1_8"
    )
    assert int(leg_ineff.status[0, 1]) == -1 and int(leg_ineff.status[0, 0]) == -1
