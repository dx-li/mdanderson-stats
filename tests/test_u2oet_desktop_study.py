"""Tests for U2OET desktop bundle parsing, section 4.3 histograms, OC batches, and reports."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from mdanderson_stats.u2oet_decision import U2OETCriteria, u2oet_allocation, u2oet_posterior
from mdanderson_stats.u2oet_desktop_study import (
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
)
from mdanderson_stats.u2oet_fit import fit_u2oet, u2oet_parameter_names
from mdanderson_stats.u2oet_patients import u2oet_next_patient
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
    assert study.initial_dose_pair == (0, 1)
    assert len(study.scenarios) == 12
    assert study.prior_mean is None
    assert study.prior_sd is None
    assert study.raw_native_prior_means is not None
    assert study.raw_native_prior_sds is not None
    assert any("unverified" in note.lower() for note in study.input_notes)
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
    assert guide_study.initial_dose_pair == bundled_study.initial_dose_pair == (0, 0)
    assert guide_study.top_randomization == bundled_study.top_randomization == 2
    assert guide_study.greedy is False
    assert guide_study.prior_mean is None
    assert bundled_study.raw_native_prior_means is not None
    assert len(bundled_study.raw_native_prior_means) == 13
    assert len(bundled_study.raw_native_prior_sds or ()) == 35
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
    assert contracts["native_prior_vector_ordering_verified"] is False
    assert contracts["native_make_final_decision_verified"] is False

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


def test_batch_rejects_unverified_split_cohorts_and_missing_priors():
    bundle = _synthetic_bundle(use_guide_keys=False)
    bundle["U2OET_TrialParams.txt"] = bundle["U2OET_TrialParams.txt"].replace(
        "CohortSize_NewDose 3", "CohortSize_NewDose 2"
    )
    mean, sd = _illustrative_binary_priors("pds")
    study = read_u2oet_desktop_bundle(bundle, prior_mean=mean, prior_sd=sd)
    assert study.fixed_cohort_size is None
    assert any("split cohort" in note.lower() for note in study.input_notes)
    with pytest.raises(ValueError, match="split cohort"):
        simulate_u2oet_desktop(
            study, study.scenario(1), repetitions=1, seed=1, draws=8, warmup=0, chains=2
        )

    no_prior = read_u2oet_desktop_bundle(_synthetic_bundle(use_guide_keys=True))
    with pytest.raises(ValueError, match="explicit Python-ordered"):
        simulate_u2oet_desktop(
            no_prior, no_prior.scenario(1), repetitions=1, seed=1, draws=8, warmup=0, chains=2
        )
