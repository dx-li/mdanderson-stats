import importlib
import json

import numpy as np
import pytest

from mdanderson_stats.boin12 import BOIN12Design
from mdanderson_stats.tite_boin12_simulation import simulate_tite_boin12

tite_rep = importlib.import_module("mdanderson_stats.tite_boin12_report")


def test_tite_boin12_al_report_replays_exact_seed_and_writes_json_html(tmp_path):
    design = BOIN12Design(0.35, 0.25, early_stop_patients=9)
    truth1 = [[0.45, 0.45, 0.05, 0.05], [0.55, 0.25, 0.10, 0.10], [0.35, 0.15, 0.25, 0.25]]
    truth2 = [[0.30, 0.60, 0.05, 0.05], [0.40, 0.40, 0.10, 0.10], [0.50, 0.20, 0.15, 0.15]]
    report = tite_rep.tite_boin12_report(
        design,
        [
            tite_rep.TITEBOIN12ReportScenario("AL <1>", truth1),
            tite_rep.TITEBOIN12ReportScenario("AL & 2", truth2),
        ],
        accrual_rate=1 / 10,
        toxicity_window=30.0,
        efficacy_window=45.0,
        time_unit="days",
        cohorts=4,
        cohort_size=3,
        trials=12,
        method="al",
        seed=152,
        title="TITE-BOIN12 <AL>",
    )
    sc0 = report.scenarios[0]
    direct = simulate_tite_boin12(
        design,
        truth1,
        1 / 10,
        toxicity_window=30.0,
        efficacy_window=45.0,
        cohorts=4,
        cohort_size=3,
        trials=12,
        method="al",
        seed=sc0.scenario_seed,
    )
    np.testing.assert_allclose(sc0.selection_probability, direct.selection_probability)
    np.testing.assert_allclose(sc0.selection_mcse, direct.selection_mcse)
    np.testing.assert_allclose(sc0.mean_patients, direct.mean_patients)
    assert sc0.mean_duration == pytest.approx(direct.mean_duration)
    assert sc0.mean_accrual_stop_time == pytest.approx(direct.mean_accrual_stop_time)

    json_path = tmp_path / "al.json"
    html_path = tmp_path / "al.html"
    assert report.write_json(json_path) == json_path
    assert report.write_html(html_path) == html_path
    parsed = json.loads(json_path.read_text(encoding="utf-8"))
    assert parsed["inputs"]["method"] == "al"
    assert parsed["scenarios"][0]["scenario_seed"] == sc0.scenario_seed
    html_text = html_path.read_text(encoding="utf-8")
    assert "TITE-BOIN12 &lt;AL&gt;" in html_text
    assert "AL &lt;1&gt;" in html_text
    assert "AL &amp; 2" in html_text
    assert "Supplement S2/S7" in html_text


def test_tite_boin12_bda_report_replays_exact_seed_and_handles_single_trial_nan_json(tmp_path):
    design = BOIN12Design(0.35, 0.25)
    truth = [[0.40, 0.50, 0.05, 0.05], [0.50, 0.30, 0.10, 0.10]]
    prior = [0.25, 0.25, 0.25, 0.25]
    report = tite_rep.tite_boin12_report(
        design,
        [tite_rep.TITEBOIN12ReportScenario("BDA1", truth)],
        accrual_rate=1 / 15,
        toxicity_window=30.0,
        efficacy_window=30.0,
        cohorts=2,
        cohort_size=3,
        trials=1,
        method="bda",
        prior_concentrations=prior,
        draws=20,
        warmup=10,
        chains=2,
        seed=2026,
    )
    sc = report.scenarios[0]
    direct = simulate_tite_boin12(
        design,
        truth,
        1 / 15,
        toxicity_window=30.0,
        efficacy_window=30.0,
        cohorts=2,
        cohort_size=3,
        trials=1,
        method="bda",
        prior_concentrations=prior,
        draws=20,
        warmup=10,
        chains=2,
        seed=sc.scenario_seed,
    )
    np.testing.assert_allclose(sc.selection_probability, direct.selection_probability)
    np.testing.assert_allclose(sc.mean_patients, direct.mean_patients)

    # Single-trial NaN MCSEs must serialize cleanly to JSON null (strict allow_nan=False).
    parsed = json.loads(report.to_json())
    assert parsed["inputs"]["method"] == "bda"
    assert parsed["scenarios"][0]["duration_mcse"] is None
    assert all(val is None for val in parsed["scenarios"][0]["selection_mcse"])
    assert "BDA chains / warmup / draws" in report.to_html()


def test_tite_boin12_report_preflights_before_simulation(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("simulation must not start")

    monkeypatch.setattr(tite_rep, "simulate_tite_boin12", forbidden)
    design = BOIN12Design(0.35, 0.25)
    truth = [[0.4, 0.5, 0.05, 0.05], [0.5, 0.3, 0.1, 0.1]]
    with pytest.raises(ValueError, match="BDA requires"):
        tite_rep.tite_boin12_report(
            design,
            [tite_rep.TITEBOIN12ReportScenario("S", truth)],
            accrual_rate=0.1,
            toxicity_window=30.0,
            efficacy_window=30.0,
            method="bda",
            trials=5,
            seed=1,
        )
    with pytest.raises(ValueError, match="method='bda'"):
        tite_rep.tite_boin12_report(
            design,
            [tite_rep.TITEBOIN12ReportScenario("S", truth)],
            accrual_rate=0.1,
            toxicity_window=30.0,
            efficacy_window=30.0,
            method="al",
            draws=20,
            trials=5,
            seed=1,
        )
    with pytest.raises(ValueError, match="max_work"):
        tite_rep.tite_boin12_report(
            design,
            [tite_rep.TITEBOIN12ReportScenario("S", truth)],
            accrual_rate=0.1,
            toxicity_window=30.0,
            efficacy_window=30.0,
            cohorts=10,
            cohort_size=3,
            trials=100,
            max_work=100,
            seed=1,
        )
