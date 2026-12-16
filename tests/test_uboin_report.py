import importlib
import json

import numpy as np
import pytest

from mdanderson_stats.uboin_conduct import UBOINDesign
from mdanderson_stats.uboin_simulation import simulate_uboin, uboin_gumbel_probabilities

uboin_rep = importlib.import_module("mdanderson_stats.uboin_report")


def test_uboin_report_binary_replays_exact_seed_and_renders_appendix_and_boundaries(tmp_path):
    design = UBOINDesign(
        prior=[[0.25, 0.25], [0.25, 0.25]],
        utilities=[[30, 0], [100, 50]],
        candidate_scope="tried",
        s1=6,
        s2=12,
        max_patients=24,
    )
    sc1 = uboin_gumbel_probabilities([0.10, 0.25, 0.45], [0.20, 0.55, 0.60], association=0.2)
    sc2 = uboin_gumbel_probabilities([0.05, 0.15, 0.30], [0.15, 0.35, 0.65], association=0.0)
    report = uboin_rep.uboin_report(
        design,
        [
            uboin_rep.UBOINReportScenario("Scenario <1>", sc1),
            uboin_rep.UBOINReportScenario("Scenario & 2", sc2),
        ],
        cohort_size=3,
        trials=20,
        seed=142,
        title="U-BOIN <Protocol>",
    )
    assert len(report.stage1_boundaries) == 6
    # Verify Stage-I elimination rule uses Beta(1,1) against toxicity_limit=0.30 (>0.95):
    # At n=3, y=3 has Pr(p > 0.30 | Beta(4, 1)) = 1 - 0.3^4 = 0.9919 > 0.95, y=2 has 0.9163 <= 0.95.
    row3 = report.stage1_boundaries[2]
    assert row3.patients == 3 and row3.eliminate_min == 3
    assert report.stage1_boundaries[0].eliminate_min is None
    assert report.stage1_boundaries[1].eliminate_min is None

    first = report.scenarios[0]
    direct = simulate_uboin(design, sc1, cohort_size=3, trials=20, seed=first.scenario_seed)
    np.testing.assert_allclose(first.selection_probability, direct.selection_probability)
    np.testing.assert_allclose(first.mean_patients, direct.mean_patients)
    assert first.early_stop_probability == pytest.approx(direct.early_stop_probability)

    json_path = tmp_path / "uboin.json"
    html_path = tmp_path / "uboin.html"
    assert report.write_json(json_path) == json_path
    assert report.write_html(html_path) == html_path
    parsed = json.loads(json_path.read_text(encoding="utf-8"))
    assert parsed["stage1"]["overdose_limit"] == pytest.approx(0.30)
    assert parsed["appendix_utility_table"]["utilities"] == [[30.0, 0.0], [100.0, 50.0]]
    assert len(parsed["scenarios"]) == 2
    html_text = html_path.read_text(encoding="utf-8")
    assert "U-BOIN &lt;Protocol&gt;" in html_text
    assert "Scenario &lt;1&gt;" in html_text
    assert "Scenario &amp; 2" in html_text
    assert "Appendix: Utility table (0–100)" in html_text


def test_uboin_report_supports_categorical_accelerated_titration():
    design = UBOINDesign(
        prior=[[1 / 6] * 3, [1 / 6] * 3],
        utilities=[[30, 15, 0], [100, 60, 20]],
        candidate_scope="tried",
        dlt_level=2,
        s1=6,
        s2=12,
        max_patients=18,
    )
    joint = np.zeros((3, 2, 3))
    joint[:, 1, 0] = 0.7
    joint[:, 0, 1] = 0.2
    joint[:, 0, 2] = 0.1
    report = uboin_rep.uboin_report(
        design,
        [uboin_rep.UBOINReportScenario("CatTitration", joint)],
        cohort_size=3,
        trials=15,
        seed=99,
        accelerated_titration=True,
        titration_cap=2,
        grade2_toxicity_level=2,
    )
    sc = report.scenarios[0]
    direct = simulate_uboin(
        design,
        joint,
        cohort_size=3,
        trials=15,
        seed=sc.scenario_seed,
        accelerated_titration=True,
        titration_cap=2,
        grade2_toxicity_level=2,
    )
    np.testing.assert_allclose(sc.selection_probability, direct.selection_probability)
    assert "Titration end reasons" in report.to_html()


def test_uboin_report_preflights_before_simulation(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("simulation must not start")

    monkeypatch.setattr(uboin_rep, "simulate_uboin", forbidden)
    design = UBOINDesign(
        prior=[[0.25, 0.25], [0.25, 0.25]],
        utilities=[[30, 0], [100, 50]],
        candidate_scope="tried",
        s1=6,
        s2=12,
        max_patients=24,
    )
    sc = uboin_gumbel_probabilities([0.1, 0.3], [0.3, 0.6], association=0.0)
    with pytest.raises(ValueError, match="trials \\* max_patients"):
        uboin_rep.uboin_report(
            design,
            [uboin_rep.UBOINReportScenario("TooBig", sc)],
            trials=5000,
        )
    with pytest.raises(ValueError, match="accelerated_titration=True"):
        uboin_rep.uboin_report(
            design,
            [uboin_rep.UBOINReportScenario("BadCap", sc)],
            trials=5,
            titration_cap=2,
        )
