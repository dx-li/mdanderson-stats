import numpy as np
import pytest

from mdanderson_stats import RareDisease123Design


def test_all_default_native_table_cells_with_explicit_uniform_prior():
    design = RareDisease123Design((1, 1))
    # Native E*/S chooses E when the next dose is untried; D/S chooses D
    # when the lower dose is admissible. S at a full dose terminates selection.
    expected = {
        1: ["ES", "DD"],
        3: ["EESS", "ESSS", "DDDD", "DDDD"],
        6: ["EEEESSS", "EEEESSS", "EEESSSS"] + ["DDDDDDD"] * 4,
    }
    for n, rows in expected.items():
        for toxicity, row in enumerate(rows):
            for response, action in enumerate(row):
                result = design.next_dose([0, n, 0], [0, toxicity, 0], [0, response, 0], 2)
                actual = {"escalate": "E", "stay": "S", "select_obd": "S", "deescalate": "D"}[
                    result.action
                ]
                assert actual == action, (n, toxicity, response)
    np.testing.assert_allclose(design.toxicity_boundaries, [0.221, 0.334], atol=0.0005)


def test_cohort_progression_and_selection_only_at_next_assigned_full_dose():
    design = RareDisease123Design((1, 1))
    for n, size in [(1, 2), (3, 3)]:
        step = design.next_dose([n, 0], [0, 0], [n, 0], 1)
        assert step.next_dose == 1 and step.cohort_size == size
        assert step.selected_dose is None
    selected = design.next_dose([6, 0], [0, 0], [6, 0], 1)
    assert selected.selected_dose == 1 and selected.next_dose is None
    # Even after the current dose is full, a different dose may need another cohort.
    move = design.next_dose([1, 6, 0], [0, 3, 0], [1, 6, 0], 2)
    assert move.next_dose == 1 and move.cohort_size == 2
    assert move.selected_dose is None


def test_generalized_1ab_cohort_sizes_and_explicit_admissibility_cutoff():
    for second in (1, 2, 3):
        for third in (1, 2, 3, 4, 5):
            design = RareDisease123Design(
                (1, 1),
                second_cohort_size=second,
                third_cohort_size=third,
                admissibility_min_patients=3,
            )
            maximum = 1 + second + third
            assert design.cumulative_cohort_sizes == (0, 1, 1 + second, maximum)
            assert design.next_cohort_size(0) == 1
            assert design.next_cohort_size(1) == second
            assert design.next_cohort_size(1 + second) == third
            assert design.maximum_patients_per_dose == maximum
            selected = design.next_dose([maximum, 0], [0, 0], [maximum, 0], 1)
            assert selected.selected_dose == 1
    with pytest.raises(ValueError, match="admissibility_min_patients"):
        RareDisease123Design((1, 1), second_cohort_size=1, third_cohort_size=1)
    default = RareDisease123Design((1, 1))
    for invalid_count in (True, 1.0, 2):
        with pytest.raises(ValueError, match="cumulative_count"):
            default.next_cohort_size(invalid_count)

    # This is an explicit Python extension: with 1+a=2, the caller's
    # threshold 3 postpones toxicity/futility exclusion until the next cohort.
    design = RareDisease123Design(
        (1, 1), second_cohort_size=1, third_cohort_size=1, admissibility_min_patients=3
    )
    after_second = design.next_dose([2, 0], [2, 0], [2, 0], 1)
    assert after_second.next_dose == 1 and after_second.cohort_size == 1
    assert not after_second.eliminated[0]
    after_third = design.next_dose([3, 0], [3, 0], [3, 0], 1)
    assert after_third.action == "stop_no_obd"
    assert after_third.eliminated[0]


def test_exemptions_exclusions_and_exploration_limit():
    design = RareDisease123Design((1, 1))
    single = design.next_dose([1, 0, 0], [1, 0, 0], [0, 0, 0], 1)
    assert single.action == "stay" and single.cohort_size == 2
    assert single.admissible.all()
    toxic = design.next_dose([3, 0, 0], [2, 0, 0], [3, 0, 0], 1)
    assert toxic.action == "stop_no_obd"
    assert toxic.eliminated.all()
    futile = design.next_dose([3, 0, 0], [0, 0, 0], [0, 0, 0], 1)
    assert futile.next_dose == 2 and futile.cohort_size == 1
    np.testing.assert_array_equal(futile.eliminated, [True, False, False])
    # A previously well-explored higher dose is not revisited by escalation.
    stay = design.next_dose([3, 3, 0], [0, 0, 0], [1, 3, 0], 1)
    assert stay.next_dose == 1
    stop = design.next_dose([3, 1, 0], [0, 1, 0], [0, 1, 0], 2, eliminated=[True, True, False])
    assert stop.action == "stop_no_obd"
    assert not stay.admissible.flags.writeable


@pytest.mark.parametrize(
    ("phi_e", "c_e", "sample_sizes", "expected_mins"),
    [
        (0.4, 0.8, [1, 2, 3, 4, 5, 6], [0, 0, 1, 1, 1, 2]),
        (0.3, 0.9, [1, 2, 3, 4, 5, 6], [0, 0, 0, 0, 0, 1]),
        (0.6, 0.9, [1, 2, 3, 4, 5, 6], [0, 0, 1, 2, 2, 3]),
        (0.8, 0.8, [1, 2, 3, 4, 5, 6], [0, 0, 3, 3, 4, 5]),
    ],
)
def test_live_v1_1_0_0_nondefault_beta11_admissibility_cutoffs(
    phi_e, c_e, sample_sizes, expected_mins
):
    design = RareDisease123Design.native(
        minimum_efficacy=phi_e,
        efficacy_cutoff=c_e,
        escalation_cutoff=0.5,
    )
    assert design.efficacy_prior == (1.0, 1.0)
    assert design.admissibility_min_patients == 3
    mins = design.efficacy_admissibility_min_responses(sample_sizes)
    np.testing.assert_array_equal(mins, expected_mins)
    assert not mins.flags.writeable


def test_live_v1_1_0_0_generalized_1ab_and_cutoff_validation():
    # Live V1.1.0.0: c_E in [0.7, 0.99] and c_es > 1 - c_E.
    with pytest.raises(ValueError, match="0.7"):
        RareDisease123Design.native(efficacy_cutoff=0.69)
    with pytest.raises(ValueError, match="0.99"):
        RareDisease123Design.native(efficacy_cutoff=0.995)
    with pytest.raises(ValueError, match="1-efficacy_cutoff"):
        RareDisease123Design.native(efficacy_cutoff=0.8, escalation_cutoff=0.2)

    # Generalized 1+1+1, 1+2+2, 1+3+2 all enforce admissibility starting at n=3,
    # never checking n=1 or n=2 even for extreme phi_E=0.8, c_E=0.8.
    for second, third, expected_cum in [
        (1, 1, (0, 1, 2, 3)),
        (2, 2, (0, 1, 3, 5)),
        (3, 2, (0, 1, 4, 6)),
    ]:
        design = RareDisease123Design.native(
            minimum_efficacy=0.8,
            efficacy_cutoff=0.8,
            escalation_cutoff=0.5,
            second_cohort_size=second,
            third_cohort_size=third,
        )
        assert design.cumulative_cohort_sizes == expected_cum
        assert design.admissibility_min_patients == 3
        # At n=1 (and n=2 for 1+1+1), 0 responses is never eliminated for futility.
        step1 = design.next_dose([1, 0], [0, 0], [0, 0], current_dose=1)
        assert step1.admissible[0] and not step1.eliminated[0]
        if second == 1:
            step2 = design.next_dose([2, 0], [0, 0], [0, 0], current_dose=1)
            assert step2.admissible[0] and not step2.eliminated[0]
            # At n=3 with phi_E=0.8, c_E=0.8: 2/3 responses is futile, 3/3 is admissible.
            futile3 = design.next_dose([3, 0], [0, 0], [2, 0], current_dose=1)
            admit3 = design.next_dose([3, 0], [0, 0], [3, 0], current_dose=1)
            assert futile3.eliminated[0] and not admit3.eliminated[0]
        else:
            # First cohort count >= 3 (n=3 for 1+2+2, n=4 for 1+3+2) checks admissibility.
            n2 = 1 + second
            min_r = int(design.efficacy_admissibility_min_responses([n2])[0])
            futile = design.next_dose([n2, 0], [0, 0], [min_r - 1, 0], current_dose=1)
            admit = design.next_dose([n2, 0], [0, 0], [min_r, 0], current_dose=1)
            assert futile.eliminated[0] and not admit.eliminated[0]


def test_rare_disease_123_protocol_report_json_html_and_replay(tmp_path):
    from mdanderson_stats.rare_disease_123_report import (
        RareDisease123ReportScenario,
        load_rare_disease_123_report,
        rare_disease_123_report,
    )

    design = RareDisease123Design.native(
        minimum_efficacy=0.4,
        efficacy_cutoff=0.8,
        escalation_cutoff=0.5,
        second_cohort_size=2,
        third_cohort_size=2,
    )
    scenarios = (
        RareDisease123ReportScenario("Scenario <1>", [0.1, 0.25, 0.45], [0.5, 0.7, 0.7]),
        RareDisease123ReportScenario("Scenario 2", [0.05, 0.15, 0.30], [0.2, 0.6, 0.8]),
    )
    report = rare_disease_123_report(
        design, scenarios, trials=40, seed=172, title="Rare <gene> 1+2+2"
    )
    html_path = report.write_html(tmp_path / "report.html")
    json_path = report.write_json(tmp_path / "report.json")
    html_text = html_path.read_text(encoding="utf-8")
    assert "&lt;gene&gt;" in html_text and "<gene>" not in html_text
    assert "Scenario &lt;1&gt;" in html_text
    assert "1+2+2" in html_text
    assert "Beta(1, 1)" in html_text

    replayed = load_rare_disease_123_report(json_path.read_text(encoding="utf-8"))
    assert replayed.inputs_json == report.inputs_json
    assert replayed.scenarios == report.scenarios

    with pytest.raises(ValueError, match="duplicate"):
        load_rare_disease_123_report('{"title": "a", "title": "b"}')
    with pytest.raises(ValueError, match="nonfinite"):
        load_rare_disease_123_report('{"format_version": NaN}')
