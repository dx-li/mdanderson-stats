"""Tests for MERIT stopped-arm weighted PAVA pooling and protocol/scenario reports."""

from __future__ import annotations

import json
from collections import defaultdict
from fractions import Fraction
from itertools import product
from pathlib import Path

import numpy as np
import pytest
from scipy.optimize import isotonic_regression
from scipy.stats import beta

from mdanderson_stats.merit import MERITDesign
from mdanderson_stats.merit_interim_search import (
    _candidate_probabilities,
    merit_interim_sample_size,
)
from mdanderson_stats.merit_interims import MERITInterims
from mdanderson_stats.merit_report import (
    MERITProtocolReport,
    MERITReportScenario,
    build_merit_report,
    load_merit_report,
)
from mdanderson_stats.merit_search import merit_sample_size
from mdanderson_stats.merit_trial import run_merit_trial, simulate_merit_interims


def _exact_weighted_pava_rates(counts: tuple[int, ...], weights: tuple[int, ...]) -> list[Fraction]:
    """Independent exact-rational min-max weighted PAVA for small-trial verification."""
    doses = len(counts)
    out: list[Fraction] = []
    for j in range(doses):
        best_lower = Fraction(-1, 1)
        for s in range(j + 1):
            best_upper = Fraction(2, 1)
            for e in range(j, doses):
                val = Fraction(sum(counts[s : e + 1]), sum(weights[s : e + 1]))
                if val < best_upper:
                    best_upper = val
            if best_upper > best_lower:
                best_lower = best_upper
        out.append(best_lower)
    return out


def test_weighted_pava_diverges_from_exclude_and_matches_scipy() -> None:
    """Weighted PAVA borrows toxicity/efficacy from stopped arms while keeping them ineligible."""
    design = MERITDesign(6, toxicity_max=2, efficacy_min=2, doses=2)
    policy = MERITInterims(0.3, 0.5, toxicity_looks=[2])
    # Dose 1: 2/2 toxicities at look n=2 -> stops early. Dose 2: 1/6 toxicities, 4/6 efficacies.
    tox = np.array([[1, 1], [1, 0], [0, 0], [0, 0], [0, 0], [0, 0]])
    eff = np.array([[1, 1], [1, 1], [0, 1], [0, 1], [0, 0], [0, 0]])

    excl = run_merit_trial(design, policy, tox, eff)
    assert excl.stopped_arm_pooling == "exclude"
    np.testing.assert_equal(excl.patients, [[2, 6]])
    np.testing.assert_equal(excl.stopped_toxicity, [[True, False]])
    np.testing.assert_equal(excl.admissible, [[False, True]])

    # Weighted PAVA pools toxicity rates (2/2, 1/6) with weights (2, 6): 6*(3/8)=2.25 > 2.
    wpava = run_merit_trial(design, policy, tox, eff, stopped_arm_pooling="weighted_pava")
    assert wpava.stopped_arm_pooling == "weighted_pava"
    np.testing.assert_equal(wpava.patients, [[2, 6]])
    np.testing.assert_equal(wpava.admissible, [[False, False]])

    # Cross-check against scipy weighted isotonic_regression directly.
    iso_t = isotonic_regression(np.array([2 / 2, 1 / 6]), weights=np.array([2.0, 6.0])).x
    assert 6.0 * iso_t[1] == pytest.approx(2.25)

    with pytest.raises(ValueError, match="stopped_arm_pooling"):
        run_merit_trial(design, policy, tox, eff, stopped_arm_pooling="invalid")  # type: ignore[arg-type]


def test_exhaustive_small_trial_enumeration_for_weighted_pava() -> None:
    """Exhaustive 2-dose small-trial enumeration validates weighted_pava simulation & search."""
    design = MERITDesign(3, toxicity_max=1, efficacy_min=2, doses=2)
    policy = MERITInterims(
        toxicity_target=0.2,
        efficacy_target=0.5,
        toxicity_looks=[1],
        efficacy_looks=[1],
        toxicity_cutoff=0.75,
        efficacy_cutoff=0.55,
    )
    pt = (0.45, 0.35)
    pe = (0.55, 0.65)
    truth = np.array([False, True])

    # Enumerate exact single-arm state distributions independently via direct Beta probabilities.
    def arm_dist(p_t: float, p_e: float) -> dict[tuple[int, int, int, bool], float]:
        states: dict[tuple[int, int, int, bool], float] = {(0, 0, 0, True): 1.0}
        for step in range(1, 4):
            nxt: dict[tuple[int, int, int, bool], float] = defaultdict(float)
            for (n, t, e, active), prob in states.items():
                if not active:
                    nxt[(n, t, e, False)] += prob
                    continue
                for xt, xe in product([0, 1], repeat=2):
                    mass = (p_t if xt else 1.0 - p_t) * (p_e if xe else 1.0 - p_e)
                    nt, ne = t + xt, e + xe
                    still_active = True
                    if step == 1:
                        st = beta.sf(0.2, nt + 0.1, 1 - nt + 0.1) > 0.75
                        se = beta.cdf(0.5, ne + 0.1, 1 - ne + 0.1) > 0.55
                        still_active = not (st or se)
                    nxt[(step, nt, ne, still_active)] += prob * mass
            states = nxt
        return states

    d0 = arm_dist(pt[0], pe[0])
    d1 = arm_dist(pt[1], pe[1])

    # Exact weighted PAVA probabilities over all pairs of arm histories.
    exp_sel = np.zeros(2)
    exp_any = 0.0
    exp_p1 = 0.0
    exp_p2 = 0.0
    for (n0, t0, e0, a0), p0 in d0.items():
        for (n1, t1, e1, a1), p1 in d1.items():
            joint_p = p0 * p1
            pt_iso = _exact_weighted_pava_rates((t0, t1), (n0, n1))
            pe_iso = _exact_weighted_pava_rates((e0, e1), (n0, n1))
            adm0 = a0 and (3 * pt_iso[0] <= 1) and (3 * pe_iso[0] >= 2)
            adm1 = a1 and (3 * pt_iso[1] <= 1) and (3 * pe_iso[1] >= 2)
            if adm0:
                exp_sel[0] += joint_p
            if adm1:
                exp_sel[1] += joint_p
            if adm0 or adm1:
                exp_any += joint_p
            if adm1 and not adm0:
                exp_p1 += joint_p
            if adm1:
                exp_p2 += joint_p

    sim = simulate_merit_interims(
        design,
        policy,
        pt,
        pe,
        correlation=0.0,
        trials=60_000,
        truly_admissible=truth,
        rng=160,
        stopped_arm_pooling="weighted_pava",
    )
    assert sim.stopped_arm_pooling == "weighted_pava"
    np.testing.assert_allclose(sim.selection_probability, exp_sel, atol=0.006)
    assert sim.any_selection_probability == pytest.approx(exp_any, abs=0.006)
    assert sim.power_one == pytest.approx(exp_p1, abs=0.006)
    assert sim.power_two == pytest.approx(exp_p2, abs=0.006)


def test_candidate_probabilities_weighted_pava_matches_exact_enumeration() -> None:
    """Weighted-PAVA _candidate_probabilities agrees with exact rational PAVA on all cutoffs."""
    toxicity = np.array([[2, 1], [1, 0], [0, 3], [2, 2], [1, 2]], dtype=np.int64)
    efficacy = np.array([[1, 2], [2, 1], [3, 1], [0, 3], [1, 1]], dtype=np.int64)
    enrolled = np.array([[2, 3], [3, 1], [3, 3], [2, 3], [1, 1]], dtype=np.int64)
    active = enrolled == 3
    truth = np.array([False, True])
    n = 3

    got_one, got_two = _candidate_probabilities(
        toxicity,
        efficacy,
        active,
        truth,
        n,
        isotonic_toxicity=True,
        isotonic_efficacy=True,
        enrolled=enrolled,
        stopped_arm_pooling="weighted_pava",
    )
    assert got_two is not None
    for mt, me in product(range(n + 1), repeat=2):
        p1_hits = 0
        p2_hits = 0
        for row in range(toxicity.shape[0]):
            pt_iso = _exact_weighted_pava_rates(tuple(toxicity[row]), tuple(enrolled[row]))
            pe_iso = _exact_weighted_pava_rates(tuple(efficacy[row]), tuple(enrolled[row]))
            sel = np.array(
                [
                    bool(active[row, j]) and (n * pt_iso[j] <= mt) and (n * pe_iso[j] >= me)
                    for j in range(2)
                ]
            )
            good = bool(np.any(sel & truth))
            bad = bool(np.any(sel & ~truth))
            p1_hits += int(good and not bad)
            p2_hits += int(good)
        assert got_one[mt, me] == pytest.approx(p1_hits / toxicity.shape[0], abs=1e-15)
        assert got_two[mt, me] == pytest.approx(p2_hits / toxicity.shape[0], abs=1e-15)


def test_interim_search_weighted_pava_and_protocol_report_roundtrip(tmp_path: Path) -> None:
    """Interim search + scenario report with weighted_pava round-trips through JSON and HTML."""
    policy = MERITInterims(
        toxicity_target=0.1,
        efficacy_target=0.8,
        toxicity_looks=[3],
        efficacy_looks=[3],
        toxicity_cutoff=0.95,
        efficacy_cutoff=0.95,
    )
    search = merit_interim_sample_size(
        interims=policy,
        toxicity_null=0.8,
        toxicity_alternative=0.1,
        efficacy_null=0.1,
        efficacy_alternative=0.8,
        doses=2,
        alpha=0.25,
        power=0.60,
        max_patients_per_arm=10,
        trials=400,
        correlation=0.0,
        rng=31,
        stopped_arm_pooling="weighted_pava",
    )
    assert search.stopped_arm_pooling == "weighted_pava"

    scenarios = (
        MERITReportScenario(
            label="Null <All Toxic>",
            toxicity_rates=np.array([0.8, 0.8]),
            efficacy_rates=np.array([0.8, 0.8]),
            truly_admissible=np.array([False, False]),
            correlation=0.0,
        ),
        MERITReportScenario(
            label="Dose 1 Admissible",
            toxicity_rates=np.array([0.1, 0.8]),
            efficacy_rates=np.array([0.8, 0.8]),
            truly_admissible=np.array([True, False]),
            correlation=0.0,
        ),
    )
    report = build_merit_report(
        search.design,
        interims=policy,
        scenarios=scenarios,
        search=search,
        trials=500,
        seed=160,
        stopped_arm_pooling="weighted_pava",
        dose_labels=("10 mg", "20 mg"),
        title="MERIT <Weighted PAVA> Protocol",
    )
    assert not report.scenarios[0].selection_probability.flags.writeable

    json_path = report.save_json(tmp_path / "merit_report.json")
    loaded = load_merit_report(json_path)
    assert loaded.title == report.title
    assert loaded.design == report.design
    assert loaded.stopped_arm_pooling == "weighted_pava"
    assert loaded.search is not None and loaded.search.kind == "interim"
    assert len(loaded.scenarios) == 2
    np.testing.assert_allclose(
        loaded.scenarios[1].selection_probability,
        report.scenarios[1].selection_probability,
    )

    html_path = report.save_html(tmp_path / "merit_report.html")
    html = html_path.read_text(encoding="utf-8")
    assert "MERIT &lt;Weighted PAVA&gt; Protocol" in html
    assert "Null &lt;All Toxic&gt;" in html
    assert "weighted_pava" in html
    assert "Interim Monitoring Boundaries" in html
    assert "unresolved interim internals" in html

    # Fixed-size search report also round-trips cleanly.
    fixed_search = merit_sample_size(
        toxicity_null=0.7,
        toxicity_alternative=0.1,
        efficacy_null=0.1,
        efficacy_alternative=0.7,
        doses=2,
        alpha=0.2,
        power=0.65,
        max_patients_per_arm=12,
        trials=400,
        rng=12,
    )
    fixed_report = build_merit_report(
        fixed_search.design,
        search=fixed_search,
        scenarios=(scenarios[1],),
        trials=300,
        seed=12,
    )
    fixed_path = fixed_report.save_json(tmp_path / "merit_fixed.json")
    loaded_fixed = load_merit_report(fixed_path)
    assert loaded_fixed.interims is None
    assert loaded_fixed.search is not None and loaded_fixed.search.kind == "fixed"

    # Reject mismatched search/pooling and malformed JSON.
    with pytest.raises(ValueError, match="stopped_arm_pooling"):
        build_merit_report(
            search.design,
            interims=policy,
            search=search,
            stopped_arm_pooling="exclude",
        )

    bad = json.loads(json_path.read_text(encoding="utf-8"))
    bad["extra"] = 1
    with pytest.raises(ValueError, match="missing or unexpected"):
        MERITProtocolReport.from_dict(bad)

    dup = tmp_path / "dup.json"
    dup.write_text('{"format": "a", "format": "b"}', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate JSON key"):
        load_merit_report(dup)
