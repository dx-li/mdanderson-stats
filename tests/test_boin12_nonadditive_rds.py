import math

import numpy as np
import pytest
from scipy.special import betainc, betaincc

from mdanderson_stats.boin12 import (
    posterior,
    rank_desirability,
    rank_desirability_joint,
)


def _exact_beta_upper_tail_integer(a: int, b: int, x: float) -> float:
    """Closed-form binomial-tail identity for integer Beta(a, b): Pr(U > x)."""
    # For integers a, b >= 1: Pr(Beta(a, b) > x) = sum_{k=0}^{a-1} C(a+b-1, k) x^k (1-x)^{a+b-1-k}.
    n = a + b - 1
    return sum(math.comb(n, k) * (x**k) * ((1.0 - x) ** (n - k)) for k in range(a))


def test_joint_rds_exact_simplex_count_and_closed_form_beta_dirichlet_math():
    # Nonadditive utility table (100, 0, 0, 0): u01 + u10 = 100 != u00 + u11 = 0.
    # Every four-cell composition has integer quasi-event count x = n01, so the
    # Beta(1 + x, 1 + n - x) tail matches the exact finite binomial sum.
    utilities = (100.0, 0.0, 0.0, 0.0)
    phi_t, phi_e = 0.30, 0.20
    table = rank_desirability_joint(
        [0, 3],
        toxicity_limit=phi_t,
        efficacy_limit=phi_e,
        utilities=utilities,
        toxicity_cutoff=0.95,
        efficacy_cutoff=0.90,
    )
    # Stars-and-bars: C(0+3,3) + C(3+3,3) = 1 + 20 = 21 rows.
    assert table.patients.size == 21
    assert not table.patients.flags.writeable
    assert not table.n01.flags.writeable
    assert not table.rds.flags.writeable

    # Exact benchmark: u_bar = 100 * (1 - phi_t) * phi_e = 14.0 -> u_b = 14 + (100 - 14)/2 = 57.0
    benchmark = 0.57
    for idx in range(table.patients.size):
        n = int(table.patients[idx])
        c01, c00, c11, c10 = (
            int(table.n01[idx]),
            int(table.n00[idx]),
            int(table.n11[idx]),
            int(table.n10[idx]),
        )
        assert c01 + c00 + c11 + c10 == n
        assert int(table.toxicities[idx]) == c11 + c10
        assert int(table.efficacies[idx]) == c01 + c11
        assert float(table.utility_events[idx]) == float(c01)
        # Closed-form integer Beta tail Pr(Beta(1 + c01, 1 + n - c01) > 0.57)
        expected_uprob = _exact_beta_upper_tail_integer(1 + c01, 1 + n - c01, benchmark)
        assert float(table.utility_probability[idx]) == pytest.approx(
            expected_uprob, rel=1e-13, abs=1e-14
        )
        # Closed-form Dirichlet marginal Beta(1+t, 1+n-t) and Beta(1+e, 1+n-e) tails
        t = c11 + c10
        e = c01 + c11
        tox_over = _exact_beta_upper_tail_integer(1 + t, 1 + n - t, phi_t)
        eff_futile = 1.0 - _exact_beta_upper_tail_integer(1 + e, 1 + n - e, phi_e)
        expected_adm = (tox_over < 0.95) and (eff_futile < 0.90)
        assert bool(table.admissible[idx]) is expected_adm


def test_nonadditive_joint_rds_distinguishes_same_marginals_with_different_n01():
    # Paper Example 2 nonadditive utilities: (100, 40, 75, 0) -> 100+0=100 != 40+75=115.
    utilities = (100.0, 40.0, 75.0, 0.0)
    table = rank_desirability_joint(
        [3],
        toxicity_limit=0.35,
        efficacy_limit=0.25,
        utilities=utilities,
    )
    # Compare two compositions with IDENTICAL marginals (n=3, t=1, e=1):
    # (a) n01=1, n00=1, n11=0, n10=1 -> utility = 100 + 40 + 0 + 0 = 140 -> x = 1.40
    # (b) n01=0, n00=2, n11=1, n10=0 -> utility = 0 + 80 + 75 + 0 = 155 -> x = 1.55
    mask_a = (table.n01 == 1) & (table.n00 == 1) & (table.n11 == 0) & (table.n10 == 1)
    mask_b = (table.n01 == 0) & (table.n00 == 2) & (table.n11 == 1) & (table.n10 == 0)
    idx_a = int(np.flatnonzero(mask_a)[0])
    idx_b = int(np.flatnonzero(mask_b)[0])
    assert table.admissible[idx_a] and table.admissible[idx_b]
    assert table.utility_events[idx_a] == pytest.approx(1.40)
    assert table.utility_events[idx_b] == pytest.approx(1.55)
    assert table.utility_probability[idx_b] > table.utility_probability[idx_a]
    assert table.rds[idx_b] > table.rds[idx_a]

    # Direct verification against scipy betainc/betaincc and boin12.posterior
    direct = posterior(
        [3, 3],
        [1, 1],
        [1, 1],
        toxicity_limit=0.35,
        efficacy_limit=0.25,
        utilities=utilities,
        efficacy_without_toxicity=[1, 0],
    )
    assert table.utility_probability[idx_a] == pytest.approx(direct.utility_probability[0])
    assert table.utility_probability[idx_b] == pytest.approx(direct.utility_probability[1])
    assert betaincc(2.0, 3.0, 0.35) < 0.95 and betainc(2.0, 3.0, 0.25) < 0.90


def test_additive_joint_rds_matches_marginal_table_pointwise():
    marginal = rank_desirability([0, 3], toxicity_limit=0.35, efficacy_limit=0.25)
    joint = rank_desirability_joint([0, 3], toxicity_limit=0.35, efficacy_limit=0.25)
    marginal_lookup = {
        (int(marginal.patients[i]), int(marginal.toxicities[i]), int(marginal.efficacies[i])): bool(
            marginal.admissible[i]
        )
        for i in range(marginal.patients.size)
    }
    for i in range(joint.patients.size):
        key = (int(joint.patients[i]), int(joint.toxicities[i]), int(joint.efficacies[i]))
        assert bool(joint.admissible[i]) is marginal_lookup[key]
    # All compositions with same (n, t, e) must share exact utility_probability and RDS rank.
    same_marginals = np.flatnonzero(
        (joint.patients == 3) & (joint.toxicities == 1) & (joint.efficacies == 1)
    )
    assert same_marginals.size == 2
    assert joint.utility_probability[same_marginals[0]] == pytest.approx(
        joint.utility_probability[same_marginals[1]]
    )
    assert joint.rds[same_marginals[0]] == pytest.approx(joint.rds[same_marginals[1]])


def test_joint_rds_validation_and_row_limit():
    with pytest.raises(ValueError, match="duplicate"):
        rank_desirability_joint([3, 3], toxicity_limit=0.35, efficacy_limit=0.25)
    with pytest.raises(ValueError, match="limit"):
        rank_desirability_joint([20], toxicity_limit=0.35, efficacy_limit=0.25, max_rows=100)
    with pytest.raises(ValueError, match="max_rows"):
        rank_desirability_joint([3], toxicity_limit=0.35, efficacy_limit=0.25, max_rows=0)
