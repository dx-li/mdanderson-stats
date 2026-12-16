"""Paired-endpoint (co-primary efficacy and efficacy-toxicity) two-arm BOP2 designs.

Implements the Dirichlet-multinomial marginal posterior monitoring, joint
stopping rules, exact DP operating characteristics (for small trials),
vectorized Monte Carlo operating characteristics with MCSEs, and parametric
``(lambda, gamma)`` calibration recovered from Zhao et al. (2022) and official
rBOP2 v1.1.1.0 source (``EndPt_CoPrimEff.R``, ``EndPt_EffAndTox.R``,
``Boundary.R``, ``calculation.cpp``; Figshare DOI 10.6084/m9.figshare.19329384).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, cast

import numpy as np
from numpy.typing import ArrayLike
from scipy.stats import norm

from ._cdflib import _freeze
from ._validation import finite, scalar
from .rbop2_binary import (
    Rbop2BinaryBoundaryTable,
    Rbop2BinaryDesign,
    _counts,
    rbop2_binary_design,
)
from .rbop2_calibration import _freeze_bool, _surface
from .rbop2_parametric import (
    GridPreset,
    MonitoringMode,
    Rbop2BoundaryRow,
    Rbop2ParametricCutoffs,
    _compact_rows_from_masks,
    _fast_tables,
    _validate_grid_1d,
    _validate_monitoring,
    rbop2_native_grid,
    rbop2_parametric_cutoffs,
)

PairedEndpoint = Literal["co_primary_efficacy", "efficacy_toxicity"]
CalibrationMethod = Literal["monte_carlo", "exact"]

_MAX_EXACT_TENSOR_ELEMENTS = 2_000_000


def _validate_paired_endpoint(endpoint: str) -> PairedEndpoint:
    key = str(endpoint).lower()
    if key not in ("co_primary_efficacy", "efficacy_toxicity"):
        raise ValueError("endpoint must be 'co_primary_efficacy' or 'efficacy_toxicity'")
    return cast(PairedEndpoint, key)


def _endpoint_directions(endpoint: PairedEndpoint) -> tuple[str, str]:
    if endpoint == "co_primary_efficacy":
        return ("efficacy", "efficacy")
    return ("efficacy", "toxicity")


def rbop2_paired_probabilities(p1: float, p2: float, p12: float) -> np.ndarray:
    """Convert marginal and joint probabilities ``(p1, p2, p12)`` to 4-cell multinomial.

    Returns ``[P(1,1), P(1,0), P(0,1), P(0,0)] = [p12, p1 - p12, p2 - p12, 1 - p1 - p2 + p12]``
    matching ``EndPt_CoPrimEff.R`` and ``EndPt_EffAndTox.R``.
    """
    m1 = scalar(p1, "p1")
    m2 = scalar(p2, "p2")
    j12 = scalar(p12, "p12")
    if not (0.0 <= m1 <= 1.0 and 0.0 <= m2 <= 1.0 and 0.0 <= j12 <= 1.0):
        raise ValueError("p1, p2, and p12 must lie in [0, 1]")
    cells = np.array([j12, m1 - j12, m2 - j12, 1.0 - m1 - m2 + j12], dtype=np.float64)
    if np.any(cells < -1e-12):
        raise ValueError(
            "p12 violates Frechet bounds: require max(0, p1 + p2 - 1) <= p12 <= min(p1, p2)"
        )
    cells = np.maximum(cells, 0.0)
    total = float(cells.sum())
    if abs(total - 1.0) > 1e-12:
        raise ValueError("multinomial probabilities must sum to 1")
    cells /= total
    return _freeze(cells)


def _validate_prob4_row(value: ArrayLike, name: str) -> np.ndarray:
    raw = np.asarray(value)
    if np.iscomplexobj(raw) or raw.dtype.kind == "b":
        raise ValueError(f"{name} must contain real probabilities")
    arr = finite(raw, name)
    if arr.shape != (4,):
        raise ValueError(f"{name} must have shape (4,) for cells [11, 10, 01, 00]")
    if np.any(arr < -1e-12) or abs(float(arr.sum()) - 1.0) > 1e-9:
        raise ValueError(f"{name} must contain nonnegative probabilities summing to 1")
    arr = np.maximum(arr, 0.0)
    arr = arr / float(arr.sum())
    return arr


def _validate_prob4_batch(value: ArrayLike, name: str) -> np.ndarray:
    raw = np.asarray(value)
    if np.iscomplexobj(raw) or raw.dtype.kind == "b":
        raise ValueError(f"{name} must contain real probabilities")
    arr = finite(raw, name)
    if arr.ndim == 1:
        arr = arr.reshape(1, 4)
    if arr.ndim != 2 or arr.shape[1] != 4 or arr.shape[0] < 1:
        raise ValueError(f"{name} must have shape (4,) or (scenarios, 4)")
    if np.any(arr < -1e-12) or np.any(np.abs(arr.sum(axis=1) - 1.0) > 1e-9):
        raise ValueError(f"{name} rows must contain nonnegative probabilities summing to 1")
    arr = np.maximum(arr, 0.0)
    arr = arr / arr.sum(axis=1, keepdims=True)
    return arr


def _validate_dirichlet_prior(value: ArrayLike) -> np.ndarray:
    raw = np.asarray(value)
    if np.iscomplexobj(raw) or raw.dtype.kind == "b":
        raise ValueError("prior must contain real Dirichlet shape parameters")
    arr = finite(raw, "prior")
    if arr.shape != (2, 4) or np.any(arr < 0.0):
        raise ValueError(
            "prior must have shape (2, 4) [experimental, control] with nonnegative Dirichlet shapes"
        )
    for arm_idx, arm_name in ((0, "experimental"), (1, "control")):
        row = arr[arm_idx]
        total = float(row.sum())
        a1 = float(row[0] + row[1])
        b1 = total - a1
        a2 = float(row[0] + row[2])
        b2 = total - a2
        if not (a1 > 0.0 and b1 > 0.0 and a2 > 0.0 and b2 > 0.0):
            raise ValueError(
                f"{arm_name} Dirichlet prior must induce strictly positive marginal Beta shapes"
            )
    return arr


def rbop2_dirichlet_prior(
    experimental_probs: ArrayLike,
    control_probs: ArrayLike,
    *,
    experimental_ess: float = 1.0,
    control_ess: float = 1.0,
) -> np.ndarray:
    """Build a (2, 4) Dirichlet prior ``[experimental, control]`` from cell probabilities and ESS.

    Cells follow the official rBOP2 ordering ``[P(1,1), P(1,0), P(0,1), P(0,0)]``,
    resolving the typographical omission of ``n11`` in the printed ``CEhelp1.pdf``
    and ``EThelp1.pdf`` marginal-mean formulas.
    """
    pe = _validate_prob4_row(experimental_probs, "experimental_probs")
    pc = _validate_prob4_row(control_probs, "control_probs")
    ne = scalar(experimental_ess, "experimental_ess")
    nc = scalar(control_ess, "control_ess")
    if ne <= 0.0 or nc <= 0.0:
        raise ValueError("prior effective sample sizes must be strictly positive")
    prior = np.vstack((pe * ne, pc * nc))
    return _freeze(_validate_dirichlet_prior(prior))


def rbop2_paired_null_experimental(
    control_probs: ArrayLike,
    *,
    endpoint: PairedEndpoint,
    margins: tuple[float, float] = (0.0, 0.0),
) -> np.ndarray:
    """Construct the boundary-null experimental 4-cell multinomial from control probabilities.

    Matches ``calculation.cpp`` lines 775-808: shifts marginal probabilities by
    ``(margin_1, margin_2)`` for ``co_primary_efficacy`` and
    ``(margin_eff, -margin_tox)`` for ``efficacy_toxicity``, preserving the
    dependence ratio ``P_11 / (p_1 * p_2)`` from the control arm.
    """
    ep = _validate_paired_endpoint(endpoint)
    pc = _validate_prob4_row(control_probs, "control_probs")
    if len(margins) != 2:
        raise ValueError("margins must be a 2-tuple (margin1, margin2)")
    d1 = scalar(margins[0], "margins[0]")
    d2_raw = scalar(margins[1], "margins[1]")
    if not (-1.0 <= d1 <= 1.0 and -1.0 <= d2_raw <= 1.0):
        raise ValueError("margins must lie in [-1, 1]")
    if d1 == 0.0 and d2_raw == 0.0:
        return _freeze(pc.copy())

    d2 = d2_raw if ep == "co_primary_efficacy" else -d2_raw
    p11_c = float(pc[0])
    p1_c = float(pc[0] + pc[1])
    p2_c = float(pc[0] + pc[2])
    if p1_c <= 0.0 or p2_c <= 0.0:
        raise ValueError(
            "control marginal probabilities must be strictly positive to construct shifted null"
        )
    p1_e = p1_c + d1
    p2_e = p2_c + d2
    p11_e = (p11_c / (p1_c * p2_c)) * p1_e * p2_e
    return rbop2_paired_probabilities(p1_e, p2_e, p11_e)


def _marginal_priors(prior: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    # Cells: [11, 10, 01, 00]. Contrast 1 = [1, 1, 0, 0], Contrast 2 = [1, 0, 1, 0].
    tot = prior.sum(axis=1)
    a1 = prior[:, 0] + prior[:, 1]
    b1 = tot - a1
    a2 = prior[:, 0] + prior[:, 2]
    b2 = tot - a2
    return _freeze(np.column_stack((a1, b1))), _freeze(np.column_stack((a2, b2)))


def _parse_arm_counts(counts: ArrayLike, n: int, name: str) -> tuple[int, int]:
    raw = np.asarray(counts)
    if np.iscomplexobj(raw) or raw.dtype.kind == "b":
        raise ValueError(f"{name} must contain nonnegative integers")
    arr = finite(raw, name)
    if arr.ndim != 1 or arr.size not in (2, 4) or np.any(arr < 0) or np.any(arr != np.floor(arr)):
        raise ValueError(f"{name} must be length-2 marginal counts or length-4 cell counts")
    ints = [int(v) for v in arr]
    if len(ints) == 4:
        if sum(ints) != n:
            raise ValueError(f"{name} 4-cell counts must sum to arm sample size {n}")
        return ints[0] + ints[1], ints[0] + ints[2]
    if ints[0] > n or ints[1] > n:
        raise ValueError(f"{name} marginal counts cannot exceed arm sample size {n}")
    return ints[0], ints[1]


def _combination_rule(
    endpoint: PairedEndpoint, monitoring: MonitoringMode
) -> dict[tuple[str, str], str]:
    if endpoint == "co_primary_efficacy":
        if monitoring == "superiority_and_futility":
            return {
                ("futility", "futility"): "futility",
                ("futility", "continue"): "continue",
                ("futility", "superiority"): "superiority",
                ("continue", "futility"): "continue",
                ("continue", "continue"): "continue",
                ("continue", "superiority"): "superiority",
                ("superiority", "futility"): "superiority",
                ("superiority", "continue"): "superiority",
                ("superiority", "superiority"): "superiority",
            }
        return {
            ("futility", "futility"): "futility",
            ("futility", "continue"): "continue",
            ("continue", "futility"): "continue",
            ("continue", "continue"): "continue",
        }
    # efficacy_toxicity: toxicity never triggers early superiority, and excessive
    # toxicity overrides efficacy superiority (matching calculation.cpp and EffToxMoni.Rmd).
    if monitoring == "superiority_and_futility":
        return {
            ("futility", "futility"): "futility",
            ("continue", "futility"): "futility",
            ("superiority", "futility"): "futility",
            ("futility", "continue"): "futility",
            ("continue", "continue"): "continue",
            ("superiority", "continue"): "superiority",
        }
    return {
        ("futility", "futility"): "futility",
        ("continue", "futility"): "futility",
        ("futility", "continue"): "futility",
        ("continue", "continue"): "continue",
    }


def _combine_decisions(
    endpoint: PairedEndpoint,
    monitoring: MonitoringMode,
    *,
    is_final: bool,
    f1: bool,
    s1: bool,
    f2: bool,
    s2: bool,
) -> tuple[bool, bool, str]:
    if endpoint == "co_primary_efficacy":
        if is_final:
            sup = s1 or s2
            fut = not sup
        else:
            sup = (monitoring == "superiority_and_futility") and (s1 or s2)
            fut = (not sup) and (f1 and f2)
    else:
        if is_final:
            sup = s1 and s2
            fut = not sup
        else:
            fut = f1 or f2
            sup = (monitoring == "superiority_and_futility") and (not fut) and s1
    return fut, sup, "futility" if fut else "superiority" if sup else "continue"


def _multinomial_2d_pmf(dn: int, probs: np.ndarray) -> np.ndarray:
    """Exact joint PMF of (delta_x1, delta_x2) for dn i.i.d. 4-cell multinomial draws."""
    kernel = np.array(
        [[probs[3], probs[2]], [probs[1], probs[0]]],
        dtype=np.float64,
    )
    pmf = np.ones((1, 1), dtype=np.float64)
    for _ in range(dn):
        nxt = np.zeros((pmf.shape[0] + 1, pmf.shape[1] + 1), dtype=np.float64)
        nxt[:-1, :-1] += pmf * kernel[0, 0]
        nxt[:-1, 1:] += pmf * kernel[0, 1]
        nxt[1:, :-1] += pmf * kernel[1, 0]
        nxt[1:, 1:] += pmf * kernel[1, 1]
        pmf = nxt
    return pmf


def _build_2d_conv_matrix(oe1: int, oe2: int, pmf: np.ndarray) -> np.ndarray:
    """Build dense 2D-convolution operator mapping (oe1, oe2) -> (oe1+de1-1, oe2+de2-1)."""
    de1, de2 = pmf.shape
    ne1, ne2 = oe1 + de1 - 1, oe2 + de2 - 1
    mat = np.zeros((ne1 * ne2, oe1 * oe2), dtype=np.float64)
    in_r = np.arange(oe1, dtype=np.int64)[:, None]
    in_c = np.arange(oe2, dtype=np.int64)[None, :]
    col_idx = (in_r * oe2 + in_c).ravel()
    nz_u, nz_v = np.nonzero(pmf)
    for u_val, v_val in zip(nz_u, nz_v, strict=True):
        u, v = int(u_val), int(v_val)
        row_idx = ((in_r + u) * ne2 + (in_c + v)).ravel()
        mat[row_idx, col_idx] = float(pmf[u, v])
    return mat


def _convolve_paired_state(alive: np.ndarray, pmf_e: np.ndarray, pmf_c: np.ndarray) -> np.ndarray:
    """Advance 4D state tensor (x1_E, x2_E, x1_C, x2_C) by independent arm increments."""
    oe1, oe2, oc1, oc2 = alive.shape
    de1, de2 = pmf_e.shape
    dc1, dc2 = pmf_c.shape
    ne1, ne2 = oe1 + de1 - 1, oe2 + de2 - 1
    nc1, nc2 = oc1 + dc1 - 1, oc2 + dc2 - 1
    if (ne1 * ne2) * (oe1 * oe2) <= 2_000_000 and (nc1 * nc2) * (oc1 * oc2) <= 2_000_000:
        te = _build_2d_conv_matrix(oe1, oe2, pmf_e)
        tc = _build_2d_conv_matrix(oc1, oc2, pmf_c)
        out_2d = te @ alive.reshape(oe1 * oe2, oc1 * oc2) @ tc.T
        return out_2d.reshape(ne1, ne2, nc1, nc2)
    mid = np.zeros((ne1, ne2, oc1, oc2), dtype=np.float64)
    nz_eu, nz_ev = np.nonzero(pmf_e)
    for u_val, v_val in zip(nz_eu, nz_ev, strict=True):
        u, v = int(u_val), int(v_val)
        mid[u : u + oe1, v : v + oe2, :, :] += float(pmf_e[u, v]) * alive
    out = np.zeros((ne1, ne2, nc1, nc2), dtype=np.float64)
    nz_cu, nz_cv = np.nonzero(pmf_c)
    for u_val, v_val in zip(nz_cu, nz_cv, strict=True):
        u, v = int(u_val), int(v_val)
        out[:, :, u : u + oc1, v : v + oc2] += float(pmf_c[u, v]) * mid
    return out


def _exact_work_estimate(looks: np.ndarray) -> tuple[int, int]:
    work = 0
    peak_elements = 0
    old_e = old_c = 0
    for ne0, nc0 in looks:
        ne, nc = int(ne0), int(nc0)
        de, dc = ne - old_e, nc - old_c
        work += (de + 1) ** 2 * (old_e + 1) ** 2 * (old_c + 1) ** 2
        work += (dc + 1) ** 2 * (ne + 1) ** 2 * (old_c + 1) ** 2
        peak_elements = max(peak_elements, (ne + 1) ** 2 * (nc + 1) ** 2)
        old_e, old_c = ne, nc
    return work, peak_elements


def _paired_masks_for_look(
    endpoint: PairedEndpoint,
    monitoring: MonitoringMode,
    *,
    is_final: bool,
    f1: np.ndarray,
    s1: np.ndarray,
    f2: np.ndarray,
    s2: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    # Broadcast (x1_E, x1_C) -> (x1_E, 1, x1_C, 1) and (x2_E, x2_C) -> (1, x2_E, 1, x2_C).
    f1_4 = f1[:, None, :, None]
    s1_4 = s1[:, None, :, None]
    f2_4 = f2[None, :, None, :]
    s2_4 = s2[None, :, None, :]
    if endpoint == "co_primary_efficacy":
        if is_final:
            sup = s1_4 | s2_4
            fut = ~sup
        else:
            if monitoring == "superiority_and_futility":
                sup = s1_4 | s2_4
                fut = (~sup) & (f1_4 & f2_4)
            else:
                sup = np.zeros((f1.shape[0], f2.shape[0], f1.shape[1], f2.shape[1]), dtype=bool)
                fut = f1_4 & f2_4
    else:
        if is_final:
            sup = s1_4 & s2_4
            fut = ~sup
        else:
            fut = f1_4 | f2_4
            if monitoring == "superiority_and_futility":
                sup = (~fut) & s1_4
            else:
                sup = np.zeros((f1.shape[0], f2.shape[0], f1.shape[1], f2.shape[1]), dtype=bool)
    return fut, sup


@dataclass(frozen=True)
class Rbop2PairedMonitor:
    """Single-look monitoring result for paired-endpoint rBOP2."""

    n_experimental: int
    n_control: int
    experimental_endpoint1_events: int
    control_endpoint1_events: int
    experimental_endpoint2_events: int
    control_endpoint2_events: int
    endpoint1_probability: float
    endpoint1_error: float
    endpoint2_probability: float
    endpoint2_error: float
    endpoint1_decision: str
    endpoint2_decision: str
    futile: bool
    superior: bool
    decision: str


@dataclass(frozen=True)
class Rbop2PairedBoundaryTable:
    """Marginal boundary tables, compact tables, and joint combination rule."""

    endpoint: PairedEndpoint
    monitoring: MonitoringMode
    endpoint1_table: Rbop2BinaryBoundaryTable
    endpoint2_table: Rbop2BinaryBoundaryTable
    endpoint1_compact: tuple[Rbop2BoundaryRow, ...]
    endpoint2_compact: tuple[Rbop2BoundaryRow, ...]
    combination_rule: dict[tuple[str, str], str]


@dataclass(frozen=True)
class Rbop2PairedExactOC:
    """Exact operating characteristics via joint 4D multinomial dynamic programming."""

    experimental_probs: np.ndarray
    control_probs: np.ndarray
    stop_futility: np.ndarray
    stop_superiority: np.ndarray
    sample_size_probability: np.ndarray
    early_futility: np.ndarray
    early_superiority: np.ndarray
    early_stopping: np.ndarray
    final_positive: np.ndarray
    final_negative: np.ndarray
    overall_positive: np.ndarray
    overall_negative: np.ndarray
    probability_no_early_stop: np.ndarray
    expected_experimental_sample_size: np.ndarray
    expected_control_sample_size: np.ndarray
    expected_total_sample_size: np.ndarray


@dataclass(frozen=True)
class Rbop2PairedSimulationOC:
    """Monte Carlo operating characteristics with explicit seed, repetitions, and MCSEs."""

    repetitions: int
    seed: int
    experimental_probs: np.ndarray
    control_probs: np.ndarray
    early_stopping: np.ndarray
    early_stopping_mcse: np.ndarray
    early_futility: np.ndarray
    early_futility_mcse: np.ndarray
    early_superiority: np.ndarray
    early_superiority_mcse: np.ndarray
    overall_positive: np.ndarray
    overall_positive_mcse: np.ndarray
    overall_negative: np.ndarray
    overall_negative_mcse: np.ndarray
    final_positive: np.ndarray
    final_negative: np.ndarray
    expected_experimental_sample_size: np.ndarray
    expected_control_sample_size: np.ndarray
    expected_total_sample_size: np.ndarray
    expected_total_sample_size_mcse: np.ndarray


def _mcse_binary(prob: float, repetitions: int) -> float:
    if repetitions <= 1:
        return float("nan")
    return float(np.sqrt(max(0.0, prob * (1.0 - prob)) / float(repetitions - 1)))


def _simulate_paths(
    looks: np.ndarray,
    pe: np.ndarray,
    pc: np.ndarray,
    *,
    repetitions: int,
    seed: int,
) -> tuple[list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]], np.ndarray]:
    rng = np.random.default_rng(seed)
    n_looks = len(looks)
    counts: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    x1_e = np.zeros(repetitions, dtype=np.int64)
    x2_e = np.zeros(repetitions, dtype=np.int64)
    x1_c = np.zeros(repetitions, dtype=np.int64)
    x2_c = np.zeros(repetitions, dtype=np.int64)
    old_e = old_c = 0
    for idx in range(n_looks):
        ne, nc = int(looks[idx, 0]), int(looks[idx, 1])
        de, dc = ne - old_e, nc - old_c
        draw_e = rng.multinomial(de, pe, size=repetitions)
        draw_c = rng.multinomial(dc, pc, size=repetitions)
        x1_e = x1_e + draw_e[:, 0] + draw_e[:, 1]
        x2_e = x2_e + draw_e[:, 0] + draw_e[:, 2]
        x1_c = x1_c + draw_c[:, 0] + draw_c[:, 1]
        x2_c = x2_c + draw_c[:, 0] + draw_c[:, 2]
        counts.append((x1_e, x2_e, x1_c, x2_c))
        old_e, old_c = ne, nc
    return counts, looks


def _evaluate_simulated_paths(
    counts: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    looks: np.ndarray,
    tables1: tuple[tuple[np.ndarray, np.ndarray], ...],
    tables2: tuple[tuple[np.ndarray, np.ndarray], ...],
    *,
    endpoint: PairedEndpoint,
    monitoring: MonitoringMode,
) -> tuple[float, float, float, float, float, float, float, float, float, float]:
    n_looks = len(looks)
    reps = counts[0][0].size
    active = np.ones(reps, dtype=bool)
    early_fut = np.zeros(reps, dtype=bool)
    early_sup = np.zeros(reps, dtype=bool)
    final_fut = np.zeros(reps, dtype=bool)
    final_sup = np.zeros(reps, dtype=bool)
    n_exp_used = np.zeros(reps, dtype=np.float64)
    n_con_used = np.zeros(reps, dtype=np.float64)

    for idx in range(n_looks):
        ne, nc = int(looks[idx, 0]), int(looks[idx, 1])
        x1_e, x2_e, x1_c, x2_c = counts[idx]
        f1_mat, s1_mat = tables1[idx]
        f2_mat, s2_mat = tables2[idx]
        f1 = f1_mat[x1_e, x1_c]
        s1 = s1_mat[x1_e, x1_c]
        f2 = f2_mat[x2_e, x2_c]
        s2 = s2_mat[x2_e, x2_c]
        is_final = idx == n_looks - 1
        if endpoint == "co_primary_efficacy":
            if is_final:
                sup = active & (s1 | s2)
                fut = active & (~(s1 | s2))
            else:
                if monitoring == "superiority_and_futility":
                    sup = active & (s1 | s2)
                    fut = active & (~sup) & (f1 & f2)
                else:
                    sup = np.zeros(reps, dtype=bool)
                    fut = active & (f1 & f2)
        else:
            if is_final:
                sup = active & (s1 & s2)
                fut = active & (~(s1 & s2))
            else:
                fut = active & (f1 | f2)
                if monitoring == "superiority_and_futility":
                    sup = active & (~fut) & s1
                else:
                    sup = np.zeros(reps, dtype=bool)

        stopped = fut | sup
        if is_final:
            final_fut |= fut
            final_sup |= sup
            n_exp_used[active] = float(ne)
            n_con_used[active] = float(nc)
            active[:] = False
        else:
            early_fut |= fut
            early_sup |= sup
            n_exp_used[stopped] = float(ne)
            n_con_used[stopped] = float(nc)
            active &= ~stopped
            if not np.any(active):
                break

    total_n = n_exp_used + n_con_used
    p_ef = float(early_fut.mean())
    p_es = float(early_sup.mean())
    p_early = float((early_fut | early_sup).mean())
    p_fp = float(final_sup.mean())
    p_fn = float(final_fut.mean())
    p_pos = float((early_sup | final_sup).mean())
    p_neg = float((early_fut | final_fut).mean())
    mean_ne = float(n_exp_used.mean())
    mean_nc = float(n_con_used.mean())
    sd_total = float(np.std(total_n, ddof=1) / np.sqrt(reps)) if reps > 1 else float("nan")
    return p_early, p_ef, p_es, p_pos, p_neg, p_fp, p_fn, mean_ne, mean_nc, sd_total


@dataclass(frozen=True)
class Rbop2PairedDesign:
    """Two-arm BOP2 design for co-primary efficacy or efficacy-toxicity endpoints."""

    looks: np.ndarray
    prior: np.ndarray
    endpoint: PairedEndpoint
    margins: tuple[float, float]
    lower_cutoffs: np.ndarray
    upper_cutoffs: np.ndarray
    monitoring: MonitoringMode = "superiority_and_futility"
    absolute_tolerance: float = 1e-9

    def marginal_designs(self) -> tuple[Rbop2BinaryDesign, Rbop2BinaryDesign]:
        """Return the two marginal binary monitoring designs induced by the Dirichlet prior."""
        p1, p2 = _marginal_priors(self.prior)
        d1_kind, d2_kind = _endpoint_directions(self.endpoint)
        upper1 = (
            self.upper_cutoffs
            if self.monitoring == "superiority_and_futility"
            else np.concatenate((np.ones(len(self.looks) - 1), [float(self.lower_cutoffs[-1])]))
        )
        if self.endpoint == "efficacy_toxicity" or self.monitoring == "futility":
            upper2 = np.concatenate((np.ones(len(self.looks) - 1), [float(self.lower_cutoffs[-1])]))
        else:
            upper2 = self.upper_cutoffs
        design1 = rbop2_binary_design(
            self.looks,
            prior=p1,
            endpoint=d1_kind,
            margin=self.margins[0],
            lower_cutoffs=self.lower_cutoffs,
            upper_cutoffs=upper1,
            absolute_tolerance=self.absolute_tolerance,
        )
        design2 = rbop2_binary_design(
            self.looks,
            prior=p2,
            endpoint=d2_kind,
            margin=self.margins[1],
            lower_cutoffs=self.lower_cutoffs,
            upper_cutoffs=upper2,
            absolute_tolerance=self.absolute_tolerance,
        )
        return design1, design2

    def monitor(
        self,
        experimental_counts: ArrayLike,
        control_counts: ArrayLike,
        sample_size: ArrayLike,
    ) -> Rbop2PairedMonitor:
        """Evaluate joint paired-endpoint monitoring decision at ``sample_size=[n_E, n_C]``.

        ``experimental_counts`` and ``control_counts`` may each be supplied either
        as marginal counts ``(x1, x2)`` or as 4-cell multinomial counts
        ``(x11, x10, x01, x00)``.
        """
        sizes = np.asarray(sample_size)
        if (
            sizes.shape != (2,)
            or np.iscomplexobj(sizes)
            or sizes.dtype.kind == "b"
            or np.any(~np.isfinite(sizes))
            or np.any(sizes != np.floor(sizes))
        ):
            raise ValueError("sample_size must be [n_experimental, n_control]")
        ne, nc = int(sizes[0]), int(sizes[1])
        if ne < 1 or nc < 1 or ne > int(self.looks[-1, 0]) or nc > int(self.looks[-1, 1]):
            raise ValueError("sample_size must be positive and cannot exceed final arm sizes")
        x1_e, x2_e = _parse_arm_counts(experimental_counts, ne, "experimental_counts")
        x1_c, x2_c = _parse_arm_counts(control_counts, nc, "control_counts")

        d1, d2 = self.marginal_designs()
        m1 = d1.monitor(x1_e, x1_c, [ne, nc])
        m2 = d2.monitor(x2_e, x2_c, [ne, nc])

        hit = np.flatnonzero(np.all(self.looks == [ne, nc], axis=1))
        if not hit.size:
            return Rbop2PairedMonitor(
                n_experimental=ne,
                n_control=nc,
                experimental_endpoint1_events=x1_e,
                control_endpoint1_events=x1_c,
                experimental_endpoint2_events=x2_e,
                control_endpoint2_events=x2_c,
                endpoint1_probability=m1.probability,
                endpoint1_error=m1.probability_error,
                endpoint2_probability=m2.probability,
                endpoint2_error=m2.probability_error,
                endpoint1_decision="continue",
                endpoint2_decision="continue",
                futile=False,
                superior=False,
                decision="continue",
            )
        look_idx = int(hit[0])
        is_final = look_idx == len(self.looks) - 1
        fut, sup, decision = _combine_decisions(
            self.endpoint,
            self.monitoring,
            is_final=is_final,
            f1=m1.futile,
            s1=m1.superior,
            f2=m2.futile,
            s2=m2.superior,
        )
        return Rbop2PairedMonitor(
            n_experimental=ne,
            n_control=nc,
            experimental_endpoint1_events=x1_e,
            control_endpoint1_events=x1_c,
            experimental_endpoint2_events=x2_e,
            control_endpoint2_events=x2_c,
            endpoint1_probability=m1.probability,
            endpoint1_error=m1.probability_error,
            endpoint2_probability=m2.probability,
            endpoint2_error=m2.probability_error,
            endpoint1_decision=m1.decision,
            endpoint2_decision=m2.decision,
            futile=fut,
            superior=sup,
            decision=decision,
        )

    def boundary_table(self) -> Rbop2PairedBoundaryTable:
        """Compute both marginal stopping-boundary tables, compact rows, and combination rule."""
        d1, d2 = self.marginal_designs()
        t1 = d1._tables()
        t2 = d2._tables()
        c1 = _compact_rows_from_masks(
            self.looks, t1, endpoint=d1.endpoint, monitoring=self.monitoring
        )
        c2 = _compact_rows_from_masks(
            self.looks,
            t2,
            endpoint=d2.endpoint,
            monitoring=self.monitoring,
            allow_interim_superiority=(self.endpoint == "co_primary_efficacy"),
        )
        return Rbop2PairedBoundaryTable(
            endpoint=self.endpoint,
            monitoring=self.monitoring,
            endpoint1_table=d1.boundary_table(),
            endpoint2_table=d2.boundary_table(),
            endpoint1_compact=c1,
            endpoint2_compact=c2,
            combination_rule=_combination_rule(self.endpoint, self.monitoring),
        )

    def _exact_oc_one(
        self,
        pe: np.ndarray,
        pc: np.ndarray,
        tables1: tuple[tuple[np.ndarray, np.ndarray], ...],
        tables2: tuple[tuple[np.ndarray, np.ndarray], ...],
        pmfs_e: list[np.ndarray] | None = None,
        pmfs_c: list[np.ndarray] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float, float, float, float, float, float]:
        n_looks = len(self.looks)
        alive = np.ones((1, 1, 1, 1), dtype=np.float64)
        old_e = old_c = 0
        sf = np.zeros(n_looks, dtype=np.float64)
        ss = np.zeros(n_looks, dtype=np.float64)
        ee = ec = reached = 0.0
        for idx in range(n_looks):
            ne, nc = int(self.looks[idx, 0]), int(self.looks[idx, 1])
            pmf_e = _multinomial_2d_pmf(ne - old_e, pe) if pmfs_e is None else pmfs_e[idx]
            pmf_c = _multinomial_2d_pmf(nc - old_c, pc) if pmfs_c is None else pmfs_c[idx]
            current = _convolve_paired_state(alive, pmf_e, pmf_c)
            is_final = idx == n_looks - 1
            if is_final:
                reached = float(current.sum())
            f1, s1 = tables1[idx]
            f2, s2 = tables2[idx]
            fut, sup = _paired_masks_for_look(
                self.endpoint,
                self.monitoring,
                is_final=is_final,
                f1=f1,
                s1=s1,
                f2=f2,
                s2=s2,
            )
            sf[idx] = float(current[fut].sum())
            ss[idx] = float(current[sup].sum())
            stopped = sf[idx] + ss[idx]
            if is_final:
                ee += ne * reached
                ec += nc * reached
            else:
                ee += ne * stopped
                ec += nc * stopped
                alive = current
                alive[fut | sup] = 0.0
            old_e, old_c = ne, nc
        return (
            sf,
            ss,
            sf + ss,
            float(ss[-1]),
            float(sf[-1]),
            float(ss.sum()),
            float(sf.sum()),
            reached,
            ee,
            ec,
        )

    def exact_operating_characteristics(
        self,
        experimental_probs: ArrayLike,
        control_probs: ArrayLike,
        *,
        max_work: int = 20_000_000,
    ) -> Rbop2PairedExactOC:
        """Compute exact operating characteristics for small paired-endpoint designs."""
        pe_arr = _validate_prob4_batch(experimental_probs, "experimental_probs")
        pc_arr = _validate_prob4_batch(control_probs, "control_probs")
        if pe_arr.shape[0] != pc_arr.shape[0]:
            if pe_arr.shape[0] == 1:
                pe_arr = np.repeat(pe_arr, pc_arr.shape[0], axis=0)
            elif pc_arr.shape[0] == 1:
                pc_arr = np.repeat(pc_arr, pe_arr.shape[0], axis=0)
            else:
                raise ValueError("experimental_probs and control_probs must have matching counts")
        budget = scalar(max_work, "max_work")
        if int(budget) != budget or budget < 1:
            raise ValueError("max_work must be a positive integer")
        work_one, peak = _exact_work_estimate(self.looks)
        if peak > _MAX_EXACT_TENSOR_ELEMENTS or pe_arr.shape[0] * work_one > budget:
            raise ValueError(
                "exact paired operating-characteristic state space exceeds budget; "
                "use simulate_operating_characteristics for larger sample sizes"
            )
        d1, d2 = self.marginal_designs()
        tables1 = d1._tables()
        tables2 = d2._tables()
        n_scen, n_looks = pe_arr.shape[0], len(self.looks)
        sf = np.empty((n_scen, n_looks), dtype=np.float64)
        ss = np.empty((n_scen, n_looks), dtype=np.float64)
        sm = np.empty((n_scen, n_looks), dtype=np.float64)
        fp = np.empty(n_scen, dtype=np.float64)
        fn = np.empty(n_scen, dtype=np.float64)
        op = np.empty(n_scen, dtype=np.float64)
        on = np.empty(n_scen, dtype=np.float64)
        no_early = np.empty(n_scen, dtype=np.float64)
        ee = np.empty(n_scen, dtype=np.float64)
        ec = np.empty(n_scen, dtype=np.float64)
        for s in range(n_scen):
            res = self._exact_oc_one(pe_arr[s], pc_arr[s], tables1, tables2)
            sf[s], ss[s], sm[s] = res[0], res[1], res[2]
            fp[s], fn[s], op[s], on[s], no_early[s], ee[s], ec[s] = res[3:]
        ef = sf[:, :-1].sum(axis=1) if n_looks > 1 else np.zeros(n_scen, dtype=np.float64)
        es = ss[:, :-1].sum(axis=1) if n_looks > 1 else np.zeros(n_scen, dtype=np.float64)
        return Rbop2PairedExactOC(
            experimental_probs=_freeze(pe_arr),
            control_probs=_freeze(pc_arr),
            stop_futility=_freeze(sf),
            stop_superiority=_freeze(ss),
            sample_size_probability=_freeze(sm),
            early_futility=_freeze(ef),
            early_superiority=_freeze(es),
            early_stopping=_freeze(ef + es),
            final_positive=_freeze(fp),
            final_negative=_freeze(fn),
            overall_positive=_freeze(op),
            overall_negative=_freeze(on),
            probability_no_early_stop=_freeze(no_early),
            expected_experimental_sample_size=_freeze(ee),
            expected_control_sample_size=_freeze(ec),
            expected_total_sample_size=_freeze(ee + ec),
        )

    def simulate_operating_characteristics(
        self,
        experimental_probs: ArrayLike,
        control_probs: ArrayLike,
        *,
        repetitions: int = 10_000,
        seed: int = 1024,
        max_work: int = 50_000_000,
    ) -> Rbop2PairedSimulationOC:
        """Estimate paired-endpoint operating characteristics by vectorized Monte Carlo.

        Each scenario is simulated independently using ``seed`` so adding or
        reordering scenarios never perturbs another scenario's estimate.
        """
        pe_arr = _validate_prob4_batch(experimental_probs, "experimental_probs")
        pc_arr = _validate_prob4_batch(control_probs, "control_probs")
        if pe_arr.shape[0] != pc_arr.shape[0]:
            if pe_arr.shape[0] == 1:
                pe_arr = np.repeat(pe_arr, pc_arr.shape[0], axis=0)
            elif pc_arr.shape[0] == 1:
                pc_arr = np.repeat(pc_arr, pe_arr.shape[0], axis=0)
            else:
                raise ValueError("experimental_probs and control_probs must have matching counts")
        if isinstance(repetitions, (bool, np.bool_)) or not isinstance(
            repetitions, (int, np.integer)
        ):
            raise ValueError("repetitions must be a positive integer")
        reps = int(repetitions)
        if not 1 <= reps <= 1_000_000:
            raise ValueError("repetitions must lie in [1, 1000000]")
        if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)):
            raise ValueError("seed must be an integer")
        seed_val = int(seed)
        if seed_val < 0:
            raise ValueError("seed must be nonnegative")
        budget = scalar(max_work, "max_work")
        if int(budget) != budget or budget < 1:
            raise ValueError("max_work must be a positive integer")
        sim_work = pe_arr.shape[0] * reps * len(self.looks)
        if sim_work > budget:
            raise ValueError(f"simulation work ({sim_work}) exceeds max_work={int(budget)}")

        d1, d2 = self.marginal_designs()
        tables1 = d1._tables()
        tables2 = d2._tables()
        n_scen = pe_arr.shape[0]
        early = np.empty(n_scen, dtype=np.float64)
        early_se = np.empty(n_scen, dtype=np.float64)
        ef = np.empty(n_scen, dtype=np.float64)
        ef_se = np.empty(n_scen, dtype=np.float64)
        es = np.empty(n_scen, dtype=np.float64)
        es_se = np.empty(n_scen, dtype=np.float64)
        pos = np.empty(n_scen, dtype=np.float64)
        pos_se = np.empty(n_scen, dtype=np.float64)
        neg = np.empty(n_scen, dtype=np.float64)
        neg_se = np.empty(n_scen, dtype=np.float64)
        fp = np.empty(n_scen, dtype=np.float64)
        fn = np.empty(n_scen, dtype=np.float64)
        mean_ne = np.empty(n_scen, dtype=np.float64)
        mean_nc = np.empty(n_scen, dtype=np.float64)
        total_se = np.empty(n_scen, dtype=np.float64)

        for s in range(n_scen):
            counts, _ = _simulate_paths(
                self.looks, pe_arr[s], pc_arr[s], repetitions=reps, seed=seed_val
            )
            p_early, p_ef, p_es, p_pos, p_neg, p_fp, p_fn, ne_m, nc_m, n_se = (
                _evaluate_simulated_paths(
                    counts,
                    self.looks,
                    tables1,
                    tables2,
                    endpoint=self.endpoint,
                    monitoring=self.monitoring,
                )
            )
            early[s] = p_early
            early_se[s] = _mcse_binary(p_early, reps)
            ef[s] = p_ef
            ef_se[s] = _mcse_binary(p_ef, reps)
            es[s] = p_es
            es_se[s] = _mcse_binary(p_es, reps)
            pos[s] = p_pos
            pos_se[s] = _mcse_binary(p_pos, reps)
            neg[s] = p_neg
            neg_se[s] = _mcse_binary(p_neg, reps)
            fp[s] = p_fp
            fn[s] = p_fn
            mean_ne[s] = ne_m
            mean_nc[s] = nc_m
            total_se[s] = n_se

        return Rbop2PairedSimulationOC(
            repetitions=reps,
            seed=seed_val,
            experimental_probs=_freeze(pe_arr),
            control_probs=_freeze(pc_arr),
            early_stopping=_freeze(early),
            early_stopping_mcse=_freeze(early_se),
            early_futility=_freeze(ef),
            early_futility_mcse=_freeze(ef_se),
            early_superiority=_freeze(es),
            early_superiority_mcse=_freeze(es_se),
            overall_positive=_freeze(pos),
            overall_positive_mcse=_freeze(pos_se),
            overall_negative=_freeze(neg),
            overall_negative_mcse=_freeze(neg_se),
            final_positive=_freeze(fp),
            final_negative=_freeze(fn),
            expected_experimental_sample_size=_freeze(mean_ne),
            expected_control_sample_size=_freeze(mean_nc),
            expected_total_sample_size=_freeze(mean_ne + mean_nc),
            expected_total_sample_size_mcse=_freeze(total_se),
        )


def rbop2_paired_design(
    looks: ArrayLike,
    *,
    prior: ArrayLike,
    endpoint: PairedEndpoint,
    margins: tuple[float, float] = (0.0, 0.0),
    lower_cutoffs: ArrayLike,
    upper_cutoffs: ArrayLike,
    monitoring: MonitoringMode = "superiority_and_futility",
    absolute_tolerance: float = 1e-9,
) -> Rbop2PairedDesign:
    """Construct a paired-endpoint two-arm BOP2 design with explicit cutoffs."""
    ep = _validate_paired_endpoint(endpoint)
    mode = _validate_monitoring(monitoring)
    rows = np.asarray(looks)
    if rows.ndim != 2 or rows.shape[1] != 2:
        raise ValueError("looks must be Kx2 [experimental, control]")
    ne = _counts(rows[:, 0], "experimental look sizes")
    nc = _counts(rows[:, 1], "control look sizes")
    if np.any(np.diff(ne) <= 0) or np.any(np.diff(nc) <= 0):
        raise ValueError("look sizes must be strictly increasing")
    if np.sum((ne + 1) * (nc + 1)) > 20_000:
        raise ValueError("marginal posterior boundary state space exceeds 20000")
    dir_prior = _validate_dirichlet_prior(prior)
    if len(margins) != 2:
        raise ValueError("margins must be a 2-tuple (margin1, margin2)")
    d1, d2 = scalar(margins[0], "margins[0]"), scalar(margins[1], "margins[1]")
    if not (-1.0 <= d1 <= 1.0 and -1.0 <= d2 <= 1.0):
        raise ValueError("margins must lie in [-1, 1]")
    lower = finite(lower_cutoffs, "lower_cutoffs")
    upper = finite(upper_cutoffs, "upper_cutoffs")
    if (
        lower.shape != (len(ne),)
        or upper.shape != lower.shape
        or np.any((lower < 0.0) | (upper > 1.0) | (lower > upper))
        or lower[-1] != upper[-1]
    ):
        raise ValueError("invalid lower/upper cutoffs")
    tol = scalar(absolute_tolerance, "absolute_tolerance")
    if not 1e-12 <= tol <= 1e-3:
        raise ValueError("absolute_tolerance must lie in [1e-12, 1e-3]")
    return Rbop2PairedDesign(
        looks=_freeze(np.column_stack((ne, nc))),
        prior=_freeze(dir_prior),
        endpoint=ep,
        margins=(d1, d2),
        lower_cutoffs=_freeze(lower),
        upper_cutoffs=_freeze(upper),
        monitoring=mode,
        absolute_tolerance=tol,
    )


@dataclass(frozen=True)
class Rbop2PairedCalibration:
    """Results of parametric (lambda, gamma) calibration for paired-endpoint rBOP2."""

    endpoint: PairedEndpoint
    monitoring: MonitoringMode
    method: CalibrationMethod
    margins: tuple[float, float]
    alpha: float
    looks: np.ndarray
    calibration_prior: np.ndarray
    analysis_prior: np.ndarray
    control_probs: np.ndarray
    null_experimental_probs: np.ndarray
    alternative_experimental_probs: np.ndarray
    lam_grid: np.ndarray
    gamma_grid: np.ndarray
    repetitions: int | None
    seed: int | None
    selected_lam: float | None
    selected_gamma: float | None
    selected_cutoffs: Rbop2ParametricCutoffs | None
    selected_design: Rbop2PairedDesign | None
    feasible: np.ndarray
    calibration_type_i_error: np.ndarray
    calibration_power: np.ndarray
    calibration_expected_null_sample_size: np.ndarray
    calibration_expected_alt_sample_size: np.ndarray
    analysis_type_i_error: np.ndarray
    analysis_power: np.ndarray
    analysis_expected_null_sample_size: np.ndarray
    analysis_expected_alt_sample_size: np.ndarray
    max_posterior_probability_error: float


def calibrate_rbop2_paired(
    looks: ArrayLike,
    *,
    calibration_prior: ArrayLike,
    endpoint: PairedEndpoint,
    control_probs: ArrayLike,
    alternative_experimental_probs: ArrayLike,
    margins: tuple[float, float] = (0.0, 0.0),
    null_experimental_probs: ArrayLike | None = None,
    alpha: float = 0.1,
    monitoring: MonitoringMode = "superiority_and_futility",
    analysis_prior: ArrayLike | None = None,
    method: CalibrationMethod = "monte_carlo",
    repetitions: int = 10_000,
    seed: int = 1024,
    lam_grid: ArrayLike | None = None,
    gamma_grid: ArrayLike | None = None,
    grid_preset: GridPreset = "shiny",
    absolute_tolerance: float = 1e-9,
    max_work: int = 200_000_000,
) -> Rbop2PairedCalibration:
    """Calibrate paired-endpoint rBOP2 ``(lam, gamma)`` cutoffs.

    Supports both ``method='monte_carlo'`` (using common random numbers across
    the grid like ``calculation.cpp``, scalable to 80+ patients) and
    ``method='exact'`` (exact 4D multinomial DP for small trials).
    """
    ep = _validate_paired_endpoint(endpoint)
    mode = _validate_monitoring(monitoring)
    method_key = str(method).lower()
    if method_key not in ("monte_carlo", "exact"):
        raise ValueError("method must be 'monte_carlo' or 'exact'")
    cal_method = cast(CalibrationMethod, method_key)

    alpha_val = scalar(alpha, "alpha")
    if not 0.0 < alpha_val < 1.0:
        raise ValueError("alpha must lie strictly in (0, 1)")
    budget = scalar(max_work, "max_work")
    if int(budget) != budget or budget < 1:
        raise ValueError("max_work must be a positive integer")

    pc = _validate_prob4_row(control_probs, "control_probs")
    pe_alt = _validate_prob4_row(alternative_experimental_probs, "alternative_experimental_probs")
    if null_experimental_probs is None:
        pe_null = rbop2_paired_null_experimental(pc, endpoint=ep, margins=margins)
    else:
        pe_null = _validate_prob4_row(null_experimental_probs, "null_experimental_probs")

    cal_prior = _validate_dirichlet_prior(calibration_prior)
    ana_prior = cal_prior if analysis_prior is None else _validate_dirichlet_prior(analysis_prior)

    default_lam, default_gamma = rbop2_native_grid(alpha=alpha_val, preset=grid_preset)
    lams = (
        default_lam
        if lam_grid is None
        else _validate_grid_1d(lam_grid, "lam_grid", upper_bound=1.0)
    )
    gammas = default_gamma if gamma_grid is None else _validate_grid_1d(gamma_grid, "gamma_grid")

    sample_cutoffs = rbop2_parametric_cutoffs(
        looks, lam=float(lams[0]), gamma=float(gammas[0]), monitoring=mode
    )
    template = rbop2_paired_design(
        looks,
        prior=cal_prior,
        endpoint=ep,
        margins=margins,
        lower_cutoffs=sample_cutoffs.lower_cutoffs,
        upper_cutoffs=sample_cutoffs.upper_cutoffs,
        monitoring=mode,
        absolute_tolerance=absolute_tolerance,
    )
    n_candidates = int(lams.size * gammas.size)
    n_priors = 1 if np.array_equal(cal_prior, ana_prior) else 2

    reps_out: int | None = None
    seed_out: int | None = None
    if cal_method == "exact":
        work_one, peak = _exact_work_estimate(template.looks)
        total_work = n_candidates * n_priors * 2 * work_one
        if peak > _MAX_EXACT_TENSOR_ELEMENTS or total_work > budget:
            raise ValueError(
                f"exact paired calibration work ({total_work}) exceeds budget; "
                "use method='monte_carlo' or a smaller grid"
            )
    else:
        if isinstance(repetitions, (bool, np.bool_)) or not isinstance(
            repetitions, (int, np.integer)
        ):
            raise ValueError("repetitions must be a positive integer")
        reps_out = int(repetitions)
        if not 1 <= reps_out <= 1_000_000:
            raise ValueError("repetitions must lie in [1, 1000000]")
        if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)):
            raise ValueError("seed must be an integer")
        seed_out = int(seed)
        if seed_out < 0:
            raise ValueError("seed must be nonnegative")
        sim_work = n_candidates * n_priors * 2 * reps_out * len(template.looks)
        if sim_work > budget:
            raise ValueError(f"paired calibration work ({sim_work}) exceeds max_work={int(budget)}")

    # Precompute marginal posterior probability surfaces ONCE per prior.
    cal_d1, cal_d2 = template.marginal_designs()
    cal_surf1 = _surface(cal_d1)
    cal_surf2 = _surface(cal_d2)
    max_err = max(
        *(float(np.max(x)) for x in cal_surf1[1]),
        *(float(np.max(x)) for x in cal_surf2[1]),
    )
    ana_surf1, ana_surf2 = cal_surf1, cal_surf2
    if n_priors == 2:
        ana_template = rbop2_paired_design(
            template.looks,
            prior=ana_prior,
            endpoint=ep,
            margins=margins,
            lower_cutoffs=sample_cutoffs.lower_cutoffs,
            upper_cutoffs=sample_cutoffs.upper_cutoffs,
            monitoring=mode,
            absolute_tolerance=absolute_tolerance,
        )
        ana_d1, ana_d2 = ana_template.marginal_designs()
        ana_surf1 = _surface(ana_d1)
        ana_surf2 = _surface(ana_d2)
        max_err = max(
            max_err,
            *(float(np.max(x)) for x in ana_surf1[1]),
            *(float(np.max(x)) for x in ana_surf2[1]),
        )

    null_paths = alt_paths = None
    pmfs_null_e = pmfs_alt_e = pmfs_c = None
    if cal_method == "monte_carlo":
        assert reps_out is not None and seed_out is not None
        null_paths, _ = _simulate_paths(
            template.looks, pe_null, pc, repetitions=reps_out, seed=seed_out
        )
        alt_paths, _ = _simulate_paths(
            template.looks, pe_alt, pc, repetitions=reps_out, seed=seed_out
        )
    else:
        pmfs_null_e = []
        pmfs_alt_e = []
        pmfs_c = []
        old_e = old_c = 0
        for ne0, nc0 in template.looks:
            ne, nc = int(ne0), int(nc0)
            pmfs_null_e.append(_multinomial_2d_pmf(ne - old_e, pe_null))
            pmfs_alt_e.append(_multinomial_2d_pmf(ne - old_e, pe_alt))
            pmfs_c.append(_multinomial_2d_pmf(nc - old_c, pc))
            old_e, old_c = ne, nc

    shape = (lams.size, gammas.size)
    feasible = np.zeros(shape, dtype=bool)
    cal_t1 = np.empty(shape, dtype=np.float64)
    cal_pwr = np.empty(shape, dtype=np.float64)
    cal_en0 = np.empty(shape, dtype=np.float64)
    cal_en1 = np.empty(shape, dtype=np.float64)
    ana_t1 = np.empty(shape, dtype=np.float64)
    ana_pwr = np.empty(shape, dtype=np.float64)
    ana_en0 = np.empty(shape, dtype=np.float64)
    ana_en1 = np.empty(shape, dtype=np.float64)

    best_key: tuple[float, float, int, int] | None = None
    best_pair: tuple[int, int] | None = None

    totals = template.looks[:, 0] + template.looks[:, 1]
    info = totals.astype(np.float64) / float(totals[-1])
    sqrt_info_interim = np.sqrt(info[:-1]) if totals.size > 1 else np.empty(0, dtype=np.float64)
    z_crits = norm.ppf(0.5 + lams / 2.0) if mode != "futility" else None
    n_looks = totals.size
    cal_p1, cal_p2 = _marginal_priors(cal_prior)
    d1_kind, d2_kind = _endpoint_directions(ep)
    ana_p1, ana_p2 = _marginal_priors(ana_prior) if n_priors == 2 else (cal_p1, cal_p2)
    ones_prefix = np.ones(n_looks - 1, dtype=np.float64)

    for i, lam_val in enumerate(lams):
        lam_f = float(lam_val)
        if mode == "futility":
            upper_base = np.ones(n_looks, dtype=np.float64)
            upper_base[-1] = lam_f
        else:
            assert z_crits is not None
            upper_base = np.empty(n_looks, dtype=np.float64)
            if n_looks > 1:
                upper_base[:-1] = 2.0 * norm.cdf(float(z_crits[i]) / sqrt_info_interim) - 1.0
            upper_base[-1] = lam_f
        upper_fut_only = np.empty(n_looks, dtype=np.float64)
        upper_fut_only[:-1] = ones_prefix
        upper_fut_only[-1] = lam_f
        for j, gamma_val in enumerate(gammas):
            lower = lam_f * np.power(info, float(gamma_val))
            lower[-1] = lam_f
            if mode == "futility":
                upper = upper_base
            else:
                upper = upper_base.copy()
                if n_looks > 1:
                    upper[:-1] = np.clip(upper[:-1], lower[:-1], 1.0)
            upper1 = upper if mode == "superiority_and_futility" else upper_fut_only
            upper2 = upper_fut_only if (ep == "efficacy_toxicity" or mode == "futility") else upper
            cd1 = Rbop2BinaryDesign(
                template.looks, cal_p1, d1_kind, margins[0], lower, upper1, absolute_tolerance
            )
            cd2 = Rbop2BinaryDesign(
                template.looks, cal_p2, d2_kind, margins[1], lower, upper2, absolute_tolerance
            )
            ct1 = _fast_tables(cd1, *cal_surf1)
            ct2 = _fast_tables(cd2, *cal_surf2)

            if cal_method == "monte_carlo":
                assert null_paths is not None and alt_paths is not None
                n_res = _evaluate_simulated_paths(
                    null_paths, template.looks, ct1, ct2, endpoint=ep, monitoring=mode
                )
                a_res = _evaluate_simulated_paths(
                    alt_paths, template.looks, ct1, ct2, endpoint=ep, monitoring=mode
                )
                t1, en0 = n_res[3], n_res[7] + n_res[8]
                pwr, en1 = a_res[3], a_res[7] + a_res[8]
            else:
                n_ex = template._exact_oc_one(pe_null, pc, ct1, ct2, pmfs_null_e, pmfs_c)
                a_ex = template._exact_oc_one(pe_alt, pc, ct1, ct2, pmfs_alt_e, pmfs_c)
                t1, en0 = n_ex[5], n_ex[8] + n_ex[9]
                pwr, en1 = a_ex[5], a_ex[8] + a_ex[9]

            cal_t1[i, j], cal_pwr[i, j], cal_en0[i, j], cal_en1[i, j] = t1, pwr, en0, en1
            is_feas = t1 <= alpha_val
            feasible[i, j] = is_feas

            if n_priors == 1:
                ana_t1[i, j], ana_pwr[i, j], ana_en0[i, j], ana_en1[i, j] = t1, pwr, en0, en1
            else:
                ad1 = Rbop2BinaryDesign(
                    template.looks, ana_p1, d1_kind, margins[0], lower, upper1, absolute_tolerance
                )
                ad2 = Rbop2BinaryDesign(
                    template.looks, ana_p2, d2_kind, margins[1], lower, upper2, absolute_tolerance
                )
                at1_tab = _fast_tables(ad1, *ana_surf1)
                at2_tab = _fast_tables(ad2, *ana_surf2)
                if cal_method == "monte_carlo":
                    assert null_paths is not None and alt_paths is not None
                    an_res = _evaluate_simulated_paths(
                        null_paths, template.looks, at1_tab, at2_tab, endpoint=ep, monitoring=mode
                    )
                    aa_res = _evaluate_simulated_paths(
                        alt_paths, template.looks, at1_tab, at2_tab, endpoint=ep, monitoring=mode
                    )
                    ana_t1[i, j], ana_en0[i, j] = an_res[3], an_res[7] + an_res[8]
                    ana_pwr[i, j], ana_en1[i, j] = aa_res[3], aa_res[7] + aa_res[8]
                else:
                    an_ex = template._exact_oc_one(
                        pe_null, pc, at1_tab, at2_tab, pmfs_null_e, pmfs_c
                    )
                    aa_ex = template._exact_oc_one(pe_alt, pc, at1_tab, at2_tab, pmfs_alt_e, pmfs_c)
                    ana_t1[i, j], ana_en0[i, j] = an_ex[5], an_ex[8] + an_ex[9]
                    ana_pwr[i, j], ana_en1[i, j] = aa_ex[5], aa_ex[8] + aa_ex[9]

            if is_feas:
                candidate_key = (-pwr, en0, i, j)
                if best_key is None or candidate_key < best_key:
                    best_key = candidate_key
                    best_pair = (i, j)

    selected_lam: float | None = None
    selected_gamma: float | None = None
    best_cutoffs: Rbop2ParametricCutoffs | None = None
    selected_design: Rbop2PairedDesign | None = None
    if best_pair is not None:
        bi, bj = best_pair
        selected_lam = float(lams[bi])
        selected_gamma = float(gammas[bj])
        best_cutoffs = rbop2_parametric_cutoffs(
            template.looks, lam=selected_lam, gamma=selected_gamma, monitoring=mode
        )
        selected_design = rbop2_paired_design(
            template.looks,
            prior=ana_prior,
            endpoint=ep,
            margins=margins,
            lower_cutoffs=best_cutoffs.lower_cutoffs,
            upper_cutoffs=best_cutoffs.upper_cutoffs,
            monitoring=mode,
            absolute_tolerance=absolute_tolerance,
        )

    return Rbop2PairedCalibration(
        endpoint=ep,
        monitoring=mode,
        method=cal_method,
        margins=(float(margins[0]), float(margins[1])),
        alpha=alpha_val,
        looks=template.looks,
        calibration_prior=_freeze(cal_prior),
        analysis_prior=_freeze(ana_prior),
        control_probs=_freeze(pc),
        null_experimental_probs=_freeze(pe_null),
        alternative_experimental_probs=_freeze(pe_alt),
        lam_grid=lams,
        gamma_grid=gammas,
        repetitions=reps_out,
        seed=seed_out,
        selected_lam=selected_lam,
        selected_gamma=selected_gamma,
        selected_cutoffs=best_cutoffs,
        selected_design=selected_design,
        feasible=_freeze_bool(feasible),
        calibration_type_i_error=_freeze(cal_t1),
        calibration_power=_freeze(cal_pwr),
        calibration_expected_null_sample_size=_freeze(cal_en0),
        calibration_expected_alt_sample_size=_freeze(cal_en1),
        analysis_type_i_error=_freeze(ana_t1),
        analysis_power=_freeze(ana_pwr),
        analysis_expected_null_sample_size=_freeze(ana_en0),
        analysis_expected_alt_sample_size=_freeze(ana_en1),
        max_posterior_probability_error=max_err,
    )
