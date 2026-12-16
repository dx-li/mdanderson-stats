"""Repeatable wall-clock benchmark suite for hot non-WFMM computational routines.

Run with:
    uv run python tools/benchmark_performance.py
    uv run python tools/benchmark_performance.py --repeats 5
    uv run python tools/benchmark_performance.py --json
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from collections.abc import Callable

import numpy as np

from mdanderson_stats.bfmonitor_calibration import calibrate_imom_shape
from mdanderson_stats.bmacrm import fit_bmacrm
from mdanderson_stats.bmacrm_calibration import calibrate_bmacrm_skeletons
from mdanderson_stats.boin import BOINDesign
from mdanderson_stats.boin12 import BOIN12Design
from mdanderson_stats.boin_combination import BOINCombDesign
from mdanderson_stats.boin_combination_simulation import simulate_boin_combination
from mdanderson_stats.keyboard_combination import KeyboardCombDesign
from mdanderson_stats.keyboard_combination_simulation import simulate_keyboard_combination
from mdanderson_stats.rbop2_paired import (
    calibrate_rbop2_paired,
    rbop2_dirichlet_prior,
    rbop2_paired_design,
    rbop2_paired_probabilities,
)
from mdanderson_stats.rbop2_parametric import calibrate_rbop2_binary_parametric
from mdanderson_stats.rounded_tte_bayesian_gof import rounded_tte_bayesian_gof
from mdanderson_stats.tite_boin12_simulation import (
    simulate_tite_boin12,
    tite_boin12_gumbel_probabilities,
)
from mdanderson_stats.tite_boin_simulation import simulate_tite_boin

# Recorded pre-optimization baseline wall-clock times (ms) on the same benchmark inputs
# on Apple Silicon / Python 3.13 before the optimization pass.
BASELINE_MS: dict[str, float] = {
    "fit_bmacrm (3 models, 5 doses, 100 calls)": 15825.6,
    "calibrate_bmacrm_skeletons (top10, 100 trials)": 7660.5,
    "rounded_tte_bayesian_gof (gamma, 400x2)": 3857.9,
    "tite_boin_sim (1000 trials, 5 doses, 12coh)": 3299.8,
    "rbop2_binary_parametric (shiny 44x21, 3 looks)": 2992.6,
    "tite_boin12_sim AL (500 trials, 4d, 10coh)": 2685.0,
    "rbop2_paired MC calib (script grid, 5000 reps)": 2316.4,
    "boin_combination_sim (1000 trials, 3x4, 15coh)": 1754.7,
    "rounded_tte_bayesian_gof (weibull, 400x2)": 1215.6,
    "keyboard_comb_sim (1000 trials, 3x4, 15coh)": 1067.8,
    "rbop2_paired exact OC (looks=[5,5],[10,10])": 318.8,
    "calibrate_imom_shape (20 calls)": 147.9,
}


def _build_benchmarks() -> list[tuple[str, Callable[[], object]]]:
    skels = np.array(
        [
            [0.05, 0.15, 0.30, 0.45, 0.60],
            [0.10, 0.25, 0.40, 0.55, 0.70],
            [0.02, 0.08, 0.20, 0.35, 0.50],
        ]
    )
    scens = np.array(
        [
            [0.05, 0.15, 0.30, 0.45, 0.60],
            [0.10, 0.20, 0.25, 0.30, 0.50],
            [0.30, 0.45, 0.55, 0.65, 0.75],
            [0.02, 0.05, 0.10, 0.15, 0.30],
        ]
    )
    looks = [[15, 15], [30, 30], [45, 45]]
    prior = [[0.2, 0.8], [0.2, 0.8]]
    pc = rbop2_paired_probabilities(0.2, 0.3, 0.1)
    pa = rbop2_paired_probabilities(0.45, 0.3, 0.15)
    dprior = rbop2_dirichlet_prior(pc, pc)
    p_tox = np.array([[0.05, 0.10, 0.20, 0.30], [0.15, 0.25, 0.35, 0.45], [0.30, 0.40, 0.50, 0.60]])
    b12 = BOIN12Design(toxicity_limit=0.3, efficacy_limit=0.2, utilities=(100, 60, 40, 0))
    jprob = tite_boin12_gumbel_probabilities(
        [0.05, 0.15, 0.30, 0.45], [0.20, 0.40, 0.55, 0.60], association=0.0
    )
    rng_data = np.random.default_rng(42)
    t_data = rng_data.exponential(10.0, size=50)
    lo_t = np.maximum(0.0, np.floor(t_data))
    hi_t = lo_t + 1.0
    ess_grid = [float(v) for v in np.linspace(3.0, 30.0, 20)]

    return [
        (
            "fit_bmacrm (3 models, 5 doses, 100 calls)",
            lambda: [
                fit_bmacrm(skels, [0, 1, 2, 1, 0], [3, 6, 9, 3, 0], target=0.3) for _ in range(100)
            ],
        ),
        (
            "calibrate_bmacrm_skeletons (top10, 100 trials)",
            lambda: calibrate_bmacrm_skeletons(
                scens,
                target=0.3,
                n_skeletons=3,
                top_n=10,
                cohorts=10,
                cohort_size=3,
                trials=100,
                rng=42,
            ),
        ),
        (
            "rounded_tte_bayesian_gof (gamma, 400x2)",
            lambda: rounded_tte_bayesian_gof(
                lo_t,
                hi_t,
                family="gamma",
                prior_mean=[0.0, 2.0],
                prior_covariance=np.eye(2),
                rng=np.random.default_rng(42),
                draws=400,
                warmup=200,
                chains=2,
            ),
        ),
        (
            "tite_boin_sim (1000 trials, 5 doses, 12coh)",
            lambda: simulate_tite_boin(
                BOINDesign(target=0.3),
                [0.05, 0.15, 0.30, 0.45, 0.60],
                window=3.0,
                accrual_rate=2.0,
                cohorts=12,
                cohort_size=3,
                trials=1000,
                rng=42,
            ),
        ),
        (
            "rbop2_binary_parametric (shiny 44x21, 3 looks)",
            lambda: calibrate_rbop2_binary_parametric(
                looks,
                calibration_prior=prior,
                endpoint="efficacy",
                control_rate=0.2,
                alternative_experimental_rate=0.45,
                alpha=0.1,
                grid_preset="shiny",
            ),
        ),
        (
            "tite_boin12_sim AL (500 trials, 4d, 10coh)",
            lambda: simulate_tite_boin12(
                b12,
                jprob,
                accrual_rate=2.0,
                toxicity_window=3.0,
                efficacy_window=3.0,
                cohorts=10,
                cohort_size=3,
                trials=500,
                seed=42,
            ),
        ),
        (
            "rbop2_paired MC calib (script grid, 5000 reps)",
            lambda: calibrate_rbop2_paired(
                [[15, 15], [30, 30]],
                calibration_prior=dprior,
                endpoint="efficacy_toxicity",
                control_probs=pc,
                alternative_experimental_probs=pa,
                method="monte_carlo",
                repetitions=5000,
                grid_preset="script",
            ),
        ),
        (
            "boin_combination_sim (1000 trials, 3x4, 15coh)",
            lambda: simulate_boin_combination(
                BOINCombDesign(target=0.3), p_tox, cohorts=15, cohort_size=3, trials=1000, rng=42
            ),
        ),
        (
            "rounded_tte_bayesian_gof (weibull, 400x2)",
            lambda: rounded_tte_bayesian_gof(
                lo_t,
                hi_t,
                family="weibull",
                prior_mean=[0.0, 2.0],
                prior_covariance=np.eye(2),
                rng=np.random.default_rng(42),
                draws=400,
                warmup=200,
                chains=2,
            ),
        ),
        (
            "keyboard_comb_sim (1000 trials, 3x4, 15coh)",
            lambda: simulate_keyboard_combination(
                KeyboardCombDesign(target=0.3),
                p_tox,
                cohorts=15,
                cohort_size=3,
                trials=1000,
                rng=42,
            ),
        ),
        (
            "rbop2_paired exact OC (looks=[5,5],[10,10])",
            lambda: rbop2_paired_design(
                [[5, 5], [10, 10]],
                prior=dprior,
                endpoint="efficacy_toxicity",
                lower_cutoffs=[0.3, 0.85],
                upper_cutoffs=[0.95, 0.85],
            ).exact_operating_characteristics(pa, pc),
        ),
        (
            "calibrate_imom_shape (20 calls)",
            lambda: [calibrate_imom_shape(0.2, 0.4, ess) for ess in ess_grid],
        ),
    ]


def run_benchmarks(repeats: int = 3) -> list[dict[str, float | str]]:
    results: list[dict[str, float | str]] = []
    for name, fn in _build_benchmarks():
        samples_ms: list[float] = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            fn()
            samples_ms.append((time.perf_counter() - t0) * 1000.0)
        med = statistics.median(samples_ms)
        mn = min(samples_ms)
        base = BASELINE_MS[name]
        results.append(
            {
                "benchmark": name,
                "baseline_ms": base,
                "median_ms": round(med, 1),
                "min_ms": round(mn, 1),
                "speedup": round(base / med, 2),
            }
        )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repeats", type=int, default=3, help="Number of repetitions per benchmark"
    )
    parser.add_argument("--json", action="store_true", help="Emit JSON output")
    args = parser.parse_args()
    rows = run_benchmarks(repeats=max(1, args.repeats))
    if args.json:
        print(json.dumps(rows, indent=2))
        return
    header = f"{'Benchmark':48s} | {'Before (ms)':>11s} | {'After (ms)':>10s} | {'Speedup':>8s}"
    print(header)
    print("-" * len(header))
    tot_before = 0.0
    tot_after = 0.0
    for row in rows:
        b = float(row["baseline_ms"])
        a = float(row["median_ms"])
        s = float(row["speedup"])
        tot_before += b
        tot_after += a
        print(f"{str(row['benchmark']):48s} | {b:11.1f} | {a:10.1f} | {s:7.2f}x")
    print("-" * len(header))
    print(
        f"{'TOTAL (12 flagship workloads)':48s} | {tot_before:11.1f} | {tot_after:10.1f} | "
        f"{tot_before / tot_after:7.2f}x"
    )


if __name__ == "__main__":
    main()
