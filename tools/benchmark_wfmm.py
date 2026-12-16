"""Benchmark WFMM transform, basis, conditional variance, MCMC, covariance, and study stages."""

from __future__ import annotations

import json
import platform
import statistics
import time
from collections.abc import Callable

import numpy as np
import scipy

from mdanderson_stats import (
    WFMMStudy,
    run_wfmm_study,
    wfmm_basis,
    wfmm_inverse,
    wfmm_named_wavelet_basis,
    wfmm_spatial_wavelet_basis,
    wfmm_summarize_covariance,
    wfmm_transform,
)
from mdanderson_stats.wfmm_boundary import _extended_pair_cached
from mdanderson_stats.wfmm_conditional import fit_wfmm_conditional_variances
from mdanderson_stats.wfmm_initialization import initialize_wfmm
from mdanderson_stats.wfmm_model import fit_wfmm_coefficients
from mdanderson_stats.wfmm_spatial import _spatial_wavelet_cached


def _time_median(fn: Callable[[], object], *, repeats: int = 3, warmup: int = 1) -> float:
    for _ in range(warmup):
        fn()
    samples: list[float] = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        samples.append(time.perf_counter() - start)
    return statistics.median(samples)


def main() -> None:
    rng = np.random.default_rng(2026)

    # 1. Periodic wavelet transform + inverse (64 curves x 512 time points, db4, J=6, x25)
    periodic_basis = wfmm_basis(512, levels=6, filter_length=8)
    periodic_curves = rng.normal(size=(64, 512))

    def bench_periodic_transform() -> None:
        for _ in range(25):
            coeffs = wfmm_transform(periodic_curves, periodic_basis).coefficients
            wfmm_inverse(coeffs, periodic_basis)

    # 2. Extended named wavelet basis construction (N=256, db4, J=4, reflection, x10)
    def bench_extended_basis() -> None:
        for _ in range(10):
            wfmm_named_wavelet_basis(256, wavelet="db4", levels=4, boundary="reflection")

    def bench_extended_basis_cold() -> None:
        for _ in range(10):
            _extended_pair_cached.cache_clear()
            wfmm_named_wavelet_basis(256, wavelet="db4", levels=4, boundary="reflection")

    # 3. Spatial 2D rectangular + 3D pyramid wavelet basis construction (x10)
    def bench_spatial_basis() -> None:
        for _ in range(10):
            wfmm_spatial_wavelet_basis((4, 4, 4), levels=2, wavelets="db2", layout="pyramid")
            wfmm_spatial_wavelet_basis(
                (16, 16), levels=2, wavelets=("db2", "coif1"), layout="rectangular"
            )

    def bench_spatial_basis_cold() -> None:
        for _ in range(10):
            _extended_pair_cached.cache_clear()
            _spatial_wavelet_cached.cache_clear()
            wfmm_spatial_wavelet_basis((4, 4, 4), levels=2, wavelets="db2", layout="pyramid")
            wfmm_spatial_wavelet_basis(
                (16, 16), levels=2, wavelets=("db2", "coif1"), layout="rectangular"
            )

    # 4. Conditional variance fitting: diagonal (h=0) and mixed-effects (h=1)
    n, k, m = 16, 32, 4
    x_mat = np.column_stack([np.ones(n), rng.normal(size=(n, 2))])
    z_mat = np.repeat(np.eye(m), n // m, axis=0)
    y_mat = rng.normal(size=(n, k))
    beta_zero = np.zeros((3, k))
    q_init = np.full((1, k), 0.5)
    s_init = np.ones((1, k))

    def bench_conditional_diagonal() -> None:
        fit_wfmm_conditional_variances(
            y_mat, x_mat, beta_zero, residual_variance=s_init, max_iterations=30
        )

    def bench_conditional_mixed() -> None:
        fit_wfmm_conditional_variances(
            y_mat,
            x_mat,
            beta_zero,
            z_mat,
            random_variance=q_init,
            residual_variance=s_init,
            max_iterations=30,
        )

    # 5. Coefficient-domain MCMC (mixed-effects with variance MH + random effects)
    init = initialize_wfmm(y_mat, x_mat, z_mat, optimizer_iterations=30)

    def bench_mcmc_mixed() -> None:
        fit_wfmm_coefficients(
            y_mat,
            x_mat,
            z_mat,
            prior=init.prior,
            random_variance=init.conditional.random_variance,
            residual_variance=init.conditional.residual_variance,
            proposal_sd=(init.conditional.proposal_sd[:1], init.conditional.proposal_sd[1:]),
            draws=60,
            warmup=30,
            chains=2,
            sample_random_effects=True,
            rng=np.random.default_rng(7),
        )

    # 6. Coefficient-domain MCMC (fixed-variance Gibbs, 240 draws x 2 chains)
    def bench_mcmc_fixed_var() -> None:
        fit_wfmm_coefficients(
            y_mat,
            x_mat,
            z_mat,
            prior=init.prior,
            random_variance=init.conditional.random_variance,
            residual_variance=init.conditional.residual_variance,
            estimate_variances=False,
            draws=240,
            warmup=60,
            chains=2,
            rng=np.random.default_rng(11),
        )

    # 7. Posterior covariance summary (variance functions + plug-in covariance)
    cov_basis = wfmm_basis(128, levels=4, filter_length=8)
    var_draws = np.exp(rng.normal(scale=0.3, size=(2, 100, 2, 128)))

    def bench_covariance_summary() -> None:
        wfmm_summarize_covariance(var_draws, cov_basis, include_covariance=True)

    # 8. End-to-end WFMMStudy (transform, initialize, MCMC, posterior + covariance summaries)
    y_study = rng.normal(size=(16, 32)) + 3.0 * rng.normal(size=(1, 32))
    x_study = np.column_stack([np.ones(16), rng.normal(size=(16, 1))])
    z_study = np.repeat(np.eye(4), 4, axis=0)
    study = WFMMStudy(
        y_study,
        x_study,
        z_study,
        transform="wavelet",
        levels=3,
        filter_length=4,
        draws=60,
        warmup=30,
        chains=2,
        seed=42,
        optimizer_iterations=30,
        include_covariance=True,
        summarize_random_effects=True,
    )

    def bench_end_to_end_study() -> None:
        result = run_wfmm_study(study)
        assert result.fit is not None

    workloads: dict[str, Callable[[], object]] = {
        "periodic_wavelet_transform_x25": bench_periodic_transform,
        "extended_wavelet_basis_x10": bench_extended_basis,
        "extended_wavelet_basis_cold_x10": bench_extended_basis_cold,
        "spatial_wavelet_basis_x10": bench_spatial_basis,
        "spatial_wavelet_basis_cold_x10": bench_spatial_basis_cold,
        "conditional_variances_h0": bench_conditional_diagonal,
        "conditional_variances_h1": bench_conditional_mixed,
        "mcmc_mixed_variances": bench_mcmc_mixed,
        "mcmc_fixed_variances": bench_mcmc_fixed_var,
        "covariance_summary": bench_covariance_summary,
        "end_to_end_study": bench_end_to_end_study,
    }

    timings = {name: round(_time_median(fn), 5) for name, fn in workloads.items()}
    output = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "platform": platform.platform(),
        "timings_seconds": timings,
    }
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
