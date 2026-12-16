# rBOP2 source audit and numerical references

## Primary sources and archive hashes

Catalog 150 implements the two-arm Bayesian Optimal Phase II (`rBOP2`) design
of Zhao, Yang, Lee, Wang, and Yuan (2022), *Bayesian Optimal Phase II Design
for Randomized Clinical Trials*, Statistics in Biopharmaceutical Research
14:423–432, [DOI 10.1080/19466315.2022.2050290](https://doi.org/10.1080/19466315.2022.2050290).

1. **Public Shiny web application** (`https://biostatistics.mdanderson.org/shinyapps/rBOP2/`,
   PID 1054, version V1.1.9.0, updated December 2, 2025), retrieved
   September 12, 2026; help-PDF hashes are recorded in
   [rbop2-binary-sources.json](rbop2-binary-sources.json).
2. **Official Taylor & Francis Figshare supplementary archive**
   ([DOI 10.6084/m9.figshare.19329384](https://doi.org/10.6084/m9.figshare.19329384)),
   containing `SupplementaryMaterials.pdf` and the full R/Rcpp Shiny source
   `rBOP2_v1.1.1.0.zip` (kept locally under gitignored `research/raw/rBOP2/figshare-19329384/`):

| File | SHA-256 |
| --- | --- |
| `README.txt` | `1c2e808917e0e50a9eeba85de89a929776c63dccc4abbbdbdd0c0593dd770ba8` |
| `SupplementaryMaterials.pdf` | `b5b12480a3c12beabd87fec336de5a5536a7a1fac8c46d3c576f21db6bfa4d1d` |
| `rBOP2_v1.1.1.0.zip` | `c9da1f9b2fe55ed323afbaec58015b9c5875447c4a3f733962a191ffea3e6c98` |
| `Boundary.R` | `bda793761cbd82cecae09cd55110c79fffd3f8f5d89e4949cf8f57325db60a75` |
| `calculation.cpp` | `e8ff1e8231e6070036227b62b9be89d92c5d67013bc310d57056429b200ac48c` |
| `EndPt_BinEff.R` | `f24247e62db6f1f66ebb28ccf73d20f7dfd38f2261a56fffc3a633aca2b2ca58` |
| `EndPt_BinTox.R` | `7e6f68e7fe4d0f39599089ee4bce658135bb132eecae7bc3e4c7c6ba5c06471b` |
| `EndPt_CoPrimEff.R` | `c67e0c385b39c2438bf809cb5405c7139925be9f4968ea278ba9a70a86a55c83` |
| `EndPt_EffAndTox.R` | `8acbe0c9004abd4cf4eee79fb7948ab5b61f1273d0847c9a7f143520fde94aeb` |
| `server.R` | `c8ee9e2ed25844742e8fb71ad47994231b8608a6ba3e7ec67ba6841caa8e63a6` |
| `ui.R` | `11d67ffc647fd755b67ccbe8b1c6c7fe31c9b3e765ece353c97eb184cdb83e84` |

## Recovered native contract and resolved upstream discrepancies

Inspecting the actual R/C++ source resolved all previously open contracts and
revealed five discrepancies between printed help documents/templates and the
executable code:

1. **Paired Dirichlet prior parameterization (`CEhelp1.pdf`, `EThelp1.pdf`)**:
   The printed PDFs displayed `n10 / n0 = p_hat_1` and `n01 / n0 = p_hat_2`,
   omitting the joint cell `n11`. The actual code (`EndPt_CoPrimEff.R` lines
   49–50, `EndPt_EffAndTox.R` lines 49–50) computes
   `priorD = ess * c(p12, p1 - p12, p2 - p12, 1 - p1 - p2 + p12)`, so the
   marginal Beta shapes are `(n11 + n10, n01 + n00)` and `(n11 + n01, n10 + n00)`
   with contrast matrix `[[1,1,0,0], [1,0,1,0]]`.
2. **Superiority cutoff formula (`.Rmd` report templates vs. code)**:
   `BinaryEfficacy.Rmd`, `BinaryToxicity.Rmd`, `CoeffMoni.Rmd`, and
   `EffToxMoni.Rmd` print `Z_{(1+lambda)/2} * sqrt(n/N)`. The executable code
   (`Boundary.R` line 121, `calculation.cpp` lines 196, 395, 475) and
   `SupplementaryMaterials.pdf` Table S9 divide by `sqrt(n/N)`:
   `P_U(n_l) = 2 * Phi(Z_{(1 + lambda) / 2} / sqrt(n_l / N)) - 1`. Python uses
   the executable formula.
3. **Binary toxicity nonzero-margin null (`calculation.cpp` lines 770, 860)**:
   `GridSearch_sf` and `GridSearch_f` pass `pcon + phi0` as the null
   experimental rate for both `Bineff` and `Bintox`, omitting the negation
   needed for `Bintox` (whereas `Efftox` lines 799 and 887 correctly use
   `phi1 = -phi[1]`). Python's `calibrate_rbop2_binary_parametric` defaults to
   `control_rate - margin` for `toxicity` (and accepts an explicit
   `null_experimental_rate`).
4. **Efficacy & toxicity combination display table (`Boundary.R` line 259)**:
   `dect("Efftox")` prints `"experimental"` when toxicity stops and efficacy is
   superior, whereas `calculation.cpp` lines 475–484 and `EffToxMoni.Rmd`
   lines 42–47 both require toxicity not to cross its stopping boundary before
   declaring superiority. Python follows `calculation.cpp` and `EffToxMoni.Rmd`.
5. **Exact boundary ties, allocation splitting, and grid pruning**:
   - `server.R` lines 103–120 strictly require `nobs / (1 + cohortRatio)` to be
     exact integers at every look (no implicit rounding); `rbop2_arm_looks`
     enforces the same exact-integer rule.
   - `Boundary.R` lines 185–192 uses strict `<` for futility/toxicity and
     inclusive `>=` for superiority, whereas `calculation.cpp` line 479 had an
     unreachable `q == P_U` gap for `Efftox`. Python uses strict `<` for
     futility and inclusive `>=` for superiority consistently.
   - `calculation.cpp` initializes `gs_out` with a dummy zero column and uses
     greedy `k = jj` pruning under Monte Carlo simulation. Python evaluates the
     full `(lam, gamma)` grid cleanly (exact DP for binary and small paired
     trials; common-random-numbers vectorized MC for large paired trials) and
     returns `None` if no candidate meets the nominal type-I error constraint.

Note that `Ordinal Efficacy` was commented out in `server.R` (lines 134–197,
959–1007) and omitted from `ui.R`'s active endpoint radio buttons (`ui.R` line
84); all four active endpoints (`Binary Efficacy`, `Binary Toxicity`,
`Co-Primary Efficacy`, `Efficacy & Toxicity`) are implemented in Python.

## Independent numerical references

1. `tools/reference_rbop2_binary.R` enumerates all 16 complete 2-patient-per-arm
   binary paths and 6 fractional-prior signed-margin integrals
   (`tests/fixtures/rbop2-binary-reference.csv`, `rbop2-binary-margins.csv`).
2. `tools/reference_rbop2_calibration.py` independently validates finite-grid
   calibration (`tests/fixtures/rbop2-calibration-reference.json`).
3. `tools/reference_rbop2_recovered.R` (base R only, zero external packages)
   produces `tests/fixtures/rbop2-recovered-reference.json` covering:
   - Parametric cutoffs `P_L(n_l)` and `P_U(n_l)` and native `shiny`/`script`
     grids (verified to `1e-13`).
   - Unequal-arm (`[[3, 2], [6, 4]]`, ratio `1.5`) binary parametric
     calibration across efficacy/toxicity, negative/positive margins, and both
     monitoring modes (verified to `1e-11`).
   - Full 80-patient non-inferiority design (`[20, 40, 60, 80]`, `margin=-0.05`,
     `lam=0.92`, `gamma=1.0`, matching `SupplementaryMaterials.pdf` Tables S2
     and S9) evaluated by base-R quadrature + exact binomial DP (verified to
     `1e-10`).
   - Paired boundary-null 4-cell multinomial construction for nonzero margins
     (verified to `1e-14`).
   - Brute-force base-R enumeration of all `4^6 = 4,096` paired outcome paths
     on unequal arms `[[2, 1], [4, 2]]` with fractional Dirichlet priors and
     margins `(-0.05, +0.05)` across all four `(endpoint, monitoring)` settings
     and two scenarios (verified to `1e-11`), plus exact 256-path paired
     calibration on `[[1, 1], [2, 2]]` (verified to `1e-11`).
