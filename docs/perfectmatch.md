# PerfectMatch: normalization, PDNN fitting and expression

Independent Python implementation of the numerical methods in MD Anderson's
[PerfectMatch manual](https://biostatistics.mdanderson.org/SoftwareDownload/SoftwareFiles/PerfectMatch/PerfectMatchManual.pdf)
(version 2.3, October 29, 2004) and Zhang, Miles and Aldape,
[A model of molecular interactions on short oligonucleotide microarrays](https://doi.org/10.1038/nbt836),
*Nature Biotechnology* 2003, 21:818–821. The site supplies a scanned copy of the
paper; its equations were inspected visually. [Source provenance](perfectmatch-sources.json)
records both documents. Original software, parameter files and array data are not redistributed.

## Available calculations

`quantile_normalize(intensities, reference=None)` accepts a nonnegative matrix
with **probes as rows and samples as columns**. Without a reference, each sorted
rank is mapped to the mean intensity at that rank across samples. A supplied
reference is a vector with one intensity per probe, sorted internally. For input
ties, all tied probes receive the mean target intensity over their occupied ranks.
The manual does not document native tie handling; this deterministic convention
is explicit. Untied samples acquire the same empirical distribution. No missing
values are imputed and no CEL cells are selected automatically.

[`pdnn_array_quantiles`](perfectmatch-quantile-profile.md) returns the manual's
separate per-array intensity profile at 2%, 25%, 50%, 75% and 98%. It uses an
explicit linear interpolation convention and preserves sample labels. Profiles
are descriptive; the manual supplies no automatic chip-rejection threshold.

`pdnn_binding_energy` evaluates paper equations (2) and (3) for 25-base probes:
the energy is the weighted sum of the 24 adjacent-base stacking energies. Inputs
are a 4-by-4 stacking matrix with both axes ordered A,C,G,T, and 24 position
weights in the sequence's 5-prime to 3-prime direction. Lowercase bases are accepted;
ambiguous bases are rejected. Use separate parameters for gene-specific and
nonspecific energies.

`pdnn_signal` evaluates equation (1):
`I = N/(1+exp(E)) + Nstar/(1+exp(Estar)) + B`.
The inputs are specific/nonspecific energies, natural-log expression, nonspecific
amount and background. Calculation in log space avoids overflow from computing
`exp(E)` or `N` separately. Arrays broadcast.

`pdnn_expression` evaluates equation (5) for one sample, **conditional on supplied
energies, Nstar and background**. With specific affinity `a=1/(1+exp(E))` and
residual `r=I-Nstar/(1+exp(Estar))-B`, it uses
`N = sum(r*sqrt(a/I))/sum(a*sqrt(a/I))` separately for each probeset. Negative
residuals are excluded. If both a reference fitted-signal vector and a global
log-intensity mean squared error `fitness` are supplied, probes with
`abs(log(I)-log(reference_fitted)) > 3*sqrt(fitness)` are also excluded, following
the paper. The function does not invent a reference fit or iterate an undocumented
outlier procedure. A probeset without usable positive specific signal raises an
error rather than receiving a fabricated expression value.

The result contains sorted integer probeset IDs, natural-log expression, fitted
signals, an inclusion mask and usable-probe counts. Expression estimates are not
automatically rescaled by `pdnn_expression`; use `pdnn_scale_expression` for the
paper's subsequent array-average-500 operation. Parameters must be calibrated for
the relevant array; these functions do not supply universal energy parameters.

```python
import numpy as np
from mdanderson_stats import quantile_normalize, pdnn_signal, pdnn_expression

normalized = quantile_normalize([[3, 20], [1, 30], [2, 10]])
np.testing.assert_array_equal(normalized, [[16.5, 11], [5.5, 16.5], [11, 5.5]])

energy = np.array([1.0, 2.0, 3.0, 4.0])
noise_energy = np.array([2.0, 3.0, 2.0, 3.0])
ids = np.array([10, 20, 10, 20])
known = np.array([100.0, 200.0, 100.0, 200.0])
signal = pdnn_signal(
    energy, noise_energy, log_expression=np.log(known), nonspecific_amount=50, background=10
)
fit = pdnn_expression(signal, ids, energy, noise_energy, nonspecific_amount=50, background=10)
np.testing.assert_allclose(np.exp(fit.log_expression), [100, 200])
```

The paper states after equation (5) that expression values are scaled so the
average on an array is 500 (Zhang, Miles and Aldape, 2003, p. 4). Given the
expression estimates for one array, `pdnn_scale_expression` applies that common
multiplicative factor using only log values:
`log_scaled[j] = log_expression[j] + log(500) - logmeanexp(log_expression)`.
It preserves sorted probeset IDs and returns the log scale factor without
mutating the input `PDNNExpression` or its probe-level fitted signals. The mean
is taken across every probeset in the supplied result; the source does not specify
a broader gene-selection or missing-gene policy. This reproduces the stated
numeric normalization but does not read or write native parameter, `.pdn`, or
expression-output files.

```python
from mdanderson_stats.pdnn_expression_scaling import pdnn_scale_expression

scaled = pdnn_scale_expression(fit)
print(scaled.log_scale_factor, scaled.log_expression)
assert (
    abs(
        np.logaddexp.reduce(scaled.log_expression)
        - np.log(len(scaled.log_expression))
        - np.log(500)
    )
    < 1e-12
)
```

## Learning parameters

`fit_pdnn(sequences, intensities, probeset_ids, initial=PDNNParameters(...))`
minimizes equation (4), the mean squared difference between observed and predicted
natural-log intensities. It fits one array at a time, using all supplied probes.
Supply two 4-by-4 stacking matrices, two 24-position weight vectors, a log-expression
vector in sorted unique probeset-ID order, and scalar `log_nonspecific_amount` and
`log_background`. All amplitudes remain positive through log parameterization.
No universal initial parameters or random initialization are supplied.

The default first fits stacking energies and amplitudes with weights fixed, then
jointly fits all parameters. `fit_weights=False` omits the joint stage;
`fit_energies=False, fit_weights=False` fits amplitudes with fixed energies/weights.
An analytic gradient and L-BFGS-B replace the paper's Monte Carlo optimizer.
`tolerance` sets the gradient threshold, and relative objective reduction can also
terminate a stage at `tolerance*1e-3`; `max_iterations` applies separately to each
stage. Results include initial/final fitness, total iterations, final active-gradient
maximum, optimizer message, fitted signals and learned parameters.

This is local optimization: convergence does not prove a global minimum, and
bilinear energy/weight scaling makes parameter estimates nonunique. Assess fitted
signals and sensitivity to starting parameters; do not interpret individual energy
coefficients as uniquely identified. `PDNNConvergenceError.result` retains a valid
checkpoint that can be passed back as `initial=result.parameters`. Invalid numerical
states raise errors. Outliers are not removed implicitly during fitting. The
log-error objective is distinct from the conditional weighted expression equation
(5); their expression estimates need not coincide with noisy observations.

`pdnn_fit_correlations(observed_signal, fitted_signal, probeset_ids)` computes
the Manual §4 per-probeset correlation between observed and model-fitted ln(PM).
Supply the original probe-level IDs: `PDNNFit.probeset_ids` contains sorted unique
labels and does not map fitted rows back to probesets. Signals are positive raw
intensities and are logged inside the function. The manual does not specify the
correlation variant or behavior for degenerate groups; Python uses Pearson's
coefficient and returns NaN for singleton groups or groups constant in either
log signal. Probeset IDs must be nonnegative integers smaller than 2**53.
Inputs are not refitted or filtered.
To bound temporary arrays, each input is limited to 500,000 probes; larger
arrays should be summarized in explicit chunks only when each probeset remains
within a single chunk.

The earlier expression example can be summarized without refitting:

```python
from mdanderson_stats import pdnn_fit_correlations

quality = pdnn_fit_correlations(signal, fit.fitted_signal, ids)
np.testing.assert_array_equal(quality.probeset_ids, fit.probeset_ids)
np.testing.assert_allclose(quality.correlation, [1.0, 1.0])
```

For an explicitly filtered summary, apply the same inclusion mask to all three
inputs. The manual does not establish which outlier subset its correlation uses.

## Validation and performance

Six focused tests cover both normalization modes and ties; independently summed
nearest-neighbor energies; recovery of known gene-expression levels; direct
weighted equation (5); negative-residual and outlier exclusion; very large
intensities; and log-expression 1,000 without intermediate exponentiation overflow.
The fitting checks compare every analytic gradient component with central finite
differences, recover known amplitudes with fixed energies, verify synthetic joint-fit
error reduction, and exercise a failed optimizer checkpoint. Synthetic intensities
are generated through the separate public signal/energy functions.
Groupwise expression sums use NumPy reductions and stabilized log sums, avoiding
one full-array scan per gene.

On the development machine, 200,000 probes across eight arrays normalized in
about 0.22 seconds. Conditional expression estimation for 200,000 probes in 20,000
probesets took about 0.047 seconds, with maximum synthetic log-expression recovery
error `2.7e-15`. These are local measurements, not cross-machine guarantees.

## File formats and PerfectMatch 2.1 `.pdn` / `PDNN.log` workflow

`mdanderson_stats.perfectmatch_files` implements the native file parsers and
per-array expression/QC calculations recovered from the official PerfectMatch 2.1
distribution (`Help.pdf`, bundled `Data/` files, and `PerfectMatch.exe`):

- `read_pdnn_energy_parameters` / `parse_pdnn_energy_parameters` /
  `write_pdnn_energy_parameters`: 82-parameter `PDNN-energy-parameter_*.txt`
  files (`base\tenergy` header, 16 specific dinucleotides `aa..tt`, 16
  nonspecific dinucleotides, 24 specific position weights `0..23`, 24
  nonspecific position weights `0..23`, `ln(N*)`, and `ln(B)`).
- `read_affymetrix_probe_tab` / `parse_affymetrix_probe_tab`: Affymetrix
  `*_probe_tab` tabular sequence files (`Probe Set Name`, `Probe X`, `Probe Y`,
  `Probe Interrogation Position`, 25-base `Probe Sequence`, optional
  `Target Strandedness`).
- `read_perfectmatch_gene_info` / `parse_perfectmatch_gene_info`: PerfectMatch
  `Gene-info-*.txt` tab-delimited annotation files (supporting both 8-column
  U95/U74 and 11-column U133A schemas).
- `read_affymetrix_text_cel` / `parse_affymetrix_text_cel`: Affymetrix
  version-3 text `.CEL` files (`[HEADER]` `Cols`/`Rows`, `[INTENSITY]`
  `NumberCells`/`CellHeader`/`X Y MEAN [STDV] [NPIXELS]`), with
  `probe_intensities(..., truncate_int=True)` reproducing `PerfectMatch.exe`'s
  integer truncation.
- `perfectmatch_estimate_expression`, `format_pdn_table` / `write_pdn_file` /
  `read_pdn_file`, `format_pdnn_log`, and `perfectmatch_fold_change`:
  - Matches PerfectMatch 2.1 (`Help.pdf` §1.2–1.3 and `PerfectMatch.exe`):
    uniform background is zeroed in fitting (`B_eff = 0.0`, while `exp(ln(B))`
    is still logged in `PDNN.log`), expression uses `(r/I)^2`-weighted
    log-expression over probes with `I > 1` and `r > 1` (floored at `2.0` when
    `N_hat <= exp(2)`), `err_T` is the log-ratio RMSE over those usable probes,
    `corr` is the uncentered cosine similarity of `ln(max(I, 10))` and
    `ln(max(fitted, 10))`, `P_size` is the usable-probe count, `crossPM` is
    `min(sum(cross) / max(sum(fitted), 0.1), 2.0)` over `I > 1`, `avg_Affynity`
    is the mean specific binding affinity `1 / (1 + exp(E_sp))` over usable
    probes, and `PDNN.log` `Fitness` uses the capped (`<= 3.0`) per-gene mean
    squared log-ratio error.
  - `perfectmatch_fold_change(ln_n1, ln_n2)` evaluates Manual §1.3
    `exp(1.5 * (lnN1 - lnN2))`.

Note that `pdnn.py` / `pdnn_fit.py` / `pdnn_fit_correlation.py` retain the
original *Nature Biotechnology* (2003) equations (1)–(5), L-BFGS-B fitting, and
Pearson correlation as separate, explicitly documented APIs alongside the
PerfectMatch 2.1 executable workflow in `perfectmatch_files.py`.

## Remaining coverage

The core PDNN model (2003 paper equations 1–5, quantile normalization,
five-quantile array profiles, array-average-500 rescaling, L-BFGS-B parameter
fitting, and Pearson log-signal correlations) and the PerfectMatch 2.1 native
file parsers (`PDNN-energy-parameter_*.txt`, `*_probe_tab`, `Gene-info-*.txt`,
version-3 text `.CEL`), `.pdn` QC workflow (`err_T`, `corr`, `P_size`,
`crossPM`, `avg_Affynity`), `PDNN.log` fitness, and §1.3 fold-change formula
are all implemented. Binary Affymetrix `.CEL`/`.binCEL` formats and Windows
GUI image/scatter/gene-view displays remain outside this Python API.
