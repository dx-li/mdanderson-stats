# Third-party notices

## Multc99 general outcome workflows

The `multc99` Python modules follow Peter F. Thall and Hsi-Guang Sung's
Multc99 2.1 C workflow, recovered from the institutional archive on October 8,
2026. Its source extraction/adaptation permission is limited to noncommercial
use; commercial use requires written permission from the upstream department.
Those terms remain applicable to adapted portions. The complete original
[README notice](notices/mdanderson-multc99-readme.txt) accompanies this port,
re-encoded from Windows-1252 to UTF-8 without changing its content. Source
hashes and corrected native defects are recorded in `docs/multc99-source.json`
and `research/multc99-audit.md`. Original C files and binaries are reference
inputs and are not bundled or required at runtime. This component is not an
unrestricted MIT relicense.

## FLECS90 source translator

`flecs90.py` follows the MD Anderson FLECS90 C source archive, retrieved on
October 8, 2026. Its README states: “This code is placed in the public domain.
Enjoy.” The original introduction, author contact, public-domain declaration
and warranty terms are preserved verbatim in
[notices/mdanderson-flecs90-readme.txt](notices/mdanderson-flecs90-readme.txt).
Archive/source hashes and reference-build adaptations are recorded in
`docs/flecs90-source.json`. Original C files are reference inputs and are not
bundled or required at runtime.

## IPDfromKM reconstruction diagnostics

`ipdfromkm_diagnostics.py` follows the report calculations in IPDfromKM 0.1.10,
by Na Liu, J. Jack Lee and Yanhong Zhou, at source revision
`16ea3e163b8ad409e51e035154c52803dcb1c28b`. The package declares GPL-2;
applicable terms remain attached to adapted portions, with the existing
[GPL version 2 text](notices/cmprsk-GPL-2.txt) retained. The Python report
distinguishes the source's signed maximum-error calculation from the correctly
named maximum absolute error. Its nominal two-sample KS comparison follows the
documented R 4.4.1 default and does not establish goodness of fit for paired,
reconstructed curves. Original R source and data are reference inputs and are
not bundled or required at runtime.

The decimal-rounding helper follows R's `fround.c`, checked for R 4.4.1
against revision `702728a10fb4f4385cbc0818c55b106c423aab12` of the
R-4-4 branch. That source credits Ross Ihaka (1998) and the R Core Team
(2000–2020) and permits GPL version 2 or later; the GPL version 2 text linked
above is retained for this adaptation.

## BCHM and aPCoA analysis plots

`bchm_plot.py` implements the subgroup-cluster, posterior-response and posterior-
density views advertised by BCHM 1.00 by Nan Chen and J. Jack Lee, including its
`boa.hpd` interval convention. BCHM identifies LGPL-2 in its DESCRIPTION;
the license is preserved in
[notices/BCHM-LGPL-2.txt](notices/BCHM-LGPL-2.txt). Applicable upstream terms
remain attached to adapted portions. Gaussian density evaluation uses the
documented R bandwidth rule and direct kernel summation; original R code and
posterior draws are not distributed.

The aPCoA plotting additions follow Yushu Shi's aPCoA 1.3, car 3.0-12 and
cluster 2.1.6.
aPCoA and car identify GPL (>= 2); the existing
[GPL version 2 text](notices/cmprsk-GPL-2.txt) is retained for these adaptations.
The car ellipse implementation is by John Fox, Sanford Weisberg, Brad Price
and contributors. Source versions, numerical conventions and independent R
references are recorded in the corresponding guides. These Python adaptations
are maintained independently; original package sources are reference inputs
and are not included in the distribution.

## CRM and TITE-CRM prior information

`crm_prior_ess.py` and `tite_crm_prior_ess.py` implement the empirical-power
CRM model and prior-information criteria checked against BayesESS 0.1.19,
by Jaejoon Song, Satoshi Morita and J. Jack Lee (GPL >=2), at revision
`4bbf4df3789912b967774e8ff5c3a2d6d5646cdd`, and Ken Cheung's dfcrm 0.2-2.1
(GPL-2), at revision `18891ccb969e3e4f87e4489a04b48df227bb9273`.
Upstream terms remain applicable to adapted portions; the bundled
[GPL version 2 text](notices/cmprsk-GPL-2.txt) is retained. Original R source is
an ignored reference input and is not bundled or required at runtime.

The Python implementation uses bounded deterministic posterior integration
and exact conditional subset expectations. It explicitly distinguishes
full-real posterior moments from dfcrm's finite moment-numerator convention,
and observed follow-up from BayesESS's legacy enrollment-time weighting.
Pinned source references, unchanged-source replay and numerical differences
are documented in `research/crm-prior-ess-audit.md` and
`research/tite-crm-prior-ess-audit.md`.

## EasyCellType ranked enrichment

`easycelltype_gsea.py` provides a separately named Python implementation of
observed ranked-enrichment statistics and contributing-gene conventions checked
against EasyCellType 1.5.4 and a chosen Bioconductor 3.18 dependency profile.
It preserves source-specific behavior from fgsea 1.28.0 and DOSE 3.28.2,
including their distinct leading-edge calculations; it is not the original
package or an endorsed replacement. `easycelltype_gsea_multilevel.py` extends
this with normalized scores and adaptive multilevel probabilities, while
`easycelltype_gsea_labels.py` supplies hard/soft label processing.
`easycelltype_reference.py` implements the author's species/tissue filtering
for caller-supplied tables. `easycelltype_builtin_reference.py` additionally
loads three packaged reference tables from EasyCellType 1.5.4 at commit
`e85e8187c540f66994b5ca12fe95f5d9eb95f1f5`. Its Artistic-2.0-declared
`R/sysdata.rda` is converted to CSV with `tools/reference_easycelltype_data.R`
and compressed without changing the rows, fields or order. The converted
tables retain applicable upstream terms and are not relicensed as MIT.

`easycelltype_gene_mapping.py` additionally uses compact symbol/Entrez tables
derived from Marc Carlson's `org.Hs.eg.db` and `org.Mm.eg.db` 3.18.0 packages,
distributed by Bioconductor under Artistic-2.0. This project explicitly chooses
the Bioconductor 3.18 annotation release; the author's EasyCellType dependency
version was not pinned. The databases identify NCBI Entrez Gene data dated
2023-Sep11. `tools/export_easycelltype_gene_mappings.py` extracts ordered
`gene_info`/`genes` pairs into compressed TSV files; these derived tables keep
their upstream terms. The original source archives and full SQLite databases
are not bundled. Official archive URLs, original and derived SHA-256 hashes,
row counts and the selected ordering are preserved in
`src/mdanderson_stats/data/easycelltype/gene-mapping-bioconductor-3.18.json`.
See the [mapping audit](research/easycelltype-gene-mapping-audit.md) and the
preserved [Artistic-2.0 license](notices/Artistic-2.0.txt).

fgsea is copyright 2016–2019 Alexey Sergushichev and distributed under MIT terms,
preserved in [notices/fgsea-MIT.txt](notices/fgsea-MIT.txt). DOSE and
clusterProfiler, by Guangchuang Yu and contributors, and EasyCellType, by its
listed authors, identify Artistic-2.0 in their pinned DESCRIPTION files. The
Artistic-2.0 license is preserved in
[notices/Artistic-2.0.txt](notices/Artistic-2.0.txt); its text is copied verbatim
from the local R distribution's license collection. Applicable upstream terms
are retained for adapted portions. This modified Python work is distributed
under the distinct name mdanderson-stats with its source available.

The marker resources are credited to Zhang et al. (2019), CellMarker
([doi:10.1093/nar/gky900](https://doi.org/10.1093/nar/gky900)); Igor Dolgalev,
Clustermole ([author repository](https://github.com/igordot/clustermole)); and
Franzén, Gan and Björkegren (2019), PanglaoDB
([doi:10.1093/database/baz046](https://doi.org/10.1093/database/baz046)).
The Clustermole package's MIT notice is retained in
[notices/clustermole-MIT.txt](notices/clustermole-MIT.txt). Its copyright
metadata was verified at revision `85ecfdad06095f7559001c9a8eb43ae03aa04f5b`;
this does not identify the Clustermole release embedded in EasyCellType.
The pinned EasyCellType snapshot does not separately record the database
release identifiers or every underlying data contribution's license.
No paper license is assumed to license a separate database, and these tables
are not presented as current live releases.

The [GSEA audit](research/easycelltype-gsea-audit.md) and
[bundled-reference audit](research/easycelltype-builtin-reference-audit.md)
record exact revisions, file hashes, behavioral differences and reference
execution. Original R package source, serialized objects and executables are
not bundled; the three converted marker tables and their provenance are.

## Pinnacle wavelet processing

`pinnacle_wavelet.py` adapts the periodic redundant wavelet transform,
Daubechies filter construction and hard-thresholding conventions of the
Rice Wavelet Toolbox 2.4, with a NumPy implementation and explicit resource
bounds. Original contributors include Markus Lang, Ramesh Gopinath,
Jan Erik Odegard and Haitao Guo. This adaptation is maintained independently.

This product includes software developed by Rice University, Houston, Texas
and its contributors. The complete original copyright, conditions and disclaimer
are preserved in [notices/rice-wavelet-LICENSE.txt](notices/rice-wavelet-LICENSE.txt).
The original transform C source is used only for local reference calculations;
it is not included in the package. Reference provenance is recorded in
[research/pinnacle-audit.md](research/pinnacle-audit.md).

`wfmm_basis.py` reuses the same Daubechies filter construction for its
orthogonal decimated transform. The Rice Wavelet Toolbox notice also applies
to that shared filter component.

The surrounding Pinnacle image-analysis methods follow the published algorithm
and official manual. No Pinnacle executable or application source is bundled.
The manual identifies US patent 8,031,925; this project makes no representation
about that patent's status or scope.

## RANGE2 and KWRANGE

The optional legacy grouping procedure in `mdanderson_stats/ranges.py` is a
modified Python adaptation of the RANGE2 and KWRANGE programs distributed by
the University of Texas M. D. Anderson Cancer Center. The original catalog lists
Dennis A. Johnston as contact for both programs. This adaptation is maintained
independently; the original authors are not responsible for its changes.

The original, identical LEGALITIES files from both distributions are preserved in
[`notices/mdanderson-range-LEGALITIES.txt`](notices/mdanderson-range-LEGALITIES.txt).
Those terms apply to the adapted portions; this project does not relicense them.
In particular, the terms permit use and redistribution subject to preservation
of notices and require written permission for incorporation into a commercial
package that will be sold.

Original archives:

- https://biostatistics.mdanderson.org/SoftwareDownload/SoftwareFiles/RANGE2/RANGE2_V1.tar.gz
- https://biostatistics.mdanderson.org/SoftwareDownload/SoftwareFiles/KWRANGE/KWRANGE_V1.tar.gz

The source archive hashes are recorded in `tests/fixtures/ranges.json`.
No original executable, Fortran source archive, or supporting numerical library
is redistributed by this project.

## MULTI

`_multi_lexer.py` adapts the original QLEX state/action tables and token behavior;
`multi_input.py` provides RDDATA input validation, diagnostics and sorting.
`multi_session.py` coordinates the adapted procedures and exports their results;
`multi_report.py` renders their report tables.
These adaptations are also subject to the original MULTI terms below.

`multiplicity.py`, `schweder.py`, `pvalue_models.py`, `nonparametric.py`, and
`nonparametric_testing.py`, `beta_mixture.py`, `beta_mixture_fit.py`, and
`beta_mixture_ml.py`, `beta_mixture_bootstrap.py`, `beta_mixture_selection.py`, and
`beta_mixture_testing.py` and `schweder_output.py` contain
modified Python implementations of MULTI's adjustment, sharpened-testing, Schweder,
order-statistic, clustered-simulation, S/desktop nonparametric, and beta-mixture
evaluation/initialization/EM/direct-likelihood/selection/simulation/decision algorithms. The original code
is copyright 1996 for The University of Texas M. D. Anderson Cancer Center.
Barry W. Brown is the original contact. This adaptation is maintained independently.

The original copyright and terms from section II of `multi.doc` are preserved in
[`notices/mdanderson-multi-LEGALITIES.txt`](notices/mdanderson-multi-LEGALITIES.txt).
They permit redistribution with the copyright section, permit noncommercial
source use, and require written permission for commercial source use. Those
terms are not replaced by a different project license.

Source archive:
https://biostatistics.mdanderson.org/SoftwareDownload/SoftwareFiles/MULTI/MULTI_V1.tar.gz

The hash and reference-build provenance are recorded in `tests/fixtures/multi.json`.
The port uses NumPy/SciPy in place of the original supporting numerical libraries;
the original executable and numerical library sources are not redistributed.

## STUKEL

`stukel.py`, `stukel_objective.py`, `stukel_fit.py`, `stukel_scan.py`, `stukel_output.py`, and `stukel_comparison.py` implement the generalized logistic formulas described by Thérèse A.
Stukel (1988), Generalized Logistic Models, JASA 83(402), 426–431,
DOI 10.1080/01621459.1988.10478613. The MD Anderson STUKEL archive was used to
validate numerical results and identify the S prediction branch discrepancy.
Its README identifies dansera@odin.mda.uth.tmc.edu as the software contact.
No explicit license statement was found in the inspected archive files. No
original STUKEL source or supporting optimizer is redistributed by this package.

`stukel_examples.json` includes the numeric beetles and Warsaw example data from
that archive, with source paths and file hashes. These data reproduce the archived
demonstration and are also checked against the native regression fixtures.

## BP1CI

The independently expressed beta/gamma quantile formulas in `intervals.py` and
the input/output conventions in `bp1ci.py` were checked against BP1CI 2.0
(May 2008), by Barry W. Brown, Floyd M. Spears and Dan M. Serachitopol.
The archived program and manual provide numerical validation and provenance;
no BP1CI Fortran, binary or supporting numerical library is redistributed.
Native reference fixtures record source/archive and executable hashes.

## ONESAMPLE

`onesample.py` independently expresses binomial/Poisson distribution-tail formulas
for the archived ONESAMPLE software. The calculation module and manual were used
for validation and identifying legacy tail cutoffs. `onesample_workflow.py`
independently exposes the four calculations, entry conventions and report content
from the main program and output module as Python calls. No original source or
supporting distribution-library code is bundled. Archive and source hashes and
the reference-only success-status initialization patch are recorded in
`tests/fixtures/onesample.json` and `tools/reference_onesample.py`.

## KSB1CI

`kstage_binomial.py` independently implements the surviving-path probability
recurrence, stage ordering and confidence inversion described by Barry W. Brown's
KSB1CI source and manual, with Python design/report interfaces. The original
[legalities and warranty notice](notices/mdanderson-ksb1ci-LEGALITIES.txt) is preserved;
this project does not relicense the original work. Those terms permit
noncommercial source use and require written permission for commercial source use.
Original numerical routines are extracted only for a local reference build; no
original Fortran or binary is bundled. Reference hashes and compiler provenance
appear in `tests/fixtures/ksb1ci.json`.

## KSBIN1

`ksbin1.py` independently evaluates fixed-design operating characteristics using
shared Python surviving-path calculations. The KSBIN1 main program and auxiliary
numerical routines were consulted for inclusive decision rules and expected-sample-
size definitions. Original source is extracted only into a local reference build;
no original Fortran or binary is distributed. Source/archive hashes and compiler
provenance are recorded in `tests/fixtures/ksbin1.json`.

`binomial_design.py` independently searches discrete binomial critical regions
and reports achieved power and adjacent alternatives, using KSBIN1's XBIN1 output
semantics with explicit empty-region handling. The private reference build applies
only the documented auxiliary success-status repair; its provenance is recorded
in `tests/fixtures/binomial_power.json`.

`binomial_significance` provides KSBIN1's significance solve mode through discrete
count search, with its original alpha search floor removed. Native mode-4 reference
provenance and the shared auxiliary status repair are recorded in
`tests/fixtures/binomial_significance.json`.

`binomial_alternative.py` independently expresses KSBIN1's alternative-probability
solve using inverse beta initialization and checked probability brackets. Mode-2
reference provenance is recorded in `tests/fixtures/binomial_alternative.json`.

`binomial_null.py` independently expresses KSBIN1's null-probability solve through
discrete region selection and checked probability inversion. Mode-1 reference
provenance is recorded in `tests/fixtures/binomial_null.json`.

`binomial_sample_size.py` independently implements the sample-size solve using a
randomized-power bound and ordered integer search, replacing the original
continuous-search/local-lookback heuristic. Mode-3 reference provenance and its
original outputs are recorded in `tests/fixtures/binomial_sample_size.json`.

`ksbin1_table.py` and `ksbin1_study.py` independently implement the source's
boundary-assistance probability definitions, study summaries, revision workflow
and numeric design-export semantics. The table corrects the original lower-cutoff
exclusion. Native table provenance is recorded in `tests/fixtures/ksbin1_table.json`;
original source remains confined to local reference builds.

## KSBIN2

`ksbin2.py` independently implements evidence-statistic formulas and weighted
outcome ordering described by KSBIN2's numerical source and executable menu.
Original Fortran routines are extracted only into a local reference build and
are not shipped. Source and extracted-code hashes and compiler provenance are
recorded in `tests/fixtures/ksbin2.json`. Documentation records the source's
criterion-description inconsistency and the exact-zero likelihood correction.

`ksbin2_probability.py` independently computes ordinary single-stage power and
null-grid significance using shared Python binomial masses. The source probability
routines are consulted and compiled locally for reference; the fixture provenance
is in `tests/fixtures/ksbin2_probability.json`. No original routines are shipped.

The KSBIN2 probability table also independently implements the source BRKARR
mid-p reporting convention and selection of complete tied rejection regions.
The native probability fixture includes unchanged BRKARR outputs. Pointwise
mid-p values are separately named to distinguish adjustment before maximization
from the original adjustment after maximization.

`ksbin2_multistage.py` independently evaluates surviving-path probabilities by
separable binomial-coefficient convolution. The original SSUPD transition/repacking
block is compiled only in a local reference build, with independent scaled-binomial
helpers; its provenance is recorded in `tests/fixtures/ksbin2_transition.json`.

`ksbin2_assistance.py` independently evaluates multistage cumulative rejection
probabilities and reference-completion power loss, following the source SSSIG,
SSPOW and SSPL definitions. It uses Python arrival masses and binomial transition
matrices; exhaustive paired trial paths validate its probabilities.

The multistage boundary table preserves the original BRKARR mid-p display
behavior, including its treatment of prior rejections in the first group.
The pointwise current-group adjustment is separately named. An unchanged native
BRKARR reference and its provenance appear in `tests/fixtures/ksbin2_midp.json`.

`ksbin2_study.py` independently implements study scans, revision and numerical
reporting. It separates actual null-rate operating characteristics from grid-maximum
significance, correcting the original summary's mixing of those quantities.

The multistage region-report methods independently export exact decision sets
as contiguous count ranges. They replace the original REGPRT display assumptions
and formatting while preserving the complete reachable rejection/quitting sets.

## SINGLE

`single.py` independently implements fixed-design Fisher information and delta-method
precision for SINGLE's logistic and log-log models. Original CPROB/CDPDB/MIX/GEXP
are compiled only in a local reference build, with source/compiler provenance in
`tests/fixtures/single.json`. No original source or binary is distributed. SINGLE's
source requires permission for commercial source use; this implementation expresses
the model formulas independently and documents its different numerical treatment.

## SEQBIN

`seqbin.py` independently implements beta-posterior boundary searches and forward
Bernoulli stopping probabilities. SEQBIN 1.5 source routines are compiled only
for local reference tests; source/compiler hashes appear in
`tests/fixtures/seqbin.json`. Original source, binaries and documentation are not
bundled. The archive's LEGALITIES file permits use and redistribution subject
to preserved notices and separate conditions for incorporating original code in
commercial packages; its original beta and root-finding dependencies also carry
ACM notices. These original routines are not incorporated into the Python package.

## CUMINC

`cumulative_incidence.py` and `gray_test.py` independently express competing-risk
incidence, Aalen variance and Gray score/covariance calculations. Original CINC,
CRSTM and CRST are used only in local native reference builds; provenance is
recorded in `tests/fixtures/cuminc.json` and `tests/fixtures/gray.json`. No
original source, binaries or documentation are bundled. The downloaded archive
contains no explicit redistribution license notice. Its cited statistical
references include Aalen (1978), Kalbfleisch and Prentice (1980), and Gray (1988).

## MUHAZ

`muhaz.py` independently expresses the kernel hazard estimator and polynomial
boundary kernels attributed to H. G. Mueller and J. L. Wang (1994). The archive's
Fortran routines carry their copyright notice, with later modifications credited
to Dan M. Serachitopol. No original source or binaries are incorporated; unchanged
HAZDEN/IBNDS/KERNEL are used only in a local reference build. Numerical fixture
provenance is recorded in `tests/fixtures/muhaz-fixed.json`.

`pehaz.py` independently calculates piecewise-exponential event/person-time
ratios. The archived S function is executed unchanged in R only for local
validation; its source/extraction/driver hashes and runtime are recorded in
`tests/fixtures/pehaz.json`. No archived S code is bundled.

`kphaz.py` independently expresses Nelson/product-limit hazard differences and
variance increments. The archived S numerical calculation is run locally in R
with documented syntax adapters; source and adapter provenance are recorded in
`tests/fixtures/kphaz.json`. No archived S code is bundled.

`muhaz_mse.py` independently expresses the archived pilot-convolution diagnostic
criterion. Unchanged MSEMSE and its dependencies are run only in a local Fortran
oracle; source/driver hashes, compiler and floating-point flags are recorded in
`tests/fixtures/muhaz-mse.json`. No original Fortran code is bundled.

`muhaz_global.py` independently combines candidate scoring and fixed-bandwidth
estimation. Local validation invokes unchanged NEW_HAD/GLMIN and dependencies;
source/driver hashes and compiler flags are recorded in
`tests/fixtures/muhaz-global.json`. No original Fortran code is bundled.

`muhaz_local.py` independently implements pointwise bandwidth selection and
kernel regression smoothing. Unchanged NEW_HAD/LOCLMN/BSMOTH are used only in the
local oracle, whose driver explicitly handles undefined source diagnostics.
Source/driver hashes and compiler flags are in `tests/fixtures/muhaz-local.json`.
No original Fortran code is bundled.

`muhaz_neighbors.py` and `muhaz_knn.py` independently implement the archived
nearest-neighbor methods and fitting workflow. Local oracles run unchanged
KNNCEN/OLAFBW/KNNHAD and dependencies, with provenance recorded in
`tests/fixtures/muhaz-neighbors.json` and `tests/fixtures/muhaz-knn.json`.
No original Fortran code is bundled.

`muhaz_summary.py` independently presents the fields described by the archived
S `summary.muhaz`, adding explicit bypass, compatibility and convergence status.
No original S function is bundled.

`muhaz_plot.py` independently implements the archived MUHAZ, PEHAZ and KPHAZ
plot/overlay workflows using the optional Matplotlib dependency. Nonfinite
estimates are consistently displayed as gaps. No original S source is bundled.

## EXPSURV

`expsurv.py` independently implements survival-curve and quantile calculations
from E. Neely Atkinson's EXPSURV XLISP-STAT package. Its source readme permits
redistribution. Original code is used as local reference material and is not
bundled; the source hash and validation limits are recorded in `docs/expsurv.md`.

`expsurv_cutpoint.py` and `expsurv_cutpoint_plot.py` independently implement
EXPSURV's CHOOSE-CUT-PLOT workflow. The density guide has an explicit Gaussian
kernel and bandwidth rule in place of the original runtime's implicit helper.

`expsurv_alignment.py` independently implements the ACCEL-FAIL-PLOT and
PROP-HAZ-PLOT coordinate transformations and slider ranges. No original Lisp
source is bundled.

`expsurv_scatter.py` independently implements SCAT-KM selection and linked
survival views, using Matplotlib rectangle controls in place of XLISP-STAT
mouse modes. Empty selections explicitly clear the survival curve.

`expsurv_event.py` independently implements SCAT-EVENT geometry and status
markers, sharing matrix controls with SCAT-KM. Initial and empty selections are
explicitly rendered; no original code is bundled.

`expsurv_box.py` and `expsurv_box_plot.py` independently implement SCAT-BOX
life-table geometry and linked display. Source interpolation is explicit,
and selections without failures have defined empty geometry.

`expsurv_data.py` replaces EXPSURV file/global-assignment helpers with explicit
named tables. `expsurv_simulation.py` independently implements GEN-EXPO-DATA and
GEN-EXPO-EXAMPLE distributions using NumPy random streams.

`generate_exploratory_data` independently implements GEN-DATA. Its sample-SD
convention was also checked against XLISP-STAT stats.lsp at revision
f1bea6053df658ee48612bf1f63c35de99e2c649; reference runtime code is not bundled.

## CTA

`cta.py` independently implements the CHISQT formulas in the CTA archive,
whose Fortran source is dated February 2, 1998. Original source and executables
are not bundled. [The retained LEGALITIES notice](notices/mdanderson-cta-LEGALITIES.txt)
allows use and redistribution subject to its terms and requires permission for
incorporation of its code into a commercial package sold to others. This Python
implementation is explicitly independent; no broader license is asserted here.
Source provenance and native-reference validation are documented in `docs/cta.md`.

`cta_mcnemar.py` independently implements CTA MCNEMAR pairwise and aggregate
formulas. Zero-discordance cases are defined explicitly and accurate gamma tails
replace the source's forced approximation; the same CTA notice applies.

`cta_kappa.py` independently implements CTA KAPPA, retaining source variance
indices through an explicit legacy option. Default variances use the multinomial
delta method; source provenance and corrections are documented in `docs/cta.md`.

`cta_diagnostic.py` independently implements SENSPEC probabilities. Probability
standard errors are the default; the source count-standard-deviation formula is
available explicitly. The retained CTA notice applies.

`cta_odds.py` independently implements RELRISK odds ratios. Corrected log-Wald
limits are default; the source CDF multiplier is available explicitly. The
retained CTA notice applies.

`cta_fisher.py` independently expresses FISHXT fixed-margin probabilities with
accurate hypergeometric evaluation and explicit source tail/cutoff compatibility.
The retained CTA notice applies.

`cta_binomial.py` independently implements BINCOMP using the existing binomial
tail engine in place of BINOP/BLFEW loops. Source event selection and duplicate-tail
reporting are retained explicitly. The retained CTA notice applies.

`cta_study.py` and `cta_report.py` independently replace the CTA program
selection loop and consolidated numerical output with reusable Python settings
and explicit report files. The retained CTA notice applies.

`cta_detail_report.py` independently supplies CHISQT cell listings and
FISHXT/BINOP term listings using shared numerical calculations. The retained
CTA notice applies.

## RANLIST

`ranlist_random.py` independently implements the phrase mapping and modular
random-stream equations used by RANLIST, whose source credits Barry W. Brown,
James Lovato and Benjamen Rundell and identifies copyright 1988/1992 for the
University of Texas M. D. Anderson Cancer Center. The manual's legal section
identifies copyright 1990 and is retained in
`notices/mdanderson-ranlist-LEGALITIES.txt`; the original readme is retained in
`notices/mdanderson-ranlist-readme.txt`. Their commercial-source-use conditions
are not replaced by a blanket package license. Original Fortran and executables
are local validation material and are not bundled. The generator comments cite
L'Ecuyer and Cote, ACM Transactions on Mathematical Software 17:98–111 (1991).

`ranlist_unrestricted.py` independently expresses IGTUT weighted assignment
and the GENLST/WRKLST cumulative-weight rules. The retained RANLIST notices apply.


## RANDLIB

The RANDLIB generator implementation is an independent Python implementation
of the documented L'Ecuyer–Cote modular recurrence and stream controls. The
archived Fortran 77 and Fortran 95 sources are compiled locally for comparison;
original source and compiled reference programs are not bundled.

The archive distinguishes the authors' public-domain contributions from code
associated with ACM publications. Its original terms and references are retained
in [RANDLIB90 LEGALITIES](notices/mdanderson-randlib90-LEGALITIES.txt) and the
[Fortran readme](notices/mdanderson-randlib-fortran-readme.txt). In particular,
the base generator is attributed to P. L'Ecuyer and S. Cote, “Implementing a
Random Number Package with Splitting Facilities,” ACM Transactions on
Mathematical Software 17(1), 98–111 (1991). The retained ACM policy addresses
use, attribution and redistribution, including direct commercial advantage.
This package does not replace those terms with a blanket license.


RANDLIB's exponential sampler also follows the documented algorithm SA of
J. H. Ahrens and U. Dieter, “Computer Methods for Sampling From the Exponential
and Normal Distributions,” Communications of the ACM 15(10), 873–882 (1972).
The archived attribution and ACM policy are retained in the RANDLIB notices
linked above; the original native implementations are used only as local
validation references.

RANDLIB's normal sampler independently expresses algorithm FL (M=5), using the
archived numerical tables, attributed to J. H. Ahrens and U. Dieter,
“Extensions of Forsythe's Method for Random Sampling from the Normal
Distribution,” Mathematics of Computation 27(124), 927–937 (1973).
The C and Fortran tables differ in several printed constants; this package
retains both numerical variants for explicit source compatibility. The original
source attribution and terms remain available in the RANDLIB notices above.

RANDLIB's gamma sampler independently expresses the archived algorithms GD
and GS, attributed to J. H. Ahrens and U. Dieter: “Generating Gamma Variates
by a Modified Rejection Technique,” Communications of the ACM 25(1), 47–54
(1982), and “Computer Methods for Sampling from Gamma, Beta, Poisson and
Binomial Distributions,” Computing 12, 223–246 (1974). The archived numerical
coefficients and source corrections are reflected in the Python implementation;
the retained RANDLIB notices and their ACM provisions apply as described above.

RANDLIB's central/noncentral chi-square and F samplers independently express
GENCHI, GENNCH, GENF and GENNF's gamma/normal composition and source rounding
rules. They reuse the attributed GS/GD and FL algorithms above. Native reference
executables are compiled locally from unchanged archived source and are not
bundled; the original RANDLIB attribution and terms remain retained.

RANDLIB's beta sampler independently expresses Cheng algorithms BB and BC,
including the archive's numerical coefficients and overflow corrections.
The source attributes them to R. C. H. Cheng, “Generating Beta Variates with
Nonintegral Shape Parameters,” Communications of the ACM 21, 317–322 (1978).
The retained RANDLIB notices include the applicable source attribution and ACM
policy; this package does not replace those terms with a blanket license.

RANDLIB's binomial sampler independently expresses IGNBIN's inversion and
BTPE algorithms, attributed to V. Kachitvichyanukul and B. W. Schmeiser,
“Binomial Random Variate Generation,” Communications of the ACM 31(2),
216–222 (1988). Source coefficients, acceptance tests and inversion restart
rules are retained. The RANDLIB source attribution and ACM terms referenced
above remain available; original native source/executables are not bundled.

RANDLIB’s Poisson sampler independently expresses IGNPOI / RANDOM_POISSON,
attributed to J. H. Ahrens and U. Dieter, “Computer Generation of Poisson
Deviates From Modified Normal Distributions,” ACM Transactions on Mathematical
Software 8(2), 163–179 (1982). Source coefficients, factorials and rejection
rules are retained. The RANDLIB notices and ACM terms referenced above remain
applicable; original native source and executables are not bundled.

RANDLIB’s negative-binomial sampler independently expresses the IGNNBN /
RANDOM_NEGATIVE_BINOMIAL gamma–Poisson mixture. The source cites Luc Devroye,
Non-Uniform Random Variate Generation, Springer-Verlag, New York (1986),
page 480. It reuses the gamma and Poisson algorithms attributed above;
the retained RANDLIB source notices remain available.

RANDLIB’s multinomial sampler independently expresses GENMUL /
RANDOM_MULTINOMIAL’s conditional binomial algorithm. The source cites Luc
Devroye, Non-Uniform Random Variate Generation, Springer-Verlag, New York
(1986), page 559. It reuses the binomial algorithm attributed above and
retains source residual-category and early-exit rules in legacy mode.

RANDLIB multivariate-normal preparation and sampling independently express
SETGMN / GENMN and the Fortran 95 equivalents. Legacy factorization retains
the archived LINPACK SPOFA and BLAS SDOT arithmetic; SPOFA credits Cleve
Moler, University of New Mexico and Argonne National Laboratory (08/14/1978).
Sampling reuses the attributed normal generator above. Original source and
executables are not bundled; retained RANDLIB notices remain available.

RANDLIB phrase seeding reuses the PHRTSD arithmetic already attributed for
RANLIST, with the archived C character table and its defined final-character
behavior available explicitly. Time seeding expresses the Fortran 95
USER_SET_GENERATOR time-of-day formatting and hash composition.

## MULTINOMPOW

The exact multinomial power implementation independently expresses the
Pearson and likelihood-ratio ordering methods in MULTINOMPOW version 1,
Barry W. Brown, MD Anderson Department of Biomathematics (May 2003;
source banner copyright 2002). Original redistribution and warranty terms
are retained in [LEGALITITES](notices/mdanderson-multinompow-LEGALITITES.txt).
The archived ACM `gamln` implementation is not copied or bundled; Python
uses SciPy special functions. Source defects and numerical differences are
identified in [the implementation notes](docs/multinomial-power.md).

## TDTASP

The TDTASP genetic model independently expresses two-locus Mendelian
transmission and the family calculations in version 1.1 (April 2003),
Barry W. Brown and Dan Serachitopol. Copyright 2003, The University of Texas
M.D. Anderson Cancer Center, Department of Biomathematics. Original
[LEGALITIES](notices/mdanderson-tdtasp-LEGALITIES.txt) are retained.
The explicit ASP compatibility option preserves the original duplicate
transmission weighting and cutoff; the default corrects that behavior.
Original source, executables and archived ACM numerical code are not bundled.


## CDFLIB90

The beta, binomial, normal, gamma, chi-square, Poisson, negative-binomial, Student's t, F and
noncentral chi-square/noncentral F/noncentral t CDF/inversion interfaces independently express CDFLIB90 1.2,
by Barry W. Brown, James Lovato and Kathy Russell, with the Fortran 95
conversion by Dan Serachitopol. The manual credits copyright 2002 to the
University of Texas M.D. Anderson Cancer Center, Department of Biomathematics.
Original [LEGALITIES](notices/mdanderson-cdflib90-LEGALITIES.txt) are retained.
The archived Fortran/C sources, binaries and ACM implementations are not
bundled. Python uses SciPy numerical kernels and independently written
array-based searches. Numerical differences and recorded native defects are
explained in [the implementation notes](docs/cdflib90.md).

The legacy `cdff` and `cumf` interfaces also independently implement the
archived DCDFLIB 1.1 F contracts by the same authors. Both C and Fortran reference
implementations are compiled unchanged for validation and remain outside the
package. Python result/error conventions and numerical repairs are documented
in [the legacy F notes](docs/dcdflib-f.md).

The legacy `cdffnc` and `cumfnc` interfaces independently implement the same
archive's noncentral F contracts, including both df inversions. Unchanged C/F77
references, contract differences and numerical repairs are documented in
[the legacy noncentral F notes](docs/dcdflib-nc-f.md); the same retained notices
apply, and the original sources and binaries are not bundled.

The legacy `cdfnor` and `cumnor` interfaces independently implement the archived
DCDFLIB normal contracts using SciPy kernels and array arithmetic. Original C/F77
code is used only for reference validation and is not bundled. The same retained
CDFLIB90 notices apply; [legacy normal notes](docs/dcdflib-normal.md) document
contract differences and numerical repairs.

The legacy `cdft` and `cumt` interfaces independently implement the archived
DCDFLIB Student t contracts using SciPy kernels and vectorized arithmetic.
Unchanged original C/F77 references are used only for validation and are not
bundled. The retained CDFLIB90 notices apply; [legacy Student t notes](docs/dcdflib-t.md)
document wider domains, numerical repairs and validation.

The legacy `cdfgam` and `cumgam` interfaces independently express the archived
C/F77 gamma contracts using SciPy special functions and logarithmic expansions.
No archived numerical kernel is copied or bundled. The retained CDFLIB90 notices
apply; [legacy gamma notes](docs/dcdflib-gamma.md) document reference validation,
source contract differences and numerical repairs.

The legacy `cdfchi` and `cumchi` interfaces independently express the archived
C/F77 chi-square contracts through gamma and exponential-integral identities.
No archived numerical kernel is copied or bundled. The retained CDFLIB90 notices
apply; [legacy chi-square notes](docs/dcdflib-chisq.md) describe independent
validation, bounded inversions and half-value underflow repairs.

The legacy `cdfpoi` and `cumpoi` interfaces independently express the archived
C/F77 Poisson contracts through the incomplete-gamma identity. No archived
numerical kernel is copied or bundled. The retained CDFLIB90 notices apply;
[legacy Poisson notes](docs/dcdflib-poisson.md) describe unchanged references,
independent high-precision validation and numerical repairs.

The legacy `cdfnbn` and `cumnbn` interfaces independently express the archived
C/F77 negative-binomial contracts through beta, power and gamma-limit identities.
No archived numerical kernel is copied or bundled. The retained CDFLIB90 notices
apply; [legacy notes](docs/dcdflib-neg-binomial.md) document numerical methods,
independent validation and the explicit zero-success convention.

The legacy `cdfbin` and `cumbin` interfaces independently express the archived
C/F77 binomial contracts through the shared complementary beta, power and
gamma-limit kernels. The CDFLIB90 authorship and retained legal notice above
apply; [legacy notes](docs/dcdflib-binomial.md) document methods, boundary choices
and unchanged native reference evidence. No archived source is bundled.

The legacy `cdfbet` and `cumbet` interfaces independently express C/F77 beta
contracts through shared numerical kernels and positive beta recurrence
identities. The CDFLIB90 authorship and retained legal notice above apply;
[legacy notes](docs/dcdflib-beta.md) document independent validation, numerical
repairs and boundary conventions. No archived numerical code is bundled.

The legacy `cdfchn` and `cumchn` interfaces independently express the C/F77
noncentral chi-square contracts through shared central and compiled distribution
kernels, shifted-normal identities and Chernoff bounds. The CDFLIB90 authorship
and retained legal notice above apply; [legacy notes](docs/dcdflib-nc-chisq.md)
document numerical methods and independent validation. No archived code is bundled.

## STATTAB

Three discrete probability terms are independently implemented through the existing
beta/gamma factor kernels. Its structured numerical result layer maps all twelve
distributions and 42 computed groups to the existing validated CDFLIB APIs, with
source columns, extra probabilities and neighboring count rows. The
STATTAB request/session layer adds checked positional parsing and isolated saved
values. The console layer supplies distribution/formula help, list editing,
formatted reports and file selection. Python streams replace Fortran unit numbers;
optional confirmation occurs before file creation or truncation. Source and manual
reconciliation is complete; documented Python semantics repair native defects and
manual formula errors.
Source inventory and native-session validation evidence are retained. The archive's
manual and source banner identify version 2.0 despite the download's 1.3 label.
Authors include Barry W. Brown, David Gutierrez, James Lovato, Dan Serachitopol,
Marty Spears and John Venier. Its exact archived
[LEGALITIES](notices/mdanderson-stattab-LEGALITIES.txt), including the referenced
algorithm notices and warranty terms, is retained. Original Fortran source and
platform executables are not bundled in the Python package. These notices do not
replace the original terms with a different license.

## SPPCR source audit

The SPPCR 1.0 (January 2003) source, by Barry W. Brown, was compiled to establish
numerical reference evidence. Independent mathematical checks and source analysis
are provided. The modified Python likelihood fitting core implements mean estimation
and observed information, with explicit repairs to source boundary handling.
Frequency summaries add calibration, mutant frequency and delta-method uncertainty;
direct complementary groups and logarithmic formulas replace unstable subtraction
and powers, and unavailable uncertainty is explicitly marked.
The Python sampling layer adds stable model probabilities and explicit-state
NumPy binomial generation in place of clock seeding and single-precision draws;
historical random-sequence equivalence is not claimed. Bootstrap generation and
replicate fits retain all observations and mark undefined frequencies explicitly.
Centered, scaled population summaries replace cancellation-prone raw squared sums.
Confidence limits use the source multiplier and observed centers, with explicit
support clipping and unbounded reciprocal calibration limits replacing invalid
wrapped or negative limits. The batch reader retains explicit DNA-unit conversion
and valid-file semantics, while checking identities/counts, disclosing omitted
alleles and repairing sign loss, stale-storage dependence and invalid progenitor
indices. FileMaker-style numeric rows add strict CSV field boundaries, repeated
identity validation and checked native output limits. Python tokenization reuses
the package's checked CDFLIB lexer. Interactive entry reuses the tested CDFLIB
console with native field order/ranges, explicit stream ownership and bounded
corrections instead of invalid identity continuation. Labeled analysis and replicate
reports preserve original counts, both DNA units and boundary diagnostics, and
replace fixed-width overflow and ambiguous unavailable values with explicit output.
Native RNG draws and state have been reconciled with existing RANDLIB. An explicit
legacy sampling path retains float32 probabilities and source cell ordering;
RANDLIB repairs the source all-stream reseeding defect and rejects unsafe inputs.
Truth-generation designs preserve native normalization and model DNA units, with
stable weight scaling and explicit validation replacing invalid truth parameters.
Truth dialogue preserves field order and numeric ranges with bounded corrections;
parameter reports disclose units and simulation choices without implicit file writes.
Reusable observed/truth analysis workflows use explicit modern or historical RNG
state and always draw initial simulated data from truth, repairing the source
bootstrap-choice dependence on uninitialized counts.
File workflows use bounded read-only input and complete staged report files with
exclusive publication by default and explicit replacement. A repeated four-mode
menu and seeded CLI use caller-owned streams, preserve prior results on EOF, and
reset per-analysis choices. Interactive output selection retains q/r/o/a choices
and basename conventions, while collecting all choices before staged publication,
protecting inputs and named active streams, and bounding append reads. The archive includes
misplaced SOGS documentation and examples, which are not SPPCR validation evidence.
Its exact [Legal.doc](notices/mdanderson-sppcr-Legal.doc.txt) is retained. Native
source and historical binaries are not bundled in the Python package.

## SURVAN

`survan_km.py` implements its Kaplan–Meier and Simon–Lee confidence calculations.
`survan_cox.py` and `survan_cox_likelihood.py` implement its Breslow-tie Cox
likelihood and inference with new scaled numerical and separation calculations.
`survan_baseline.py` implements the Kalbfleisch–Prentice survivor calculation
with log-domain roots and explicit limiting cases.
`survan_descriptive.py` implements frequency grouping and descriptive summaries,
with stable moments and an explicit legacy standard-error field.
`survan_tests.py` implements SURVAN's log-rank and Gehan–Breslow calculations
with NumPy risk tables and covariance eigendecomposition. This adaptation is
maintained independently of the original authors. Original copyright, use terms
and warranty text are preserved in
[`notices/mdanderson-survan-LEGALITIES.txt`](notices/mdanderson-survan-LEGALITIES.txt).
Those terms are not replaced by a different project license. Source provenance
and validation are described in `docs/survan.md` and `docs/survan-sources.json`.
Original Fortran programs and binaries are not redistributed.

## BLiP

`blip.py` implements BLiP standard distribution-plot geometry and rendering.
Original source: Lee, J. Jack and Tu, Z. Nora (1997), “A Versatile
One-dimensional Distribution Plot: The BLiP Plot,” The American Statistician
51:353–358. The archive permits noncommercial use and distribution with source
citation; its [readme](notices/mdanderson-blip-readme.txt) is preserved. This
independent adaptation does not replace those terms with another license.
Archive hashes and numerical comparisons are documented in `docs/blip.md` and
`docs/blip-sources.json`. Original S code and archives are not redistributed.

## EVENTCHART

`eventchart.py` and `eventchart_goldman.py` independently implement event conversion,
calendar/interval/Goldman timelines and the original current-date boundary geometry
from the MD Anderson EVENTCHART distribution by J. Jack Lee, K. R. Hess and
J. A. Dubin. See Lee JJ, Hess KR, Dubin JA, “Extensions and applications of
event charts,” The American Statistician 54:63–70 (2000). Source provenance and
implementation differences are in `docs/eventchart.md` and
`docs/eventchart-sources.json`. The original S source and example data are not
redistributed. The downloaded readme identifies authors and references but does
not include a separate software license grant.

## SOGS

`sogs.py`, `sogs_simulation.py` and `sogs_reporting.py` implement chromosome
recombination, screening, offspring selection, replicate breeding and reporting
from SOGS by Michael M. Weil, Barry W. Brown and Dan M. Seachitopol. Copyright
(1997), The University of Texas, M. D. Anderson Cancer Center, Department of
Biomathematics. The [original legal notice](notices/mdanderson-sogs-Legal.txt)
permits copying/distribution under its stated terms, permits non-commercial
source reuse and requires written permission for commercial source use. These
terms are preserved; this adaptation does not replace them with another license.
Source archives and original implementation files are not redistributed. See
`docs/sogs.md` and `docs/sogs-sources.json` for methods and provenance.

## SORTF90

`sortf90.py` independently implements the source-organizing behavior described
and implemented by Barry W. Brown, Department of Biomathematics, University of
Texas M. D. Anderson Cancer Center, in SORTF90. The downloaded archive contains
no separate software license grant. Original Perl source and documentation are
not redistributed. See `docs/sortf90.md` and `docs/sortf90-sources.json` for
scope, differences, source provenance and native-output validation.

## Misclib

`misclib_maximum.py` adapts the scalar maximizer in Misclib's `max_fun_mod.f90`,
which credits Forsythe, Malcolm and Moler, *Computer Methods for Mathematical
Computations*, p. 185, and Richard Brent, *Algorithms for Minimization without
Derivatives* (1973). The archive places MD Anderson's own efforts in the public
domain while identifying separate terms for ACM and other incorporated code;
the [original legal notice](notices/mdanderson-misclib-Legal.txt) is retained.
Existing CDFLIB implementations cover identical math, string and root-finder
source procedures under their documented implementation choices and notices.
See `docs/misclib.md`, `docs/misclib-shared-source.json` and
`docs/misclib-sources.json`. Original implementation sources are not bundled.

`misclib_sort.py` implements Misclib matrix sorting and permutation contracts
using NumPy and Python sorting, with stable ties. The original sorting modules
credit Robert Sedgewick, “Implementing Quicksort Programs,” CACM 21(10):847–857
(1978). The original quicksort code is not copied into this implementation.

`misclib_format.py` independently implements the integer/single/double
number-formatting contracts from `format_number_mod.f90`, using Python integer
and decimal arithmetic. Native buffer and exponent-display repairs are described
in `docs/misclib.md`.

`misclib_messages.py` implements the `format_specs` page syntax and the
fixed-width substitution contracts of `print_it_mod.f90`. It reuses the existing
CDFConsole message controls. Native validation repairs are documented in
`docs/misclib.md`; original source files are not redistributed.

`misclib_files.py` implements the selection workflow documented in Misclib’s
`open_file.f90` using Python-owned streams and confirmation before filesystem
mutation. Source behavior and deliberate I/O repairs are described in
`docs/misclib.md`; the original Fortran source is not redistributed.

## Proportional Density

`proportional_density.py` implements the method of Yu Shen, Jing Qin and
Joseph P. Costantino, “Inference of Tamoxifen’s Effects on Prevention of Breast
Cancer from a Randomized Controlled Trial,” JASA 102:1235–1244 (2007),
DOI 10.1198/016214506000001446, and the numerical contracts of MD Anderson's
`parameterest.R` and `modelchecking.R`. The two-file download contains no separate
software license grant. Original R source and paper text are not redistributed.
The missing likelihood is reconstructed from the published equations, and
existing Python Kaplan–Meier routines supply survival calculations. See
`docs/proportional-density.md` and `docs/proportional-density-sources.json` for
attribution, source repairs, scope and validation provenance.

`proportional_density_bootstrap.py` independently implements the paper's
section 3.1 failure-only goodness-of-fit bootstrap from its statistical
specification. No corresponding bootstrap source was supplied in the archive.

## Response and Survival

`response_survival.py` and `response_survival_simulation.py` independently
implement the method in Huang, Ning, Li, Estey, Issa and Berry, “Using short-term
response information to facilitate adaptive randomization for survival clinical
trials,” Statistics in Medicine 28:1680–1689 (2009), DOI 10.1002/sim.3578, and the
contracts of Jing Ning's accompanying R simulator. The article is copyright
2009 John Wiley & Sons, Ltd.; the R download contains no separate software
license grant. Original source and article are not redistributed. See
`docs/response-survival.md` and `docs/response-survival-sources.json` for source
attribution, numerical scope, deliberate repairs and validation.

## ANOVA DDP

`anovaddp.py` adapts the supplied nonlinear observation curve and Gaussian
conditional-update formulas of the ANOVA DDP package by De Iorio, Müller,
Rosner and MacEachern, packaged by P. Roebuck and R. Herrick. The archive states
that the MDACC-derived portion is released under the Artistic license;
Copyright 2004–5 MD Anderson Cancer Center. Its original declaration is preserved
in `notices/mdanderson-anovaddp-COPYING.txt`. These adaptations do not replace
those terms. Original C++ sources, NEWMAT/RANDLIB code, data and article are not
redistributed. See `docs/anovaddp.md` and `docs/anovaddp-sources.json` for source
provenance, scope, native comparisons and documented differences.

`anovaddp_updates.py` adapts the `simtheta` subject transition and the `vardati`
residual-variance conditional under the same ANOVA DDP attribution and terms.
The documented variance prior is the default; the source's omitted scale is
available only through an explicitly named mode.

`anovaddp_clusters.py` adapts the Gaussian atom and cluster-allocation formulas
in `clusters` and `musimul` under the same attribution and terms. Empty-cluster
atom/label alignment is repaired, and probabilities use log-scale arithmetic;
these differences are documented in `docs/anovaddp.md`.

`anovaddp_hyperparameters.py` implements the `Basesim`, `SampleCovmu`, `S_Sample`
and `M_sample` conditional formulas under the same attribution and terms. It
retains the covariance update discarded by the original caller and explicitly
requires the block-independence needed by its base-covariance update.

`anovaddp_mcmc.py` assembles these adapted conditional transitions according to
`anovaddp.cpp`, retaining the documented source corrections. It returns posterior
states independently of the original R interface and predictive plot routines.

`anovaddp_prediction.py` adapts `Newpatient`, `Baseline`, `PREDSTEP`, `NADIRSTEP`
and the predictive assembly in `anovaddp.cpp` under the same attribution and
terms. Source study transformations, shared-atom and nominal-nadir conventions
are documented; original implementation files are not redistributed.

`anovaddp_io.py` and `anovaddp_plots.py` adapt the numeric input roles, native
predictive output mapping and five figures in `R/anovaddpio.R`, `anovaddp.cpp`
and `R/plotResults.R` under the same attribution and terms. No original data
files are redistributed.

## ACCFLF (entry 16)

`accflf.py` and `accflf_model.py` are Python implementations of the log-F
accelerated failure-time model described in the ACCFLF manual and source by
Barry W. Brown, with shape conversion, normalized probability outputs,
right-censored likelihood, fixed-shape fitting and prediction. The original
LEGALITIES is preserved in `notices/mdanderson-accflf-LEGALITIES.txt`; its
redistribution/commercial-package qualifications should not be confused with an
unqualified open-source license grant. The archive includes ACM Algorithms 708,
762 and 611. Their Fortran implementations, native binaries and original example
data are not bundled here. Python uses the existing NumPy/SciPy dependencies,
package beta factors, independently expressed derivatives and a beta continued
fraction. Explicit differences from the source and native validation are recorded
in `docs/accflf.md`. This is modified Python software, not the original ACCFLF.

`accflf_search.py` follows the profile-refitting, rectangular-grid and six-model
workflows in `psftdo`, `pqnll`, `scan_over_several_values` and `fit_all_models`.
It uses SciPy's bounded Nelder-Mead algorithm rather than copying ACM Algorithm
611. Failed evaluations, boundary clipping and local convergence are explicit.

`accflf_data.py` and `accflf_reporting.py` complete the source table/covariate,
`SRVPRB` averaging and report workflows with explicit Python semantics. They
reuse the package QLEX implementation and preserve native equal-row averaging
independently of multiplicity. Original patient data are not included.

## U2OET (entry 77)

Independent Python implementation of the published PDS/GCR and FGM model
equations in Thall, Nguyen and Zinner, JRSS Series C 66 (2017), 201–224,
doi:10.1111/rssc.12162. Original executables, papers, examples and comparator
code are not bundled. No general redistribution grant was found in the inspected
U2OET 1.8 guide or README. See `docs/u2oet.md` for provenance and limitations.

## CATBUB Design (entry 97)

Independent Python implementation of categorical utility comparison and sequential
design methods of Murray, Thall and Yuan, *Utility-Based Designs for Randomized
Comparative Trials with Categorical Outcomes*. The reference archive is
`SoftwareFiles/BUBDesign/CATBUBDesign.zip` on MD Anderson's download site. No
explicit general redistribution license was found in the inspected R code or
README. Original source, papers and examples are not bundled. Python reuses the
package's beta-comparison quadrature; provenance, validation and corrections to
source analysis/reporting behavior are documented in `docs/catbub.md`.

## Parallel phase I/II design (entry 85)

`parallel_phase12.py` independently expresses the four-arm beta-binomial trial
workflow of Huang, Biswas, Oki, Issa and Berry (Biometrics 63, 2007, 429–436),
using the P12Xuelin archive's C program as a behavioral reference. Original C/C++
code, libraries, executables, papers and data are not bundled. The C++ source
explicitly prohibits redistribution of the original program; the inspected C
main/functions have no explicit general redistribution grant. The separate C++
workflow's logistic response model, beta toxicity model, six-dose phase-I
progression, calendar conduct and operating-characteristic summaries are
independently implemented in Python. Remaining source-output limits,
numerical and control-flow validation, adapters
and reporting differences are documented in `docs/parallel-phase12.md`.

## BlockARAND

`blockarand.py` independently implements the statistical method in John D. Cook's
*Block Adaptive Randomization* (2011), the MD Anderson BlockARAND user's guide
(2012), and the workflow distributed by Suyu Liu, John Cook and Clift Norris.
The archived .NET method bodies were inspected for rational-approximation tie
handling, burn-in transition and stopping semantics. Reference tooling reads
those binaries only from an ignored local research directory; original programs,
DLLs and documents are not redistributed. The inspected archive contains no
explicit general redistribution license; this notice grants none for those files.

Archive: https://biostatistics.mdanderson.org/SoftwareDownload/SoftwareFiles/BlockARAND/BlockARAND_V1.0_NoFX4.0.zip
SHA-256: `36340570171e960a10c4a9ae52106e1e5e3e537f0d95b828b8c41ce968c167cf`.

## Adaptive Randomization (ARAND)

`arand_posterior.py` independently implements the beta and inverse-gamma posterior
models, multi-arm stochastic ordering and exponential tuning documented in the
MD Anderson Adaptive Randomization 5.2 guide. The guide prohibits redistribution
of the original program. Original executables, native libraries, installer files
and documents are not bundled or relicensed by this package. The archived 5.2.2
installer is retained only in the ignored research directory for inspection.

Archive: https://biostatistics.mdanderson.org/SoftwareDownload/SoftwareFiles/ARAND/AdaptiveRandomization_V5.2.2.zip
SHA-256: `ff9c4d490a8876e1b3197d6fcb809bd8d001761be13f083a667e0e7db34fc877`.

## PRT (predicted risks of toxicity)

`prt.py` and `prt_fit.py` independently express the probability model, predictive-risk equations
and cohort/final decision rules in Bekele, Ji, Shen and Thall, *Monitoring late-onset
toxicities in phase I trials using predicted risks*, Biostatistics 9 (2008), 442–457,
doi:10.1093/biostatistics/kxm044. The PRT Windows archive and guides were inspected;
no original program, data file or paper is redistributed. The archive has no
explicit general redistribution grant. This notice does not license those files.

Independently authored reference tools execute hash-pinned local copies on synthetic
inputs to characterize native projection, hazard calibration/event generation,
patient counting and arrival sorting. Only those synthetic inputs/results and
independently written probes are included; no executable bytes are redistributed.
Native defects are documented separately from the published mathematical method.

Archive: https://biostatistics.mdanderson.org/SoftwareDownload/SoftwareFiles/PRT/PRT_V1.0.exe
SHA-256: `0a3de4fee7c6cd0f113aa214c863f84ead79ef08a2ec2259b9f5d7cc2e3b4dd0`.

## ROSE

`rose.py` independently implements the published one- and two-stage ROSE and
exact ROSE methods of Shuqi Wang, Ying Yuan and Suyu Liu, *ROSE: Randomized
Optimal Selection Design for Dose Optimization* (2025), including its unequal
allocation formulas. Sources: https://arxiv.org/abs/2505.03898 and
https://biostatistics.mdanderson.org/shinyapps/ROSE/ (V1.2.1.0).
No original source code, application assets or paper PDF is distributed.
No original software redistribution license was identified; the paper and app
are cited as mathematical references. See `docs/rose.md` for scope and validation.

## SurvivalContour Cox workflow

`survival_contour.py` and the Efron extension to the SURVAN Cox fitter are
independent Python numerical implementations. The author package
https://github.com/YushuShi/survivalContour at commit
`d4645f69f23fc1146c07432f576b4c40f85e1bba` declares GPL >=2. Its unchanged
`coxContour.R` and `cox3DContour.R` helpers and R `survival` 3.6-4 were used
as executable prediction references. Original R source and app assets are
not redistributed; the repository contains a reference harness and generated
numeric fixtures. See `docs/survival-contour.md` and the source audit for
model scope, prediction conventions and verification.

The stratified extension also uses unchanged `coxStrataContour.R` and
`coxStrata3DContour.R` from that revision to audit native behavior. Corrected
stratum-specific predictions are checked directly against R `survival` 3.6-4;
the original helper's repeated-group and mismatched-dimension defects are
recorded in `research/survival-stratified-audit.md`.

## Fine–Gray competing-risk regression

The `fine_gray` implementation adapts the likelihood, baseline and sandwich
variance algorithms in Robert Gray's `cmprsk` 2.2-12, especially `src/crr.f`
and `R/cmprsk.R`, at
https://github.com/cran/cmprsk/tree/f81411e1e3f57822796bae2a6870657e455362e9.
Original source: Copyright (C) 2000 Robert Gray, distributed under GNU GPL
version 2 or later. The Python adaptations are distributed on those terms;
the GPL version 2 text is retained in `notices/cmprsk-GPL-2.txt`. Python changes
include bounded array operations, scaled/log-domain calculations, exact
censoring-survival left limits and a numeric-design interface. Original R and
Fortran source files and compiled reference binaries are not redistributed.

The model is described by Fine JP and Gray RJ (1999), *A Proportional Hazards
Model for the Subdistribution of a Competing Risk*, JASA 94:496–509,
https://doi.org/10.1080/01621459.1999.10474144. Source and executable-reference
details are recorded in `research/fine-gray-audit.md`.

The contour contract also uses `FGContour.R` and `FGContour3D.R` from the
SurvivalContour revision cited above. The GPL >=2 `riskRegression` 2026.03.11
source at `08a60f7e9a24735b17c77d8b99752baaee6b6bf6` was inspected to verify
that its FGR fit/prediction wrappers delegate to cmprsk; its formula stack is
not included in this Python interface.

## SurvivalContour parametric workflow

The parametric contour workflow follows the numeric grid and adjustment-profile
contract in `paraContour.R` and `paraContour3D.R` from the SurvivalContour
revision credited above. The fitted models are independent implementations of
the standard Weibull, log-normal and log-logistic accelerated failure-time
likelihoods. Numerical references execute Terry Therneau's `survival` 3.6-4
`survreg` implementation in R; that implementation is not redistributed.

Parameter mappings and the native prediction workflow were checked against
Christopher Jackson and contributors' GPL >=2 `flexsurv` 2.3.2 source, pinned at
https://github.com/cran/flexsurv/tree/2aae4c8ac56823d0eac30c1a9ad654ac599b5938.
The implementation exposes deterministic delta-method bounds rather than
claiming equivalence to flexsurv's simulated parameter-draw intervals.
The source and reference details are in `research/parametric-survival-audit.md`.

`generalized_gamma.py` implements the Prentice and Stacy generalized-gamma
likelihoods. Distribution definitions and parameter mappings were checked
against `src/gengamma.cpp` and `R/GenGamma.R` from that same GPL >=2 `flexsurv`
revision. Its unchanged C++ kernels supply executable density and tail
references; an independent base-R harness supplies fitted-model references.
Original source and compiled objects are not redistributed. Python adds
stable near-zero shape expansions, log-tail recovery, normalized fitting and
bounded prediction surfaces. See `research/generalized-gamma-audit.md` for
provenance, native-wrapper limitations and verification scope.

`survival_spline.py` independently implements the Royston–Parmar natural cubic
spline survival likelihood on hazard, odds and normal scales. The basis,
distribution definitions and log-time knot conventions were checked against
`src/splines.cpp`, `R/spline.R`, `R/deriv.R` and `R/deriv2.R` at the same
GPL >=2 flexsurv revision. Unchanged native basis/distribution kernels supply
numerical references through an independent base-R fitting harness; the full
flexsurv formula/fitting stack is not executed or redistributed. Python uses
analytic observed information, normalized fitting, complete-support
monotonicity checks, linear-tail extrapolation and bounded predictions.
See `research/survival-spline-audit.md` for reference scope and limitations.

`random_survival_forest.py` and its contour interface independently implement
ordinary log-rank survival forests with continuous and explicit categorical
predictors. Algorithm definitions were checked
against Hemant Ishwaran and Udaya Kogalur's GPL >=3 `randomForestSRC` 3.2.2,
pinned at `b4d099e262423362a8872c13c468e6dbe2f9e9da`. Native C split/leaf
kernels and an R event-grid helper supply numerical references; source code
and compiled objects are not redistributed. An independent deterministic tree
driver uses those kernels for additional fixtures, without executing the
complete native forest engine. Categorical subset splitting, OOB diagnostics,
permutation importance, anti-split routing and represented-count-weighted
random routing, the scalar Brier-gradient criterion and the one-candidate
random split rule were checked
against the same pinned source. The Brier reference harness compiles unchanged
C helper bodies from an independently supplied source cache; those bodies and
compiled objects are not redistributed. The contour contract also follows the original
author `rfsrcContour.R` at the SurvivalContour revision credited above.
Python uses a distinct seeded random stream and bounded sequential fitting and
prediction. See `research/random-survival-forest-audit.md` for source hashes,
kernel scope and remaining native features.

The forest missing-data path independently implements complete-case omission
and first-pass node-local donor imputation from the same pinned RF-SRC source.
It retains original missingness for candidate-specific split masks, uses
completed outcomes in terminal curves, and supports prediction from retained
training donors. An independent base-R ledger checks donor multiplicity,
split masks, terminal summaries and time-grid conventions without executing
the native forest. Missing-outcome OOB concordance follows the separate
performance-response contract: it averages per-tree snapped terminal times
without snapping their ensemble mean, with modal statuses and observed-data
fallback. Independent R response and concordance ledgers check this contract.
The global-censor Brier path also accepts imputed predictors with complete
analyzed outcomes. Python uses a distinct random stream and explicit resource
limits; iterative imputation and remaining missing-data diagnostics are still
open. See `research/random-survival-missing-reference-audit.md`,
`research/random-survival-missing-oob-audit.md` and
`research/random-survival-missing-brier-audit.md`.

`random_survival_forest_brier.py` independently implements the same revision's
full-training OOB Brier/CRPS helper with its exponential censor-hazard estimate,
optional 50-tree random-split censoring forest, event-grid projection and
tied-time conventions. The reference harness loads
the unchanged `get.brier.survival` R helper from a caller-supplied cache;
upstream R function bodies are not redistributed. The censoring-forest
reference uses deterministic fit/prediction boundary stubs to verify the
helper's data flow and arithmetic, without claiming native whole-forest parity.
The no-censoring path corrects the original helper's vector/matrix indexing
defect through the explicit mathematical convention G(t)=1. See
`research/random-survival-oob-brier-audit.md` for the exact supported scope.

`interval_survival.py` independently implements the nonparametric
interval-censored proportional-hazards likelihood on Turnbull support
intervals. Algorithm definitions and numerical references were checked against
Clifford Anderson-Bergman's `icenReg` 2.0.16, declared LGPL >=2.0 and <3, pinned
at `26fadac37c6b54dd0e29c91c2bf07942ae120356`. The unchanged native support
builder, PH optimizer and survival transformation supply five reference fits;
original sources and compiled objects are not redistributed. Python uses exact
endpoint inclusion, stable log-domain arithmetic and explicit survival
identification bounds. Its contour API does not claim equivalence to the
original application's unresolved `mets` interval2 route. See
`research/interval-survival-audit.md` for source hashes and validation scope.
The separate coefficient-bootstrap interface follows the pinned package's
weighted row-resampling, frequency-weight refitting and sample-covariance
conventions. Fixed-resample native references and differences in failure
reporting are documented in `research/interval-survival-bootstrap-audit.md`.
The cluster coefficient-bootstrap interface follows `clusterBootstrap.R` from
that same pin: whole-group resampling, complete refits and sample covariance.
Python compresses repeated groups to integer row frequencies and provides an
explicit optional failure ledger; source scope and fixed-resample evidence are
documented in `research/interval-survival-cluster-bootstrap-audit.md`.

`interval_competing_risk.py` and its contour interface independently implement
the two-cause generalized odds-rate interval likelihood and residualized-score
regression covariance described by Giorgos Bakoyannis and Jun Park's `intccr`
3.0.4 (GPL >=2), pinned at `252644c0d347a663ea5d7bef88fa2ab04f114b1e`.
Source-loaded R routines supply likelihood, coefficient-covariance and prediction
references at three native parameter vectors. The reference harness uses
source-loaded `alabama` 2025.1.0 (GPL >=2) and `numDeriv` 2016.8-1.1 (GPL-2);
none is a Python runtime dependency. Original sources and app assets are not
redistributed. The contour contract follows `FGIntContour.R` at the author
SurvivalContour revision credited above. Python uses its own constrained fit,
corrected constraint derivatives and an explicit finite lower-boundary incidence
tolerance. Native optimizer results are compatibility diagnostics, not certified
maximum-likelihood targets. See `research/interval-competing-risk-audit.md`.
The repeated-visit preparation interface follows the same pinned package's
`dataprep` first-event rule, with corrected chronological ordering and first-visit
event handling. `research/interval-competing-risk-data-audit.md` records these
differences and native source references.

`interval_competing_risk_bootstrap.py` follows the ordinary row-resampling and
coefficient-covariance conventions of the same pinned `intccr::bssmle_se`.
Each resample rebuilds its endpoint support and spline knots. Python records
failed optimizer fits and offers an explicit extension for invalid resamples;
it does not reproduce native optimizer defects or R random streams. The source
audit and portable reference generator are documented in
`research/interval-competing-risk-bootstrap-audit.md`.

## Bayesian success calibration

`success_calibration.py` is an independent implementation of the mathematical
framework of Peng Yang, Li Wang and Ying Yuan, *On the Calibration of Bayesian
Success Criteria and Operating Characteristics for Clinical Trials* (2026),
https://arxiv.org/abs/2603.20015. The original application is
https://biostatistics.mdanderson.org/shinyapps/BayesianCalibration/ (V1.0.1.0).
No original code, paper or application assets are redistributed. See
`docs/success-calibration.md` for numerical evidence and outstanding scope.

## Keyboard drug combinations

`keyboard_combination.py` and `keyboard_combination_simulation.py` implement the
non-diagonal drug-combination Keyboard method using independent Python numerical
code. References include Pan, Lin, Zhou and Yuan (2020), *Keyboard design for
phase I drug-combination trials*, doi:10.1016/j.cct.2020.105972, and the earlier
Pan, Lin and Yuan (2017) methods manuscript, https://arxiv.org/abs/1712.06718.
The original CRAN `Keyboard` 0.1.3 package declares GPL-2 and was used as an
executable reference; `Iso` provides the independent bivariate-isotonic reference.
Original R source, app assets and PDFs are not redistributed. Generated numerical
fixtures and independent reference runners are included. Source versions, hashes
and known differences are recorded in `docs/keyboard-combination-source.md`.

## BOIN drug combinations and waterfall

`boin_combination.py`, `boin_combination_simulation.py` and `boin_waterfall.py`
independently implement the combination BOIN and waterfall methods described by
Lin and Yin (2017), doi:10.1177/0962280215594494; Zhang and Yuan (2016),
doi:10.1002/sim.7095; and Yan et al. (2020), doi:10.18637/jss.v094.i13.
The CRAN `BOIN` 2.7.2 package declares GPL-2 and serves as an executable
reference, with `Iso` supplying independent isotonic fits. Original R source,
app assets and paper PDFs are not redistributed. Generated numerical fixtures
and the independent reference runner are included. See
`docs/boin-combination-source.md` for provenance and backend differences.

## BOIN12

`boin12.py` and `boin12_simulation.py` independently implement the binary
single-stage BOIN12 method of Lin, Zhou, Yan, Li and Yuan (2020),
*BOIN12: Bayesian Optimal Interval Phase I/II Trial Design for Utility-Based
Dose Finding in Immunotherapy and Targeted Therapies*,
doi:10.1200/PO.20.00257. The current MD Anderson app supplies workflow details.
CRAN `escalation` 0.2.3 (GPL >= 3), whose BOIN12 routines credit Michael
Sweeting and Kristian Brock, is an independent executable comparator rather
than the original MD Anderson backend. Original code, paper PDFs and app assets
are not redistributed. See `docs/boin12-reference.md` for source hashes and
documented differences.

## BF-BOIN

`bf_boin.py` and `bf_boin_simulation.py` independently implement the backfill method of Zhao,
Yuan, Korn and Freidlin (2024), doi:10.1158/1078-0432.CCR-23-2585.
The CRAN `bfboin` 0.1.1 package by Magirr and Zhang (GPL >= 3) supplies
independent numerical references; it is not the MD Anderson app backend.
Original source and app assets are not redistributed. See
`docs/bf-boin-reference.md` for provenance and differences.

## BOP2-DC

`bop2_dc.py`, `bop2_dc_optimization.py`, `bop2_dc_paired.py` and
`bop2_dc_survival.py` independently implement binary, paired and time-to-event
dual-criterion monitoring, exact binary/paired operating characteristics and
binary finite-grid calibration from
Zhao, Li, Liu and Yuan (2023), doi:10.1002/pst.2296, using the authors’
accessible preprint equations and the MD Anderson app description.
Base-R calculations provide independent numerical references. No original
backend code or paper content is redistributed. See `docs/bop2-dc-reference.md`.

## BARPO

`barpo.py` independently implements posterior monitoring and allocation formulas
from the [MD Anderson BARPO support guide](https://biostatistics.mdanderson.org/shinyapps/BARPO/BARPO.pdf),
by J. Jack Lee, Ying-Wei Kuo and Nan Chen. It reuses this package's beta posterior
integration. DBCD takes an explicit target; simultaneous allocation floors use
a documented Python policy. Original app code and guide assets are not
redistributed. See `docs/barpo-reference.md`.

## PLBARPO

`plbarpo_control.py` independently implements entire-trial and concurrent
control posterior comparisons described by J. Jack Lee, Ying-Wei Kuo and Nan
Chen in the [PLBARPO guide](https://biostatistics.mdanderson.org/shinyapps/PLBARPO/PLBARPO.pdf).
Explicit half-open enrollment windows and outcome availability define the
Python selection contract; exact app boundary parity is unverified. It reuses
the package's beta comparison kernels. Original app and guide assets are not
redistributed. See `docs/plbarpo-control-reference.md`.

## ToxFinder

`toxfinder_model.py` and `toxfinder_decision.py` independently implement the model
and first-stage/contour methods of Thall, Millikan,
Mueller and Lee (2003), *Dose-Finding with Two Agents in Phase I Oncology Trials*,
Biometrics 59:487–496, doi:10.1111/1541-0420.00058, with contracts clarified by
MD Anderson's official ToxFinder guides. The Python sampling algorithm differs
from the original implementation. Base-R mathematical calculations provide
independent references. Original source, executable and guide assets are not
redistributed. See `docs/toxfinder.md` and `docs/toxfinder-sources.json` for
provenance and numerical scope. The `toxfinder_native_*` modules are independent
Python implementations of contracts recovered through bounded inspection and
execution of the original 1.1.1 executable. Their own reference harness is
`tools/reference_toxfinder_native.py`; it requires a separately supplied,
hash-pinned executable. Numeric fixtures include a bounded excerpt of recorded
posterior draws from the official 2004 example archive. No original executable,
program source, installer or guide is redistributed. No new rights in original
assets or unrestricted licensing of retained upstream material are asserted.

## CondiS and CondiS-X learners

`condis.py` and its refinement interfaces implement the imputation method of
Yizhuo Wang, Christopher Flowers, Ziyi Li and Xuelin Huang (2022),
doi:10.1016/j.jbi.2022.104117. The original CondiS 0.1.2 package declares GPL-2.
Source provenance is recorded in `docs/condis-sources.json`.

The ridge, lasso and nearest-neighbor workflows were checked against Max Kuhn
and contributors' caret 7.0-1 (GPL >=2) and Jerome Friedman, Trevor Hastie,
Rob Tibshirani and contributors' glmnet 4.1-10 (GPL-2). caret's nearest-neighbor
kernel credits W. N. Venables and B. D. Ripley, with modifications by Andre
Williams; its R regression interface also credits Max Kuhn and Chris Keefer.
The Python implementation expresses the numerical models in NumPy and follows
the verified tuning, scaling, path interpolation and retained-neighbor rules.
The original Gaussian and nearest-neighbor kernels are compiled only for local
reference calculations, without installing their packages. Original R/C/C++
source and compiled objects are not redistributed. See
`research/condis-refinement-audit.md` for the reference scope and source pins.

The radial SVM reference uses Alexandros Karatzoglou, Alex Smola, Kurt Hornik
and contributors' kernlab 0.9-33 (GPL-2). Its unchanged C/C++ numerical sources
and R fit/predict methods are used only for local reference calculations.
`docs/condis-svm-sources.json` records the pinned files and
`research/condis-svm-audit.md` describes the verified epsilon-SVR objective,
bandwidth estimation, scaling and numerical convergence checks. Original
kernlab sources and compiled objects are not distributed.
`condis_svm.py` implements the convex epsilon-SVR dual in NumPy using pairwise
coefficient updates, double-precision kernel values and explicit optimality
checks. It follows the verified kernlab model, bandwidth and scaling rules;
the Python working-set order and random-number stream are not asserted to
match the native implementation.

The neural learner follows W. N. Venables and B. D. Ripley's nnet
7.3-19 (GPL-2 or GPL-3), already installed in the local R environment.
`research/condis-nnet-sources.json` pins the network source and an R `vmmin`
optimizer source lead; `research/condis-refinement-audit.md` records the
executed reference scope. The reference script calls the original network,
optimizer and derivative routines with explicit starting weights. Original
nnet and R sources and compiled objects are not distributed.
`condis_neural.py` expresses the network, gradient and inverse-Hessian BFGS
algorithm in NumPy. Its optimizer follows R's `vmmin`, based on J. C. Nash's
*Compact Numerical Methods for Computers*, with the R conversion and revisions
by B. D. Ripley. Floating-point arithmetic can lead to different nonconvex
fitting paths; exact final-weight parity is not claimed.

The regression-forest reference uses randomForest 4.7-1.2 (GPL >=2), by Leo
Breiman, Adele Cutler, Andy Liaw and Matthew Wiener. The C tree code credits
Leo Breiman, Adele Cutler and Merck & Co., Inc.
`research/condis-random-forest-sources.json` pins the original sources, and
`research/condis-random-forest-audit.md` records the native compilation and
reference scope. A local recorder preserves the original R uniform draws
for later tree-construction checks. Original randomForest source and compiled
objects are not distributed.

The gradient-boosting reference uses Greg Ridgeway and contributors' gbm
2.3.1 (GPL version 2 or later). The complete native source directory is
compiled locally for Gaussian fitting and prediction, together with its
original R helpers. `research/condis-gbm-sources.json` records source pins,
and `research/condis-gbm-audit.md` describes the reference scope and checks.
Original gbm source and compiled objects are not distributed.

## SYNERGY parametric verification sources

The original institutional SYNERGY V3 S-PLUS/R listings are by J. Jack Lee,
Maiying Kong, G. Dan Ayers and Reuben Lotan. They implement Greco et al. (1990),
Machado and Robinson (1994), Plummer and Short (1990), and Carter et al. (1988).
The recovered original listings and readme contain no express source license;
they are used locally for numerical verification and are excluded from this
distribution. The Python modules independently implement the mathematical
equations in NumPy/SciPy. Source pins, citations and reference scope appear in
`docs/synergy-parametric-source.json` and `research/synergy-parametric-audit.md`.

## WFMM native variance-prior verification

Jeffrey S. Morris and Raymond J. Carroll's WFMM 3.1 Linux program provides
external numerical references for the inverse-gamma prior mapping. Eight
wholly synthetic initializations were run with the original executable. The
executable, bundled libraries and example observations are excluded from this
distribution. The Python helper implements the verified shape/scale equations;
see `research/wfmm-native-prior-audit.md` for provenance and validation limits.

## Multc Lean native behavior references

John Cook and John Venier's Multc Lean 2.1 institutional Windows calculation
DLL supplies external references for the independently implemented legacy
duration replay. The authored research harness runs original x86 instructions
with controlled external variates and vector helpers; it distributes no
original executable, DLL, installer or runtime. The original License.rtf
restricts redistribution of the original program. Numerical fixtures are
wholly synthetic factual outputs. Additional original managed save/restore and
reset-default control references substitute CLR/IO/UI services; only the authored
interpreter and synthetic factual fixtures ship. The archive, EXE, DLL, config,
original protocol template and research runtimes remain excluded. See
`research/multc-native-duration-audit.md` and `research/multc-lean-model-audit.md`.

The recovered WFMM executable also supplies five Haar transform and 46
compression/bypass/error references for the independent Python compression
rule; original executables/libraries remain excluded. See
`research/wfmm-native-compression-audit.md`.

## ARAND native-profile continuation (October 12, 2026)

`arand_native.py`, `arand_native_trial.py`, `arand_native_study.py`, and
`arand_native_xml.py` are newly
authored Python implementations of recovered controller behavior, connected to
the existing independent posterior mathematics. Source evidence includes bounded
execution and inspection of the hash-pinned ARAND 5.2.2 library; reference tools
require a separately supplied original and ship no original instructions,
binaries, installer or manual. This is source-informed compatibility work, not a
claim of clean-room authorship or a new grant for the original program. Its
original redistribution prohibition and all existing package notices remain.
Native/XML/RNG/report identity limits are documented in the workflow guide.

## BOIN desktop 1.1.0 workflow references

The `boin_desktop*.py` modules independently express saved-project interchange,
BOIN statistical methods and explicitly labeled compatibility profiles. The
existing `boin_waterfall_trial.py` adds bounded titration and separately retained
legacy reported counts. Original English/Chinese protocol prose and native
HTML templates are not included. Original R, DLLs, installer and default projects
are external reference inputs only and are excluded from distribution artifacts.

The official BOIN desktop 1.1.0 archive's License.rtf states that redistribution
of the original program is not permitted. That restriction is preserved here;
it is not permission to redistribute original assets or a blanket clearance for
this mixed-license package. Independently authored reference drivers execute
user-supplied, hash-pinned originals and retain synthetic numerical outputs.
See `research/boin-desktop-source-recovery-2026-10-12.md` and
`research/boin-desktop-workflow-checkpoint-2026-10-12.md` for exact source versions,
execution substitutions, numerical qualifications and outstanding scope.

## Current mTPI spreadsheet reference evidence

`mtpi_desktop*.py` connects independently authored Python inputs, computations and
reports for the current mTPI workflow. `tools/reference_mtpi_desktop.py` and its
reference drivers require user-supplied, hash-pinned original XLSM/XLL/R files;
they execute bounded original instructions/statements and extract synthetic
numerical or cached result fixtures. No original binaries, VBA, R program,
manuscript, guide or report prose is redistributed. The legacy profile exposes
recovered computational defects explicitly; numerical agreement is not clinical
validation or new distribution permission. Existing mixed-license terms remain.

## Dose Schedule Finder 2.2.0 desktop references

Dose Schedule Finder 2.2.0 desktop recovery uses externally supplied original
assets only for bounded reference execution. New Python integration and reference
harnesses are independently authored; synthetic numeric/saved-study fixtures do
not include the original DLL, executable, installer or guide. The original
no-redistribution terms and all existing repository notices remain unchanged.
See `research/dose-schedule-desktop-recovery-2026-10-12.md` for hashes and scope.

## UAROET 1.8 desktop references

UAROET 1.8 reference recovery uses an externally supplied original executable and
its guide. Independently authored bounded instruction probes produce synthetic
numerical fixtures for marginal probabilities, patient likelihood, screening,
randomization, cohort bookkeeping, parser spellings and ESS moment reduction.
Original software and guide files remain excluded from distribution. These
reference-only assets do not replace or relax any existing component notices;
source compatibility, numerical correctness and clinical validity remain distinct.

The UAROET saved-study adapter and count/escalation probes are independently
authored. Synthetic count fixtures exercise externally supplied original code;
no original example bundle or guide is included. Input repair notes identify
explicit deviations from the original parser and missing example utility file.

## WFMM 3.1 initialization references

WFMM 3.1 initialization references additionally cover synthetic MOM equations,
empirical-Bayes inputs/outputs, conditional likelihoods/bounds and proposal
standard deviations. Authored Python implements the recovered equations and
explicitly isolates legacy numerical defects; no original binary, library,
source listing or patient data is distributed. Checksummed child-process
reference tools and validation boundaries are documented in
`research/wfmm-initialization-recovery-2026-10-12.md`. These observations establish
bounded behavior compatibility, not clinical validation or additional license
permissions.

## EffTox 5.2.3 desktop references (`efftox_desktop`)

The `efftox_desktop*.py` modules independently implement the six-coefficient
binary EffTox 5.2.3 saved-study, calibration, patient conduct, simulation, and
reporting workflows. External hash-pinned original EffTox 5.2.3 binaries and
saved examples are used solely by local bounded reference harnesses to produce
synthetic numerical verification fixtures (738 instruction cases, including 81
posterior-integrand cases). No original executable, DLL, installer, saved study,
or documentation is distributed, and existing mixed-license terms remain unchanged.
See `research/efftox-current-scope-2026-10-12.md` and
`research/efftox-current-workflow-contracts-2026-10-12.md`.

## CRM Suite and BMA-CRM desktop references (`crm_desktop`)

The `crm_desktop*.py` modules independently implement CRM Suite 1.0.0 and
BMA-CRM 2.2.4 saved-study interchange, explicit-date patient conduct, cohort
replay, simulation, and captured-input reports using independent Python
integration and sampling. Externally supplied original installers and binaries
are inspected and probed only locally for bounded control-rule reference
verification; no original executable, library, installer, or embedded script is
distributed. Existing upstream restrictions and repository notices remain
unchanged. See `research/crm-guide-scope-2026-10-12.md` and
`research/crm-desktop-conduct-2026-10-12.md`.

## BLESS published-table provenance (`bless`)

The `bless.py` module independently implements the four published malignant
pleural effusion survival models on the exact seven-day grid transcribed from
the 47-page supplement (PDF pages 15–19) of Molina et al., *Chest* (2021),
DOI `10.1016/j.chest.2021.03.059`. Only factual numeric parameters audited in
`research/bless-published-parameters-audit.json` are encoded; neither the
original article nor its supplement PDF is redistributed, and no upstream terms
are altered. See `research/bless-published-recovery-2026-10-12.md`.

## ComPAS published-hierarchy provenance (`compas`)

The `compas.py` module independently implements the five-model hierarchical
Bayesian borrowing core described in the PNOC022 v3.0 trial protocol (January
26, 2023, pp. 83–95; originally Tang, Shen, and Yuan, DOI `10.1002/sim.8026`).
Factual specification parameters are recorded in
`research/compas-pnoc022-specification-2026-10-12.json`. Neither the protocol
PDF nor any proprietary application asset is redistributed, and no license grant
is implied beyond the repository's existing notices. See
`research/compas-published-core-2026-10-12.md`.

## rBOP2 Figshare supplement provenance (`rbop2`)

The `rbop2*.py` modules independently implement the two-arm Bayesian Optimal
Phase II (`rBOP2`) binary and paired-endpoint designs from Zhao, Yang, Lee,
Wang, and Yuan (2022), *Statistics in Biopharmaceutical Research* 14:423–432
(DOI `10.1080/19466315.2022.2050290`). Source verification consulted the
official Taylor & Francis Figshare supplementary archive
(DOI `10.6084/m9.figshare.19329384`, containing `SupplementaryMaterials.pdf` and
`rBOP2_v1.1.1.0.zip`) stored locally under the gitignored `research/raw/`
directory. No original R, C++, R Markdown, or PDF files from the archive are
redistributed; independent base-R references (`tools/reference_rbop2_recovered.R`)
validate the Python implementation. See `docs/rbop2-binary-source.md`.

## PMC NCBI E-utilities full-text JATS XML provenance

Mathematical equations and section-level methodological checks for BMA-CRM
skeleton calibration (`PMC5026535`, Pan & Yuan 2017, DOI `10.1002/sim.6941`),
BFMonitor Morita ESS calibration (`PMC9308506`, Zhou, Lin, & Lee 2021, DOI
`10.1002/pst.2139`), U-BOIN delayed-efficacy and immune-admissibility modeling
(`PMC7927960`, Zhou, Lee, & Yuan 2019), and TITE-BOIN12 (`PMC9199061`, Zhou et
al. 2022) were verified against full-text JATS XML articles retrieved locally via
NCBI E-utilities. No article XML, figures, or copyrighted prose is redistributed;
all Python implementations are independently authored from the published
mathematical specifications, and existing repository license notices remain
unchanged.

## v0.2.0 native archive and Wine reference verification (December 2026)

Five additional official MD Anderson desktop distributions were audited locally
from the gitignored `research/raw/` directory (with bounded Wine reference
execution under `scottyhardy/docker-wine:latest`, `linux/amd64`,
`WINEARCH=win32` where noted) to verify previously undocumented native
contracts:

- **`CiBolus` v1.1 (`CIBOLUS_V1.1.zip`)**: SHA-256
  `fc6d32fd68f96e5d73d0ae6ac9079c93d3497203a5ae2a34a838dc44cb63e225`. Live
  `CiBolus.exe` v1.1 runs and binary inspection verified the no-response-only
  `beta4` term, 3-decimal manuscript prior, desktop text bundle parsers,
  `safe`/`legacy_1_1` selector profiles, and exact v1.1 scope in `cibolus.py`,
  `cibolus_decision.py`, `cibolus_study.py`, and
  `tests/fixtures/cibolus-native-reference.json`.
- **`BCSTTE` v1.0 (`BCSTTE_V1.0.exe`)**: SHA-256
  `fe11b7f0d1247ffa60b88b63bb2f0bc7134ec7628ce323a92be1a5feea471279`. Live
  `BCSTTE.exe` v1.0 runs verified the right-censored randomized CDF diagnostic,
  seven-family MLE/Laplace posterior, `Beta(5, 5)` fallback perturbations,
  fixed-quantile Rychlik bound, and BIC/DIC definitions in `bcstte_native.py`,
  `bayesian_chi_square.py`, and `tests/fixtures/bcstte-native-reference.json`.
- **`PerfectMatch` v2.1 (`PerfectMatchv2.1.zip`)**: SHA-256
  `e688fce76c0a9b938aa3d6041f3e27e0d15e141742d3542e15cd1e6d19218b91`. Binary and
  schema inspection of `PerfectMatch.exe` v2.1, `Help.pdf`, and bundled `Data/`
  schemas verified the 82-parameter energy files, probe-tab/gene-info/text-CEL
  parsers, `.pdn` QC definitions, `PDNN.log` fitness, and §1.3 fold-change
  formula in `perfectmatch_files.py` and
  `tests/fixtures/perfectmatch-v21-reference.json`.
- **`U2OET` v1.8 (`U2OET_V1.8.zip`)**: SHA-256
  `b40a200f9e93aadbf8b247251a7e548ed6f8fb59a6157a7bafcd819a3c11ec9c`. Live
  `U2OET.exe` v1.8 Wine runs verified native prior-vector coordinate orderings
  across all four model types, split-cohort state replay, `MakeFinalDecision`
  eligibility, `safe`/`legacy_1_8` acceptability profiles, and section 4.3
  histogram conventions in `u2oet_desktop_study.py`, `u2oet_patients.py`,
  `u2oet_simulation.py`, `u2oet_report.py`, and
  `tests/fixtures/u2oet-native-reference.json`.
- **`bCRM` v1.1.3 (`bCRM_V1.1.3.zip`)**: archive SHA-256
  `a05cb3358711d85a59baf7924ae339f76d782697938e09493e0134adbee8af55`
  (`bCRMmodel.exe` v0.1.4 SHA-256 `91b2f3676290d42f...`). Live Wine runs
  verified the averaged-dose bivariate `Beta1`/`Beta2` model, `Psi`/`s.d.Psi`
  summary, empirical extreme-dose futility rule, native extreme-dose allocation
  probability, two-stage MTD→MED controller, and post-trial 4PL Hill MLE/MH
  workflow in `bcrm_bivariate.py` and
  `tests/fixtures/bcrm-native-reference.json`.

No original archive, installer, executable, DLL, manual, or bundled data file
is redistributed by this package. All Python implementations and synthetic
numerical verification fixtures are independently authored, and no existing
upstream license terms or redistribution restrictions are altered.

## 2026-12-16 live MD Anderson Shiny application probes

Seven live MD Anderson Biostatistics Shiny web applications were probed on
December 16, 2026 to verify behavioral contracts, parameter bounds, and
numerical outputs against independently authored Python implementations:

- **`BOINComb` V2.6.4.0** (`Guide.pdf` Remarks 2/3/5, `Safety.pdf`): 3+3 run-in
  at `target=0.25`, accelerated titration escalation caps and second-grade-2
  stopping, and `bound_mtd` selection (`boin_combination.py`,
  `boin_combination_simulation.py`, `boin_combination_report.py`).
- **`BOIN12` V2.2.0.0** (PID 1048): 3+3 run-in at `toxicity_limit=0.25`
  (`Simulation` rule verified quantitatively; `Trial Conduct` UI quirk
  documented) (`boin12.py`, `boin12_two_stage.py`, `boin12_report.py`).
- **`iBOIN` V1.6.3.0** (PID 1040): `Select MTD` `Beta(..., 0.05)` borrowing,
  inverse-posterior-variance PAVA weights, BOIN tie-breaking, `robust_prior`
  invariance, and `boundMTD` filtering (`iboin_final.py`, `iboin_simulation.py`,
  `iboin_report.py`).
- **`TITE-BOIN12` V1.4.3.0** (PID 1062): Day-315 Table 2 decision agreement
  with Python AL, marginal toxicity/efficacy checks, and `Trial Conduct`
  `pending_imputation="unconditional"` desirability convention (`tite_boin12.py`).
- **`MERIT` V1.1.3.0** (PID 1126): `math.ceil(n * fraction)` fractional
  interim-look rounding and sample-size-weighted PAVA pooling across unequal or
  early-stopped arms (`merit_interims.py`, `merit_trial.py`).
- **`1+2+3` V1.1.0.0** (PID 1188): `Beta(1, 1)` efficacy prior, `n=3` minimum
  admissibility count across generalized `1+a+b` schedules, `c_E in [0.7, 0.99]`,
  and zero within-cohort staggering (`rare_disease_123.py`,
  `rare_disease_123_report.py`).
- **`BARPO` V2.0.3.0**: live interface confirmation recorded while DBCD
  desired-target vector construction remains unexposed server logic (entry #130
  remains partial).

No upstream Shiny server code, R scripts, HTML/Word report templates, or UI
assets are copied or redistributed. All existing repository license terms and
third-party notices remain unchanged.
