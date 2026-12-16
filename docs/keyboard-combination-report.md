# KeyboardComb protocol and simulation report

`keyboard_combination_report` builds a bounded, reproducible Python protocol,
operating-characteristic, conduct, and final MTD selection report for
[KeyboardComb](https://biostatistics.mdanderson.org/shinyapps/KeyboardComb/)
(catalog entry 121, live app V1.2.3.0). It validates every design setting,
scenario matrix, optional conduct/selection snapshot, and workload bound before
creating a random-number generator or running any simulation.

## Workflow coverage

The report workflow covers all four calculation tabs of the live KeyboardComb
V1.2.3.0 application plus saved static JSON/HTML protocol export:

1. **Trial Setting & Decision Boundary Table**: captures `KeyboardCombDesign`
   parameters (`target`, `margin_left`, `margin_right`, `cutoff_eli`,
   `extra_safe`, `safety_offset`, `early_stop_patients`, `movement_algorithm`),
   grid dimensions (`drug_a_doses` × `drug_b_doses`, with
   `2 <= drug_a_doses <= drug_b_doses <= 20`), cohort plan (`cohort_size`,
   `cohorts`, `start_dose`), and computes the complete integer boundary table
   from `1` through `cohort_size * cohorts`.
2. **Simulation Operating Characteristics**: runs `simulate_keyboard_combination`
   serially across 1 to 20 named 2D true toxicity scenarios using one explicitly
   seeded NumPy generator (`np.random.default_rng(seed)`). For each scenario, it
   records the full selection probability and binomial MCSE matrices (with
   `(0, 0)` representing no selected MTD), target-key selection probability and
   MCSE, mean patient and DLT count matrices, mean total patients and DLTs, and
   stop-reason frequencies (`max_cohorts`, `stop_safety`, `stop_precision`).
   Passing `movement_algorithm` supports both the audited live-app / CRAN
   `Keyboard 0.1.3` `key1` algorithm and the published Pan et al. (2020)
   `key2`–`key4` variants.
3. **Get Next Dose (Conduct Snapshot)**: when supplied via
   `KeyboardCombConductInput` (or run standalone via
   `keyboard_combination_conduct_snapshot`), captures interim `patients`,
   `toxicities`, optional prior `eliminated` mask, one-based `current_dose`, and
   an explicit conduct `seed`, then records the recommended `action`,
   `next_dose`, rectangular-closed `eliminated` mask, posterior overdose
   probabilities, and (`key2`–`key4`) candidate doses and probabilities. The
   conduct seed is independent of the simulation RNG stream.
4. **Select MTD (Final Selection Snapshot)**: when supplied via
   `KeyboardCombSelectionInput` (or run standalone via
   `keyboard_combination_selection_snapshot`), captures final `patients`,
   `toxicities`, and optional prior `eliminated` mask, then records the selected
   combination (or `None` when no admissible treated dose exists), cross-closed
   `eliminated` mask, bivariate isotonic toxicity estimates (`None` / `null` for
   untreated cells), reporting overdose probabilities (`None` / `null` for
   eliminated cells), and safety overdose probabilities.

## Quick example

```python
import numpy as np
from mdanderson_stats.keyboard_combination import KeyboardCombDesign
from mdanderson_stats.keyboard_combination_report import (
    KeyboardCombConductInput,
    KeyboardCombProtocolReport,
    KeyboardCombReportScenario,
    KeyboardCombSelectionInput,
    keyboard_combination_report,
)

design = KeyboardCombDesign(target=0.3, extra_safe=True, early_stop_patients=12)
scenarios = (
    KeyboardCombReportScenario(
        label="MTD at (2, 2)",
        true_toxicity=[[0.05, 0.12, 0.20], [0.10, 0.30, 0.45]],
    ),
    KeyboardCombReportScenario(
        label="Overly toxic high doses",
        true_toxicity=[[0.15, 0.30, 0.50], [0.35, 0.55, 0.75]],
    ),
)
conduct = KeyboardCombConductInput(
    patients=np.array([[3, 3, 0], [0, 0, 0]]),
    toxicities=np.array([[0, 0, 0], [0, 0, 0]]),
    current_dose=(1, 2),
    seed=6,
)
selection = KeyboardCombSelectionInput(
    patients=np.array([[3, 6, 3], [3, 9, 0]]),
    toxicities=np.array([[0, 1, 2], [0, 3, 0]]),
)

report = keyboard_combination_report(
    design,
    scenarios,
    cohort_size=3,
    cohorts=6,
    start_dose=(1, 1),
    trials=200,
    seed=2026,
    conduct=conduct,
    selection=selection,
)
report.write_json("keyboard-combination-report.json")
report.write_html("keyboard-combination-report.html")
reopened = KeyboardCombProtocolReport.read_json("keyboard-combination-report.json")
assert reopened == report
```

## Bounds, immutability, and serialization

- **Pre-RNG workload limits**: at most 20 scenarios, 2–20 dose levels per drug
  with `drug_a_doses <= drug_b_doses`, at most 150 planned patients
  (`cohort_size * cohorts <= 150`, matching `KeyboardCombDesign.boundary_table`),
  at most 1,000,000 `trials * drug_a_doses * drug_b_doses` cells per scenario,
  and at most 2,000,000 aggregate simulated patient replications
  (`len(scenarios) * trials * cohort_size * cohorts`). Conduct and selection
  matrices allow up to 200 total patients.
- **Owned immutable snapshots**: input dataclasses copy and freeze all caller
  arrays (`writeable = False`) and store immutable tuple representations so
  later mutation of caller arrays cannot alter the report.
- **Versioned JSON**: `to_json()` / `from_json()` / `write_json()` /
  `read_json()` use schema `"mdanderson-stats.keyboard-combination-report"`,
  version `1`, strict RFC 8259 JSON (`allow_nan=False`, rejecting duplicate keys
  and `NaN`/`Infinity`), and verify reconstructed design boundaries on load.
- **Self-contained HTML and atomic writes**: `to_html()` escapes all user labels
  and titles with `html.escape` and emits offline UTF-8 HTML with no external
  assets. Both `write_json()` and `write_html()` write to a same-directory
  temporary file, `fsync`, and atomically swap with `os.replace`.

## Documented limits

Live app V1.2.3.0 (`Keyboard 0.1.3` `key1`) and the published Pan et al. (2020)
`key2`–`key4` movement algorithms are covered by this workflow. The following
items remain explicit documented limits:

- **Paper-only `key5`**: Section 3 of Pan et al. (2020) defines `key5` with a
  self-contradictory rule—its text says to randomize among two candidates while
  its diagonal candidate set (`AE2` / `AD2`) contains three combinations. It is
  intentionally not implemented.
- **Section 4.1 random-matrix scenario generator**: Step 3 of Pan et al. (2020)
  specifies drawing the upper toxicity bound `p_max` from a Beta distribution
  with mean $\mu = 1 - \exp(-(J \times K)/8)$ and variance $\mu(1 - \mu)$. No
  proper Beta distribution attains variance $\mu(1 - \mu)$ (which requires
  $\alpha + \beta = 0$, a degenerate Bernoulli limit), so the paper's generator
  cannot be reproduced without inventing an unstated variance parameter.
- **Native Word (`.docx`) protocol templates**: this module emits versioned JSON
  and self-contained UTF-8 HTML protocol reports rather than reproducing the
  Shiny application's downloadable `.docx` or dynamic R Markdown templates.
- **Native R RNG stream identity**: Python uses `numpy.random.default_rng`
  serially across scenarios (and an explicit separate seed for `Get Next Dose`).
  Reproducibility is exact within Python; bitwise parity with R's RNG or the
  CRAN package's per-call `set.seed(1)` / fixed `set.seed(6)` is not claimed.

See [docs/keyboard-combination.md](keyboard-combination.md) and
[docs/keyboard-combination-source.md](keyboard-combination-source.md) for the
underlying statistical rules and source audit.
