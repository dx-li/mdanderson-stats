---
name: mdanderson-stats
description: Discover MD Anderson biostatistics software catalog methods, audit implementation status and caveats, execute typed Phase I/II/biostatistics workflows, inspect Lean 4 formal proofs, and create SHA-256-verified reproducible research bundles via CLI, Python API, or MCP.
---

# MD Anderson Biostatistics Agent Skill (`mdanderson-stats`)

Use this skill when designing clinical trials, running biostatistical analyses, auditing MD Anderson software catalog coverage, citing formally verified mathematical invariants, or archiving reproducible statistical outputs with `mdanderson-stats`.

## Core Workflow

Always follow this five-step scientific discipline:

1. **Discover methods in the catalog.**
   - Use MCP `search_catalog` / `get_software_entry` (or CLI `mda-stats catalog search` / `mda-stats catalog show <id>`, or resource `mdanderson://software/{id}`).
   - Identify candidate methods across the 138 desktop and online catalog entries.

2. **Audit implementation status and caveats before running or citing.**
   - Inspect `status` (`implemented`, `partial`, `pending`), `implemented_features`, and `validation`.
   - Explicitly surface documented limitations and open native-compatibility caveats (e.g., `implemented` means a validated Python workflow for the recovered specification, not identical native binary bytes or legacy RNG streams).
   - **Never** invent formulas, guess undocumented defaults, or fabricate results for `pending` entries or blocked upstream native contracts. State clearly what is supported and what remains open.

3. **Inspect typed schemas before executing workflows.**
   - Call `list_workflows` and `get_workflow_schema(name)` (or `mda-stats workflows list` / `mda-stats workflows schema <name>`) to confirm exact JSON Schema Draft 2020-12 parameter names, types, bounds, and defaults across all 22 workflows.
   - Execute via `run_workflow(name, params)` (or `mda-stats workflows run <name> --params '...'`).
   - Always pass an explicit integer `seed` for any stochastic/Monte Carlo workflow.

4. **Check Lean 4 formally verified invariants.**
   - Call `list_formal_proofs` (or read `mdanderson://formal-proofs` / run `mda-stats formal list`) to identify machine-checked theorems in `lean/MDAndersonStats/` (`Core`, `BOIN`, `Isotonic`, `RBOP2`, `CondiS`, `ConjugateESS` — zero `sorry`, zero custom axioms).
   - Distinguish formally verified mathematical invariants from numerical test validations (`pytest` / independent base-R references).

5. **Archive reproducible SHA-256 research bundles.**
   - For any decision-grade design, protocol table, or report, run `create_research_bundle(workflow, params, output_dir, title=..., notes=...)` (or `mda-stats bundle create <workflow> --params '...' --output <dir>`).
   - Immediately call `verify_research_bundle(output_dir)` (or `mda-stats bundle verify <dir>`) and confirm `valid: true` before citing the outputs.
   - Use `inspect_research_bundle(output_dir)` (or `mda-stats bundle inspect <dir>`) to review `manifest.json`, `input.json`, `result.json`, and any generated `report.html`.

## MCP Server Quick Reference

Start the zero-dependency stdio MCP server with `mda-stats mcp` (or `python -m mdanderson_stats.agent.mcp_server`).

- **Tools**: `search_catalog`, `get_software_entry`, `list_workflows`, `get_workflow_schema`, `run_workflow`, `create_research_bundle`, `verify_research_bundle`, `inspect_research_bundle`, `list_formal_proofs`.
- **Resources**: `mdanderson://catalog`, `mdanderson://workflows`, `mdanderson://formal-proofs`, `mdanderson://software/{id}`.
- **Guided Prompts**: `design_phase1_trial`, `design_phase2_trial`, `audit_software_limitations`, `reproducible_analysis_bundle`.

## Domain Quick-Routing

- **Phase I dose-finding (`phase1_dose_finding`, `combination_dose_finding`, `phase1_2_dose_finding`)**: Audit and compare BOIN (`boin_boundaries`, `boin_simulate`), TITE-BOIN (`tite_boin_simulate`), Keyboard (`keyboard_boundaries`, `keyboard_combination_report`), BMA-CRM (`bmacrm_calibrate`), BOIN12 (`boin12_design`), and U-BOIN (`uboin_report`).
- **Phase II efficacy/safety monitoring (`phase2_monitoring`, `phase2_dose_optimization`)**: Audit and compare Simon2S (`simon_two_stage`), BFMonitor (`bfmonitor_calibrate`, `bfmonitor_report`), rBOP2 (entry `150`, `rbop2_binary_calibrate`, `rbop2_paired_design`), and MERIT (`merit_design`).
- **Survival, sample size, ESS, synergy, and GOF (`survival_analysis`, `sample_size`, `prior_elicitation`, `drug_combination_synergy`, `goodness_of_fit`)**: Inspect `condis_study`, `survival_sample_size`, `survival_contour_study`, `binary_sample_size`, `bayes_ess`, `synergy_interaction_index`, and `bcstte_compare`.
