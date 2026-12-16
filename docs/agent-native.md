# Agent-Native Research Interface

`mdanderson-stats` ships a zero-dependency agent-native interface spanning a structured CLI (`mda-stats`), a pure-stdlib Model Context Protocol (MCP) stdio server, a typed registry of 22 executable statistical workflows, Lean 4 formal-proof traceability (6 modules, 103 theorems), and SHA-256-verified reproducible research bundles.

This guide covers how AI research agents and human biostatisticians discover methods, audit limitations, execute calculations, verify formal invariants, and archive tamper-evident results.

---

## 1. CLI Quickstart

Install the package (Python 3.12+):

```sh
uv sync --locked --group dev --extra plot
# or: python -m pip install .
```

### Catalog discovery

Search across all 138 entries in the MD Anderson biostatistics software catalog (append `--json` to any subcommand for machine-readable output):

```sh
mda-stats catalog search "BOIN"
mda-stats catalog search "Phase II" --status implemented --kind online --limit 10
mda-stats catalog show 150 --json
```

### Executable workflows

Inspect all 22 registered workflows, retrieve strict JSON Schema Draft 2020-12 definitions, and execute calculations with inline `--params` or `--params-file`:

```sh
mda-stats workflows list
mda-stats workflows list --category phase1_dose_finding
mda-stats workflows schema boin_boundaries
mda-stats workflows run boin_boundaries --params '{"target": 0.3, "max_patients": 30}'
mda-stats workflows run bfmonitor_calibrate \
  --params '{"null_rate": 0.2, "mode": 0.4, "target_ess": 5.0, "rounding": "nearest_0.01"}' \
  --json
```

### Reproducible research bundles

Execute a workflow into a self-contained, atomically written, SHA-256-verified bundle directory, then verify and inspect it:

```sh
mda-stats bundle create boin_boundaries \
  --params '{"target": 0.3, "max_patients": 30}' \
  --output ./bundles/phase1-boin \
  --title "Phase I BOIN target 0.30" \
  --notes "Protocol draft boundary table"

mda-stats bundle verify ./bundles/phase1-boin
mda-stats bundle inspect ./bundles/phase1-boin --json
```

### Lean 4 formal proofs

List formally verified mathematical invariants checked in `lean/MDAndersonStats/` (`Core`, `BOIN`, `Isotonic`, `RBOP2`, `CondiS`, `ConjugateESS`):

```sh
mda-stats formal list
mda-stats formal list --module BOIN
```

---

## 2. MCP Server Setup (`mda-stats mcp`)

`mdanderson_stats.agent.mcp_server` implements a zero-dependency JSON-RPC 2.0 MCP server (`protocolVersion: "2024-11-05"`) over stdio. It automatically detects and responds using either newline-delimited JSON-RPC (standard modern MCP stdio) or `Content-Length` framing, and never writes non-protocol text to `stdout`.

Start the server directly:

```sh
mda-stats mcp
# or via module entrypoint:
python -m mdanderson_stats.agent.mcp_server
```

### MCP Client Configuration

Add this snippet to your MCP client configuration (Claude Desktop, Cursor, Antigravity, Codex, or any MCP-compatible host):

```json
{
  "mcpServers": {
    "mdanderson-stats": {
      "command": "mda-stats",
      "args": ["mcp"]
    }
  }
}
```

If running from a local source checkout with `uv`:

```json
{
  "mcpServers": {
    "mdanderson-stats": {
      "command": "uv",
      "args": ["--directory", "/path/to/mdanderson-stats", "run", "mda-stats", "mcp"]
    }
  }
}
```

### Exposed MCP Capabilities

#### Tools (9)

| Tool | Purpose |
| --- | --- |
| `search_catalog` | Search the 138-entry catalog by keyword, `status`, `kind`, and `limit` |
| `get_software_entry` | Inspect full metadata, `implemented_features`, `validation`, linked workflows, and formal proofs for a catalog ID |
| `list_workflows` | List registered executable statistical workflows (optional `category` filter) |
| `get_workflow_schema` | Retrieve JSON Schema Draft 2020-12 inputs, defaults, citations, and caveats |
| `run_workflow` | Validate parameters against schema, run the workflow, and return structured JSON outputs |
| `create_research_bundle` | Run a workflow and atomically archive inputs, outputs, optional HTML report, and SHA-256 digests |
| `verify_research_bundle` | Recompute and verify SHA-256 digests, byte sizes, and manifest integrity on disk |
| `inspect_research_bundle` | Read a saved bundle's manifest, inputs, results, and integrity metadata |
| `list_formal_proofs` | Enumerate Lean 4 formally verified modules and theorems |

#### Resources & Templates

- `mdanderson://catalog` — JSON summary of all 138 catalog entries
- `mdanderson://workflows` — Full JSON schemas for all 22 executable workflows
- `mdanderson://formal-proofs` — Lean 4 formal verification manifest
- `mdanderson://software/{id}` — Dynamic lookup for any catalog entry by numeric ID (e.g. `mdanderson://software/150`)

#### Guided Prompts (4)

- `design_phase1_trial` — Phase I BOIN / Keyboard / BMA-CRM / TITE-BOIN design and caveat audit
- `design_phase2_trial` — Phase II Simon2S / BFMonitor / rBOP2 / MERIT calibration and exact OC check
- `audit_software_limitations` — Pre-citation check of catalog status, validation scope, and limits
- `reproducible_analysis_bundle` — End-to-end bundle creation, SHA-256 verification, and inspection

---

## 3. Reproducible Research Bundles & SHA-256 Verification

Every `create_research_bundle(...)` call atomically writes a self-contained directory containing canonical JSON inputs, structured numerical outputs, optional HTML protocol reports, environment/provenance metadata, linked Lean 4 formal proof references, and cryptographic SHA-256 checksums for every recorded file.

Bundle directory layout:

```text
<bundle_dir>/
├── manifest.json   # Schema metadata, timestamp, workflow, catalog IDs, environment, formal proofs, file SHA-256 + byte-size map
├── input.json      # Canonical validated workflow parameters
├── result.json     # Structured workflow outputs, caveats, and literature citations
└── report.html     # Optional HTML protocol/diagnostic report (written when workflow returns HTML)
```

Verify a bundle at any time before quoting numbers in a protocol, manuscript, or review:

```python
from mdanderson_stats.agent.bundles import (
    create_research_bundle,
    inspect_research_bundle,
    verify_research_bundle,
)

created = create_research_bundle(
    "boin_boundaries",
    {"target": 0.3, "max_patients": 30},
    "./bundles/phase1-boin",
    title="Phase I BOIN design",
)
verification = verify_research_bundle("./bundles/phase1-boin")
assert verification["valid"] is True
summary = inspect_research_bundle("./bundles/phase1-boin")
```

Any post-hoc modification, truncation, unexpected extra file, or missing artifact file causes `verify_research_bundle` to report `valid: False` with explicit file-level mismatch diagnostics.

---

## 4. Scientific-Integrity Conventions for AI Research Agents

AI agents operating on `mdanderson-stats` should enforce four strict rules:

1. **Audit catalog `status` and caveats before citing an application.**
   Call `get_software_entry(id)` (or read `mdanderson://software/{id}`) and report whether the software is `implemented`, `partial`, or `pending`. Remember that `implemented` means a validated Python workflow for the recovered specification—not identical Windows GUI bytes or legacy random streams—and `partial` entries explicitly document open native contracts (for example, TITE-BOIN native evaluation labels or BFMonitor live Shiny rounding conventions).
2. **Never guess or synthesize blocked upstream models.**
   If a catalog entry is `pending` or a requested sub-feature is an open limitation in `validation` / docs, report the gap transparently instead of inventing formulas or undocumented defaults.
3. **Verify schemas and record explicit seeds.**
   Always call `get_workflow_schema` before `run_workflow`. For any simulation-based workflow, specify an explicit integer `seed` and preserve it inside a research bundle so results can be replayed bit-for-bit under the recorded package revision.
4. **Cite Lean 4 formally verified invariants accurately.**
   Query `list_formal_proofs` (or `mdanderson://formal-proofs`) to distinguish mathematical properties that are machine-checked in Lean 4 (zero `sorry`, zero custom axioms across `Core`, `BOIN`, `Isotonic`, `RBOP2`, `CondiS`, and `ConjugateESS`) from numerical/reference validations checked via `pytest` against independent R/native fixtures.
