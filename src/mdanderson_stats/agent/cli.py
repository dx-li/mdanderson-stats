"""Structured zero-dependency CLI for mdanderson-stats agent workflows and bundles."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from .bundles import create_research_bundle, inspect_research_bundle, verify_research_bundle
from .registry import (
    get_software_entry,
    get_workflow_schema,
    list_formal_proofs,
    list_workflows,
    run_workflow,
    search_catalog,
)

__all__ = ["build_parser", "main"]


def _print_json(payload: Any) -> None:
    print(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False))


def _load_params(params_json: str | None, params_file: str | None) -> dict[str, Any]:
    if params_json is not None and params_file is not None:
        raise ValueError("Specify at most one of --params or --params-file")
    if params_file is not None:
        raw_text = Path(params_file).read_text(encoding="utf-8")
    elif params_json is not None:
        raw_text = params_json
    else:
        return {}
    parsed = json.loads(raw_text)
    if not isinstance(parsed, dict):
        raise ValueError("Workflow parameters must decode to a JSON object")
    return parsed


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mdanderson-stats",
        description=(
            "MD Anderson biostatistics catalog, executable workflows, reproducible research "
            "bundles, formal proofs, and MCP stdio server."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # --- catalog -----------------------------------------------------------
    p_cat = sub.add_parser("catalog", help="Browse and search the MD Anderson software catalog.")
    cat_sub = p_cat.add_subparsers(dest="catalog_cmd", required=True)

    p_cat_list = cat_sub.add_parser("list", help="List software catalog entries.")
    p_cat_list.add_argument("--status", choices=["implemented", "partial", "pending"], default=None)
    p_cat_list.add_argument("--kind", choices=["desktop", "online"], default=None)
    p_cat_list.add_argument("--limit", type=int, default=20)
    p_cat_list.add_argument("--json", action="store_true", dest="as_json")

    p_cat_search = cat_sub.add_parser("search", help="Search software catalog entries by keyword.")
    p_cat_search.add_argument("query", help="Search query string.")
    p_cat_search.add_argument(
        "--status", choices=["implemented", "partial", "pending"], default=None
    )
    p_cat_search.add_argument("--kind", choices=["desktop", "online"], default=None)
    p_cat_search.add_argument("--limit", type=int, default=20)
    p_cat_search.add_argument("--json", action="store_true", dest="as_json")

    p_cat_show = cat_sub.add_parser("show", help="Show full details for one catalog entry.")
    p_cat_show.add_argument("entry_id", type=int, help="Numeric software catalog entry ID.")
    p_cat_show.add_argument("--json", action="store_true", dest="as_json")

    # --- workflows ---------------------------------------------------------
    p_wf = sub.add_parser("workflows", help="Discover, inspect, and execute statistical workflows.")
    wf_sub = p_wf.add_subparsers(dest="workflows_cmd", required=True)

    p_wf_list = wf_sub.add_parser("list", help="List executable workflows.")
    p_wf_list.add_argument("--category", default=None, help="Filter by workflow category.")
    p_wf_list.add_argument("--json", action="store_true", dest="as_json")

    p_wf_schema = wf_sub.add_parser("schema", help="Display JSON Schema for a workflow.")
    p_wf_schema.add_argument("name", help="Registered workflow name.")
    p_wf_schema.add_argument("--json", action="store_true", dest="as_json")

    p_wf_run = wf_sub.add_parser("run", help="Execute a statistical workflow.")
    p_wf_run.add_argument("name", help="Registered workflow name.")
    wf_param_grp = p_wf_run.add_mutually_exclusive_group()
    wf_param_grp.add_argument("--params", default=None, help="JSON object of workflow parameters.")
    wf_param_grp.add_argument(
        "--params-file", default=None, help="Path to JSON file containing workflow parameters."
    )
    p_wf_run.add_argument("--json", action="store_true", dest="as_json")

    # --- bundle ------------------------------------------------------------
    p_bun = sub.add_parser("bundle", help="Create, verify, and inspect research artifact bundles.")
    bun_sub = p_bun.add_subparsers(dest="bundle_cmd", required=True)

    p_bun_create = bun_sub.add_parser("create", help="Run a workflow and write a verified bundle.")
    p_bun_create.add_argument("workflow", help="Registered workflow name.")
    p_bun_create.add_argument("--output", required=True, help="Output directory for the bundle.")
    bun_param_grp = p_bun_create.add_mutually_exclusive_group()
    bun_param_grp.add_argument("--params", default=None, help="JSON object of workflow parameters.")
    bun_param_grp.add_argument(
        "--params-file", default=None, help="Path to JSON file containing workflow parameters."
    )
    p_bun_create.add_argument("--title", default=None, help="Optional bundle title.")
    p_bun_create.add_argument("--notes", default=None, help="Optional bundle notes.")
    p_bun_create.add_argument("--json", action="store_true", dest="as_json")

    p_bun_verify = bun_sub.add_parser("verify", help="Verify SHA-256 integrity of a bundle.")
    p_bun_verify.add_argument("dir", help="Path to bundle directory.")
    p_bun_verify.add_argument("--json", action="store_true", dest="as_json")

    p_bun_inspect = bun_sub.add_parser("inspect", help="Inspect bundle manifest and summaries.")
    p_bun_inspect.add_argument("dir", help="Path to bundle directory.")
    p_bun_inspect.add_argument("--json", action="store_true", dest="as_json")

    # --- formal ------------------------------------------------------------
    p_for = sub.add_parser("formal", help="Inspect Lean 4 formal verification traceability.")
    for_sub = p_for.add_subparsers(dest="formal_cmd", required=True)

    p_for_list = for_sub.add_parser("list", help="List verified Lean 4 proof modules and theorems.")
    p_for_list.add_argument("--module", default=None, help="Filter by Lean module name.")
    p_for_list.add_argument("--json", action="store_true", dest="as_json")

    # --- mcp ---------------------------------------------------------------
    sub.add_parser("mcp", help="Run the Model Context Protocol (MCP) stdio server.")

    return parser


def build_parser() -> argparse.ArgumentParser:
    """Return the configured top-level CLI argument parser."""
    return _build_parser()


def _handle_catalog(args: argparse.Namespace) -> int:
    if args.catalog_cmd == "list":
        entries = search_catalog("", status=args.status, kind=args.kind, limit=args.limit)
        if args.as_json:
            _print_json(entries)
        else:
            for e in entries:
                print(f"#{e['id']:>3}  [{e['status']:<11} | {e['kind']:<7}]  {e['name']}")
        return 0

    if args.catalog_cmd == "search":
        entries = search_catalog(args.query, status=args.status, kind=args.kind, limit=args.limit)
        if args.as_json:
            _print_json(entries)
        else:
            if not entries:
                print("No matching catalog entries.")
            for e in entries:
                print(f"#{e['id']:>3}  [{e['status']:<11} | {e['kind']:<7}]  {e['name']}")
        return 0

    if args.catalog_cmd == "show":
        entry = get_software_entry(args.entry_id)
        if args.as_json:
            _print_json(entry)
        else:
            print(f"#{entry['id']}: {entry['name']} ({entry['kind']}, {entry['status']})")
            if entry.get("workflows"):
                print(f"  Workflows: {', '.join(entry['workflows'])}")
            if entry.get("formal_proofs"):
                mods = ", ".join(p["module"] for p in entry["formal_proofs"])
                print(f"  Formal proofs: {mods}")
            if entry.get("detail_url"):
                print(f"  Detail URL: {entry['detail_url']}")
            for feat in entry.get("implemented_features") or ():
                print(f"  - {feat}")
        return 0

    return 2


def _handle_workflows(args: argparse.Namespace) -> int:
    if args.workflows_cmd == "list":
        wfs = list_workflows(category=args.category)
        if args.as_json:
            _print_json(wfs)
        else:
            if not wfs:
                print("No matching workflows.")
            for w in wfs:
                cids = ",".join(f"#{c}" for c in w["catalog_ids"])
                html_tag = " [HTML]" if w["returns_html"] else ""
                print(f"{w['name']:<32} ({w['category']}, {cids}){html_tag} — {w['title']}")
        return 0

    if args.workflows_cmd == "schema":
        spec = get_workflow_schema(args.name)
        if args.as_json:
            _print_json(spec)
        else:
            print(f"{spec['name']}: {spec['title']}")
            print(f"Category: {spec['category']} | Catalog IDs: {spec['catalog_ids']}")
            print(f"Description: {spec['description']}")
            print("Input Schema:")
            _print_json(spec["input_schema"])
        return 0

    if args.workflows_cmd == "run":
        params = _load_params(args.params, args.params_file)
        result = run_workflow(args.name, params)
        if args.as_json:
            _print_json(result)
        else:
            print(f"Workflow: {result['workflow']} (catalog IDs: {result['catalog_ids']})")
            if "html" in result:
                print(f"HTML report generated ({len(result['html'])} chars)")
            summary = {k: v for k, v in result.items() if k != "html"}
            _print_json(summary)
        return 0

    return 2


def _handle_bundle(args: argparse.Namespace) -> int:
    if args.bundle_cmd == "create":
        params = _load_params(args.params, args.params_file)
        manifest = create_research_bundle(
            args.workflow,
            params,
            args.output,
            title=args.title,
            notes=args.notes,
        )
        if args.as_json:
            _print_json(manifest)
        else:
            print(f"Created research bundle at {manifest['bundle_dir']}")
            print(f"  Workflow: {manifest['workflow']} (catalog IDs: {manifest['catalog_ids']})")
            for fname, meta in manifest["files"].items():
                print(f"  - {fname}: {meta['bytes']} bytes, sha256={meta['sha256'][:16]}...")
        return 0

    if args.bundle_cmd == "verify":
        report = verify_research_bundle(args.dir)
        if args.as_json:
            _print_json(report)
        else:
            status = "VALID" if report["valid"] else "INVALID"
            print(f"Bundle verification: {status} ({report['bundle_dir']})")
            for item in report["checked_files"]:
                print(f"  - {item['file']}: {item['status']}")
            for err in report["errors"]:
                print(f"  ERROR: {err}", file=sys.stderr)
        return 0 if report["valid"] else 1

    if args.bundle_cmd == "inspect":
        info = inspect_research_bundle(args.dir)
        if args.as_json:
            _print_json(info)
        else:
            valid = info["verification"]["valid"]
            print(f"Bundle: {info['bundle_dir']} (valid={valid})")
            if info["manifest"] is not None:
                m = info["manifest"]
                print(f"  Title: {m.get('title')}")
                print(f"  Workflow: {m.get('workflow')} | Created: {m.get('created_utc')}")
                print(f"  Files: {', '.join(sorted((m.get('files') or {}).keys()))}")
            if info["output_summary"] is not None:
                os_info = info["output_summary"]
                print(f"  Output keys: {', '.join(os_info.get('output_keys') or ())}")
                print(f"  Has HTML report: {os_info.get('has_html_report')}")
        return 0 if info["verification"]["valid"] else 1

    return 2


def _handle_formal(args: argparse.Namespace) -> int:
    if args.formal_cmd == "list":
        proofs = list_formal_proofs(module=args.module)
        if args.as_json:
            _print_json(proofs)
        else:
            if not proofs:
                print("No matching formal proof modules.")
            for p in proofs:
                cids = ",".join(f"#{c}" for c in p["catalog_ids"])
                print(
                    f"{p['module']:<15} ({p['theorem_count']:>2} theorems, {p['source']}) "
                    f"catalog=[{cids}] — {p['lean_file']}"
                )
        return 0
    return 2


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point returning an integer process exit code."""
    parser = _build_parser()
    try:
        args = parser.parse_args(list(argv) if argv is not None else None)
    except SystemExit as exc:
        code = exc.code
        return int(code) if isinstance(code, int) else 1

    try:
        if args.command == "catalog":
            return _handle_catalog(args)
        if args.command == "workflows":
            return _handle_workflows(args)
        if args.command == "bundle":
            return _handle_bundle(args)
        if args.command == "formal":
            return _handle_formal(args)
        if args.command == "mcp":
            from .mcp_server import serve_stdio

            return serve_stdio()
    except (KeyError, ValueError, FileNotFoundError, json.JSONDecodeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
