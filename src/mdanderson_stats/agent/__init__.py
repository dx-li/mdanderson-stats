"""Agent-native capability registry, reproducible research bundles, and structured CLI."""

from __future__ import annotations

from .bundles import (
    BUNDLE_SCHEMA,
    BUNDLE_VERSION,
    create_research_bundle,
    inspect_research_bundle,
    verify_research_bundle,
)
from .cli import build_parser, main
from .mcp_server import MCPServer, serve_stdio
from .registry import (
    get_software_entry,
    get_workflow_schema,
    list_formal_proofs,
    list_workflows,
    run_workflow,
    search_catalog,
)

__all__ = [
    "BUNDLE_SCHEMA",
    "BUNDLE_VERSION",
    "MCPServer",
    "build_parser",
    "create_research_bundle",
    "get_software_entry",
    "get_workflow_schema",
    "inspect_research_bundle",
    "list_formal_proofs",
    "list_workflows",
    "main",
    "run_workflow",
    "search_catalog",
    "serve_stdio",
    "verify_research_bundle",
]
