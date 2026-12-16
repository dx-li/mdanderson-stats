"""Zero-dependency Model Context Protocol (MCP) stdio server for mdanderson-stats.

Implements JSON-RPC 2.0 over stdio supporting both newline-delimited JSON-RPC
and ``Content-Length`` framed streams, exposing catalog search, executable
statistical workflows, reproducible SHA-256 research bundles, and Lean 4
formal verification manifests.
"""

from __future__ import annotations

import importlib.metadata
import io
import json
import re
import sys
from collections.abc import Callable
from typing import Any, BinaryIO, TextIO, cast

from mdanderson_stats.agent.bundles import (
    create_research_bundle,
    inspect_research_bundle,
    verify_research_bundle,
)
from mdanderson_stats.agent.registry import (
    get_software_entry,
    get_workflow_schema,
    list_formal_proofs,
    list_workflows,
    run_workflow,
    search_catalog,
)


def _package_version() -> str:
    try:
        return importlib.metadata.version("mdanderson-stats")
    except importlib.metadata.PackageNotFoundError:
        return "0.2.0"


PROTOCOL_VERSION = "2024-11-05"
SERVER_INFO: dict[str, str] = {"name": "mdanderson-stats", "version": _package_version()}
SERVER_CAPABILITIES: dict[str, dict[str, Any]] = {
    "tools": {},
    "resources": {},
    "prompts": {},
}

_ERR_PARSE = -32700
_ERR_INVALID_REQUEST = -32600
_ERR_METHOD_NOT_FOUND = -32601
_ERR_INVALID_PARAMS = -32602
_ERR_INTERNAL = -32603
_ERR_RESOURCE_NOT_FOUND = -32002

_SOFTWARE_URI_RE = re.compile(r"^mdanderson://software/([0-9]+)$")

StreamIn = BinaryIO | TextIO | io.BytesIO | io.StringIO
StreamOut = BinaryIO | TextIO | io.BytesIO | io.StringIO


class _JSONRPCError(Exception):
    """Internal exception carrying a structured JSON-RPC 2.0 error."""

    def __init__(self, code: int, message: str, data: Any = None) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.data = data


def _require_str(args: dict[str, Any], key: str) -> str:
    value = args.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Parameter {key!r} must be a non-empty string.")
    return value


def _optional_str(args: dict[str, Any], key: str) -> str | None:
    value = args.get(key)
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"Parameter {key!r} must be a string or null.")
    return value


def _require_int(args: dict[str, Any], key: str) -> int:
    value = args.get(key)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"Parameter {key!r} must be an integer.")
    return value


def _optional_int(args: dict[str, Any], key: str, default: int) -> int:
    if key not in args or args[key] is None:
        return default
    value = args[key]
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"Parameter {key!r} must be an integer.")
    return value


def _require_dict(args: dict[str, Any], key: str, *, default_empty: bool = False) -> dict[str, Any]:
    if key not in args or args[key] is None:
        if default_empty:
            return {}
        raise ValueError(f"Parameter {key!r} must be an object.")
    value = args[key]
    if not isinstance(value, dict):
        raise ValueError(f"Parameter {key!r} must be a JSON object.")
    return value


def _tool_definitions() -> list[dict[str, Any]]:
    """Return the MCP tool specifications for all 9 agent tools."""
    return [
        {
            "name": "search_catalog",
            "description": (
                "Search the 138-entry MD Anderson biostatistics software catalog by keyword, "
                "implementation status (implemented/partial/pending), or distribution kind "
                "(desktop/online)."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": (
                            "Case-insensitive substring query against software metadata."
                        ),
                        "default": "",
                    },
                    "status": {
                        "type": "string",
                        "enum": ["implemented", "partial", "pending"],
                        "description": "Optional implementation status filter.",
                    },
                    "kind": {
                        "type": "string",
                        "enum": ["desktop", "online"],
                        "description": "Optional software distribution kind filter.",
                    },
                    "limit": {
                        "type": "integer",
                        "minimum": 1,
                        "default": 20,
                        "description": "Maximum number of matching catalog entries to return.",
                    },
                },
                "additionalProperties": False,
            },
        },
        {
            "name": "get_software_entry",
            "description": (
                "Retrieve full metadata, implementation status, implemented features, "
                "validation evidence, and documented caveats for a catalog entry by numeric ID."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "entry_id": {
                        "type": "integer",
                        "minimum": 1,
                        "description": "Numeric MD Anderson catalog entry ID (e.g. 150 for rBOP2).",
                    }
                },
                "required": ["entry_id"],
                "additionalProperties": False,
            },
        },
        {
            "name": "list_workflows",
            "description": (
                "List registered executable biostatistical workflows, optionally filtered by "
                "methodological category."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "category": {
                        "type": "string",
                        "description": (
                            "Optional workflow category filter (e.g. phase1_dose_finding, "
                            "phase2_monitoring, sample_size, survival_analysis)."
                        ),
                    }
                },
                "additionalProperties": False,
            },
        },
        {
            "name": "get_workflow_schema",
            "description": (
                "Inspect the typed parameter schema, defaults, catalog links, and scientific "
                "caveats of a named workflow before calling run_workflow."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "name": {
                        "type": "string",
                        "description": "Registered workflow name (from list_workflows).",
                    }
                },
                "required": ["name"],
                "additionalProperties": False,
            },
        },
        {
            "name": "run_workflow",
            "description": (
                "Execute a validated MD Anderson biostatistical workflow with JSON parameters "
                "and return structured numerical outputs and caveats."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "name": {
                        "type": "string",
                        "description": "Registered workflow name (e.g. boin_boundaries).",
                    },
                    "params": {
                        "type": "object",
                        "description": "Workflow input parameters matching get_workflow_schema.",
                        "default": {},
                    },
                },
                "required": ["name"],
                "additionalProperties": False,
            },
        },
        {
            "name": "create_research_bundle",
            "description": (
                "Execute a statistical workflow and write a self-contained, SHA-256-verified "
                "reproducible research bundle (manifest, request, result, report) to disk."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "workflow": {
                        "type": "string",
                        "description": "Registered workflow name to execute and archive.",
                    },
                    "params": {
                        "type": "object",
                        "description": "Workflow parameters to record and execute.",
                    },
                    "output_dir": {
                        "type": "string",
                        "description": "Target directory path for the research bundle.",
                    },
                    "title": {
                        "type": "string",
                        "description": "Optional human-readable title for the research bundle.",
                    },
                    "notes": {
                        "type": "string",
                        "description": "Optional provenance or clinical-context notes.",
                    },
                },
                "required": ["workflow", "params", "output_dir"],
                "additionalProperties": False,
            },
        },
        {
            "name": "verify_research_bundle",
            "description": (
                "Verify the SHA-256 cryptographic integrity and manifest structure of a saved "
                "research bundle directory."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "bundle_dir": {
                        "type": "string",
                        "description": "Path to an existing research bundle directory.",
                    }
                },
                "required": ["bundle_dir"],
                "additionalProperties": False,
            },
        },
        {
            "name": "inspect_research_bundle",
            "description": (
                "Read and summarize a saved research bundle's manifest, parameters, workflow "
                "results, and integrity metadata."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "bundle_dir": {
                        "type": "string",
                        "description": "Path to an existing research bundle directory.",
                    }
                },
                "required": ["bundle_dir"],
                "additionalProperties": False,
            },
        },
        {
            "name": "list_formal_proofs",
            "description": (
                "List Lean 4 formally verified mathematical theorems and invariants checked "
                "for MD Anderson biostatistical methods, optionally filtered by Lean module."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "module": {
                        "type": "string",
                        "description": "Optional Lean module name filter (e.g. Core, BOIN).",
                    }
                },
                "additionalProperties": False,
            },
        },
    ]


def _resource_definitions() -> list[dict[str, Any]]:
    """Return static MCP resource descriptors."""
    return [
        {
            "uri": "mdanderson://catalog",
            "name": "MD Anderson Software Catalog",
            "description": (
                "138-application summary of the MD Anderson biostatistics software catalog."
            ),
            "mimeType": "application/json",
        },
        {
            "uri": "mdanderson://workflows",
            "name": "Executable Statistical Workflows",
            "description": "All registered executable workflows and their JSON input schemas.",
            "mimeType": "application/json",
        },
        {
            "uri": "mdanderson://formal-proofs",
            "name": "Lean 4 Formal Verification Manifest",
            "description": "Formally verified Lean 4 mathematical invariants and theorems.",
            "mimeType": "application/json",
        },
    ]


def _resource_template_definitions() -> list[dict[str, Any]]:
    """Return dynamic MCP resource URI template descriptors."""
    return [
        {
            "uriTemplate": "mdanderson://software/{id}",
            "name": "Catalog Software Entry",
            "description": (
                "Full catalog record, implementation status, validation evidence, and caveats "
                "for a single MD Anderson software entry by numeric ID."
            ),
            "mimeType": "application/json",
        }
    ]


def _prompt_definitions() -> list[dict[str, Any]]:
    """Return MCP guided prompt templates."""
    return [
        {
            "name": "design_phase1_trial",
            "description": (
                "Guided Phase I dose-finding trial design workflow covering BOIN, Keyboard, "
                "BMA-CRM, and TITE-BOIN selection, execution, and caveat auditing."
            ),
            "arguments": [
                {
                    "name": "target_dlt",
                    "description": "Target DLT probability (e.g. '0.30').",
                    "required": False,
                },
                {
                    "name": "num_doses",
                    "description": "Number of candidate dose levels (e.g. '5').",
                    "required": False,
                },
                {
                    "name": "method",
                    "description": "Preferred Phase I family (BOIN, Keyboard, BMA-CRM, TITE-BOIN).",
                    "required": False,
                },
            ],
        },
        {
            "name": "design_phase2_trial",
            "description": (
                "Guided Phase II efficacy/safety trial design workflow covering Simon2S, "
                "BFMonitor, rBOP2, and MERIT calibration and operating characteristics."
            ),
            "arguments": [
                {
                    "name": "null_rate",
                    "description": "Null response rate p0 (e.g. '0.20').",
                    "required": False,
                },
                {
                    "name": "alt_rate",
                    "description": "Alternative/target response rate p1 (e.g. '0.40').",
                    "required": False,
                },
                {
                    "name": "method",
                    "description": "Preferred Phase II family (Simon2S, BFMonitor, rBOP2, MERIT).",
                    "required": False,
                },
            ],
        },
        {
            "name": "audit_software_limitations",
            "description": (
                "Audit an MD Anderson software catalog entry's implementation status, validation "
                "evidence, and documented limitations before citing or relying on results."
            ),
            "arguments": [
                {
                    "name": "software_name_or_id",
                    "description": (
                        "Software name (e.g. 'BOIN', 'BFMonitor') or numeric catalog ID."
                    ),
                    "required": True,
                }
            ],
        },
        {
            "name": "reproducible_analysis_bundle",
            "description": (
                "Generate, inspect, and cryptographically verify a SHA-256 reproducible "
                "research bundle for a biostatistical workflow run."
            ),
            "arguments": [
                {
                    "name": "workflow",
                    "description": "Registered workflow name to execute and archive.",
                    "required": False,
                },
                {
                    "name": "output_dir",
                    "description": "Directory path where the research bundle should be written.",
                    "required": False,
                },
            ],
        },
    ]


def _render_prompt(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    """Build the MCP ``prompts/get`` response for a named prompt."""
    if name == "design_phase1_trial":
        target_dlt = str(arguments.get("target_dlt") or "0.30")
        num_doses = str(arguments.get("num_doses") or "5")
        method = str(arguments.get("method") or "BOIN / Keyboard / BMA-CRM / TITE-BOIN")
        text = (
            f"Design a Phase I dose-finding study with target DLT rate {target_dlt}, "
            f"{num_doses} dose levels, considering {method}.\n\n"
            "Follow this scientific verification checklist:\n"
            "1. Call `search_catalog` and `get_software_entry` for the candidate Phase I method(s) "
            "(BOIN, Keyboard, BMA-CRM, TITE-BOIN) to check `status`, `validation`, and caveats "
            "(e.g. TITE-BOIN native evaluation-label notes or overdose-control settings).\n"
            "2. Call `list_workflows` and `get_workflow_schema` to inspect exact parameter names, "
            "bounds, and defaults.\n"
            "3. Call `run_workflow` to compute escalation/de-escalation/elimination boundaries and "
            "operating characteristics; never extrapolate unimplemented native features.\n"
            "4. Call `list_formal_proofs` to cite any Lean 4 formally verified invariants (such as "
            "BOIN boundary ordering or monotonicity properties).\n"
            "5. If archiving for protocol review, call `create_research_bundle` followed by "
            "`verify_research_bundle` and report the verified SHA-256 digest summary."
        )
        return {
            "description": "Guided Phase I dose-finding design and caveat audit.",
            "messages": [{"role": "user", "content": {"type": "text", "text": text}}],
        }

    if name == "design_phase2_trial":
        null_rate = str(arguments.get("null_rate") or "0.20")
        alt_rate = str(arguments.get("alt_rate") or "0.40")
        method = str(arguments.get("method") or "Simon2S / BFMonitor / rBOP2 / MERIT")
        text = (
            f"Design a Phase II clinical trial testing null rate p0={null_rate} against "
            f"alternative rate p1={alt_rate} using {method}.\n\n"
            "Follow this scientific verification checklist:\n"
            "1. Call `search_catalog` and `get_software_entry` for the chosen Phase II method "
            "(Simon2S, BFMonitor, rBOP2, MERIT) and summarize its catalog status and documented "
            "scope limitations (for example, BFMonitor iMOM ESS calibration rounding conventions "
            "or rBOP2 supplied-cutoff exact evaluation).\n"
            "2. Call `list_workflows` (with category='phase2_monitoring' or unfiltered) and "
            "`get_workflow_schema` to verify parameter constraints.\n"
            "3. Run calibration / boundary calculation via `run_workflow` and report exact "
            "type I error, power, expected sample size E[N], and stopping boundaries.\n"
            "4. Call `list_formal_proofs` to identify applicable Lean 4 verified invariants.\n"
            "5. Archive final parameters and outputs using `create_research_bundle` and confirm "
            "integrity with `verify_research_bundle`."
        )
        return {
            "description": (
                "Guided Phase II efficacy/safety design and operating-characteristics audit."
            ),
            "messages": [{"role": "user", "content": {"type": "text", "text": text}}],
        }

    if name == "audit_software_limitations":
        target = arguments.get("software_name_or_id")
        if target is None or not str(target).strip():
            raise _JSONRPCError(
                _ERR_INVALID_PARAMS,
                "Prompt 'audit_software_limitations' requires argument 'software_name_or_id'.",
            )
        target_str = str(target).strip()
        text = (
            f"Perform a pre-citation scientific integrity audit for MD Anderson software "
            f"'{target_str}'.\n\n"
            "Required steps:\n"
            "1. Locate the entry via `get_software_entry` (if numeric ID) or `search_catalog` "
            "followed by `get_software_entry`.\n"
            "2. Report its exact catalog `id`, `name`, `kind` (desktop/online), and `status` "
            "(`implemented`, `partial`, or `pending`).\n"
            "3. Distinguish clearly between `implemented_features`, `validation` evidence, "
            "and remaining limitations or unrecovered upstream contracts. Never guess or fabricate "
            "parameters for `pending` or blocked upstream components.\n"
            "4. Check `list_workflows` and `list_formal_proofs` to determine whether an executable "
            "typed workflow and/or Lean 4 formal proofs cover the specific calculation required."
        )
        return {
            "description": "Pre-citation audit of catalog status, validation evidence, and limits.",
            "messages": [{"role": "user", "content": {"type": "text", "text": text}}],
        }

    if name == "reproducible_analysis_bundle":
        workflow = str(arguments.get("workflow") or "<workflow_name>")
        output_dir = str(arguments.get("output_dir") or "./research_bundle")
        text = (
            f"Create and cryptographically verify a reproducible research bundle for workflow "
            f"`{workflow}` in `{output_dir}`.\n\n"
            "Required steps:\n"
            "1. Call `get_workflow_schema` for `{workflow}` and confirm every parameter, including "
            "explicit random seeds for any Monte Carlo workflow.\n"
            "2. Call `create_research_bundle` with `workflow`, `params`, `output_dir`, and a "
            "clear `title` and `notes` explaining clinical assumptions.\n"
            "3. Call `verify_research_bundle` on `{output_dir}` and confirm `valid: true` with "
            "zero hash mismatches or missing files.\n"
            "4. Call `inspect_research_bundle` to summarize the recorded inputs, outputs, "
            "package version, and SHA-256 manifest for the final research report."
        )
        return {
            "description": "Create, verify, and inspect a SHA-256 reproducible research bundle.",
            "messages": [{"role": "user", "content": {"type": "text", "text": text}}],
        }

    raise _JSONRPCError(_ERR_INVALID_PARAMS, f"Unknown prompt: {name}")


class MCPServer:
    """Zero-dependency JSON-RPC 2.0 MCP server for mdanderson-stats."""

    PROTOCOL_VERSION: str = PROTOCOL_VERSION
    SERVER_INFO: dict[str, str] = SERVER_INFO
    CAPABILITIES: dict[str, dict[str, Any]] = SERVER_CAPABILITIES

    def __init__(self) -> None:
        self._tool_handlers: dict[str, Callable[[dict[str, Any]], Any]] = {
            "search_catalog": self._tool_search_catalog,
            "get_software_entry": self._tool_get_software_entry,
            "list_workflows": self._tool_list_workflows,
            "get_workflow_schema": self._tool_get_workflow_schema,
            "run_workflow": self._tool_run_workflow,
            "create_research_bundle": self._tool_create_research_bundle,
            "verify_research_bundle": self._tool_verify_research_bundle,
            "inspect_research_bundle": self._tool_inspect_research_bundle,
            "list_formal_proofs": self._tool_list_formal_proofs,
        }

    # ------------------------------------------------------------------
    # Tool implementations
    # ------------------------------------------------------------------
    def _tool_search_catalog(self, args: dict[str, Any]) -> list[dict[str, Any]]:
        query = args.get("query", "")
        if not isinstance(query, str):
            raise ValueError("Parameter 'query' must be a string.")
        status = _optional_str(args, "status")
        kind = _optional_str(args, "kind")
        limit = _optional_int(args, "limit", 20)
        if limit < 1:
            raise ValueError("Parameter 'limit' must be >= 1.")
        return search_catalog(query=query, status=status, kind=kind, limit=limit)

    def _tool_get_software_entry(self, args: dict[str, Any]) -> dict[str, Any]:
        entry_id = _require_int(args, "entry_id")
        return get_software_entry(entry_id)

    def _tool_list_workflows(self, args: dict[str, Any]) -> list[dict[str, Any]]:
        category = _optional_str(args, "category")
        return list_workflows(category=category)

    def _tool_get_workflow_schema(self, args: dict[str, Any]) -> dict[str, Any]:
        name = _require_str(args, "name")
        return get_workflow_schema(name)

    def _tool_run_workflow(self, args: dict[str, Any]) -> dict[str, Any]:
        name = _require_str(args, "name")
        params = _require_dict(args, "params", default_empty=True)
        return run_workflow(name, params)

    def _tool_create_research_bundle(self, args: dict[str, Any]) -> dict[str, Any]:
        workflow = _require_str(args, "workflow")
        params = _require_dict(args, "params")
        output_dir = _require_str(args, "output_dir")
        title = _optional_str(args, "title")
        notes = _optional_str(args, "notes")
        return create_research_bundle(workflow, params, output_dir, title=title, notes=notes)

    def _tool_verify_research_bundle(self, args: dict[str, Any]) -> dict[str, Any]:
        bundle_dir = _require_str(args, "bundle_dir")
        return verify_research_bundle(bundle_dir)

    def _tool_inspect_research_bundle(self, args: dict[str, Any]) -> dict[str, Any]:
        bundle_dir = _require_str(args, "bundle_dir")
        return inspect_research_bundle(bundle_dir)

    def _tool_list_formal_proofs(self, args: dict[str, Any]) -> list[dict[str, Any]]:
        module = _optional_str(args, "module")
        return list_formal_proofs(module=module)

    # ------------------------------------------------------------------
    # MCP method dispatch
    # ------------------------------------------------------------------
    def _handle_initialize(self, params: dict[str, Any]) -> dict[str, Any]:
        # Accept client protocolVersion gracefully and advertise our supported version.
        _ = params.get("protocolVersion")
        return {
            "protocolVersion": self.PROTOCOL_VERSION,
            "capabilities": self.CAPABILITIES,
            "serverInfo": self.SERVER_INFO,
            "instructions": (
                "MD Anderson biostatistics research server. Check catalog status and caveats "
                "before citing software, execute typed workflows via run_workflow, inspect Lean 4 "
                "formal proofs via list_formal_proofs, and archive results with "
                "create_research_bundle / verify_research_bundle."
            ),
        }

    def _handle_tools_list(self, _params: dict[str, Any]) -> dict[str, Any]:
        return {"tools": _tool_definitions()}

    def _handle_tools_call(self, params: dict[str, Any]) -> dict[str, Any]:
        name = params.get("name")
        if not isinstance(name, str) or not name:
            raise _JSONRPCError(_ERR_INVALID_PARAMS, "tools/call requires a non-empty 'name'.")
        raw_args = params.get("arguments")
        if raw_args is None:
            arguments: dict[str, Any] = {}
        elif isinstance(raw_args, dict):
            arguments = raw_args
        else:
            return {
                "content": [
                    {
                        "type": "text",
                        "text": "ValueError: Tool 'arguments' must be a JSON object.",
                    }
                ],
                "isError": True,
            }

        handler = self._tool_handlers.get(name)
        if handler is None:
            return {
                "content": [{"type": "text", "text": f"Unknown tool: {name}"}],
                "isError": True,
            }

        try:
            result = handler(arguments)
        except Exception as exc:  # noqa: BLE001 - MCP tool errors must never crash server
            return {
                "content": [{"type": "text", "text": f"{type(exc).__name__}: {exc}"}],
                "isError": True,
            }

        return {
            "content": [
                {
                    "type": "text",
                    "text": json.dumps(result, indent=2, sort_keys=True, default=str),
                }
            ],
            "structuredContent": result,
            "isError": False,
        }

    def _handle_resources_list(self, _params: dict[str, Any]) -> dict[str, Any]:
        return {"resources": _resource_definitions()}

    def _handle_resources_templates_list(self, _params: dict[str, Any]) -> dict[str, Any]:
        return {"resourceTemplates": _resource_template_definitions()}

    def _handle_resources_read(self, params: dict[str, Any]) -> dict[str, Any]:
        uri = params.get("uri")
        if not isinstance(uri, str) or not uri:
            raise _JSONRPCError(_ERR_INVALID_PARAMS, "resources/read requires a non-empty 'uri'.")

        payload: Any
        if uri == "mdanderson://catalog":
            entries = search_catalog(limit=1000)
            payload = {"count": len(entries), "entries": entries}
        elif uri == "mdanderson://workflows":
            workflows = list_workflows()
            schemas = [get_workflow_schema(str(item["name"])) for item in workflows]
            payload = {"count": len(schemas), "workflows": schemas}
        elif uri == "mdanderson://formal-proofs":
            proofs = list_formal_proofs()
            payload = {"count": len(proofs), "proofs": proofs}
        else:
            match = _SOFTWARE_URI_RE.match(uri)
            if match is None:
                raise _JSONRPCError(_ERR_RESOURCE_NOT_FOUND, f"Unknown resource URI: {uri}")
            entry_id = int(match.group(1))
            try:
                payload = get_software_entry(entry_id)
            except (KeyError, LookupError, ValueError) as exc:
                raise _JSONRPCError(_ERR_RESOURCE_NOT_FOUND, str(exc)) from exc

        return {
            "contents": [
                {
                    "uri": uri,
                    "mimeType": "application/json",
                    "text": json.dumps(payload, indent=2, sort_keys=True, default=str),
                }
            ]
        }

    def _handle_prompts_list(self, _params: dict[str, Any]) -> dict[str, Any]:
        return {"prompts": _prompt_definitions()}

    def _handle_prompts_get(self, params: dict[str, Any]) -> dict[str, Any]:
        name = params.get("name")
        if not isinstance(name, str) or not name:
            raise _JSONRPCError(_ERR_INVALID_PARAMS, "prompts/get requires a non-empty 'name'.")
        raw_args = params.get("arguments")
        if raw_args is None:
            arguments: dict[str, Any] = {}
        elif isinstance(raw_args, dict):
            arguments = raw_args
        else:
            raise _JSONRPCError(
                _ERR_INVALID_PARAMS,
                "prompts/get 'arguments' must be a JSON object when provided.",
            )
        return _render_prompt(name, arguments)

    def handle_message(self, message: Any) -> dict[str, Any] | None:
        """Process one decoded JSON-RPC 2.0 message.

        Returns a JSON-RPC 2.0 response dictionary, or ``None`` for notifications.
        """
        if not isinstance(message, dict):
            return _error_response(None, _ERR_INVALID_REQUEST, "Request must be a JSON object.")

        msg_id = message.get("id")
        is_notification = "id" not in message
        method = message.get("method")
        if not isinstance(method, str) or not method:
            if is_notification:
                return None
            return _error_response(msg_id, _ERR_INVALID_REQUEST, "Missing or invalid 'method'.")

        # Notifications produce no response.
        if method == "notifications/initialized" or (
            is_notification and method.startswith("notifications/")
        ):
            return None

        raw_params = message.get("params")
        if raw_params is None:
            params: dict[str, Any] = {}
        elif isinstance(raw_params, dict):
            params = raw_params
        else:
            if is_notification:
                return None
            return _error_response(msg_id, _ERR_INVALID_PARAMS, "'params' must be a JSON object.")

        dispatch: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] = {
            "initialize": self._handle_initialize,
            "ping": lambda _p: {},
            "tools/list": self._handle_tools_list,
            "tools/call": self._handle_tools_call,
            "resources/list": self._handle_resources_list,
            "resources/templates/list": self._handle_resources_templates_list,
            "resources/read": self._handle_resources_read,
            "prompts/list": self._handle_prompts_list,
            "prompts/get": self._handle_prompts_get,
        }

        handler = dispatch.get(method)
        if handler is None:
            if is_notification:
                return None
            return _error_response(msg_id, _ERR_METHOD_NOT_FOUND, f"Method not found: {method}")

        try:
            result = handler(params)
        except _JSONRPCError as exc:
            if is_notification:
                return None
            return _error_response(msg_id, exc.code, exc.message, exc.data)
        except Exception as exc:  # noqa: BLE001
            if is_notification:
                return None
            return _error_response(msg_id, _ERR_INTERNAL, f"Internal error: {exc}")

        if is_notification:
            return None

        return {"jsonrpc": "2.0", "id": msg_id, "result": result}

    # ------------------------------------------------------------------
    # Stdio transport (supports both JSONL and Content-Length framing)
    # ------------------------------------------------------------------
    def serve_stdio(
        self,
        stdin: StreamIn | None = None,
        stdout: StreamOut | None = None,
    ) -> int:
        """Serve JSON-RPC 2.0 MCP requests over stdio until EOF.

        Automatically detects newline-delimited JSON-RPC vs ``Content-Length``
        framing on input and responds using the matching framing. Never writes
        non-protocol output to ``stdout``.
        """
        in_stream: Any = stdin if stdin is not None else _default_stdin()
        out_stream: Any = stdout if stdout is not None else _default_stdout()

        while True:
            read_result = _read_framed_message(in_stream)
            if read_result is None:
                break
            framing, raw_body, parse_error = read_result
            if parse_error is not None:
                _write_framed_message(out_stream, parse_error, framing)
                continue

            try:
                message = json.loads(raw_body)
            except json.JSONDecodeError as exc:
                err = _error_response(None, _ERR_PARSE, f"Parse error: {exc.msg}")
                _write_framed_message(out_stream, err, framing)
                continue

            response = self.handle_message(message)
            if response is not None:
                _write_framed_message(out_stream, response, framing)

        return 0


def _error_response(
    msg_id: Any,
    code: int,
    message: str,
    data: Any = None,
) -> dict[str, Any]:
    error_obj: dict[str, Any] = {"code": code, "message": message}
    if data is not None:
        error_obj["data"] = data
    return {"jsonrpc": "2.0", "id": msg_id, "error": error_obj}


def _default_stdin() -> Any:
    return sys.stdin.buffer if hasattr(sys.stdin, "buffer") else sys.stdin


def _default_stdout() -> Any:
    return sys.stdout.buffer if hasattr(sys.stdout, "buffer") else sys.stdout


def _is_binary_stream(stream: Any) -> bool:
    if isinstance(stream, (io.BytesIO, io.BufferedIOBase, io.RawIOBase)):
        return True
    mode = getattr(stream, "mode", "")
    return isinstance(mode, str) and "b" in mode


def _read_exact_text_bytes(stream: TextIO, byte_count: int) -> str:
    """Read characters from a text stream until ``byte_count`` UTF-8 bytes are consumed."""
    chunks: list[str] = []
    consumed = 0
    while consumed < byte_count:
        ch = stream.read(1)
        if not ch:
            break
        chunks.append(ch)
        consumed += len(ch.encode("utf-8"))
    return "".join(chunks)


def _read_exact_bytes(stream: BinaryIO, byte_count: int) -> bytes:
    """Read exactly ``byte_count`` bytes from a binary stream (or until EOF)."""
    chunks: list[bytes] = []
    remaining = byte_count
    while remaining > 0:
        chunk = stream.read(remaining)
        if not chunk:
            break
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def _looks_like_header(line: str) -> bool:
    stripped = line.strip()
    if not stripped or stripped.startswith("{") or stripped.startswith("["):
        return False
    colon = stripped.find(":")
    if colon <= 0:
        return False
    header_name = stripped[:colon].strip().lower()
    return header_name in {"content-length", "content-type"}


def _read_framed_message(
    stream: Any,
) -> tuple[str, str, dict[str, Any] | None] | None:
    """Read one JSON-RPC message, auto-detecting JSONL vs Content-Length framing.

    Returns ``(framing, raw_json_text, error_response)`` or ``None`` on EOF.
    """
    binary = _is_binary_stream(stream)

    while True:
        raw_line = stream.readline()
        if not raw_line:
            return None
        line_str = raw_line.decode("utf-8", errors="replace") if binary else cast(str, raw_line)
        if line_str.strip() == "":
            continue
        break

    if not _looks_like_header(line_str):
        return ("jsonl", line_str.strip(), None)

    headers: dict[str, str] = {}
    current = line_str
    while True:
        stripped = current.strip()
        if stripped == "":
            break
        if ":" in stripped:
            key, value = stripped.split(":", 1)
            headers[key.strip().lower()] = value.strip()
        next_line = stream.readline()
        if not next_line:
            break
        current = next_line.decode("utf-8", errors="replace") if binary else cast(str, next_line)

    raw_length = headers.get("content-length")
    if raw_length is None:
        return (
            "content-length",
            "",
            _error_response(None, _ERR_PARSE, "Missing Content-Length header."),
        )
    try:
        content_length = int(raw_length)
    except ValueError:
        return (
            "content-length",
            "",
            _error_response(None, _ERR_PARSE, f"Invalid Content-Length: {raw_length!r}"),
        )
    if content_length < 0:
        return (
            "content-length",
            "",
            _error_response(None, _ERR_PARSE, f"Negative Content-Length: {content_length}"),
        )

    if binary:
        body_bytes = _read_exact_bytes(cast(BinaryIO, stream), content_length)
        if len(body_bytes) < content_length:
            return None
        body_text = body_bytes.decode("utf-8", errors="replace")
    else:
        body_text = _read_exact_text_bytes(cast(TextIO, stream), content_length)
        if len(body_text.encode("utf-8")) < content_length:
            return None

    return ("content-length", body_text, None)


def _write_framed_message(stream: Any, payload: dict[str, Any], framing: str) -> None:
    """Serialize and flush a single JSON-RPC 2.0 frame in the requested framing mode."""
    encoded_json = json.dumps(payload, separators=(",", ":"), ensure_ascii=False)
    binary = _is_binary_stream(stream)
    if framing == "content-length":
        body_bytes = encoded_json.encode("utf-8")
        header = f"Content-Length: {len(body_bytes)}\r\n\r\n"
        if binary:
            stream.write(header.encode("ascii") + body_bytes)
        else:
            stream.write(header + encoded_json)
    else:
        line = encoded_json + "\n"
        if binary:
            stream.write(line.encode("utf-8"))
        else:
            stream.write(line)
    stream.flush()


def serve_stdio(
    stdin: StreamIn | None = None,
    stdout: StreamOut | None = None,
) -> int:
    """Run the mdanderson-stats MCP server over stdio."""
    return MCPServer().serve_stdio(stdin=stdin, stdout=stdout)


def main() -> int:
    """Entry point for running ``python -m mdanderson_stats.agent.mcp_server``."""
    return serve_stdio()


if __name__ == "__main__":
    raise SystemExit(main())
