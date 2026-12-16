"""Tests for the zero-dependency stdio MCP server in mdanderson_stats.agent.mcp_server."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import pytest

from mdanderson_stats.agent.mcp_server import MCPServer, serve_stdio

EXPECTED_TOOLS = {
    "search_catalog",
    "get_software_entry",
    "list_workflows",
    "get_workflow_schema",
    "run_workflow",
    "create_research_bundle",
    "verify_research_bundle",
    "inspect_research_bundle",
    "list_formal_proofs",
}

EXPECTED_PROMPTS = {
    "design_phase1_trial",
    "design_phase2_trial",
    "audit_software_limitations",
    "reproducible_analysis_bundle",
}


def _encode_content_length(payload: dict[str, Any]) -> bytes:
    body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    return f"Content-Length: {len(body)}\r\n\r\n".encode("ascii") + body


def _decode_content_length_stream(raw: bytes) -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = []
    pos = 0
    while pos < len(raw):
        sep = raw.find(b"\r\n\r\n", pos)
        assert sep != -1, f"Missing CRLF header separator in {raw[pos:]!r}"
        header_block = raw[pos:sep].decode("ascii")
        length = None
        for line in header_block.split("\r\n"):
            if line.lower().startswith("content-length:"):
                length = int(line.split(":", 1)[1].strip())
        assert length is not None
        body_start = sep + 4
        body_end = body_start + length
        messages.append(json.loads(raw[body_start:body_end].decode("utf-8")))
        pos = body_end
    return messages


def test_initialize_notification_and_ping() -> None:
    server = MCPServer()

    # Newer client protocol version should be accepted gracefully.
    init_resp = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2025-06-18",
                "capabilities": {},
                "clientInfo": {"name": "pytest-client", "version": "1.0"},
            },
        }
    )
    assert init_resp is not None
    assert init_resp["jsonrpc"] == "2.0"
    assert init_resp["id"] == 1
    result = init_resp["result"]
    assert result["protocolVersion"] == "2024-11-05"
    assert result["serverInfo"] == {"name": "mdanderson-stats", "version": "0.2.0"}
    assert set(result["capabilities"]) == {"tools", "resources", "prompts"}

    # notifications/initialized must return None (no response frame).
    assert server.handle_message({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None

    # ping must return empty object result.
    ping_resp = server.handle_message({"jsonrpc": "2.0", "id": "ping-1", "method": "ping"})
    assert ping_resp == {"jsonrpc": "2.0", "id": "ping-1", "result": {}}


def test_tools_list_exposes_all_nine_tools() -> None:
    server = MCPServer()
    resp = server.handle_message({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    assert resp is not None
    tools = resp["result"]["tools"]
    assert len(tools) == 9
    assert {t["name"] for t in tools} == EXPECTED_TOOLS
    for tool in tools:
        assert isinstance(tool["description"], str) and tool["description"]
        schema = tool["inputSchema"]
        assert schema["type"] == "object"
        assert "properties" in schema


def test_tools_call_catalog_workflows_and_formal_proofs() -> None:
    server = MCPServer()

    # search_catalog
    search_resp = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 10,
            "method": "tools/call",
            "params": {
                "name": "search_catalog",
                "arguments": {"query": "BOIN", "status": "implemented", "limit": 10},
            },
        }
    )
    assert search_resp is not None
    search_res = search_resp["result"]
    assert search_res["isError"] is False
    assert isinstance(search_res["structuredContent"], list)
    assert len(search_res["structuredContent"]) >= 1
    assert json.loads(search_res["content"][0]["text"]) == search_res["structuredContent"]

    # get_software_entry
    entry_resp = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 11,
            "method": "tools/call",
            "params": {"name": "get_software_entry", "arguments": {"entry_id": 150}},
        }
    )
    assert entry_resp is not None
    assert entry_resp["result"]["isError"] is False
    assert entry_resp["result"]["structuredContent"]["id"] == 150
    assert "BOP2" in entry_resp["result"]["structuredContent"]["name"]

    # list_workflows & get_workflow_schema
    list_wf_resp = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 12,
            "method": "tools/call",
            "params": {"name": "list_workflows", "arguments": {"category": "phase1_dose_finding"}},
        }
    )
    assert list_wf_resp is not None
    assert list_wf_resp["result"]["isError"] is False
    wf_names = {w["name"] for w in list_wf_resp["result"]["structuredContent"]}
    assert "boin_boundaries" in wf_names

    schema_resp = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 13,
            "method": "tools/call",
            "params": {"name": "get_workflow_schema", "arguments": {"name": "boin_boundaries"}},
        }
    )
    assert schema_resp is not None
    assert schema_resp["result"]["isError"] is False
    assert schema_resp["result"]["structuredContent"]["name"] == "boin_boundaries"

    # run_workflow on boin_boundaries
    boin_resp = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 14,
            "method": "tools/call",
            "params": {
                "name": "run_workflow",
                "arguments": {
                    "name": "boin_boundaries",
                    "params": {"target": 0.3, "max_patients": 12},
                },
            },
        }
    )
    assert boin_resp is not None
    assert boin_resp["result"]["isError"] is False
    boin_out = boin_resp["result"]["structuredContent"]["outputs"]
    assert boin_out["target"] == pytest.approx(0.3)
    assert boin_out["escalation_boundary"] < 0.3 < boin_out["deescalation_boundary"]
    assert len(boin_out["table"]) == 12

    # run_workflow on bfmonitor_calibrate (Zhou et al. 2021 Table 1 benchmark: k=1.24)
    bfm_resp = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 15,
            "method": "tools/call",
            "params": {
                "name": "run_workflow",
                "arguments": {
                    "name": "bfmonitor_calibrate",
                    "params": {
                        "null_rate": 0.2,
                        "mode": 0.4,
                        "target_ess": 5.0,
                        "rounding": "nearest_0.01",
                    },
                },
            },
        }
    )
    assert bfm_resp is not None
    assert bfm_resp["result"]["isError"] is False
    bfm_out = bfm_resp["result"]["structuredContent"]["outputs"]
    assert bfm_out["shape"] == pytest.approx(1.24)
    assert bfm_out["nu"] == pytest.approx(2.48)

    # list_formal_proofs
    proofs_resp = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 16,
            "method": "tools/call",
            "params": {"name": "list_formal_proofs", "arguments": {"module": "BOIN"}},
        }
    )
    assert proofs_resp is not None
    assert proofs_resp["result"]["isError"] is False
    proofs = proofs_resp["result"]["structuredContent"]
    assert len(proofs) == 1
    assert proofs[0]["module"] == "BOIN"
    assert proofs[0]["theorem_count"] >= 1


def test_tools_call_research_bundle_lifecycle_and_tamper_detection(tmp_path: Path) -> None:
    server = MCPServer()
    bundle_dir = tmp_path / "boin_bundle"

    create_resp = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 20,
            "method": "tools/call",
            "params": {
                "name": "create_research_bundle",
                "arguments": {
                    "workflow": "boin_boundaries",
                    "params": {"target": 0.3, "max_patients": 9},
                    "output_dir": str(bundle_dir),
                    "title": "MCP Bundle Test",
                    "notes": "Automated test bundle",
                },
            },
        }
    )
    assert create_resp is not None
    assert create_resp["result"]["isError"] is False
    assert (bundle_dir / "manifest.json").is_file()
    assert (bundle_dir / "input.json").is_file()
    assert (bundle_dir / "result.json").is_file()

    verify_resp = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 21,
            "method": "tools/call",
            "params": {
                "name": "verify_research_bundle",
                "arguments": {"bundle_dir": str(bundle_dir)},
            },
        }
    )
    assert verify_resp is not None
    assert verify_resp["result"]["isError"] is False
    assert verify_resp["result"]["structuredContent"]["valid"] is True

    inspect_resp = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 22,
            "method": "tools/call",
            "params": {
                "name": "inspect_research_bundle",
                "arguments": {"bundle_dir": str(bundle_dir)},
            },
        }
    )
    assert inspect_resp is not None
    assert inspect_resp["result"]["isError"] is False
    assert inspect_resp["result"]["structuredContent"]["manifest"]["title"] == "MCP Bundle Test"

    # Tamper with result.json and verify SHA-256 mismatch is caught cleanly.
    (bundle_dir / "result.json").write_text('{"tampered": true}\n', encoding="utf-8")
    tamper_resp = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 23,
            "method": "tools/call",
            "params": {
                "name": "verify_research_bundle",
                "arguments": {"bundle_dir": str(bundle_dir)},
            },
        }
    )
    assert tamper_resp is not None
    assert tamper_resp["result"]["isError"] is False
    assert tamper_resp["result"]["structuredContent"]["valid"] is False
    assert tamper_resp["result"]["structuredContent"]["errors"]


def test_tools_call_errors_return_is_error_true() -> None:
    server = MCPServer()

    cases = [
        {"name": "nonexistent_tool", "arguments": {}},
        {"name": "get_software_entry", "arguments": {"entry_id": 999999}},
        {"name": "get_software_entry", "arguments": {"entry_id": True}},
        {"name": "run_workflow", "arguments": {"name": "unknown_workflow", "params": {}}},
        {
            "name": "run_workflow",
            "arguments": {"name": "boin_boundaries", "params": {"target": 1.5}},
        },
        {"name": "search_catalog", "arguments": {"limit": 0}},
        {"name": "list_workflows", "arguments": "not-an-object"},
    ]

    for idx, params in enumerate(cases, start=100):
        resp = server.handle_message(
            {"jsonrpc": "2.0", "id": idx, "method": "tools/call", "params": params}
        )
        assert resp is not None
        assert "result" in resp
        assert resp["result"]["isError"] is True
        assert resp["result"]["content"][0]["text"]


def test_resources_list_templates_and_read() -> None:
    server = MCPServer()

    list_resp = server.handle_message({"jsonrpc": "2.0", "id": 30, "method": "resources/list"})
    assert list_resp is not None
    uris = {r["uri"] for r in list_resp["result"]["resources"]}
    assert uris == {
        "mdanderson://catalog",
        "mdanderson://workflows",
        "mdanderson://formal-proofs",
    }

    tmpl_resp = server.handle_message(
        {"jsonrpc": "2.0", "id": 31, "method": "resources/templates/list"}
    )
    assert tmpl_resp is not None
    templates = tmpl_resp["result"]["resourceTemplates"]
    assert any(t["uriTemplate"] == "mdanderson://software/{id}" for t in templates)

    # mdanderson://catalog
    cat_resp = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 32,
            "method": "resources/read",
            "params": {"uri": "mdanderson://catalog"},
        }
    )
    assert cat_resp is not None
    cat_payload = json.loads(cat_resp["result"]["contents"][0]["text"])
    assert cat_payload["count"] == 138
    assert len(cat_payload["entries"]) == 138

    # mdanderson://workflows
    wf_resp = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 33,
            "method": "resources/read",
            "params": {"uri": "mdanderson://workflows"},
        }
    )
    assert wf_resp is not None
    wf_payload = json.loads(wf_resp["result"]["contents"][0]["text"])
    assert wf_payload["count"] >= 20
    assert any(w["name"] == "boin_boundaries" for w in wf_payload["workflows"])

    # mdanderson://formal-proofs
    fp_resp = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 34,
            "method": "resources/read",
            "params": {"uri": "mdanderson://formal-proofs"},
        }
    )
    assert fp_resp is not None
    fp_payload = json.loads(fp_resp["result"]["contents"][0]["text"])
    assert fp_payload["count"] >= 1
    assert any(p["module"] == "Core" for p in fp_payload["proofs"])

    # mdanderson://software/150
    sw_resp = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 35,
            "method": "resources/read",
            "params": {"uri": "mdanderson://software/150"},
        }
    )
    assert sw_resp is not None
    sw_payload = json.loads(sw_resp["result"]["contents"][0]["text"])
    assert sw_payload["id"] == 150
    assert "BOP2" in sw_payload["name"]

    # Unknown resource URI -> JSON-RPC error
    missing_resp = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 36,
            "method": "resources/read",
            "params": {"uri": "mdanderson://software/999999"},
        }
    )
    assert missing_resp is not None
    assert "error" in missing_resp
    assert missing_resp["error"]["code"] == -32002


def test_prompts_list_and_get() -> None:
    server = MCPServer()

    list_resp = server.handle_message({"jsonrpc": "2.0", "id": 40, "method": "prompts/list"})
    assert list_resp is not None
    prompts = list_resp["result"]["prompts"]
    assert {p["name"] for p in prompts} == EXPECTED_PROMPTS

    p1_resp = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 41,
            "method": "prompts/get",
            "params": {
                "name": "design_phase1_trial",
                "arguments": {"target_dlt": "0.25", "num_doses": "4", "method": "BOIN"},
            },
        }
    )
    assert p1_resp is not None
    p1_text = p1_resp["result"]["messages"][0]["content"]["text"]
    assert "0.25" in p1_text and "BOIN" in p1_text

    p2_resp = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 42,
            "method": "prompts/get",
            "params": {
                "name": "design_phase2_trial",
                "arguments": {"null_rate": "0.20", "alt_rate": "0.40", "method": "BFMonitor"},
            },
        }
    )
    assert p2_resp is not None
    assert "BFMonitor" in p2_resp["result"]["messages"][0]["content"]["text"]

    audit_resp = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 43,
            "method": "prompts/get",
            "params": {
                "name": "audit_software_limitations",
                "arguments": {"software_name_or_id": "150"},
            },
        }
    )
    assert audit_resp is not None
    assert "150" in audit_resp["result"]["messages"][0]["content"]["text"]

    bundle_resp = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 44,
            "method": "prompts/get",
            "params": {
                "name": "reproducible_analysis_bundle",
                "arguments": {"workflow": "boin_boundaries", "output_dir": "/tmp/b"},
            },
        }
    )
    assert bundle_resp is not None
    assert "boin_boundaries" in bundle_resp["result"]["messages"][0]["content"]["text"]

    # Missing required prompt argument -> -32602
    missing_arg = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 45,
            "method": "prompts/get",
            "params": {"name": "audit_software_limitations", "arguments": {}},
        }
    )
    assert missing_arg is not None
    assert missing_arg["error"]["code"] == -32602

    # Unknown prompt -> -32602
    unknown_prompt = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 46,
            "method": "prompts/get",
            "params": {"name": "does_not_exist"},
        }
    )
    assert unknown_prompt is not None
    assert unknown_prompt["error"]["code"] == -32602


def test_unknown_method_and_invalid_requests() -> None:
    server = MCPServer()

    unknown = server.handle_message(
        {"jsonrpc": "2.0", "id": 50, "method": "unknown/method", "params": {}}
    )
    assert unknown is not None
    assert unknown["id"] == 50
    assert unknown["error"]["code"] == -32601

    invalid_req = server.handle_message(["not", "an", "object"])
    assert invalid_req is not None
    assert invalid_req["error"]["code"] == -32600


def test_serve_stdio_newline_delimited_framing() -> None:
    frames = [
        json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}),
        json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}),
        json.dumps({"jsonrpc": "2.0", "id": 2, "method": "ping"}),
        "{malformed json",
        json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "run_workflow",
                    "arguments": {
                        "name": "boin_boundaries",
                        "params": {"target": 0.3, "max_patients": 6},
                    },
                },
            }
        ),
        json.dumps({"jsonrpc": "2.0", "id": 4, "method": "no/such/method"}),
    ]
    stdin_buf = io.StringIO("\n".join(frames) + "\n")
    stdout_buf = io.StringIO()

    code = serve_stdio(stdin=stdin_buf, stdout=stdout_buf)
    assert code == 0

    raw_output = stdout_buf.getvalue()
    assert "Content-Length:" not in raw_output
    lines = [line for line in raw_output.splitlines() if line.strip()]
    assert len(lines) == 5  # notification produced no line

    parsed = [json.loads(line) for line in lines]
    assert parsed[0]["id"] == 1
    assert parsed[0]["result"]["protocolVersion"] == "2024-11-05"
    assert parsed[1] == {"jsonrpc": "2.0", "id": 2, "result": {}}
    assert parsed[2]["error"]["code"] == -32700
    assert parsed[3]["id"] == 3
    assert parsed[3]["result"]["isError"] is False
    assert len(parsed[3]["result"]["structuredContent"]["outputs"]["table"]) == 6
    assert parsed[4]["id"] == 4
    assert parsed[4]["error"]["code"] == -32601


def test_serve_stdio_content_length_framing_binary_and_text() -> None:
    messages = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "ping"},
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "resources/read",
            "params": {"uri": "mdanderson://software/150"},
        },
        {"jsonrpc": "2.0", "id": 4, "method": "nonexistent/method"},
    ]

    # Binary BytesIO stream with Content-Length framing
    raw_in = b"".join(_encode_content_length(m) for m in messages)
    bin_in = io.BytesIO(raw_in)
    bin_out = io.BytesIO()
    assert serve_stdio(stdin=bin_in, stdout=bin_out) == 0

    decoded_bin = _decode_content_length_stream(bin_out.getvalue())
    assert len(decoded_bin) == 4  # notification produced no frame
    assert decoded_bin[0]["result"]["serverInfo"]["name"] == "mdanderson-stats"
    assert decoded_bin[1] == {"jsonrpc": "2.0", "id": 2, "result": {}}
    sw_json = json.loads(decoded_bin[2]["result"]["contents"][0]["text"])
    assert sw_json["id"] == 150
    assert decoded_bin[3]["error"]["code"] == -32601

    # Text StringIO stream with Content-Length framing (including non-ASCII UTF-8 bytes)
    utf8_req = {
        "jsonrpc": "2.0",
        "id": 10,
        "method": "prompts/get",
        "params": {
            "name": "audit_software_limitations",
            "arguments": {"software_name_or_id": "BOIN — α=0.05"},
        },
    }
    text_in = io.StringIO(_encode_content_length(utf8_req).decode("utf-8"))
    text_out = io.StringIO()
    assert serve_stdio(stdin=text_in, stdout=text_out) == 0

    decoded_text = _decode_content_length_stream(text_out.getvalue().encode("utf-8"))
    assert len(decoded_text) == 1
    assert "BOIN — α=0.05" in decoded_text[0]["result"]["messages"][0]["content"]["text"]
