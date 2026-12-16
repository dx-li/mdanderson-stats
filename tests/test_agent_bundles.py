"""Tests for SHA-256 verified reproducible research artifact bundles."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from mdanderson_stats.agent import (
    BUNDLE_SCHEMA,
    BUNDLE_VERSION,
    create_research_bundle,
    inspect_research_bundle,
    verify_research_bundle,
)


def test_create_and_verify_non_html_bundle(tmp_path: Path) -> None:
    bundle_dir = tmp_path / "boin_bundle"
    manifest = create_research_bundle(
        "boin_boundaries",
        {"target": 0.30, "max_patients": 12},
        bundle_dir,
        title="BOIN Phase I Protocol Boundaries",
        notes="Target DLT 30%, standard Beta(1,1) elimination",
    )

    assert manifest["schema"] == BUNDLE_SCHEMA
    assert manifest["version"] == BUNDLE_VERSION
    assert manifest["workflow"] == "boin_boundaries"
    assert manifest["catalog_ids"] == [120]
    assert manifest["title"] == "BOIN Phase I Protocol Boundaries"
    assert manifest["notes"] == "Target DLT 30%, standard Beta(1,1) elimination"
    assert Path(manifest["bundle_dir"]) == bundle_dir.resolve()

    env = manifest["environment"]
    assert set(env.keys()) == {"package_version", "python", "numpy", "scipy", "platform"}
    assert all(isinstance(v, str) and v for v in env.values())

    proof_modules = {p["module"] for p in manifest["formal_proofs"]}
    assert "BOIN" in proof_modules
    assert "Isotonic" in proof_modules

    assert set(manifest["files"].keys()) == {"input.json", "result.json"}
    assert (bundle_dir / "manifest.json").is_file()
    assert (bundle_dir / "input.json").is_file()
    assert (bundle_dir / "result.json").is_file()
    assert not (bundle_dir / "report.html").exists()

    # Check exact SHA-256 and byte counts independently
    for fname, meta in manifest["files"].items():
        raw = (bundle_dir / fname).read_bytes()
        assert meta["bytes"] == len(raw)
        assert meta["sha256"] == hashlib.sha256(raw).hexdigest()

    verification = verify_research_bundle(bundle_dir)
    assert verification["valid"] is True
    assert verification["workflow"] == "boin_boundaries"
    assert verification["errors"] == []
    assert all(item["status"] == "ok" for item in verification["checked_files"])

    inspected = inspect_research_bundle(bundle_dir)
    assert inspected["verification"]["valid"] is True
    assert inspected["manifest"]["workflow"] == "boin_boundaries"
    assert inspected["input_summary"]["workflow"] == "boin_boundaries"
    assert "target" in inspected["input_summary"]["param_keys"]
    assert "table" in inspected["output_summary"]["output_keys"]
    assert inspected["output_summary"]["has_html_report"] is False


def test_create_and_verify_html_bundle(tmp_path: Path) -> None:
    bundle_dir = tmp_path / "condis_html_bundle"
    manifest = create_research_bundle(
        "condis_study",
        {
            "observed_time": [1.0, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 10.0],
            "status": [1, 0, 1, 0, 1, 1, 0, 1, 0, 1],
            "method": "base",
        },
        bundle_dir,
    )

    assert set(manifest["files"].keys()) == {"input.json", "result.json", "report.html"}
    html_file = bundle_dir / "report.html"
    assert html_file.is_file()
    html_text = html_file.read_text(encoding="utf-8")
    assert "<html" in html_text.lower()

    proof_modules = {p["module"] for p in manifest["formal_proofs"]}
    assert "CondiS" in proof_modules

    verification = verify_research_bundle(bundle_dir)
    assert verification["valid"] is True
    assert len(verification["checked_files"]) == 3

    inspected = inspect_research_bundle(bundle_dir)
    assert inspected["verification"]["valid"] is True
    assert inspected["output_summary"]["has_html_report"] is True


def test_single_byte_tamper_on_result_json_detected(tmp_path: Path) -> None:
    bundle_dir = tmp_path / "tamper_bundle"
    create_research_bundle(
        "simon_two_stage",
        {"null_rate": 0.10, "alternative_rate": 0.30, "alpha": 0.05, "power": 0.80, "max_n": 60},
        bundle_dir,
    )

    # Alter a single byte of result.json while keeping exact same byte length
    result_path = bundle_dir / "result.json"
    raw = bytearray(result_path.read_bytes())
    idx = raw.index(b"simon_two_stage")
    raw[idx] = ord("S")  # 's' -> 'S' (1-byte change, identical file size)
    result_path.write_bytes(bytes(raw))

    verification = verify_research_bundle(bundle_dir)
    assert verification["valid"] is False
    assert any("SHA-256 mismatch" in err and "result.json" in err for err in verification["errors"])
    by_file = {item["file"]: item for item in verification["checked_files"]}
    assert by_file["result.json"]["status"] == "tampered"
    assert by_file["result.json"]["expected_bytes"] == by_file["result.json"]["actual_bytes"]
    assert by_file["result.json"]["expected_sha256"] != by_file["result.json"]["actual_sha256"]
    assert by_file["input.json"]["status"] == "ok"


def test_missing_file_and_extra_file_detection(tmp_path: Path) -> None:
    bundle_dir = tmp_path / "missing_extra_bundle"
    create_research_bundle(
        "bayes_ess",
        {"model": "beta_binomial", "parameters": [2.0, 8.0]},
        bundle_dir,
    )

    # Add an unexpected extra file
    extra_file = bundle_dir / "rogue.txt"
    extra_file.write_text("untracked", encoding="utf-8")
    v_extra = verify_research_bundle(bundle_dir)
    assert v_extra["valid"] is False
    assert any("Unexpected extra file" in err and "rogue.txt" in err for err in v_extra["errors"])

    # Remove extra file and delete a tracked file
    extra_file.unlink()
    (bundle_dir / "input.json").unlink()
    v_missing = verify_research_bundle(bundle_dir)
    assert v_missing["valid"] is False
    assert any("Missing bundle file" in err and "input.json" in err for err in v_missing["errors"])
    by_file = {item["file"]: item for item in v_missing["checked_files"]}
    assert by_file["input.json"]["status"] == "missing"


def test_verify_handles_missing_and_corrupt_manifest(tmp_path: Path) -> None:
    # Non-existent directory
    v_none = verify_research_bundle(tmp_path / "does_not_exist")
    assert v_none["valid"] is False
    assert v_none["errors"]

    # Directory without manifest.json
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    v_empty = verify_research_bundle(empty_dir)
    assert v_empty["valid"] is False
    assert any("Missing manifest.json" in err for err in v_empty["errors"])

    # Corrupt manifest JSON
    corrupt_dir = tmp_path / "corrupt"
    corrupt_dir.mkdir()
    (corrupt_dir / "manifest.json").write_text("{bad json", encoding="utf-8")
    v_corrupt = verify_research_bundle(corrupt_dir)
    assert v_corrupt["valid"] is False
    assert any("Failed to parse manifest.json" in err for err in v_corrupt["errors"])

    # Wrong schema + path traversal attempt
    bad_schema_dir = tmp_path / "bad_schema"
    bad_schema_dir.mkdir()
    (bad_schema_dir / "manifest.json").write_text(
        json.dumps(
            {
                "schema": "wrong.schema",
                "version": 99,
                "workflow": "boin_boundaries",
                "files": {"../escape.json": {"sha256": "0" * 64, "bytes": 1}},
            }
        ),
        encoding="utf-8",
    )
    v_bad = verify_research_bundle(bad_schema_dir)
    assert v_bad["valid"] is False
    assert any("Unexpected manifest schema" in err for err in v_bad["errors"])
    assert any("Unexpected manifest version" in err for err in v_bad["errors"])
    assert any("Unsafe file path" in err for err in v_bad["errors"])
