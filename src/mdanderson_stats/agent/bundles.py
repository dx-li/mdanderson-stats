"""Reproducible research artifact bundles with SHA-256 integrity verification."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import sys
import tempfile
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import scipy

from .registry import get_workflow_schema, list_formal_proofs, run_workflow

__all__ = [
    "BUNDLE_SCHEMA",
    "BUNDLE_VERSION",
    "create_research_bundle",
    "verify_research_bundle",
    "inspect_research_bundle",
]

BUNDLE_SCHEMA = "mdanderson-stats.research-bundle"
BUNDLE_VERSION = 1


def _canonical_json_bytes(payload: Any) -> bytes:
    text = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)
    return (text + "\n").encode("utf-8")


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    """Atomically write bytes to ``path`` using a same-directory temp file and os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _sha256_file(path: Path) -> tuple[str, int]:
    digest = hashlib.sha256()
    total = 0
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(65536)
            if not chunk:
                break
            digest.update(chunk)
            total += len(chunk)
    return digest.hexdigest(), total


def _package_version() -> str:
    try:
        return importlib.metadata.version("mdanderson-stats")
    except importlib.metadata.PackageNotFoundError:
        return "0.1.0"


def _environment_metadata() -> dict[str, str]:
    return {
        "package_version": _package_version(),
        "python": sys.version.split()[0],
        "numpy": str(np.__version__),
        "scipy": str(scipy.__version__),
        "platform": platform.platform(),
    }


def _matching_formal_proofs(catalog_ids: list[int]) -> list[dict[str, Any]]:
    cid_set = set(catalog_ids)
    matched: list[dict[str, Any]] = []
    for proof in list_formal_proofs():
        if any(cid in cid_set for cid in proof["catalog_ids"]):
            matched.append(
                {
                    "module": proof["module"],
                    "lean_file": proof["lean_file"],
                    "source": proof["source"],
                    "theorem_count": proof["theorem_count"],
                    "theorems": [t["name"] for t in proof["theorems"]],
                }
            )
    return matched


def _is_safe_relative_filename(name: str) -> bool:
    if not isinstance(name, str) or not name or name.startswith("/") or "\\" in name:
        return False
    parts = Path(name).parts
    if not parts or any(p in ("", ".", "..") for p in parts):
        return False
    return True


def create_research_bundle(
    workflow: str,
    params: dict[str, Any],
    output_dir: str | Path,
    *,
    title: str | None = None,
    notes: str | None = None,
) -> dict[str, Any]:
    """Execute ``workflow`` and atomically write a SHA-256 verified research bundle."""
    if title is not None and not isinstance(title, str):
        raise ValueError("title must be a string or None")
    if notes is not None and not isinstance(notes, str):
        raise ValueError("notes must be a string or None")

    spec = get_workflow_schema(workflow)
    result = run_workflow(workflow, params)

    out_path = Path(output_dir).expanduser().resolve()
    out_path.mkdir(parents=True, exist_ok=True)

    input_payload = {
        "workflow": result["workflow"],
        "params": result["inputs"],
    }
    result_payload = {
        "workflow": result["workflow"],
        "catalog_ids": result["catalog_ids"],
        "outputs": result["outputs"],
        "caveats": result["caveats"],
        "citations": result["citations"],
    }

    written_files: dict[str, dict[str, Any]] = {}

    input_bytes = _canonical_json_bytes(input_payload)
    input_file = out_path / "input.json"
    _atomic_write_bytes(input_file, input_bytes)
    written_files["input.json"] = {
        "sha256": hashlib.sha256(input_bytes).hexdigest(),
        "bytes": len(input_bytes),
    }

    result_bytes = _canonical_json_bytes(result_payload)
    result_file = out_path / "result.json"
    _atomic_write_bytes(result_file, result_bytes)
    written_files["result.json"] = {
        "sha256": hashlib.sha256(result_bytes).hexdigest(),
        "bytes": len(result_bytes),
    }

    html_content = result.get("html")
    if isinstance(html_content, str):
        html_bytes = html_content.encode("utf-8")
        html_file = out_path / "report.html"
        _atomic_write_bytes(html_file, html_bytes)
        written_files["report.html"] = {
            "sha256": hashlib.sha256(html_bytes).hexdigest(),
            "bytes": len(html_bytes),
        }

    manifest: dict[str, Any] = {
        "schema": BUNDLE_SCHEMA,
        "version": BUNDLE_VERSION,
        "created_utc": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "title": title if title is not None else spec["title"],
        "notes": notes,
        "workflow": result["workflow"],
        "catalog_ids": list(result["catalog_ids"]),
        "environment": _environment_metadata(),
        "formal_proofs": _matching_formal_proofs(list(result["catalog_ids"])),
        "files": written_files,
    }
    manifest_bytes = _canonical_json_bytes(manifest)
    _atomic_write_bytes(out_path / "manifest.json", manifest_bytes)

    return {**manifest, "bundle_dir": str(out_path)}


def verify_research_bundle(bundle_dir: str | Path) -> dict[str, Any]:
    """Verify integrity (SHA-256, byte size, missing/extra files) of a research bundle."""
    root = Path(bundle_dir).expanduser().resolve()
    errors: list[str] = []
    checked_files: list[dict[str, Any]] = []
    workflow_name: str | None = None

    if not root.exists() or not root.is_dir():
        return {
            "valid": False,
            "bundle_dir": str(root),
            "workflow": None,
            "checked_files": [],
            "errors": [f"Bundle directory does not exist or is not a directory: {root}"],
        }

    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        return {
            "valid": False,
            "bundle_dir": str(root),
            "workflow": None,
            "checked_files": [],
            "errors": ["Missing manifest.json"],
        }

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return {
            "valid": False,
            "bundle_dir": str(root),
            "workflow": None,
            "checked_files": [],
            "errors": [f"Failed to parse manifest.json: {exc}"],
        }

    if not isinstance(manifest, Mapping):
        errors.append("manifest.json must contain a JSON object")
    else:
        if manifest.get("schema") != BUNDLE_SCHEMA:
            errors.append(
                f"Unexpected manifest schema: {manifest.get('schema')!r} "
                f"(expected {BUNDLE_SCHEMA!r})"
            )
        if manifest.get("version") != BUNDLE_VERSION:
            errors.append(
                f"Unexpected manifest version: {manifest.get('version')!r} "
                f"(expected {BUNDLE_VERSION})"
            )
        wf = manifest.get("workflow")
        if isinstance(wf, str) and wf:
            workflow_name = wf
        else:
            errors.append("manifest.json is missing a valid 'workflow' string")

        files_map = manifest.get("files")
        if not isinstance(files_map, Mapping) or not files_map:
            errors.append("manifest.json must contain a non-empty 'files' mapping")
            files_map = {}

        expected_rel_paths: set[str] = {"manifest.json"}
        for rel_name, meta in files_map.items():
            if not _is_safe_relative_filename(rel_name):
                errors.append(f"Unsafe file path in manifest: {rel_name!r}")
                continue
            expected_rel_paths.add(rel_name)
            file_path = (root / rel_name).resolve()
            try:
                file_path.relative_to(root)
            except ValueError:
                errors.append(f"Manifest path escapes bundle directory: {rel_name!r}")
                continue

            if not isinstance(meta, Mapping):
                errors.append(f"Invalid metadata entry for {rel_name!r}")
                continue

            expected_sha = meta.get("sha256")
            expected_bytes = meta.get("bytes")
            if not isinstance(expected_sha, str) or not isinstance(expected_bytes, int):
                errors.append(f"Invalid sha256/bytes metadata for {rel_name!r}")
                continue

            if not file_path.is_file():
                errors.append(f"Missing bundle file: {rel_name}")
                checked_files.append(
                    {
                        "file": rel_name,
                        "status": "missing",
                        "expected_sha256": expected_sha,
                        "actual_sha256": None,
                        "expected_bytes": expected_bytes,
                        "actual_bytes": None,
                    }
                )
                continue

            actual_sha, actual_bytes = _sha256_file(file_path)
            file_ok = actual_sha == expected_sha and actual_bytes == expected_bytes
            if not file_ok:
                if actual_bytes != expected_bytes:
                    errors.append(
                        f"Byte size mismatch for {rel_name}: "
                        f"expected {expected_bytes}, got {actual_bytes}"
                    )
                if actual_sha != expected_sha:
                    errors.append(
                        f"SHA-256 mismatch for {rel_name}: "
                        f"expected {expected_sha}, got {actual_sha}"
                    )
            checked_files.append(
                {
                    "file": rel_name,
                    "status": "ok" if file_ok else "tampered",
                    "expected_sha256": expected_sha,
                    "actual_sha256": actual_sha,
                    "expected_bytes": expected_bytes,
                    "actual_bytes": actual_bytes,
                }
            )

        # Detect unexpected extra files anywhere inside bundle_dir
        for item in sorted(root.rglob("*")):
            if item.is_file():
                rel = item.relative_to(root).as_posix()
                if rel not in expected_rel_paths:
                    errors.append(f"Unexpected extra file in bundle: {rel}")

    return {
        "valid": len(errors) == 0,
        "bundle_dir": str(root),
        "workflow": workflow_name,
        "checked_files": checked_files,
        "errors": errors,
    }


def inspect_research_bundle(bundle_dir: str | Path) -> dict[str, Any]:
    """Return manifest, verification status, and structured input/output summary."""
    root = Path(bundle_dir).expanduser().resolve()
    verification = verify_research_bundle(root)

    manifest: dict[str, Any] | None = None
    manifest_path = root / "manifest.json"
    if manifest_path.is_file():
        try:
            loaded_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if isinstance(loaded_manifest, dict):
                manifest = loaded_manifest
        except (OSError, json.JSONDecodeError):
            manifest = None

    input_summary: dict[str, Any] | None = None
    input_path = root / "input.json"
    if input_path.is_file():
        try:
            input_data = json.loads(input_path.read_text(encoding="utf-8"))
            if isinstance(input_data, dict):
                params = input_data.get("params")
                input_summary = {
                    "workflow": input_data.get("workflow"),
                    "param_keys": sorted(params.keys()) if isinstance(params, dict) else [],
                    "params": params,
                }
        except (OSError, json.JSONDecodeError):
            input_summary = None

    output_summary: dict[str, Any] | None = None
    result_path = root / "result.json"
    if result_path.is_file():
        try:
            result_data = json.loads(result_path.read_text(encoding="utf-8"))
            if isinstance(result_data, dict):
                outputs = result_data.get("outputs")
                output_summary = {
                    "workflow": result_data.get("workflow"),
                    "catalog_ids": result_data.get("catalog_ids"),
                    "output_keys": sorted(outputs.keys()) if isinstance(outputs, dict) else [],
                    "caveat_count": len(result_data.get("caveats") or ()),
                    "citation_count": len(result_data.get("citations") or ()),
                    "has_html_report": (root / "report.html").is_file(),
                }
        except (OSError, json.JSONDecodeError):
            output_summary = None

    return {
        "bundle_dir": str(root),
        "verification": verification,
        "manifest": manifest,
        "input_summary": input_summary,
        "output_summary": output_summary,
    }
