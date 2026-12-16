"""Tests for repository catalog, docs, notices, and public export consistency."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import ModuleType

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_checker() -> ModuleType:
    script = REPO_ROOT / "tools" / "check_repo_consistency.py"
    spec = importlib.util.spec_from_file_location("check_repo_consistency", script)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


CHECKER = _load_checker()


def test_catalog_schema_and_counts() -> None:
    errors, id_to_status, counts = CHECKER.check_catalog_schema(REPO_ROOT)
    assert errors == []
    assert len(id_to_status) == 138
    assert counts == {"implemented": 108, "partial": 26, "pending": 4}


def test_catalog_and_software_status_sync() -> None:
    assert CHECKER.check_software_status_sync(REPO_ROOT) == []


def test_markdown_relative_links() -> None:
    assert CHECKER.check_markdown_links(REPO_ROOT) == []


def test_notices_bijection() -> None:
    assert CHECKER.check_notices_bijection(REPO_ROOT) == []


def test_public_exports_hygiene() -> None:
    assert CHECKER.check_public_exports() == []


def test_cli_main_passes() -> None:
    assert CHECKER.main(["--repo-root", str(REPO_ROOT)]) == 0


def test_checker_detects_broken_link_and_notice_mismatch(tmp_path: Path) -> None:
    (tmp_path / "docs").mkdir()
    (tmp_path / "notices").mkdir()
    (tmp_path / "README.md").write_text(
        "[ok](docs/good.md#sec)\n[broken](docs/missing.md#anchor)\n",
        encoding="utf-8",
    )
    (tmp_path / "docs" / "good.md").write_text("# Sec\n", encoding="utf-8")
    (tmp_path / "notices" / "a.txt").write_text("license a\n", encoding="utf-8")
    (tmp_path / "notices" / "orphan.txt").write_text("orphan\n", encoding="utf-8")
    (tmp_path / "THIRD_PARTY_NOTICES.md").write_text(
        "[a](notices/a.txt) and [missing](notices/missing.txt)\n",
        encoding="utf-8",
    )

    link_errors = CHECKER.check_markdown_links(tmp_path)
    assert len(link_errors) == 2
    assert any("docs/missing.md#anchor" in e for e in link_errors)
    assert any("notices/missing.txt" in e for e in link_errors)

    notice_errors = CHECKER.check_notices_bijection(tmp_path)
    assert len(notice_errors) == 2
    assert any("notices/orphan.txt" in e for e in notice_errors)
    assert any("notices/missing.txt" in e for e in notice_errors)


def test_checker_detects_catalog_status_mismatch(tmp_path: Path) -> None:
    catalog_dir = tmp_path / "src" / "mdanderson_stats"
    catalog_dir.mkdir(parents=True)
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()

    entry = {
        "id": 1,
        "name": "Example",
        "kind": "online",
        "detail_url": "https://example.org",
        "application_url": "https://example.org",
        "references": [],
        "downloads": [],
        "retrieval_error": None,
        "status": "implemented",
        "implemented_features": [],
        "validation": [],
    }
    (catalog_dir / "catalog.json").write_text(
        json.dumps({"entries": [entry]}),
        encoding="utf-8",
    )
    (docs_dir / "software-status.md").write_text(
        "| Implemented | 0 |\n"
        "| Partial | 1 |\n"
        "| Pending | 0 |\n\n"
        "## Implemented\n\n"
        "## Partially implemented\n"
        "| Example | [online #1](https://example.org) | [Guide](ex.md) |\n\n"
        "## Pending\n",
        encoding="utf-8",
    )

    errors = CHECKER.check_software_status_sync(tmp_path)
    assert any("138" in e for e in errors)
    assert any("summary count for 'implemented'" in e for e in errors)
    assert any("Entry #1 status mismatch" in e for e in errors)
