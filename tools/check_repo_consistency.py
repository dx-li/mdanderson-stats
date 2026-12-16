"""Repository consistency checks for catalog, docs, notices, and public exports."""

from __future__ import annotations

import argparse
import importlib
import json
import re
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

EXPECTED_CATALOG_COUNT = 138
EXPECTED_CATALOG_KEYS = (
    "id",
    "name",
    "kind",
    "detail_url",
    "application_url",
    "references",
    "downloads",
    "retrieval_error",
    "status",
    "implemented_features",
    "validation",
)
VALID_STATUSES = frozenset({"implemented", "partial", "pending"})

_STATUS_SUMMARY_MAP = {
    "Implemented": "implemented",
    "Partial": "partial",
    "Pending": "pending",
}
_SECTION_STATUS_MAP = {
    "## Implemented": "implemented",
    "## Partially implemented": "partial",
    "## Pending": "pending",
}

_SUMMARY_ROW_RE = re.compile(r"^\|\s*(Implemented|Partial|Pending)\s*\|\s*(\d+)\s*\|")
_ENTRY_ID_RE = re.compile(r"\[(?:desktop|online)\s+#(\d+)\]\([^)]+\)")
_FENCED_CODE_RE = re.compile(r"```.*?```", flags=re.DOTALL)
_INLINE_CODE_RE = re.compile(r"`[^`\n]+`")
_MARKDOWN_LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")
_NOTICE_REF_RE = re.compile(r"\bnotices/[A-Za-z0-9._-]+")


def default_repo_root() -> Path:
    """Return the repository root directory inferred from this script's location."""
    return Path(__file__).resolve().parents[1]


def check_catalog_schema(
    repo_root: Path,
) -> tuple[list[str], dict[int, str], dict[str, int]]:
    """Validate src/mdanderson_stats/catalog.json schema, IDs, and statuses."""
    errors: list[str] = []
    catalog_path = repo_root / "src" / "mdanderson_stats" / "catalog.json"
    if not catalog_path.is_file():
        return [f"Missing catalog file: {catalog_path}"], {}, {}

    payload = json.loads(catalog_path.read_text(encoding="utf-8"))
    entries = payload.get("entries")
    if not isinstance(entries, list):
        return ["catalog.json must contain a top-level 'entries' list"], {}, {}

    if len(entries) != EXPECTED_CATALOG_COUNT:
        errors.append(f"catalog.json has {len(entries)} entries; expected {EXPECTED_CATALOG_COUNT}")

    id_to_status: dict[int, str] = {}
    counts: Counter[str] = Counter()

    for index, entry in enumerate(entries):
        if not isinstance(entry, dict):
            errors.append(f"catalog.json entry[{index}] is not a JSON object")
            continue

        keys = tuple(entry.keys())
        if keys != EXPECTED_CATALOG_KEYS:
            errors.append(
                f"catalog.json entry[{index}] keys {keys!r} do not match expected "
                f"{EXPECTED_CATALOG_KEYS!r}"
            )

        entry_id = entry.get("id")
        if not isinstance(entry_id, int) or isinstance(entry_id, bool):
            errors.append(f"catalog.json entry[{index}] has non-integer id: {entry_id!r}")
            continue

        if entry_id in id_to_status:
            errors.append(f"catalog.json contains duplicate entry id #{entry_id}")
            continue

        status = entry.get("status")
        if status not in VALID_STATUSES:
            errors.append(
                f"catalog.json entry #{entry_id} has invalid status {status!r}; "
                f"expected one of {sorted(VALID_STATUSES)}"
            )
            continue

        id_to_status[entry_id] = status
        counts[status] += 1

    return errors, id_to_status, {status: counts[status] for status in sorted(VALID_STATUSES)}


def check_software_status_sync(repo_root: Path) -> list[str]:
    """Verify catalog.json and docs/software-status.md counts and per-ID sections match."""
    errors, catalog_statuses, catalog_counts = check_catalog_schema(repo_root)
    status_path = repo_root / "docs" / "software-status.md"
    if not status_path.is_file():
        return [*errors, f"Missing software status file: {status_path}"]

    lines = status_path.read_text(encoding="utf-8").splitlines()

    summary_counts: dict[str, int] = {}
    section_statuses: dict[int, str] = {}
    current_section: str | None = None

    for line_no, raw_line in enumerate(lines, start=1):
        line = raw_line.strip()
        if line.startswith("## "):
            current_section = _SECTION_STATUS_MAP.get(line)
            continue

        if current_section is None:
            summary_match = _SUMMARY_ROW_RE.match(line)
            if summary_match:
                label, count_text = summary_match.groups()
                summary_counts[_STATUS_SUMMARY_MAP[label]] = int(count_text)
            continue

        if not line.startswith("|"):
            continue
        id_match = _ENTRY_ID_RE.search(line)
        if not id_match:
            continue

        entry_id = int(id_match.group(1))
        if entry_id in section_statuses:
            errors.append(f"docs/software-status.md line {line_no}: duplicate entry #{entry_id}")
            continue
        section_statuses[entry_id] = current_section

    for status in sorted(VALID_STATUSES):
        if status not in summary_counts:
            errors.append(f"docs/software-status.md summary table missing '{status}' row")
        elif status in catalog_counts and summary_counts[status] != catalog_counts[status]:
            errors.append(
                f"docs/software-status.md summary count for '{status}' is "
                f"{summary_counts[status]}, but catalog.json has {catalog_counts[status]}"
            )

    catalog_ids = set(catalog_statuses)
    doc_ids = set(section_statuses)

    missing_in_doc = sorted(catalog_ids - doc_ids)
    if missing_in_doc:
        errors.append(f"IDs in catalog.json missing from docs/software-status.md: {missing_in_doc}")

    extra_in_doc = sorted(doc_ids - catalog_ids)
    if extra_in_doc:
        errors.append(f"IDs in docs/software-status.md missing from catalog.json: {extra_in_doc}")

    for entry_id in sorted(catalog_ids & doc_ids):
        if catalog_statuses[entry_id] != section_statuses[entry_id]:
            errors.append(
                f"Entry #{entry_id} status mismatch: catalog.json='{catalog_statuses[entry_id]}', "
                f"docs/software-status.md='{section_statuses[entry_id]}'"
            )

    return errors


def _markdown_files_to_check(repo_root: Path) -> list[Path]:
    files: list[Path] = []
    for name in ("README.md", "CONTRIBUTING.md", "LICENSE.md", "THIRD_PARTY_NOTICES.md"):
        candidate = repo_root / name
        if candidate.is_file():
            files.append(candidate)
    docs_dir = repo_root / "docs"
    if docs_dir.is_dir():
        files.extend(sorted(docs_dir.glob("*.md")))
    research_dir = repo_root / "research"
    if research_dir.is_dir():
        files.extend(sorted(research_dir.glob("*.md")))
    return files


def _clean_link_target(raw_target: str) -> str:
    target = raw_target.strip()
    if target.startswith("<") and ">" in target:
        target = target[1 : target.index(">")].strip()
    else:
        # Strip optional Markdown link title after whitespace.
        target = target.split(None, 1)[0]
    return target


def check_markdown_links(repo_root: Path) -> list[str]:
    """Verify relative Markdown links across top-level, docs/, and research/ files."""
    errors: list[str] = []
    resolved_root = repo_root.resolve()

    for md_path in _markdown_files_to_check(repo_root):
        text = md_path.read_text(encoding="utf-8")
        cleaned = _INLINE_CODE_RE.sub("", _FENCED_CODE_RE.sub("", text))

        for match in _MARKDOWN_LINK_RE.finditer(cleaned):
            raw = match.group(1).strip()
            if not raw:
                continue
            target = _clean_link_target(raw)
            if not target or target.startswith(("http://", "https://", "mailto:", "#")):
                continue

            path_part = target.split("#", 1)[0]
            if not path_part:
                continue

            resolved = (md_path.parent / path_part).resolve()
            rel_source = md_path.relative_to(repo_root)
            try:
                resolved.relative_to(resolved_root)
            except ValueError:
                errors.append(f"{rel_source}: relative link escapes repository root: {raw!r}")
                continue

            if not resolved.exists():
                errors.append(f"{rel_source}: broken relative link {raw!r}")

    return errors


def check_notices_bijection(repo_root: Path) -> list[str]:
    """Verify notices/*.txt bijectively match notices/... references in THIRD_PARTY_NOTICES.md."""
    errors: list[str] = []
    notices_dir = repo_root / "notices"
    tpn_path = repo_root / "THIRD_PARTY_NOTICES.md"

    if not notices_dir.is_dir():
        return [f"Missing notices directory: {notices_dir}"]
    if not tpn_path.is_file():
        return [f"Missing third-party notices file: {tpn_path}"]

    notice_files: set[str] = set()
    for path in sorted(notices_dir.iterdir()):
        if not path.is_file():
            errors.append(f"Unexpected non-file entry in notices/: {path.name}")
            continue
        if path.suffix != ".txt":
            errors.append(f"Unexpected non-.txt file in notices/: {path.name}")
            continue
        notice_files.add(f"notices/{path.name}")

    tpn_text = tpn_path.read_text(encoding="utf-8")
    referenced = set(_NOTICE_REF_RE.findall(tpn_text))

    unreferenced = sorted(notice_files - referenced)
    if unreferenced:
        errors.append(f"Files in notices/ not referenced in THIRD_PARTY_NOTICES.md: {unreferenced}")

    missing_files = sorted(referenced - notice_files)
    if missing_files:
        errors.append(
            f"References in THIRD_PARTY_NOTICES.md missing from notices/: {missing_files}"
        )

    return errors


def check_public_exports() -> list[str]:
    """Verify mdanderson_stats.__all__ has no duplicates and every symbol resolves."""
    errors: list[str] = []
    pkg = importlib.import_module("mdanderson_stats")
    exports = getattr(pkg, "__all__", None)
    if not isinstance(exports, list | tuple) or not exports:
        return ["mdanderson_stats.__all__ must be a non-empty sequence"]

    seen: set[str] = set()
    duplicates: list[str] = []
    for symbol in exports:
        if not isinstance(symbol, str):
            errors.append(f"Non-string entry in mdanderson_stats.__all__: {symbol!r}")
            continue
        if symbol in seen:
            duplicates.append(symbol)
        else:
            seen.add(symbol)
        if not hasattr(pkg, symbol):
            errors.append(f"Symbol in mdanderson_stats.__all__ cannot be resolved: {symbol!r}")

    if duplicates:
        errors.append(f"Duplicate symbols in mdanderson_stats.__all__: {sorted(set(duplicates))}")

    return errors


def run_all_checks(repo_root: Path) -> list[str]:
    """Run all repository consistency checks and return combined error messages."""
    errors: list[str] = []
    errors.extend(check_software_status_sync(repo_root))
    errors.extend(check_markdown_links(repo_root))
    errors.extend(check_notices_bijection(repo_root))
    errors.extend(check_public_exports())
    return errors


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check repository metadata consistency.")
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=default_repo_root(),
        help="Repository root directory (default: inferred from script path).",
    )
    args = parser.parse_args(argv)
    errors = run_all_checks(args.repo_root.resolve())
    if errors:
        for err in errors:
            print(f"ERROR: {err}", file=sys.stderr)
        print(f"Consistency check failed with {len(errors)} error(s).", file=sys.stderr)
        return 1
    print("All repository consistency checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
