"""Agent-native capability registry for mdanderson-stats.

Provides structured discovery, strict JSON-Schema validation, execution, and
formal-proof traceability across the MD Anderson biostatistics software catalog
and 22 directly executable statistical workflows.
"""

from __future__ import annotations

import dataclasses
import functools
import json
import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from importlib import resources
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np

from ..bayes_ess_study import BayesESSStudy
from ..bcstte_report import (
    BCSTTE_FAMILIES,
    BCSTTEFamily,
    CompleteFamilyPrior,
    ExponentialPrior,
    GaussianLogPrior,
    LognormalNIGPrior,
    compare_bcstte_complete,
    compare_bcstte_rounded,
)
from ..bfmonitor_calibration import RoundingPolicy, calibrate_imom_shape
from ..bfmonitor_report import BFMonitorStudy, MonitoringPurpose, bfmonitor_report
from ..binary_sample_size import binary_proportion_sample_size
from ..bmacrm_calibration import bmacrm_skeleton_nonequivalence, calibrate_bmacrm_skeletons
from ..boin import BOINDesign
from ..boin12 import BOIN12Design, rank_desirability
from ..boin12_report import BOIN12ReportScenario, boin12_report
from ..boin_combination import BOINCombDesign
from ..boin_combination_report import boin_combination_desirability_table
from ..boin_simulation import simulate_boin
from ..condis_study import (
    CondiSLearnerMethod,
    CondiSStudy,
    CondiSStudyMethod,
    evaluate_condis_prediction_split,
    run_condis_study,
)
from ..interaction_index import interaction_index_ray
from ..interaction_index_pooled import interaction_index_pooled_error
from ..keyboard import KeyboardDesign
from ..keyboard_combination import KeyboardCombDesign
from ..keyboard_combination_report import (
    KeyboardCombReportScenario,
    keyboard_combination_report,
)
from ..median_effect import fit_median_effect
from ..merit_search import merit_sample_size
from ..parameter_distribution import ParameterDistribution
from ..rbop2_paired import PairedEndpoint, rbop2_paired_design
from ..rbop2_parametric import GridPreset, MonitoringMode, calibrate_rbop2_binary_parametric
from ..simon_two_stage import simon_two_stage
from ..survival_contour_study import SurvivalContourStudy, SurvivalFamily
from ..survival_sample_size import survival_sample_size
from ..tite_boin_simulation import simulate_tite_boin
from ..uboin_conduct import UBOINDesign
from ..uboin_report import UBOINReportScenario, uboin_report

__all__ = [
    "search_catalog",
    "get_software_entry",
    "list_workflows",
    "get_workflow_schema",
    "run_workflow",
    "list_formal_proofs",
]

JSON_SCHEMA_DRAFT_2020_12 = "https://json-schema.org/draft/2020-12/schema"
_VALID_STATUSES = frozenset({"implemented", "partial", "pending"})
_VALID_KINDS = frozenset({"desktop", "online"})

_THEOREM_RE = re.compile(r"^(?:theorem|lemma)\s+([A-Za-z_][A-Za-z0-9_.']*)\b")
_PYTHON_MOD_RE = re.compile(r"src/mdanderson_stats/[A-Za-z0-9_./-]+\.py")


# ---------------------------------------------------------------------------
# Strict JSON sanitization
# ---------------------------------------------------------------------------


def _to_json_safe(value: Any) -> Any:
    """Recursively convert values into strictly RFC 8259 JSON-serializable primitives."""
    if value is None or isinstance(value, str):
        return value
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        fval = float(value)
        if math.isnan(fval):
            return None
        if math.isinf(fval):
            return "inf" if fval > 0 else "-inf"
        return fval
    if isinstance(value, Fraction):
        return float(value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        if value.ndim == 0:
            return _to_json_safe(value.item())
        return [_to_json_safe(item) for item in value.tolist()]
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {
            f.name: _to_json_safe(getattr(value, f.name))
            for f in dataclasses.fields(value)
            if not f.name.startswith("_")
        }
    if isinstance(value, Mapping):
        return {str(k): _to_json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_to_json_safe(item) for item in value]
    raise TypeError(f"Value of type {type(value).__name__} is not JSON-serializable")


# ---------------------------------------------------------------------------
# Strict JSON Schema Draft 2020-12 parameter validator
# ---------------------------------------------------------------------------


def _is_int(value: Any) -> bool:
    return isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_))


def _is_number(value: Any) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return False
    if isinstance(value, (int, float, np.integer, np.floating)):
        return math.isfinite(float(value))
    return False


def _validate_value(value: Any, schema: Mapping[str, Any], path: str) -> Any:
    """Validate and normalize a value against a JSON Schema subset."""
    if "anyOf" in schema:
        errors: list[str] = []
        for option in schema["anyOf"]:
            try:
                return _validate_value(value, option, path)
            except ValueError as exc:
                errors.append(str(exc))
        raise ValueError(f"{path}: value did not match any allowed schema ({'; '.join(errors)})")

    schema_type = schema.get("type")
    if isinstance(schema_type, list):
        if value is None and "null" in schema_type:
            return None
        allowed_non_null = [t for t in schema_type if t != "null"]
        last_err: Exception | None = None
        for t in allowed_non_null:
            sub = dict(schema)
            sub["type"] = t
            try:
                return _validate_value(value, sub, path)
            except ValueError as exc:
                last_err = exc
        raise ValueError(
            f"{path}: expected one of {schema_type}, got {type(value).__name__}"
            + (f" ({last_err})" if last_err else "")
        )

    if schema_type == "null":
        if value is not None:
            raise ValueError(f"{path}: expected null, got {type(value).__name__}")
        return None

    if schema_type == "boolean":
        if not isinstance(value, (bool, np.bool_)):
            raise ValueError(f"{path}: expected boolean, got {type(value).__name__}")
        result: Any = bool(value)

    elif schema_type == "integer":
        if not _is_int(value):
            raise ValueError(f"{path}: expected integer, got {type(value).__name__}")
        result = int(value)
        _check_numeric_bounds(result, schema, path)

    elif schema_type == "number":
        if not _is_number(value):
            raise ValueError(f"{path}: expected finite number, got {value!r}")
        result = float(value)
        _check_numeric_bounds(result, schema, path)

    elif schema_type == "string":
        if not isinstance(value, str):
            raise ValueError(f"{path}: expected string, got {type(value).__name__}")
        min_len = schema.get("minLength")
        max_len = schema.get("maxLength")
        if min_len is not None and len(value) < int(min_len):
            raise ValueError(f"{path}: string length must be >= {min_len}")
        if max_len is not None and len(value) > int(max_len):
            raise ValueError(f"{path}: string length must be <= {max_len}")
        result = value

    elif schema_type == "array":
        if not isinstance(value, (list, tuple)):
            raise ValueError(f"{path}: expected array, got {type(value).__name__}")
        min_items = schema.get("minItems")
        max_items = schema.get("maxItems")
        if min_items is not None and len(value) < int(min_items):
            raise ValueError(f"{path}: expected at least {min_items} items, got {len(value)}")
        if max_items is not None and len(value) > int(max_items):
            raise ValueError(f"{path}: expected at most {max_items} items, got {len(value)}")
        item_schema = schema.get("items")
        if isinstance(item_schema, Mapping):
            result = [
                _validate_value(item, item_schema, f"{path}[{idx}]")
                for idx, item in enumerate(value)
            ]
        else:
            result = [_to_json_safe(item) for item in value]

    elif schema_type == "object":
        if not isinstance(value, Mapping):
            raise ValueError(f"{path}: expected object, got {type(value).__name__}")
        properties: Mapping[str, Any] = schema.get("properties", {})
        required: Sequence[str] = schema.get("required", ())
        additional = schema.get("additionalProperties", True)

        out: dict[str, Any] = {}
        for key in required:
            if key not in value:
                raise ValueError(f"{path}.{key}: required parameter is missing")

        for key, raw_val in value.items():
            if not isinstance(key, str):
                raise ValueError(f"{path}: object keys must be strings, got {type(key).__name__}")
            if key in properties:
                out[key] = _validate_value(raw_val, properties[key], f"{path}.{key}")
            elif additional is False:
                allowed = ", ".join(sorted(properties))
                raise ValueError(f"{path}.{key}: unknown parameter {key!r} (allowed: {allowed})")
            elif isinstance(additional, Mapping):
                out[key] = _validate_value(raw_val, additional, f"{path}.{key}")
            else:
                out[key] = _to_json_safe(raw_val)

        for key, prop_schema in properties.items():
            if key not in out and "default" in prop_schema:
                out[key] = _to_json_safe(prop_schema["default"])

        min_props = schema.get("minProperties")
        if min_props is not None and len(out) < int(min_props):
            raise ValueError(f"{path}: expected at least {min_props} properties, got {len(out)}")

        result = out
    else:
        result = _to_json_safe(value)

    if "enum" in schema:
        allowed_values = schema["enum"]
        if result not in allowed_values:
            raise ValueError(f"{path}: value {result!r} not in allowed enum {allowed_values!r}")

    return result


def _check_numeric_bounds(value: int | float, schema: Mapping[str, Any], path: str) -> None:
    if "minimum" in schema and value < schema["minimum"]:
        raise ValueError(f"{path}: value {value} must be >= {schema['minimum']}")
    if "exclusiveMinimum" in schema and value <= schema["exclusiveMinimum"]:
        raise ValueError(f"{path}: value {value} must be > {schema['exclusiveMinimum']}")
    if "maximum" in schema and value > schema["maximum"]:
        raise ValueError(f"{path}: value {value} must be <= {schema['maximum']}")
    if "exclusiveMaximum" in schema and value >= schema["exclusiveMaximum"]:
        raise ValueError(f"{path}: value {value} must be < {schema['exclusiveMaximum']}")


def _schema_object(
    properties: dict[str, dict[str, Any]],
    required: Sequence[str] = (),
    *,
    include_draft: bool = True,
) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    if include_draft:
        obj["$schema"] = JSON_SCHEMA_DRAFT_2020_12
    obj["type"] = "object"
    obj["properties"] = properties
    obj["required"] = list(required)
    obj["additionalProperties"] = False
    return obj


# ---------------------------------------------------------------------------
# Software Catalog loading & search
# ---------------------------------------------------------------------------


@functools.lru_cache(maxsize=1)
def _load_catalog_entries() -> tuple[dict[str, Any], ...]:
    """Load bundled catalog.json via importlib.resources (wheel-safe)."""
    text = resources.files("mdanderson_stats").joinpath("catalog.json").read_text(encoding="utf-8")
    payload = json.loads(text)
    entries = payload.get("entries", [])
    return tuple(entries)


def _format_catalog_summary(entry: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "id": int(entry["id"]),
        "name": str(entry["name"]),
        "kind": str(entry["kind"]),
        "status": str(entry["status"]),
        "detail_url": entry.get("detail_url"),
        "application_url": entry.get("application_url"),
        "implemented_features": list(entry.get("implemented_features") or ()),
        "validation": list(entry.get("validation") or ()),
        "references": list(entry.get("references") or ()),
    }


def search_catalog(
    query: str = "",
    *,
    status: str | None = None,
    kind: str | None = None,
    limit: int = 20,
) -> list[dict[str, Any]]:
    """Search the bundled MD Anderson biostatistics software catalog."""
    if not isinstance(query, str):
        raise ValueError("query must be a string")
    if status is not None and status not in _VALID_STATUSES:
        raise ValueError(f"status must be one of {sorted(_VALID_STATUSES)}, got {status!r}")
    if kind is not None and kind not in _VALID_KINDS:
        raise ValueError(f"kind must be one of {sorted(_VALID_KINDS)}, got {kind!r}")
    if not _is_int(limit) or limit <= 0:
        raise ValueError("limit must be a positive integer")

    entries = _load_catalog_entries()
    filtered = [
        e
        for e in entries
        if (status is None or e.get("status") == status) and (kind is None or e.get("kind") == kind)
    ]

    q = query.strip().lower()
    if not q:
        return [_format_catalog_summary(e) for e in filtered[:limit]]

    tokens = [tok for tok in re.split(r"\s+", q) if tok]
    scored: list[tuple[int, int, dict[str, Any]]] = []
    for entry in filtered:
        eid_str = str(entry["id"])
        name_l = str(entry.get("name", "")).lower()
        features_l = " ".join(str(x) for x in (entry.get("implemented_features") or ())).lower()
        validation_l = " ".join(str(x) for x in (entry.get("validation") or ())).lower()
        haystack = f"{eid_str} {name_l} {features_l} {validation_l}"

        score = 0
        if q == eid_str:
            score += 100
        if q in name_l:
            score += 50
            if name_l.startswith(q):
                score += 20
        if q in haystack:
            score += 20
        elif all(tok in haystack for tok in tokens):
            score += 10
            for tok in tokens:
                if tok in name_l or tok == eid_str:
                    score += 8
        else:
            continue

        scored.append((score, int(entry["id"]), entry))

    scored.sort(key=lambda item: (-item[0], item[1]))
    return [_format_catalog_summary(item[2]) for item in scored[:limit]]


def get_software_entry(entry_id: int) -> dict[str, Any]:
    """Return the full catalog entry plus matching workflows and Lean formal proofs."""
    if not _is_int(entry_id):
        raise ValueError(f"entry_id must be an integer, got {entry_id!r}")

    target_id = int(entry_id)
    for entry in _load_catalog_entries():
        if int(entry["id"]) == target_id:
            result = _to_json_safe(dict(entry))
            matching_workflows = [
                spec.name for spec in _WORKFLOW_REGISTRY.values() if target_id in spec.catalog_ids
            ]
            matching_proofs = [
                {
                    "module": proof["module"],
                    "lean_file": proof["lean_file"],
                    "theorem_count": proof["theorem_count"],
                    "theorems": [t["name"] for t in proof["theorems"]],
                }
                for proof in list_formal_proofs()
                if target_id in proof["catalog_ids"]
            ]
            result["workflows"] = matching_workflows
            result["formal_proofs"] = matching_proofs
            return cast(dict[str, Any], result)

    raise KeyError(f"Unknown software catalog entry id: {target_id}")


# ---------------------------------------------------------------------------
# Formal proof traceability manifest (live Lean parser + wheel-safe fallback)
# ---------------------------------------------------------------------------


_EMBEDDED_FORMAL_PROOFS: dict[str, dict[str, Any]] = {
    "Core": {
        "module": "Core",
        "lean_file": "lean/MDAndersonStats/Core.lean",
        "description": (
            "Core exact-rational probability, simplex, and empirical rate helpers shared "
            "across all MD Anderson biostatistics Lean 4 formal proofs."
        ),
        "python_modules": [
            "src/mdanderson_stats/_validation.py",
        ],
        "catalog_ids": [120, 127, 128, 129, 142, 143, 148, 150, 154, 157],
        "theorems": [
            {
                "name": "isProb_of_strict",
                "doc": "Strict interior probabilities are valid.",
                "line": None,
            },
            {"name": "isProb_zero", "doc": "0 is a valid probability.", "line": None},
            {"name": "isProb_one", "doc": "1 is a valid probability.", "line": None},
            {
                "name": "natCast_pos_of_pos",
                "doc": "Positive Nat casts to positive Rat.",
                "line": None,
            },
            {"name": "natCast_nonneg", "doc": "Nat casts to non-negative Rat.", "line": None},
            {
                "name": "natCast_ne_zero_of_pos",
                "doc": "Positive Nat cast is nonzero.",
                "line": None,
            },
        ],
    },
    "BOIN": {
        "module": "BOIN",
        "lean_file": "lean/MDAndersonStats/BOIN.lean",
        "description": (
            "Formal verification of Phase I BOIN interval decision completeness, "
            "exclusivity, toxicity antitonicity, dose-step bounds, and permanent elimination."
        ),
        "python_modules": [
            "src/mdanderson_stats/boin.py",
            "src/mdanderson_stats/boin_simulation.py",
            "src/mdanderson_stats/tite_boin_simulation.py",
            "src/mdanderson_stats/boin_combination.py",
        ],
        "catalog_ids": [120, 128, 129],
        "theorems": [
            {
                "name": "boinDecision_eq_escalate_iff",
                "doc": "Exact escalation condition.",
                "line": None,
            },
            {
                "name": "boinDecision_eq_deescalate_iff",
                "doc": "Exact de-escalation condition.",
                "line": None,
            },
            {"name": "boinDecision_eq_stay_iff", "doc": "Exact stay condition.", "line": None},
            {
                "name": "boinDecision_complete_exclusive",
                "doc": "Decisions partition all outcomes.",
                "line": None,
            },
            {
                "name": "boinDecision_antitone_in_tox",
                "doc": "Higher toxicity never increases action.",
                "line": None,
            },
            {
                "name": "boinDecision_zero_tox_escalate",
                "doc": "Zero DLT always escalates.",
                "line": None,
            },
            {
                "name": "boinDecision_all_tox_deescalate",
                "doc": "All-DLT always de-escalates.",
                "line": None,
            },
            {
                "name": "nextDose_step_bound",
                "doc": "Single-step dose movement bound.",
                "line": None,
            },
            {
                "name": "nextDose_respects_elimination",
                "doc": "Eliminated doses are never selected.",
                "line": None,
            },
            {
                "name": "updateElimination_permanent",
                "doc": "Dose elimination is permanent.",
                "line": None,
            },
        ],
    },
    "Isotonic": {
        "module": "Isotonic",
        "lean_file": "lean/MDAndersonStats/Isotonic.lean",
        "description": (
            "Formal verification of Pool-Adjacent-Violators Algorithm (PAVA) isotonic "
            "regression monotonicity, weighted-sum conservation, probability-range "
            "preservation, idempotence, and WLS block-merge optimality."
        ),
        "python_modules": [
            "src/mdanderson_stats/isotonic.py",
            "src/mdanderson_stats/boin.py",
            "src/mdanderson_stats/keyboard.py",
            "src/mdanderson_stats/boin12.py",
            "src/mdanderson_stats/merit.py",
        ],
        "catalog_ids": [120, 127, 148, 160],
        "theorems": [
            {
                "name": "mergeBlocks_weighted_sum_conserved",
                "doc": "Block merge conserves weighted sum.",
                "line": None,
            },
            {
                "name": "mergeBlocks_avg_bounds",
                "doc": "Merged average stays within bounds.",
                "line": None,
            },
            {
                "name": "mergeBlocks_avg_wls_optimal",
                "doc": "Weighted average minimizes WLS loss.",
                "line": None,
            },
            {"name": "pava_monotone", "doc": "PAVA output is non-decreasing.", "line": None},
            {"name": "pava_length", "doc": "PAVA preserves sequence length.", "line": None},
            {
                "name": "pava_weighted_sum_conserved",
                "doc": "PAVA conserves total weighted sum.",
                "line": None,
            },
            {
                "name": "pava_bounds_preserved",
                "doc": "PAVA preserves interval bounds.",
                "line": None,
            },
            {
                "name": "pava_prob_preserved",
                "doc": "PAVA maps probabilities into [0, 1].",
                "line": None,
            },
            {
                "name": "pava_idempotent_on_sorted",
                "doc": "PAVA is idempotent on monotone inputs.",
                "line": None,
            },
        ],
    },
    "RBOP2": {
        "module": "RBOP2",
        "lean_file": "lean/MDAndersonStats/RBOP2.lean",
        "description": (
            "Formal verification of randomized two-arm BOP2 and Bayesian sequential "
            "monitoring cutoffs, open-support endpoints, simplex conservation, and arm splits."
        ),
        "python_modules": [
            "src/mdanderson_stats/rbop2_binary.py",
            "src/mdanderson_stats/rbop2_parametric.py",
            "src/mdanderson_stats/rbop2_paired.py",
            "src/mdanderson_stats/bop2_binary.py",
            "src/mdanderson_stats/bfmonitor_report.py",
        ],
        "catalog_ids": [143, 150],
        "theorems": [
            {
                "name": "evalSequentialLooks_early_stop_absorbs",
                "doc": "Early stop absorbs future looks.",
                "line": None,
            },
            {
                "name": "upper_one_never_triggers_superiority",
                "doc": "Open-support upper cutoff pU=1 invariant.",
                "line": None,
            },
            {
                "name": "lower_zero_never_triggers_futility",
                "doc": "Open-support lower cutoff pL=0 invariant.",
                "line": None,
            },
            {
                "name": "futility_superiority_exclusive",
                "doc": "Strict cutoffs prevent simultaneous stop.",
                "line": None,
            },
            {
                "name": "stoppingDistribution_isSimplex",
                "doc": "Stopping outcomes form a simplex.",
                "line": None,
            },
            {
                "name": "armSplit_conservation",
                "doc": "Experimental and control counts conserve N.",
                "line": None,
            },
        ],
    },
    "CondiS": {
        "module": "CondiS",
        "lean_file": "lean/MDAndersonStats/CondiS.lean",
        "description": (
            "Formal verification of CondiS censored-lifetime imputation bounds, exact "
            "event preservation, Kaplan-Meier antitonicity, and train-only leakage-free splits."
        ),
        "python_modules": [
            "src/mdanderson_stats/condis.py",
            "src/mdanderson_stats/condis_study.py",
        ],
        "catalog_ids": [157],
        "theorems": [
            {
                "name": "condis_preserves_observed_events",
                "doc": "Uncensored event times are unchanged.",
                "line": None,
            },
            {
                "name": "condis_censoring_lower_bound",
                "doc": "Imputed censored times >= observed time.",
                "line": None,
            },
            {
                "name": "condis_nonneg",
                "doc": "Imputed survival times remain non-negative.",
                "line": None,
            },
            {
                "name": "condis_horizon_bound",
                "doc": "Imputed survival times respect horizon.",
                "line": None,
            },
            {
                "name": "kmCurve_antitone",
                "doc": "Kaplan-Meier curve is non-increasing.",
                "line": None,
            },
            {
                "name": "train_only_pipeline_leakage_free",
                "doc": "Train-only imputation/IPCW is leakage-free.",
                "line": None,
            },
        ],
    },
    "ConjugateESS": {
        "module": "ConjugateESS",
        "lean_file": "lean/MDAndersonStats/ConjugateESS.lean",
        "description": (
            "Formal verification of Beta-Binomial and Dirichlet-Multinomial conjugate "
            "effective sample size additivity, posterior convexity, and simplex invariants."
        ),
        "python_modules": [
            "src/mdanderson_stats/conjugate_ess.py",
            "src/mdanderson_stats/bayes_ess_study.py",
            "src/mdanderson_stats/beta_binomial.py",
            "src/mdanderson_stats/boin12.py",
            "src/mdanderson_stats/uboin.py",
        ],
        "catalog_ids": [142, 148, 154],
        "theorems": [
            {
                "name": "betaMean_is_strict_prob",
                "doc": "Beta prior mean lies in (0, 1).",
                "line": None,
            },
            {"name": "betaESS_pos", "doc": "Beta prior ESS is strictly positive.", "line": None},
            {
                "name": "betaESS_additive",
                "doc": "Posterior Beta ESS equals prior ESS + n.",
                "line": None,
            },
            {
                "name": "betaPosteriorMean_convex_combination",
                "doc": "Posterior mean is convex combination.",
                "line": None,
            },
            {
                "name": "betaPosteriorMean_monotone_in_successes",
                "doc": "Posterior mean increases in successes.",
                "line": None,
            },
            {
                "name": "dirichletMeans_isSimplex",
                "doc": "Dirichlet prior means form a simplex.",
                "line": None,
            },
            {
                "name": "dirichletESS_additive",
                "doc": "Posterior Dirichlet ESS equals prior ESS + n.",
                "line": None,
            },
        ],
    },
}


def _find_lean_dir() -> Path | None:
    """Locate lean/MDAndersonStats when running from a source checkout."""
    here = Path(__file__).resolve()
    for parent in here.parents:
        candidate = parent / "lean" / "MDAndersonStats"
        if candidate.is_dir():
            return candidate
    return None


def _parse_lean_file(lean_path: Path) -> tuple[list[dict[str, Any]], list[str]]:
    """Parse theorem/lemma names (with preceding docstrings) and referenced Python modules."""
    text = lean_path.read_text(encoding="utf-8")
    py_mods = sorted(set(_PYTHON_MOD_RE.findall(text)))

    lines = text.splitlines()
    theorems: list[dict[str, Any]] = []
    pending_doc_lines: list[str] = []
    in_doc = False

    for lineno, raw_line in enumerate(lines, start=1):
        stripped = raw_line.strip()
        if stripped.startswith("/--"):
            in_doc = True
            body = stripped[3:]
            if body.endswith("-/"):
                pending_doc_lines = [body[:-2].strip()]
                in_doc = False
            else:
                pending_doc_lines = [body.strip()]
            continue
        if in_doc:
            if stripped.endswith("-/"):
                pending_doc_lines.append(stripped[:-2].strip())
                in_doc = False
            else:
                pending_doc_lines.append(stripped)
            continue

        match = _THEOREM_RE.match(stripped)
        if match:
            doc = " ".join(part for part in pending_doc_lines if part).strip()
            theorems.append({"name": match.group(1), "doc": doc, "line": lineno})
            pending_doc_lines = []
        elif stripped and not stripped.startswith("--") and not stripped.startswith("@["):
            pending_doc_lines = []

    return theorems, py_mods


def list_formal_proofs(*, module: str | None = None) -> list[dict[str, Any]]:
    """Return structured traceability records mapping Lean 4 proofs to Python & catalog IDs."""
    if module is not None and (not isinstance(module, str) or not module.strip()):
        raise ValueError("module must be a non-empty string or None")

    lean_dir = _find_lean_dir()
    records_by_name: dict[str, dict[str, Any]] = {}

    for mod_name, meta in _EMBEDDED_FORMAL_PROOFS.items():
        records_by_name[mod_name] = {
            "module": mod_name,
            "lean_file": meta["lean_file"],
            "source": "embedded_manifest",
            "description": meta["description"],
            "python_modules": list(meta["python_modules"]),
            "catalog_ids": list(meta["catalog_ids"]),
            "theorems": [dict(t) for t in meta["theorems"]],
        }

    if lean_dir is not None:
        for lean_file in sorted(lean_dir.glob("*.lean")):
            mod_name = lean_file.stem
            theorems, py_mods = _parse_lean_file(lean_file)
            base = records_by_name.get(mod_name)
            if base is not None:
                merged_py = list(dict.fromkeys([*base["python_modules"], *py_mods]))
                records_by_name[mod_name] = {
                    **base,
                    "source": "live_lean",
                    "python_modules": merged_py,
                    "theorems": theorems if theorems else base["theorems"],
                }
            else:
                records_by_name[mod_name] = {
                    "module": mod_name,
                    "lean_file": f"lean/MDAndersonStats/{lean_file.name}",
                    "source": "live_lean",
                    "description": f"Lean 4 formal verification module {mod_name}.",
                    "python_modules": py_mods,
                    "catalog_ids": [],
                    "theorems": theorems,
                }

    out: list[dict[str, Any]] = []
    target_mod = module.strip().lower() if module is not None else None
    for mod_name, rec in records_by_name.items():
        if target_mod is not None and mod_name.lower() != target_mod:
            continue
        cids = set(rec["catalog_ids"])
        linked_workflows = [
            spec.name
            for spec in _WORKFLOW_REGISTRY.values()
            if any(cid in cids for cid in spec.catalog_ids)
        ]
        out.append(
            {
                "module": rec["module"],
                "lean_file": rec["lean_file"],
                "source": rec["source"],
                "description": rec["description"],
                "python_modules": list(rec["python_modules"]),
                "catalog_ids": list(rec["catalog_ids"]),
                "workflows": linked_workflows,
                "theorem_count": len(rec["theorems"]),
                "theorems": list(rec["theorems"]),
            }
        )
    return out


# ---------------------------------------------------------------------------
# Workflow Specification & Registry (22 executable workflows)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _WorkflowSpec:
    name: str
    title: str
    category: str
    catalog_ids: tuple[int, ...]
    description: str
    input_schema: dict[str, Any]
    caveats: tuple[str, ...]
    citations: tuple[str, ...]
    returns_html: bool
    runner: Callable[[dict[str, Any]], tuple[dict[str, Any], str | None]]

    def to_metadata(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "title": self.title,
            "category": self.category,
            "catalog_ids": list(self.catalog_ids),
            "description": self.description,
            "input_schema": _to_json_safe(self.input_schema),
            "caveats": list(self.caveats),
            "citations": list(self.citations),
            "returns_html": self.returns_html,
        }


# --- Individual workflow runners -------------------------------------------


def _run_boin_boundaries(params: dict[str, Any]) -> tuple[dict[str, Any], str | None]:
    design = BOINDesign(
        target=params["target"],
        safe_probability=params["safe_probability"],
        toxic_probability=params["toxic_probability"],
        elimination_probability=params["elimination_probability"],
        extra_safe=params["extra_safe"],
        safety_offset=params["safety_offset"],
        stay_at_one_of_three=params["stay_at_one_of_three"],
        deescalate_at_two_of_six=params["deescalate_at_two_of_six"],
        bound_mtd=params["bound_mtd"],
    )
    table = design.boundary_table(max_patients=params["max_patients"])
    rows = [
        {
            "patients": int(n),
            "escalate_max": int(e),
            "deescalate_min": int(d),
            "eliminate_min": int(el),
            "lowest_stop_min": int(ls),
        }
        for n, e, d, el, ls in zip(
            table.patients,
            table.escalate_max,
            table.deescalate_min,
            table.eliminate_min,
            table.lowest_stop_min,
            strict=True,
        )
    ]
    return (
        {
            "target": design.target,
            "safe_probability": design.safe_probability,
            "toxic_probability": design.toxic_probability,
            "escalation_boundary": design.escalation_boundary,
            "deescalation_boundary": design.deescalation_boundary,
            "elimination_probability": design.elimination_probability,
            "table": rows,
        },
        None,
    )


def _run_boin_simulate(params: dict[str, Any]) -> tuple[dict[str, Any], str | None]:
    design = BOINDesign(
        target=params["target"],
        safe_probability=params["safe_probability"],
        toxic_probability=params["toxic_probability"],
        elimination_probability=params["elimination_probability"],
        extra_safe=params["extra_safe"],
        bound_mtd=params["bound_mtd"],
    )
    sim = simulate_boin(
        design,
        params["true_toxicity"],
        cohorts=params["cohorts"],
        cohort_size=params["cohort_size"],
        trials=params["trials"],
        start_dose=params["start_dose"],
        titration=params["titration"],
        rng=params["seed"],
    )
    return (
        {
            "target": design.target,
            "escalation_boundary": design.escalation_boundary,
            "deescalation_boundary": design.deescalation_boundary,
            "trials": params["trials"],
            "selection_probability": sim.selection_probability,
            "selection_mcse": sim.selection_mcse,
            "mean_patients": sim.mean_patients,
            "mean_toxicities": sim.mean_toxicities,
            "total_mean_patients": float(np.sum(sim.mean_patients)),
            "total_mean_toxicities": float(np.sum(sim.mean_toxicities)),
            "safety_stop_probability": sim.safety_stop_probability,
            "precision_stop_probability": sim.precision_stop_probability,
        },
        None,
    )


def _run_tite_boin_simulate(params: dict[str, Any]) -> tuple[dict[str, Any], str | None]:
    design = BOINDesign(
        target=params["target"],
        elimination_probability=params["elimination_probability"],
        extra_safe=params["extra_safe"],
    )
    sim = simulate_tite_boin(
        design,
        params["true_toxicity"],
        window=params["window"],
        accrual_rate=params["accrual_rate"],
        cohorts=params["cohorts"],
        cohort_size=params["cohort_size"],
        trials=params["trials"],
        start_dose=params["start_dose"],
        arrival=params["arrival"],
        event_distribution=params["event_distribution"],
        rng=params["seed"],
        true_mtd=params["true_mtd"],
    )
    stop_counts: dict[str, int] = {}
    for reason in sim.stop_reason:
        key = str(reason)
        stop_counts[key] = stop_counts.get(key, 0) + 1
    out: dict[str, Any] = {
        "target": design.target,
        "trials": params["trials"],
        "selection_probability": sim.selection_probability,
        "selection_mcse": sim.selection_mcse,
        "mean_patients": np.mean(sim.patients, axis=0),
        "mean_toxicities": np.mean(sim.toxicities, axis=0),
        "mean_duration": float(np.mean(sim.duration)),
        "mean_suspension_time": float(np.mean(sim.suspension_time)),
        "stop_reason_counts": stop_counts,
        "mtd_summary": sim.mtd_summary,
    }
    return out, None


def _run_keyboard_boundaries(params: dict[str, Any]) -> tuple[dict[str, Any], str | None]:
    design = KeyboardDesign(
        target=params["target"],
        lower=params["lower"],
        upper=params["upper"],
        edge_rule=params["edge_rule"],
        elimination_probability=params["elimination_probability"],
        extra_safe=params["extra_safe"],
    )
    table = design.boundary_table(max_patients=params["max_patients"])
    rows = [
        {
            "patients": int(n),
            "escalate_max": int(e),
            "deescalate_min": int(d),
            "eliminate_min": int(el),
            "lowest_stop_min": int(ls),
        }
        for n, e, d, el, ls in zip(
            table.patients,
            table.escalate_max,
            table.deescalate_min,
            table.eliminate_min,
            table.lowest_stop_min,
            strict=True,
        )
    ]
    return (
        {
            "target": design.target,
            "lower": design.lower,
            "upper": design.upper,
            "edge_rule": design.edge_rule,
            "target_key": design.target_key,
            "intervals": design.intervals,
            "table": rows,
        },
        None,
    )


def _run_keyboard_combination_report(params: dict[str, Any]) -> tuple[dict[str, Any], str | None]:
    design = KeyboardCombDesign(
        target=params["target"],
        margin_left=params["margin_left"],
        margin_right=params["margin_right"],
        cutoff_eli=params["cutoff_eli"],
        extra_safe=params["extra_safe"],
        movement_algorithm=params["movement_algorithm"],
    )
    scenarios = [
        KeyboardCombReportScenario(label=sc["label"], true_toxicity=sc["true_toxicity"])
        for sc in params["scenarios"]
    ]
    report = keyboard_combination_report(
        design,
        scenarios,
        cohort_size=params["cohort_size"],
        cohorts=params["cohorts"],
        start_dose=params["start_dose"],
        trials=params["trials"],
        seed=params["seed"],
        title=params["title"],
    )
    return report.to_dict(), report.to_html()


def _run_boin_combination_desirability(params: dict[str, Any]) -> tuple[dict[str, Any], str | None]:
    design = BOINCombDesign(
        target=params["target"],
        safe_probability=params["safe_probability"],
        toxic_probability=params["toxic_probability"],
        elimination_probability=params["elimination_probability"],
        extra_safe=params["extra_safe"],
    )
    table = boin_combination_desirability_table(design, params["sample_sizes"])
    rows = [
        {
            "patients": int(n),
            "toxicities": int(y),
            "interval_probability": float(ip),
            "overdose_probability": float(op),
            "eliminated": bool(el),
            "rank": (
                None
                if not math.isfinite(float(rk))
                else (int(rk) if float(rk).is_integer() else float(rk))
            ),
            "conduct_tie_adjusted_score": float(sc),
        }
        for n, y, ip, op, el, rk, sc in zip(
            table.patients,
            table.toxicities,
            table.interval_probability,
            table.overdose_probability,
            table.eliminated,
            table.rank,
            table.conduct_tie_adjusted_score,
            strict=True,
        )
    ]
    return (
        {
            "target": table.target,
            "escalation_boundary": table.escalation_boundary,
            "deescalation_boundary": table.deescalation_boundary,
            "elimination_probability": table.elimination_probability,
            "row_count": len(rows),
            "rows": rows,
        },
        None,
    )


def _run_boin12_design(params: dict[str, Any]) -> tuple[dict[str, Any], str | None]:
    utilities_list = params["utilities"]
    if len(utilities_list) != 4:
        raise ValueError("utilities must be a 4-element list [u01, u00, u11, u10]")
    utilities = (
        float(utilities_list[0]),
        float(utilities_list[1]),
        float(utilities_list[2]),
        float(utilities_list[3]),
    )
    design = BOIN12Design(
        toxicity_limit=params["toxicity_limit"],
        efficacy_limit=params["efficacy_limit"],
        utilities=utilities,
        toxicity_cutoff=params["toxicity_cutoff"],
        efficacy_cutoff=params["efficacy_cutoff"],
        exploration_patients=params["exploration_patients"],
        stay_patients=params["stay_patients"],
    )
    rds = rank_desirability(
        params["sample_sizes"],
        toxicity_limit=design.toxicity_limit,
        efficacy_limit=design.efficacy_limit,
        utilities=design.utilities,
        toxicity_cutoff=design.toxicity_cutoff,
        efficacy_cutoff=design.efficacy_cutoff,
    )
    rds_rows = [
        {
            "patients": int(n),
            "toxicities": int(yt),
            "efficacies": int(ye),
            "admissible": bool(adm),
            "rds": float(score),
        }
        for n, yt, ye, adm, score in zip(
            rds.patients,
            rds.toxicities,
            rds.efficacies,
            rds.admissible,
            rds.rds,
            strict=True,
        )
    ]
    out: dict[str, Any] = {
        "design": {
            "toxicity_limit": design.toxicity_limit,
            "efficacy_limit": design.efficacy_limit,
            "utilities": list(design.utilities),
            "toxicity_cutoff": design.toxicity_cutoff,
            "efficacy_cutoff": design.efficacy_cutoff,
            "exploration_patients": design.exploration_patients,
            "stay_patients": design.stay_patients,
        },
        "rds_row_count": len(rds_rows),
        "rds_table": rds_rows,
    }
    html: str | None = None
    if params["scenarios"]:
        sc_objs = tuple(
            BOIN12ReportScenario(label=sc["label"], joint_probability=sc["joint_probability"])
            for sc in params["scenarios"]
        )
        rep = boin12_report(
            design,
            sc_objs,
            cohorts=params["cohorts"],
            cohort_size=params["cohort_size"],
            trials=params["trials"],
            start_dose=params["start_dose"],
            seed=params["seed"],
        )
        out["scenario_summaries"] = [
            {
                "label": s.label,
                "obd_probability": s.obd_probability,
                "obd_mcse": s.obd_mcse,
                "mtd_probability": s.mtd_probability,
                "mean_patients": s.mean_patients,
                "mean_toxicities": s.mean_toxicities,
                "mean_efficacies": s.mean_efficacies,
                "stop_reason_frequency": s.stop_reason_frequency,
            }
            for s in rep.scenarios
        ]
        html = rep.to_html()
    return out, html


def _run_uboin_report(params: dict[str, Any]) -> tuple[dict[str, Any], str | None]:
    design = UBOINDesign(
        prior=params["prior"],
        utilities=params["utilities"],
        candidate_scope=params["candidate_scope"],
        toxicity_limit=params["toxicity_limit"],
        efficacy_limit=params["efficacy_limit"],
        delta=params["delta"],
        safety_cutoff=params["safety_cutoff"],
        efficacy_cutoff=params["efficacy_cutoff"],
        s1=params["s1"],
        s2=params["s2"],
        max_patients=params["max_patients"],
        starting_dose=params["starting_dose"],
        method=params["method"],
    )
    scenarios = [
        UBOINReportScenario(label=sc["label"], joint_probabilities=sc["joint_probabilities"])
        for sc in params["scenarios"]
    ]
    report = uboin_report(
        design,
        scenarios,
        cohort_size=params["cohort_size"],
        trials=params["trials"],
        seed=params["seed"],
        title=params["title"],
    )
    return cast(dict[str, Any], json.loads(report.to_json())), report.to_html()


def _run_bfmonitor_calibrate(params: dict[str, Any]) -> tuple[dict[str, Any], str | None]:
    cal = calibrate_imom_shape(
        null_rate=params["null_rate"],
        mode=params["mode"],
        target_ess=params["target_ess"],
        reference_ess=params["reference_ess"],
        rounding=cast(RoundingPolicy, params["rounding"]),
    )
    return (
        {
            "null_rate": cal.null_rate,
            "mode": cal.mode,
            "target_ess": cal.target_ess,
            "reference_ess": cal.reference_ess,
            "rounding": cal.rounding,
            "exact_shape": cal.exact_shape,
            "exact_ess": cal.exact_ess,
            "shape": cal.shape,
            "nu": cal.nu,
            "tau": cal.tau,
            "ess": cal.ess,
            "prior_mean": cal.prior_mean,
        },
        None,
    )


def _run_bfmonitor_report(params: dict[str, Any]) -> tuple[dict[str, Any], str | None]:
    study = BFMonitorStudy(
        max_subjects=params["max_subjects"],
        null_rate=params["null_rate"],
        alternative_mode=params["alternative_mode"],
        purpose=cast(MonitoringPurpose, params["purpose"]),
        superiority_bf_cutoff=params["superiority_bf_cutoff"],
        futility_bf_cutoff=params["futility_bf_cutoff"],
        min_subjects=params["min_subjects"],
        cohort_size=params["cohort_size"],
        target_ess=params["target_ess"],
        imom_shape=params["imom_shape"],
        scenarios=tuple(float(s) for s in params["scenarios"]),
        n_trials=params["n_trials"],
        seed=params["seed"],
        title=params["title"],
    )
    report = bfmonitor_report(study)
    return report.to_dict(), report.to_html()


def _run_rbop2_binary_calibrate(params: dict[str, Any]) -> tuple[dict[str, Any], str | None]:
    cal = calibrate_rbop2_binary_parametric(
        params["looks"],
        calibration_prior=params["calibration_prior"],
        endpoint=params["endpoint"],
        control_rate=params["control_rate"],
        alternative_experimental_rate=params["alternative_experimental_rate"],
        margin=params["margin"],
        null_experimental_rate=params["null_experimental_rate"],
        alpha=params["alpha"],
        monitoring=cast(MonitoringMode, params["monitoring"]),
        lam_grid=params["lam_grid"],
        gamma_grid=params["gamma_grid"],
        grid_preset=cast(GridPreset, params["grid_preset"]),
    )
    selected_idx = None
    if cal.selected_lam is not None and cal.selected_gamma is not None:
        lam_matches = np.where(np.isclose(cal.lam_grid, cal.selected_lam))[0]
        gam_matches = np.where(np.isclose(cal.gamma_grid, cal.selected_gamma))[0]
        if lam_matches.size > 0 and gam_matches.size > 0:
            selected_idx = (int(lam_matches[0]), int(gam_matches[0]))

    out: dict[str, Any] = {
        "endpoint": cal.endpoint,
        "monitoring": cal.monitoring,
        "margin": cal.margin,
        "alpha": cal.alpha,
        "null_rates": list(cal.null_rates),
        "alternative_rates": list(cal.alternative_rates),
        "feasible_count": int(np.sum(cal.feasible)),
        "selected_lam": cal.selected_lam,
        "selected_gamma": cal.selected_gamma,
        "selected_cutoffs": cal.selected_cutoffs,
        "max_posterior_probability_error": cal.max_posterior_probability_error,
    }
    if selected_idx is not None:
        i, j = selected_idx
        out["selected_operating_characteristics"] = {
            "calibration_type_i_error": float(cal.calibration_type_i_error[i, j]),
            "calibration_power": float(cal.calibration_power[i, j]),
            "calibration_expected_null_sample_size": float(
                cal.calibration_expected_null_sample_size[i, j]
            ),
            "calibration_expected_alt_sample_size": float(
                cal.calibration_expected_alt_sample_size[i, j]
            ),
            "analysis_type_i_error": float(cal.analysis_type_i_error[i, j]),
            "analysis_power": float(cal.analysis_power[i, j]),
        }
    return out, None


def _run_rbop2_paired_design(params: dict[str, Any]) -> tuple[dict[str, Any], str | None]:
    margins_list = params["margins"]
    if len(margins_list) != 2:
        raise ValueError("margins must be a 2-element list [margin1, margin2]")
    design = rbop2_paired_design(
        params["looks"],
        prior=params["prior"],
        endpoint=cast(PairedEndpoint, params["endpoint"]),
        margins=(float(margins_list[0]), float(margins_list[1])),
        lower_cutoffs=params["lower_cutoffs"],
        upper_cutoffs=params["upper_cutoffs"],
        monitoring=cast(MonitoringMode, params["monitoring"]),
    )
    if params["method"] == "exact":
        oc: Any = design.exact_operating_characteristics(
            params["experimental_probs"],
            params["control_probs"],
        )
    else:
        oc = design.simulate_operating_characteristics(
            params["experimental_probs"],
            params["control_probs"],
            repetitions=params["repetitions"],
            seed=params["seed"],
        )
    btable = design.boundary_table()
    return (
        {
            "endpoint": design.endpoint,
            "monitoring": design.monitoring,
            "method": params["method"],
            "looks": design.looks,
            "margins": list(design.margins),
            "operating_characteristics": oc,
            "endpoint1_compact_boundaries": btable.endpoint1_compact,
            "endpoint2_compact_boundaries": btable.endpoint2_compact,
        },
        None,
    )


def _run_bmacrm_calibrate(params: dict[str, Any]) -> tuple[dict[str, Any], str | None]:
    out: dict[str, Any] = {}
    if params["skeletons"] is not None:
        neq = bmacrm_skeleton_nonequivalence(
            params["skeletons"], include_intercept=params["include_intercept"]
        )
        out["evaluated_skeletons_nonequivalence"] = neq

    if params["scenarios"] is not None:
        cal = calibrate_bmacrm_skeletons(
            params["scenarios"],
            target=params["target"],
            n_skeletons=params["n_skeletons"],
            halfwidths=params["halfwidths"],
            prior_mtds=params["prior_mtds"],
            candidate_mode=params["candidate_mode"],
            include_intercept=params["include_intercept"],
            top_n=params["top_n"],
            criterion=params["criterion"],
            conduct_policy=params["conduct_policy"],
            aggregation=params["aggregation"],
            cohorts=params["cohorts"],
            cohort_size=params["cohort_size"],
            starting_dose=params["starting_dose"],
            trials=params["trials"],
            rng=params["seed"],
        )
        out.update(
            {
                "target": cal.target,
                "n_doses": cal.n_doses,
                "n_skeletons": cal.n_skeletons,
                "total_candidates": cal.total_candidates,
                "max_nonequivalence": cal.max_nonequivalence,
                "recommended_index": cal.recommended_index,
                "recommended": cal.recommended,
            }
        )
    if not out:
        raise ValueError("Provide at least one of 'scenarios' or 'skeletons'")
    return out, None


def _run_condis_study(params: dict[str, Any]) -> tuple[dict[str, Any], str | None]:
    cov_arr = (
        np.asarray(params["covariates"], dtype=np.float64)
        if params["covariates"] is not None
        else None
    )
    study = CondiSStudy(
        observed_time=np.asarray(params["observed_time"], dtype=np.float64),
        status=np.asarray(params["status"], dtype=np.int64),
        covariates=cov_arr,
        method=cast(CondiSStudyMethod, params["method"]),
        horizon=params["horizon"],
        interpolation=cast(Literal["linear", "step"], params["interpolation"]),
        enforce_censoring=params["enforce_censoring"],
        folds=params["folds"],
        random_state=params["random_state"],
        title=params["title"],
    )
    result = run_condis_study(study)
    out = cast(dict[str, Any], json.loads(result.to_json()))
    out["final_imputed_time"] = result.final_imputed_time

    if params["evaluate_prediction"]:
        if cov_arr is None:
            raise ValueError("covariates are required when evaluate_prediction=true")
        learner: CondiSLearnerMethod = (
            "glm" if params["method"] == "base" else cast(CondiSLearnerMethod, params["method"])
        )
        pred_eval = evaluate_condis_prediction_split(
            params["observed_time"],
            params["status"],
            cov_arr,
            method=learner,
            test_fraction=params["test_fraction"],
            random_state=params["random_state"],
            horizon=params["horizon"],
            interpolation=cast(Literal["linear", "step"], params["interpolation"]),
            folds=params["folds"],
        )
        out["prediction_evaluation"] = {
            "method": learner,
            "n_train": pred_eval.n_train,
            "n_test": pred_eval.n_test,
            "event_mae": pred_eval.event_mae,
            "event_rmse": pred_eval.event_rmse,
            "ipcw_mae": pred_eval.ipcw_mae,
            "ipcw_rmse": pred_eval.ipcw_rmse,
            "concordance_index": pred_eval.concordance_index,
            "train_test_disjoint": pred_eval.train_test_disjoint,
            "imputation_fitted_on_train_only": pred_eval.imputation_fitted_on_train_only,
            "censoring_weights_fitted_on_train_only": (
                pred_eval.censoring_weights_fitted_on_train_only
            ),
            "status_excluded_from_predictors": pred_eval.status_excluded_from_predictors,
        }
    return out, result.to_html()


def _run_merit_design(params: dict[str, Any]) -> tuple[dict[str, Any], str | None]:
    search = merit_sample_size(
        toxicity_null=params["toxicity_null"],
        toxicity_alternative=params["toxicity_alternative"],
        efficacy_null=params["efficacy_null"],
        efficacy_alternative=params["efficacy_alternative"],
        doses=params["doses"],
        alpha=params["alpha"],
        power=params["power"],
        power_definition=params["power_definition"],
        max_patients_per_arm=params["max_patients_per_arm"],
        trials=params["trials"],
        correlation=params["correlation"],
        isotonic_toxicity=params["isotonic_toxicity"],
        isotonic_efficacy=params["isotonic_efficacy"],
        rng=params["seed"],
    )
    return (
        {
            "design": search.design,
            "global_type_one_error": search.global_type_one_error,
            "global_power_one": search.global_power_one,
            "global_power_two": search.global_power_two,
            "null_error": search.null_error,
            "alternative_power_one": search.alternative_power_one,
            "alternative_power_two": search.alternative_power_two,
            "trials": search.trials,
            "correlation": search.correlation,
            "power_definition": search.power_definition,
        },
        None,
    )


def _run_bayes_ess(params: dict[str, Any]) -> tuple[dict[str, Any], str | None]:
    coeff_priors = None
    if params["coefficient_priors"] is not None:
        coeff_priors = tuple(
            ParameterDistribution(p["family"], p["parameter1"], p["parameter2"])
            for p in params["coefficient_priors"]
        )
    prec_prior = None
    if params["precision_prior"] is not None:
        pp = params["precision_prior"]
        prec_prior = ParameterDistribution(pp["family"], pp["parameter1"], pp["parameter2"])
    study = BayesESSStudy(
        model=params["model"],
        title=params["title"],
        convention=cast(Literal["information", "native"], params["convention"]),
        parameters=tuple(params["parameters"]) if params["parameters"] is not None else None,
        coefficient_priors=coeff_priors,
        precision_prior=prec_prior,
        covariate_second_moments=(
            tuple(params["covariate_second_moments"])
            if params["covariate_second_moments"] is not None
            else None
        ),
        censoring_time=params["censoring_time"],
        max_patients=params["max_patients"],
    )
    res = study.run()
    out = res.to_dict()
    out["ess"] = res.ess
    out["log_ess"] = res.log_ess
    return out, res.to_html()


def _run_simon_two_stage(params: dict[str, Any]) -> tuple[dict[str, Any], str | None]:
    search = simon_two_stage(
        params["null_rate"],
        params["alternative_rate"],
        alpha=params["alpha"],
        power=params["power"],
        max_n=params["max_n"],
    )

    def _summarize(d: Any) -> dict[str, Any] | None:
        if d is None:
            return None
        return {
            "n1": d.n1,
            "n": d.n,
            "r1": d.r1,
            "r": d.r,
            "null_oc": d.operating_characteristics(params["null_rate"]),
            "alternative_oc": d.operating_characteristics(params["alternative_rate"]),
        }

    return (
        {
            "null_rate": search.null_rate,
            "alternative_rate": search.alternative_rate,
            "alpha": search.alpha,
            "power": search.power,
            "max_n": search.max_n,
            "optimal": _summarize(search.optimal),
            "minimax": _summarize(search.minimax),
        },
        None,
    )


def _run_binary_sample_size(params: dict[str, Any]) -> tuple[dict[str, Any], str | None]:
    res = binary_proportion_sample_size(
        params["control_rate"],
        params["treatment_rate"],
        allocation_ratio=params["allocation_ratio"],
        objective=params["objective"],
        margin=params["margin"],
        method=params["method"],
        alpha=params["alpha"],
        sides=params["sides"],
        target_power=params["target_power"],
    )
    return (
        {
            "sample_type": "one_sample" if params["allocation_ratio"] is None else "two_sample",
            "group_sizes": list(res.group_sizes),
            "total_sample_size": int(sum(res.group_sizes)),
            "power": res.power,
            "previous_power": res.previous_power,
            "target_power": res.target_power,
            "method": res.method,
        },
        None,
    )


def _run_survival_sample_size(params: dict[str, Any]) -> tuple[dict[str, Any], str | None]:
    res = survival_sample_size(
        params["control"],
        params["treatment"],
        accrual=params["accrual"],
        followup=params["followup"],
        parameter=params["parameter"],
        allocation_ratio=params["allocation_ratio"],
        objective=params["objective"],
        margin=params["margin"],
        alpha=params["alpha"],
        sides=params["sides"],
        target_power=params["target_power"],
        event_method=params["event_method"],
        equivalence=params["equivalence"],
    )
    sizes = [int(x) for x in np.atleast_1d(res.group_sizes).tolist()]
    return (
        {
            "group_sizes": sizes,
            "total_sample_size": int(sum(sizes)),
            "event_probabilities": res.event_probabilities,
            "required_events": res.required_events,
            "rounded_events": res.rounded_events,
            "expected_events": res.expected_events,
            "power": res.power,
            "log_median_ratio": res.log_median_ratio,
            "target_power": res.target_power,
            "objective": res.objective,
            "event_method": res.event_method,
            "equivalence": res.equivalence,
        },
        None,
    )


def _run_survival_contour_study(params: dict[str, Any]) -> tuple[dict[str, Any], str | None]:
    study = SurvivalContourStudy(
        family=cast(SurvivalFamily, params["family"]),
        covariates=params["covariates"],
        continuous_covariate=params["continuous_covariate"],
        categorical_columns=tuple(params["categorical_columns"]),
        adjustment=params["adjustment"],
        time=params["time"],
        event=params["event"],
        status=params["status"],
        lower=params["lower"],
        upper=params["upper"],
        strata=params["strata"],
        distribution=params["distribution"],
        n_grid=params["n_grid"],
        confidence=params["confidence"],
        title=params["title"],
    )
    res = study.run()
    return res.to_dict(), res.to_html()


def _parse_bcstte_prior(
    family: str, spec: Mapping[str, Any], *, mode: str
) -> CompleteFamilyPrior | GaussianLogPrior:
    if mode == "rounded":
        if "prior_mean" not in spec or "prior_covariance" not in spec:
            raise ValueError(
                f"Rounded BCSTTE prior for {family!r} requires 'prior_mean' and 'prior_covariance'"
            )
        return GaussianLogPrior(
            prior_mean=np.asarray(spec["prior_mean"], dtype=np.float64),
            prior_covariance=np.asarray(spec["prior_covariance"], dtype=np.float64),
        )
    if family == "exponential" and "prior_shape" in spec and "prior_rate" in spec:
        return ExponentialPrior(
            prior_shape=float(spec["prior_shape"]),
            prior_rate=float(spec["prior_rate"]),
        )
    if family == "lognormal" and "prior_location" in spec:
        return LognormalNIGPrior(
            prior_location=float(spec["prior_location"]),
            prior_location_precision=float(spec["prior_location_precision"]),
            prior_variance_shape=float(spec["prior_variance_shape"]),
            prior_variance_scale=float(spec["prior_variance_scale"]),
        )
    if "prior_mean" in spec and "prior_covariance" in spec:
        return GaussianLogPrior(
            prior_mean=np.asarray(spec["prior_mean"], dtype=np.float64),
            prior_covariance=np.asarray(spec["prior_covariance"], dtype=np.float64),
        )
    raise ValueError(f"Unrecognized BCSTTE prior specification for family {family!r}")


def _run_bcstte_compare(params: dict[str, Any]) -> tuple[dict[str, Any], str | None]:
    mode = params["mode"]
    raw_priors: Mapping[str, Mapping[str, Any]] = params["priors"]
    families = (
        tuple(cast(BCSTTEFamily, f) for f in params["families"])
        if params["families"] is not None
        else tuple(cast(BCSTTEFamily, f) for f in raw_priors.keys())
    )
    if not families:
        raise ValueError("At least one BCSTTE family must be specified")
    for fam in families:
        if fam not in BCSTTE_FAMILIES:
            raise ValueError(f"Unknown BCSTTE family {fam!r}; expected one of {BCSTTE_FAMILIES}")
        if fam not in raw_priors:
            raise ValueError(f"Missing explicit prior specification for family {fam!r}")

    if mode == "complete":
        if params["times"] is None:
            raise ValueError("times is required when mode='complete'")
        complete_priors: dict[str, CompleteFamilyPrior] = {
            fam: _parse_bcstte_prior(fam, raw_priors[fam], mode="complete") for fam in families
        }
        report = compare_bcstte_complete(
            params["times"],
            priors=complete_priors,
            families=families,
            draws=params["draws"],
            warmup=params["warmup"],
            chains=params["chains"],
            bins=params["bins"],
            seed=params["seed"],
            title=params["title"],
        )
    else:
        if params["lower"] is None or params["upper"] is None:
            raise ValueError("lower and upper are required when mode='rounded'")
        rounded_priors: dict[str, GaussianLogPrior] = {
            fam: cast(GaussianLogPrior, _parse_bcstte_prior(fam, raw_priors[fam], mode="rounded"))
            for fam in families
        }
        report = compare_bcstte_rounded(
            params["lower"],
            params["upper"],
            priors=rounded_priors,
            families=families,
            draws=params["draws"],
            warmup=params["warmup"],
            chains=params["chains"],
            bins=params["bins"],
            seed=params["seed"],
            title=params["title"],
        )
    return report.to_dict(), report.to_html()


def _run_synergy_interaction_index(params: dict[str, Any]) -> tuple[dict[str, Any], str | None]:
    agents = [
        fit_median_effect(agent["dose"], agent["effect"]) for agent in params["single_agents"]
    ]
    mode = params["mode"]
    confidence = params["confidence"]
    if mode == "ray":
        if params["combination"] is None or params["proportions"] is None:
            raise ValueError("combination and proportions are required when mode='ray'")
        combo_fit = fit_median_effect(
            params["combination"]["dose"], params["combination"]["effect"]
        )
        effects = params["effects"]
        res = interaction_index_ray(
            agents,
            combo_fit,
            params["proportions"],
            effects,
            confidence=confidence,
        )
    else:
        if params["combination_doses"] is None or params["combination_effects"] is None:
            raise ValueError(
                "combination_doses and combination_effects are required when mode='pointwise'"
            )
        effects = params["combination_effects"]
        res = interaction_index_pooled_error(
            agents,
            params["combination_doses"],
            effects,
            confidence=confidence,
        )

    intervals = np.atleast_2d(res.interval)
    classifications: list[str] = []
    for lo, hi in intervals:
        if float(hi) < 1.0:
            classifications.append("synergistic")
        elif float(lo) > 1.0:
            classifications.append("antagonistic")
        else:
            classifications.append("additive_or_indeterminate")

    return (
        {
            "mode": mode,
            "confidence": res.confidence,
            "effects": effects,
            "single_agent_fits": [
                {
                    "intercept": fit.intercept,
                    "slope": fit.slope,
                    "observations": fit.observations,
                    "residual_variance": fit.residual_variance,
                }
                for fit in agents
            ],
            "interaction_index": res.index,
            "interval": res.interval,
            "log_index": res.log_index,
            "log_standard_error": res.log_standard_error,
            "degrees_of_freedom": res.degrees_of_freedom,
            "classification": classifications,
        },
        None,
    )


# --- Registry construction (all 22 workflows) ------------------------------


def _build_workflow_registry() -> dict[str, _WorkflowSpec]:
    prior_dist_schema: dict[str, Any] = _schema_object(
        {
            "family": {
                "type": "string",
                "enum": [
                    "normal",
                    "gamma",
                    "beta",
                    "inverse_gamma",
                    "lognormal",
                    "uniform",
                    "t",
                ],
                "description": "Prior distribution family.",
            },
            "parameter1": {"type": "number", "description": "First distribution parameter."},
            "parameter2": {
                "type": "number",
                "exclusiveMinimum": 0.0,
                "description": "Second distribution parameter.",
            },
        },
        required=("family", "parameter1", "parameter2"),
        include_draft=False,
    )

    dose_effect_schema: dict[str, Any] = _schema_object(
        {
            "dose": {
                "type": "array",
                "items": {"type": "number", "exclusiveMinimum": 0.0},
                "minItems": 3,
                "description": "Positive dose values.",
            },
            "effect": {
                "type": "array",
                "items": {"type": "number", "exclusiveMinimum": 0.0, "exclusiveMaximum": 1.0},
                "minItems": 3,
                "description": "Fractional effects strictly in (0, 1).",
            },
        },
        required=("dose", "effect"),
        include_draft=False,
    )

    specs: list[_WorkflowSpec] = [
        _WorkflowSpec(
            name="boin_boundaries",
            title="BOIN Phase I Decision Boundaries",
            category="phase1_dose_finding",
            catalog_ids=(120,),
            description=(
                "Compute Bayesian Optimal Interval (BOIN) Phase I escalation, de-escalation, "
                "and overdose elimination decision boundaries for up to max_patients."
            ),
            input_schema=_schema_object(
                {
                    "target": {
                        "type": "number",
                        "exclusiveMinimum": 0.0,
                        "exclusiveMaximum": 1.0,
                        "default": 0.3,
                        "description": "Target DLT rate.",
                    },
                    "max_patients": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 300,
                        "default": 30,
                        "description": "Maximum number of patients per dose in boundary table.",
                    },
                    "safe_probability": {
                        "type": ["number", "null"],
                        "exclusiveMinimum": 0.0,
                        "exclusiveMaximum": 1.0,
                        "default": None,
                        "description": "Under-dosing toxicity rate p1 (default 0.6 * target).",
                    },
                    "toxic_probability": {
                        "type": ["number", "null"],
                        "exclusiveMinimum": 0.0,
                        "exclusiveMaximum": 1.0,
                        "default": None,
                        "description": "Over-dosing toxicity rate p2 (default 1.4 * target).",
                    },
                    "elimination_probability": {
                        "type": "number",
                        "exclusiveMinimum": 0.0,
                        "exclusiveMaximum": 1.0,
                        "default": 0.95,
                        "description": "Posterior overdose elimination cutoff.",
                    },
                    "extra_safe": {
                        "type": "boolean",
                        "default": False,
                        "description": "Apply extra safety stopping rule at lowest dose.",
                    },
                    "safety_offset": {
                        "type": "number",
                        "minimum": 0.0,
                        "maximum": 0.5,
                        "default": 0.05,
                        "description": "Cutoff offset for lowest-dose extra safety check.",
                    },
                    "stay_at_one_of_three": {
                        "type": "boolean",
                        "default": False,
                        "description": "Override 1/3 DLT decision to stay.",
                    },
                    "deescalate_at_two_of_six": {
                        "type": "boolean",
                        "default": False,
                        "description": "Override 2/6 DLT decision to de-escalate.",
                    },
                    "bound_mtd": {
                        "type": "boolean",
                        "default": False,
                        "description": "Prevent selecting an MTD above de-escalation boundary.",
                    },
                }
            ),
            caveats=(
                "Boundaries are exact for binary DLT counts with Beta(1, 1) overdose elimination.",
                "Clinical protocol use requires review of extra_safe and cohort size settings.",
            ),
            citations=(
                "Liu S, Yuan Y (2015). Bayesian Optimal Interval Designs for Phase I Clinical "
                "Trials. JRSS-C 64(3):507-523.",
            ),
            returns_html=False,
            runner=_run_boin_boundaries,
        ),
        _WorkflowSpec(
            name="boin_simulate",
            title="BOIN Phase I Operating-Characteristic Simulation",
            category="phase1_dose_finding",
            catalog_ids=(120,),
            description=(
                "Simulate Phase I BOIN trials under a specified true dose-toxicity curve and "
                "summarize MTD selection probabilities, patient allocation, and early stopping."
            ),
            input_schema=_schema_object(
                {
                    "true_toxicity": {
                        "type": "array",
                        "items": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                        "minItems": 2,
                        "description": "True DLT probability at each dose level.",
                    },
                    "target": {
                        "type": "number",
                        "exclusiveMinimum": 0.0,
                        "exclusiveMaximum": 1.0,
                        "default": 0.3,
                        "description": "Target DLT rate.",
                    },
                    "safe_probability": {
                        "type": ["number", "null"],
                        "exclusiveMinimum": 0.0,
                        "exclusiveMaximum": 1.0,
                        "default": None,
                        "description": "Optional p1 under-dosing rate.",
                    },
                    "toxic_probability": {
                        "type": ["number", "null"],
                        "exclusiveMinimum": 0.0,
                        "exclusiveMaximum": 1.0,
                        "default": None,
                        "description": "Optional p2 over-dosing rate.",
                    },
                    "elimination_probability": {
                        "type": "number",
                        "exclusiveMinimum": 0.0,
                        "exclusiveMaximum": 1.0,
                        "default": 0.95,
                        "description": "Overdose elimination threshold.",
                    },
                    "extra_safe": {
                        "type": "boolean",
                        "default": False,
                        "description": "Extra safety.",
                    },
                    "bound_mtd": {"type": "boolean", "default": False, "description": "Bound MTD."},
                    "cohorts": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 200,
                        "default": 10,
                        "description": "Number of cohorts.",
                    },
                    "cohort_size": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 20,
                        "default": 3,
                        "description": "Patients per cohort.",
                    },
                    "trials": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 50000,
                        "default": 200,
                        "description": "Number of simulated trials.",
                    },
                    "start_dose": {
                        "type": "integer",
                        "minimum": 1,
                        "default": 1,
                        "description": "1-based starting dose index.",
                    },
                    "titration": {
                        "type": "boolean",
                        "default": False,
                        "description": "Enable accelerated single-patient titration.",
                    },
                    "seed": {
                        "type": "integer",
                        "minimum": 0,
                        "default": 42,
                        "description": "Random number generator seed.",
                    },
                },
                required=("true_toxicity",),
            ),
            caveats=(
                "Monte Carlo estimates carry simulation error quantified by selection_mcse.",
                "Use trials >= 1000 for publication-grade operating characteristics.",
            ),
            citations=(
                "Liu S, Yuan Y (2015). Bayesian Optimal Interval Designs for Phase I Clinical "
                "Trials. JRSS-C 64(3):507-523.",
            ),
            returns_html=False,
            runner=_run_boin_simulate,
        ),
        _WorkflowSpec(
            name="tite_boin_simulate",
            title="TITE-BOIN Delayed-Outcome Phase I Simulation",
            category="phase1_dose_finding",
            catalog_ids=(129,),
            description=(
                "Simulate Time-to-Event BOIN (TITE-BOIN) Phase I trials with delayed toxicities, "
                "calendar accrual, suspension tracking, and optional true_mtd accuracy summaries."
            ),
            input_schema=_schema_object(
                {
                    "true_toxicity": {
                        "type": "array",
                        "items": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                        "minItems": 2,
                        "description": "True DLT probability per dose level.",
                    },
                    "target": {
                        "type": "number",
                        "exclusiveMinimum": 0.0,
                        "exclusiveMaximum": 1.0,
                        "default": 0.3,
                        "description": "Target DLT rate.",
                    },
                    "window": {
                        "type": "number",
                        "exclusiveMinimum": 0.0,
                        "default": 3.0,
                        "description": "DLT assessment window length.",
                    },
                    "accrual_rate": {
                        "type": "number",
                        "exclusiveMinimum": 0.0,
                        "default": 2.0,
                        "description": "Patient accrual rate per time unit.",
                    },
                    "cohorts": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 100,
                        "default": 10,
                        "description": "Number of cohorts.",
                    },
                    "cohort_size": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 12,
                        "default": 3,
                        "description": "Cohort size.",
                    },
                    "trials": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 10000,
                        "default": 100,
                        "description": "Number of simulated trials.",
                    },
                    "start_dose": {
                        "type": "integer",
                        "minimum": 1,
                        "default": 1,
                        "description": "1-based starting dose.",
                    },
                    "arrival": {
                        "type": "string",
                        "enum": ["fixed", "exponential"],
                        "default": "fixed",
                        "description": "Inter-arrival distribution.",
                    },
                    "event_distribution": {
                        "type": "string",
                        "enum": ["uniform", "weibull", "log-logistic"],
                        "default": "uniform",
                        "description": "DLT onset timing distribution inside window.",
                    },
                    "elimination_probability": {
                        "type": "number",
                        "exclusiveMinimum": 0.0,
                        "exclusiveMaximum": 1.0,
                        "default": 0.95,
                        "description": "Overdose elimination cutoff.",
                    },
                    "extra_safe": {
                        "type": "boolean",
                        "default": False,
                        "description": "Extra safety.",
                    },
                    "true_mtd": {
                        "type": ["integer", "null"],
                        "minimum": 1,
                        "default": None,
                        "description": "Optional 1-based true MTD index for PCS/overdose summary.",
                    },
                    "seed": {
                        "type": "integer",
                        "minimum": 0,
                        "default": 42,
                        "description": "RNG seed.",
                    },
                },
                required=("true_toxicity",),
            ),
            caveats=(
                "TITE-BOIN relies on uniform/parametric DLT onset assumptions for pending "
                "follow-up.",
                "Python RNG streams differ from upstream R TITE-BOIN trial-by-trial streams.",
            ),
            citations=(
                "Yuan Y, Lin R, Li D, Nie L, Warren KE (2018). Time-to-Event Bayesian Optimal "
                "Interval Design to Accelerate Phase I Trials. Clin Cancer Res 24(20):4921-4930.",
            ),
            returns_html=False,
            runner=_run_tite_boin_simulate,
        ),
        _WorkflowSpec(
            name="keyboard_boundaries",
            title="Keyboard Phase I Decision Boundaries",
            category="phase1_dose_finding",
            catalog_ids=(127,),
            description=(
                "Compute Keyboard Phase I escalation, de-escalation, and overdose elimination "
                "boundaries using posterior strongest-key intervals."
            ),
            input_schema=_schema_object(
                {
                    "target": {
                        "type": "number",
                        "exclusiveMinimum": 0.0,
                        "exclusiveMaximum": 1.0,
                        "default": 0.3,
                        "description": "Target DLT rate.",
                    },
                    "max_patients": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 300,
                        "default": 30,
                        "description": "Maximum sample size for boundary table.",
                    },
                    "lower": {
                        "type": ["number", "null"],
                        "exclusiveMinimum": 0.0,
                        "exclusiveMaximum": 1.0,
                        "default": None,
                        "description": "Lower endpoint of target key (default target - 0.05).",
                    },
                    "upper": {
                        "type": ["number", "null"],
                        "exclusiveMinimum": 0.0,
                        "exclusiveMaximum": 1.0,
                        "default": None,
                        "description": "Upper endpoint of target key (default target + 0.05).",
                    },
                    "edge_rule": {
                        "type": "string",
                        "enum": ["discard", "keep"],
                        "default": "discard",
                        "description": "Handling of partial edge keys near 0 and 1.",
                    },
                    "elimination_probability": {
                        "type": "number",
                        "exclusiveMinimum": 0.0,
                        "exclusiveMaximum": 1.0,
                        "default": 0.95,
                        "description": "Overdose elimination threshold.",
                    },
                    "extra_safe": {
                        "type": "boolean",
                        "default": False,
                        "description": "Extra safety.",
                    },
                }
            ),
            caveats=("Uses uniform Beta(1, 1) prior for key posterior probabilities.",),
            citations=(
                "Yan F, Mandrekar SJ, Yuan Y (2017). Keyboard: A Novel Bayesian Toxicity "
                "Probability Interval Design for Phase I Clinical Trials. Clin Cancer Res "
                "23(15):3994-4003.",
            ),
            returns_html=False,
            runner=_run_keyboard_boundaries,
        ),
        _WorkflowSpec(
            name="keyboard_combination_report",
            title="KeyboardComb Drug-Combination Protocol & OC Report",
            category="combination_dose_finding",
            catalog_ids=(121,),
            description=(
                "Generate a full KeyboardComb drug-combination trial protocol, boundary table, "
                "multi-scenario operating-characteristic simulation, and HTML report."
            ),
            input_schema=_schema_object(
                {
                    "scenarios": {
                        "type": "array",
                        "minItems": 1,
                        "description": "List of 2D combination toxicity scenarios.",
                        "items": _schema_object(
                            {
                                "label": {
                                    "type": "string",
                                    "minLength": 1,
                                    "description": "Scenario label.",
                                },
                                "true_toxicity": {
                                    "type": "array",
                                    "minItems": 2,
                                    "items": {
                                        "type": "array",
                                        "minItems": 2,
                                        "items": {
                                            "type": "number",
                                            "minimum": 0.0,
                                            "maximum": 1.0,
                                        },
                                    },
                                    "description": "2D matrix of true DLT probabilities.",
                                },
                            },
                            required=("label", "true_toxicity"),
                            include_draft=False,
                        ),
                    },
                    "target": {
                        "type": "number",
                        "exclusiveMinimum": 0.0,
                        "exclusiveMaximum": 1.0,
                        "default": 0.3,
                        "description": "Target DLT rate.",
                    },
                    "margin_left": {
                        "type": "number",
                        "exclusiveMinimum": 0.0,
                        "exclusiveMaximum": 0.5,
                        "default": 0.05,
                        "description": "Left half-width of target key.",
                    },
                    "margin_right": {
                        "type": "number",
                        "exclusiveMinimum": 0.0,
                        "exclusiveMaximum": 0.5,
                        "default": 0.05,
                        "description": "Right half-width of target key.",
                    },
                    "cutoff_eli": {
                        "type": "number",
                        "exclusiveMinimum": 0.0,
                        "exclusiveMaximum": 1.0,
                        "default": 0.95,
                        "description": "Overdose elimination cutoff.",
                    },
                    "extra_safe": {
                        "type": "boolean",
                        "default": False,
                        "description": "Extra safety.",
                    },
                    "movement_algorithm": {
                        "type": "string",
                        "enum": ["key1", "key2"],
                        "default": "key1",
                        "description": "Combination movement algorithm (key1 or key2).",
                    },
                    "cohort_size": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 12,
                        "default": 3,
                        "description": "Cohort size.",
                    },
                    "cohorts": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 100,
                        "default": 10,
                        "description": "Number of cohorts.",
                    },
                    "start_dose": {
                        "type": "array",
                        "items": {"type": "integer", "minimum": 1},
                        "minItems": 2,
                        "maxItems": 2,
                        "default": [1, 1],
                        "description": "1-based [row, col] starting combination.",
                    },
                    "trials": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 10000,
                        "default": 100,
                        "description": "Number of simulated trials per scenario.",
                    },
                    "seed": {
                        "type": "integer",
                        "minimum": 0,
                        "default": 42,
                        "description": "RNG seed.",
                    },
                    "title": {
                        "type": "string",
                        "minLength": 1,
                        "default": "KeyboardComb Protocol Report",
                        "description": "Report title.",
                    },
                },
                required=("scenarios",),
            ),
            caveats=(
                "Supports both key1 and key2 movement rules with bivariate isotonic MTD selection.",
            ),
            citations=(
                "Pan H, Lin R, Zhou Y, Yuan Y (2020). Keyboard Design for Phase I Drug-Combination "
                "Trials. Contemp Clin Trials 92:105972.",
            ),
            returns_html=True,
            runner=_run_keyboard_combination_report,
        ),
        _WorkflowSpec(
            name="boin_combination_desirability",
            title="BOINComb Enumerated Desirability Table",
            category="combination_dose_finding",
            catalog_ids=(128,),
            description=(
                "Enumerate the BOIN drug-combination desirability scores, interval probabilities, "
                "overdose elimination flags, and tie-adjusted conduct ranks for given sample sizes."
            ),
            input_schema=_schema_object(
                {
                    "sample_sizes": {
                        "type": "array",
                        "items": {"type": "integer", "minimum": 1, "maximum": 100},
                        "minItems": 1,
                        "description": "Cohort sample sizes to enumerate (e.g. [3, 6, 9]).",
                    },
                    "target": {
                        "type": "number",
                        "exclusiveMinimum": 0.0,
                        "exclusiveMaximum": 1.0,
                        "default": 0.3,
                        "description": "Target DLT rate.",
                    },
                    "safe_probability": {
                        "type": ["number", "null"],
                        "exclusiveMinimum": 0.0,
                        "exclusiveMaximum": 1.0,
                        "default": None,
                        "description": "Optional under-dosing probability p1.",
                    },
                    "toxic_probability": {
                        "type": ["number", "null"],
                        "exclusiveMinimum": 0.0,
                        "exclusiveMaximum": 1.0,
                        "default": None,
                        "description": "Optional over-dosing probability p2.",
                    },
                    "elimination_probability": {
                        "type": "number",
                        "exclusiveMinimum": 0.0,
                        "exclusiveMaximum": 1.0,
                        "default": 0.95,
                        "description": "Overdose elimination cutoff.",
                    },
                    "extra_safe": {
                        "type": "boolean",
                        "default": False,
                        "description": "Extra safety.",
                    },
                },
                required=("sample_sizes",),
            ),
            caveats=(
                "Ranks reflect interval probability within [lambda_e, lambda_d] and exact "
                "tie-breaking.",
            ),
            citations=(
                "Lin R, Yin G (2017). Bayesian Optimal Interval Design for Dose Finding in "
                "Drug-Combination Trials. Stat Methods Med Res 26(5):2155-2167.",
            ),
            returns_html=False,
            runner=_run_boin_combination_desirability,
        ),
        _WorkflowSpec(
            name="boin12_design",
            title="BOIN12 Utility-Based Phase I/II Design & RDS Table",
            category="phase1_2_dose_finding",
            catalog_ids=(148,),
            description=(
                "Construct a BOIN12 Phase I/II utility-based dose-finding design, enumerate its "
                "Rank-Based Desirability Score (RDS) table, and optionally simulate operating "
                "characteristics across joint toxicity-efficacy scenarios."
            ),
            input_schema=_schema_object(
                {
                    "toxicity_limit": {
                        "type": "number",
                        "exclusiveMinimum": 0.0,
                        "exclusiveMaximum": 1.0,
                        "description": "Maximum tolerable DLT rate phi_T.",
                    },
                    "efficacy_limit": {
                        "type": "number",
                        "exclusiveMinimum": 0.0,
                        "exclusiveMaximum": 1.0,
                        "description": "Minimum acceptable efficacy rate phi_E.",
                    },
                    "sample_sizes": {
                        "type": "array",
                        "items": {"type": "integer", "minimum": 1, "maximum": 30},
                        "minItems": 1,
                        "default": [3, 6],
                        "description": "Sample sizes for RDS table enumeration.",
                    },
                    "utilities": {
                        "type": "array",
                        "items": {"type": "number", "minimum": 0.0, "maximum": 100.0},
                        "minItems": 4,
                        "maxItems": 4,
                        "default": [100.0, 40.0, 60.0, 0.0],
                        "description": (
                            "Utilities [no_tox_eff, no_tox_no_eff, tox_eff, tox_no_eff]."
                        ),
                    },
                    "toxicity_cutoff": {
                        "type": "number",
                        "exclusiveMinimum": 0.0,
                        "exclusiveMaximum": 1.0,
                        "default": 0.95,
                        "description": "Posterior safety admissibility cutoff.",
                    },
                    "efficacy_cutoff": {
                        "type": "number",
                        "exclusiveMinimum": 0.0,
                        "exclusiveMaximum": 1.0,
                        "default": 0.9,
                        "description": "Posterior futility admissibility cutoff.",
                    },
                    "exploration_patients": {
                        "type": "integer",
                        "minimum": 1,
                        "default": 9,
                        "description": "Exploration threshold N*.",
                    },
                    "stay_patients": {
                        "type": "integer",
                        "minimum": 1,
                        "default": 6,
                        "description": "Stay threshold.",
                    },
                    "scenarios": {
                        "type": "array",
                        "default": [],
                        "description": "Optional list of joint-probability scenarios to simulate.",
                        "items": _schema_object(
                            {
                                "label": {"type": "string", "minLength": 1},
                                "joint_probability": {
                                    "type": "array",
                                    "minItems": 2,
                                    "items": {
                                        "type": "array",
                                        "minItems": 4,
                                        "maxItems": 4,
                                        "items": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                                    },
                                },
                            },
                            required=("label", "joint_probability"),
                            include_draft=False,
                        ),
                    },
                    "cohorts": {"type": "integer", "minimum": 1, "default": 10},
                    "cohort_size": {"type": "integer", "minimum": 1, "default": 3},
                    "trials": {"type": "integer", "minimum": 1, "maximum": 10000, "default": 100},
                    "start_dose": {"type": "integer", "minimum": 1, "default": 1},
                    "seed": {"type": "integer", "minimum": 0, "default": 42},
                },
                required=("toxicity_limit", "efficacy_limit"),
            ),
            caveats=(
                "Utilities are ordered (no-tox/eff, no-tox/no-eff, tox/eff, tox/no-eff) matching "
                "Lin et al. (2020).",
            ),
            citations=(
                "Lin R, Zhou Y, Yan F, Li D, Yuan Y (2020). BOIN12: Bayesian Optimal Interval "
                "Phase I/II Trial Design for Utility-Based Dose Finding in Immunotherapy and "
                "Targeted Therapies. JCO Precis Oncol 4:1393-1402.",
            ),
            returns_html=False,
            runner=_run_boin12_design,
        ),
        _WorkflowSpec(
            name="uboin_report",
            title="U-BOIN Phase I/II Protocol & Utility Report",
            category="phase1_2_dose_finding",
            catalog_ids=(142,),
            description=(
                "Run a two-stage U-BOIN Phase I/II utility-based optimal biological dose (OBD) "
                "design study across scenarios and produce a structured report and HTML output."
            ),
            input_schema=_schema_object(
                {
                    "scenarios": {
                        "type": "array",
                        "minItems": 1,
                        "description": (
                            "Scenarios with 3D joint_probabilities [dose, tox_level, eff_level]."
                        ),
                        "items": _schema_object(
                            {
                                "label": {"type": "string", "minLength": 1},
                                "joint_probabilities": {
                                    "type": "array",
                                    "minItems": 2,
                                    "items": {
                                        "type": "array",
                                        "minItems": 2,
                                        "items": {
                                            "type": "array",
                                            "minItems": 2,
                                            "items": {
                                                "type": "number",
                                                "minimum": 0.0,
                                                "maximum": 1.0,
                                            },
                                        },
                                    },
                                },
                            },
                            required=("label", "joint_probabilities"),
                            include_draft=False,
                        ),
                    },
                    "prior": {
                        "type": "array",
                        "default": [[0.25, 0.25], [0.25, 0.25]],
                        "items": {
                            "type": "array",
                            "items": {"type": "number", "exclusiveMinimum": 0.0},
                        },
                        "description": "Dirichlet prior pseudocounts matching outcome table shape.",
                    },
                    "utilities": {
                        "type": "array",
                        "default": [[40.0, 100.0], [0.0, 60.0]],
                        "items": {
                            "type": "array",
                            "items": {"type": "number", "minimum": 0.0, "maximum": 100.0},
                        },
                        "description": "Utility matrix [tox_level, eff_level].",
                    },
                    "candidate_scope": {
                        "type": "string",
                        "enum": ["tried", "all"],
                        "default": "tried",
                        "description": "Stage 2 candidate dose scope.",
                    },
                    "toxicity_limit": {
                        "type": "number",
                        "exclusiveMinimum": 0.0,
                        "exclusiveMaximum": 1.0,
                        "default": 0.3,
                        "description": "Upper toxicity limit.",
                    },
                    "efficacy_limit": {
                        "type": "number",
                        "exclusiveMinimum": 0.0,
                        "exclusiveMaximum": 1.0,
                        "default": 0.2,
                        "description": "Lower efficacy limit.",
                    },
                    "delta": {
                        "type": "number",
                        "exclusiveMinimum": 0.0,
                        "exclusiveMaximum": 0.5,
                        "default": 0.05,
                        "description": "Stage 1 BOIN margin delta.",
                    },
                    "safety_cutoff": {
                        "type": "number",
                        "exclusiveMinimum": 0.0,
                        "exclusiveMaximum": 1.0,
                        "default": 0.95,
                        "description": "Posterior safety admissibility cutoff.",
                    },
                    "efficacy_cutoff": {
                        "type": "number",
                        "exclusiveMinimum": 0.0,
                        "exclusiveMaximum": 1.0,
                        "default": 0.9,
                        "description": "Posterior efficacy admissibility cutoff.",
                    },
                    "s1": {"type": "integer", "minimum": 3, "default": 12},
                    "s2": {"type": "integer", "minimum": 3, "default": 24},
                    "max_patients": {"type": "integer", "minimum": 6, "default": 54},
                    "starting_dose": {"type": "integer", "minimum": 1, "default": 1},
                    "method": {
                        "type": "string",
                        "enum": ["winner", "equal", "adaptive"],
                        "default": "winner",
                        "description": "Stage 2 allocation method.",
                    },
                    "cohort_size": {"type": "integer", "minimum": 1, "default": 3},
                    "trials": {"type": "integer", "minimum": 1, "maximum": 10000, "default": 100},
                    "seed": {"type": "integer", "minimum": 0, "default": 142},
                    "title": {
                        "type": "string",
                        "minLength": 1,
                        "default": "U-BOIN Protocol Report",
                    },
                },
                required=("scenarios",),
            ),
            caveats=(
                "Outcome matrices are indexed [toxicity_level, efficacy_level] with Dirichlet "
                "posterior updating.",
            ),
            citations=(
                "Zhou Y, Lee JJ, Yuan Y (2019). A Utility-Based Bayesian Optimal Interval (U-BOIN) "
                "Phase I/II Design to Identify the Optimal Biological Dose for Targeted and Immune "
                "Therapies. Stat Med 38(28):5299-5316.",
            ),
            returns_html=True,
            runner=_run_uboin_report,
        ),
        _WorkflowSpec(
            name="bfmonitor_calibrate",
            title="BFMonitor Morita ESS-to-Shape iMOM Calibration",
            category="phase2_monitoring",
            catalog_ids=(143,),
            description=(
                "Calibrate the inverse-moment (iMOM) nonlocal prior shape parameter for binary "
                "Phase II Bayes-factor monitoring to achieve a target Morita effective sample size."
            ),
            input_schema=_schema_object(
                {
                    "null_rate": {
                        "type": "number",
                        "exclusiveMinimum": 0.0,
                        "exclusiveMaximum": 1.0,
                        "description": "Null response probability p0.",
                    },
                    "mode": {
                        "type": "number",
                        "exclusiveMinimum": 0.0,
                        "exclusiveMaximum": 1.0,
                        "description": "Alternative iMOM prior mode p1 (!= null_rate).",
                    },
                    "target_ess": {
                        "type": "number",
                        "exclusiveMinimum": 0.0,
                        "description": "Target Morita prior effective sample size.",
                    },
                    "reference_ess": {
                        "type": "number",
                        "exclusiveMinimum": 0.0,
                        "default": 0.0001,
                        "description": "Reference non-informative Beta prior ESS.",
                    },
                    "rounding": {
                        "type": "string",
                        "enum": ["none", "nearest_0.01", "nearest_0.05"],
                        "default": "none",
                        "description": "Optional rounding policy for calibrated shape parameter.",
                    },
                },
                required=("null_rate", "mode", "target_ess"),
            ),
            caveats=(
                "target_ess must lie within the achievable Morita ESS range on shape in "
                "[0.1, 100].",
            ),
            citations=(
                "Zhou H, Lee JJ, Yuan Y (2021). Single-Arm Phase II Monitoring Using Bayes Factor "
                "with Nonlocal iMOM Prior.",
            ),
            returns_html=False,
            runner=_run_bfmonitor_calibrate,
        ),
        _WorkflowSpec(
            name="bfmonitor_report",
            title="BFMonitor Phase II Bayes-Factor Monitoring Report",
            category="phase2_monitoring",
            catalog_ids=(143,),
            description=(
                "Construct a complete BFMonitor single-arm Phase II binary sequential monitoring "
                "protocol with exact stopping boundaries, exact/MC OCs, and HTML."
            ),
            input_schema=_schema_object(
                {
                    "max_subjects": {
                        "type": "integer",
                        "minimum": 2,
                        "maximum": 500,
                        "description": "Maximum sample size.",
                    },
                    "null_rate": {
                        "type": "number",
                        "exclusiveMinimum": 0.0,
                        "exclusiveMaximum": 1.0,
                        "default": 0.2,
                        "description": "Null response rate.",
                    },
                    "alternative_mode": {
                        "type": "number",
                        "exclusiveMinimum": 0.0,
                        "exclusiveMaximum": 1.0,
                        "default": 0.4,
                        "description": "Alternative prior mode.",
                    },
                    "purpose": {
                        "type": "string",
                        "enum": ["superiority_only", "futility_only", "both"],
                        "default": "superiority_only",
                        "description": "Monitoring purpose.",
                    },
                    "superiority_bf_cutoff": {
                        "type": ["number", "null"],
                        "exclusiveMinimum": 0.0,
                        "default": None,
                        "description": "BF10 superiority stopping cutoff.",
                    },
                    "futility_bf_cutoff": {
                        "type": ["number", "null"],
                        "exclusiveMinimum": 0.0,
                        "default": None,
                        "description": "BF01 futility stopping cutoff.",
                    },
                    "min_subjects": {
                        "type": "integer",
                        "minimum": 1,
                        "default": 10,
                        "description": "Minimum subjects before first interim look.",
                    },
                    "cohort_size": {
                        "type": "integer",
                        "minimum": 1,
                        "default": 5,
                        "description": "Cohort increment between looks.",
                    },
                    "target_ess": {
                        "type": ["number", "null"],
                        "exclusiveMinimum": 0.0,
                        "default": None,
                        "description": "Target Morita ESS (mutually exclusive with imom_shape).",
                    },
                    "imom_shape": {
                        "type": ["number", "null"],
                        "exclusiveMinimum": 0.0,
                        "default": None,
                        "description": "Direct iMOM shape parameter.",
                    },
                    "scenarios": {
                        "type": "array",
                        "items": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                        "default": [],
                        "description": "True response rates to evaluate.",
                    },
                    "n_trials": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 50000,
                        "default": 200,
                        "description": "Monte Carlo simulation replicates.",
                    },
                    "seed": {"type": "integer", "minimum": 0, "default": 1},
                    "title": {
                        "type": "string",
                        "minLength": 1,
                        "default": "BFMonitor Phase II Binary Monitoring Protocol",
                    },
                },
                required=("max_subjects",),
            ),
            caveats=(
                "Provide either target_ess or imom_shape (or omit both for default shape).",
                "Provide superiority_bf_cutoff and/or futility_bf_cutoff matching purpose.",
            ),
            citations=(
                "Zhou H, Lee JJ, Yuan Y (2021). Single-Arm Phase II Monitoring Using Bayes Factor "
                "with Nonlocal iMOM Prior.",
            ),
            returns_html=True,
            runner=_run_bfmonitor_report,
        ),
        _WorkflowSpec(
            name="rbop2_binary_calibrate",
            title="Two-Arm BOP2 Parametric Binary Calibration",
            category="phase2_monitoring",
            catalog_ids=(150,),
            description=(
                "Calibrate parametric sequential stopping cutoffs (lambda, gamma) for a randomized "
                "two-arm BOP2 binary trial controlling Type I error and maximizing power."
            ),
            input_schema=_schema_object(
                {
                    "looks": {
                        "type": "array",
                        "minItems": 1,
                        "items": {
                            "type": "array",
                            "minItems": 2,
                            "maxItems": 2,
                            "items": {"type": "integer", "minimum": 1},
                        },
                        "description": "Cumulative [n_experimental, n_control] at each look.",
                    },
                    "control_rate": {
                        "type": "number",
                        "exclusiveMinimum": 0.0,
                        "exclusiveMaximum": 1.0,
                        "description": "Control arm response/event rate.",
                    },
                    "alternative_experimental_rate": {
                        "type": "number",
                        "exclusiveMinimum": 0.0,
                        "exclusiveMaximum": 1.0,
                        "description": "Alternative experimental arm rate.",
                    },
                    "calibration_prior": {
                        "type": "array",
                        "minItems": 2,
                        "maxItems": 2,
                        "default": [[0.2, 0.8], [0.2, 0.8]],
                        "items": {
                            "type": "array",
                            "minItems": 2,
                            "maxItems": 2,
                            "items": {"type": "number", "exclusiveMinimum": 0.0},
                        },
                        "description": (
                            "Shape (2, 2) Beta priors [[a_exp, b_exp], [a_ctrl, b_ctrl]]."
                        ),
                    },
                    "endpoint": {
                        "type": "string",
                        "enum": ["efficacy", "toxicity"],
                        "default": "efficacy",
                        "description": "Endpoint direction.",
                    },
                    "margin": {
                        "type": "number",
                        "minimum": -0.99,
                        "maximum": 0.99,
                        "default": 0.0,
                        "description": "Superiority/non-inferiority margin.",
                    },
                    "null_experimental_rate": {
                        "type": ["number", "null"],
                        "exclusiveMinimum": 0.0,
                        "exclusiveMaximum": 1.0,
                        "default": None,
                        "description": "Optional explicit null experimental rate.",
                    },
                    "alpha": {
                        "type": "number",
                        "exclusiveMinimum": 0.0,
                        "exclusiveMaximum": 0.5,
                        "default": 0.1,
                        "description": "Target one-sided Type I error bound.",
                    },
                    "monitoring": {
                        "type": "string",
                        "enum": ["futility", "superiority_and_futility"],
                        "default": "superiority_and_futility",
                        "description": "Interim monitoring rule.",
                    },
                    "lam_grid": {
                        "type": ["array", "null"],
                        "items": {
                            "type": "number",
                            "exclusiveMinimum": 0.0,
                            "exclusiveMaximum": 1.0,
                        },
                        "default": None,
                        "description": "Optional explicit lambda grid.",
                    },
                    "gamma_grid": {
                        "type": ["array", "null"],
                        "items": {"type": "number", "minimum": 0.0},
                        "default": None,
                        "description": "Optional explicit gamma grid.",
                    },
                    "grid_preset": {
                        "type": "string",
                        "enum": ["shiny", "script"],
                        "default": "shiny",
                        "description": "Preset grid when lam_grid/gamma_grid are omitted.",
                    },
                },
                required=("looks", "control_rate", "alternative_experimental_rate"),
            ),
            caveats=(
                "Uses exact dynamic programming over binomial transitions for Type I error "
                "and power.",
            ),
            citations=(
                "Zhou H, Lee JJ, Yuan Y (2017). BOP2: Bayesian Optimal Design for Phase II "
                "Clinical Trials with Simple and Complex Endpoints. Stat Med 36(21):3302-3314.",
            ),
            returns_html=False,
            runner=_run_rbop2_binary_calibrate,
        ),
        _WorkflowSpec(
            name="rbop2_paired_design",
            title="Two-Arm BOP2 Paired Co-Primary / EffTox Design & OC",
            category="phase2_monitoring",
            catalog_ids=(150,),
            description=(
                "Construct a randomized two-arm BOP2 paired-endpoint design (co-primary efficacy "
                "or efficacy-toxicity) and evaluate exact or Monte Carlo operating characteristics."
            ),
            input_schema=_schema_object(
                {
                    "looks": {
                        "type": "array",
                        "minItems": 1,
                        "items": {
                            "type": "array",
                            "minItems": 2,
                            "maxItems": 2,
                            "items": {"type": "integer", "minimum": 1},
                        },
                        "description": "Cumulative [n_experimental, n_control] per look.",
                    },
                    "lower_cutoffs": {
                        "type": "array",
                        "minItems": 1,
                        "items": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                        "description": "Per-look lower futility cutoffs.",
                    },
                    "upper_cutoffs": {
                        "type": "array",
                        "minItems": 1,
                        "items": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                        "description": "Per-look upper superiority cutoffs.",
                    },
                    "experimental_probs": {
                        "type": "array",
                        "minItems": 4,
                        "maxItems": 4,
                        "items": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                        "description": "4-cell multinomial probabilities for experimental arm.",
                    },
                    "control_probs": {
                        "type": "array",
                        "minItems": 4,
                        "maxItems": 4,
                        "items": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                        "description": "4-cell multinomial probabilities for control arm.",
                    },
                    "prior": {
                        "type": "array",
                        "minItems": 2,
                        "maxItems": 2,
                        "default": [[0.25, 0.25, 0.25, 0.25], [0.25, 0.25, 0.25, 0.25]],
                        "items": {
                            "type": "array",
                            "minItems": 4,
                            "maxItems": 4,
                            "items": {"type": "number", "exclusiveMinimum": 0.0},
                        },
                        "description": "Shape (2, 4) Dirichlet prior for [experimental, control].",
                    },
                    "endpoint": {
                        "type": "string",
                        "enum": ["co_primary_efficacy", "efficacy_toxicity"],
                        "default": "co_primary_efficacy",
                        "description": "Paired endpoint type.",
                    },
                    "margins": {
                        "type": "array",
                        "minItems": 2,
                        "maxItems": 2,
                        "items": {"type": "number", "minimum": -0.99, "maximum": 0.99},
                        "default": [0.0, 0.0],
                        "description": "Two-element endpoint margins.",
                    },
                    "monitoring": {
                        "type": "string",
                        "enum": ["futility", "superiority_and_futility"],
                        "default": "superiority_and_futility",
                        "description": "Interim monitoring rule.",
                    },
                    "method": {
                        "type": "string",
                        "enum": ["exact", "monte_carlo"],
                        "default": "exact",
                        "description": "Operating-characteristic evaluation method.",
                    },
                    "repetitions": {
                        "type": "integer",
                        "minimum": 10,
                        "maximum": 100000,
                        "default": 2000,
                        "description": "Monte Carlo repetitions (used when method='monte_carlo').",
                    },
                    "seed": {"type": "integer", "minimum": 0, "default": 1024},
                },
                required=(
                    "looks",
                    "lower_cutoffs",
                    "upper_cutoffs",
                    "experimental_probs",
                    "control_probs",
                ),
            ),
            caveats=(
                "Exact evaluation scales polynomially in per-arm sample size; use monte_carlo for "
                "large multi-look trials.",
            ),
            citations=(
                "Zhou H, Lee JJ, Yuan Y (2017). BOP2: Bayesian Optimal Design for Phase II "
                "Clinical Trials with Simple and Complex Endpoints. Stat Med 36(21):3302-3314.",
            ),
            returns_html=False,
            runner=_run_rbop2_paired_design,
        ),
        _WorkflowSpec(
            name="bmacrm_calibrate",
            title="BMA-CRM Skeleton Calibration & Pan-Yuan Nonequivalence",
            category="phase1_dose_finding",
            catalog_ids=(133,),
            description=(
                "Evaluate Pan-Yuan skeleton nonequivalence and calibrate multi-skeleton BMA-CRM "
                "designs across toxicity scenarios using average or minimax PCS criteria."
            ),
            input_schema=_schema_object(
                {
                    "scenarios": {
                        "type": ["array", "null"],
                        "default": None,
                        "items": {
                            "type": "array",
                            "minItems": 2,
                            "items": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                        },
                        "description": (
                            "2D array of true toxicity scenarios for skeleton calibration."
                        ),
                    },
                    "skeletons": {
                        "type": ["array", "null"],
                        "default": None,
                        "items": {
                            "type": "array",
                            "minItems": 2,
                            "items": {
                                "type": "number",
                                "exclusiveMinimum": 0.0,
                                "exclusiveMaximum": 1.0,
                            },
                        },
                        "description": "Optional explicit skeletons to evaluate nonequivalence.",
                    },
                    "target": {
                        "type": "number",
                        "exclusiveMinimum": 0.0,
                        "exclusiveMaximum": 1.0,
                        "default": 0.3,
                        "description": "Target DLT rate.",
                    },
                    "n_skeletons": {
                        "type": "integer",
                        "minimum": 2,
                        "maximum": 8,
                        "default": 3,
                        "description": "Number of BMA-CRM skeletons.",
                    },
                    "halfwidths": {
                        "type": ["array", "null"],
                        "items": {
                            "type": "number",
                            "exclusiveMinimum": 0.0,
                            "exclusiveMaximum": 0.3,
                        },
                        "default": None,
                        "description": "Optional candidate indifference half-widths.",
                    },
                    "prior_mtds": {
                        "type": ["array", "null"],
                        "items": {"type": "integer", "minimum": 0},
                        "default": None,
                        "description": "Optional 0-based prior MTD indices.",
                    },
                    "candidate_mode": {
                        "type": "string",
                        "enum": ["distinct_combinations", "distinct_permutations", "cartesian"],
                        "default": "distinct_combinations",
                        "description": "Candidate skeleton generation mode.",
                    },
                    "include_intercept": {"type": "boolean", "default": True},
                    "top_n": {"type": "integer", "minimum": 1, "maximum": 100, "default": 5},
                    "criterion": {
                        "type": "string",
                        "enum": ["average_pcs", "minimax_pcs"],
                        "default": "average_pcs",
                    },
                    "conduct_policy": {
                        "type": "string",
                        "enum": ["jasa", "crm_suite"],
                        "default": "jasa",
                    },
                    "aggregation": {
                        "type": "string",
                        "enum": ["bma", "bms", "occam"],
                        "default": "bma",
                    },
                    "cohorts": {"type": "integer", "minimum": 1, "maximum": 100, "default": 8},
                    "cohort_size": {"type": "integer", "minimum": 1, "maximum": 12, "default": 3},
                    "starting_dose": {"type": "integer", "minimum": 0, "default": 0},
                    "trials": {"type": "integer", "minimum": 1, "maximum": 5000, "default": 50},
                    "seed": {"type": "integer", "minimum": 0, "default": 42},
                }
            ),
            caveats=(
                "Provide scenarios for full simulation-based calibration, skeletons for direct "
                "Pan-Yuan nonequivalence analysis, or both.",
            ),
            citations=(
                "Yin G, Yuan Y (2009). Bayesian Model Averaging Continual Reassessment Method in "
                "Phase I Clinical Trials. JASA 104(487):954-968.",
                "Pan H, Yuan Y (2017). A Default Method to Specify Skeletons for Bayesian Model "
                "Averaging Continual Reassessment Method for Phase I Clinical Trials. Stat Med.",
            ),
            returns_html=False,
            runner=_run_bmacrm_calibrate,
        ),
        _WorkflowSpec(
            name="condis_study",
            title="CondiS Censored-Survival Imputation & Prediction Study",
            category="survival_analysis",
            catalog_ids=(157,),
            description=(
                "Impute right-censored survival lifetimes via conditional survival (CondiS), "
                "optionally refine with ML learners, evaluate leakage-free train/test predictions, "
                "and produce a full structured and HTML report."
            ),
            input_schema=_schema_object(
                {
                    "observed_time": {
                        "type": "array",
                        "items": {"type": "number", "minimum": 0.0},
                        "minItems": 4,
                        "description": "Observed or censored survival times.",
                    },
                    "status": {
                        "type": "array",
                        "items": {"type": "integer", "enum": [0, 1]},
                        "minItems": 4,
                        "description": "Event indicators (1 = event, 0 = right-censored).",
                    },
                    "covariates": {
                        "type": ["array", "null"],
                        "default": None,
                        "items": {"type": "array", "items": {"type": "number"}},
                        "description": "Optional 2D numeric covariate matrix (n_obs x n_features).",
                    },
                    "method": {
                        "type": "string",
                        "enum": ["base", "glm", "ridge", "lasso", "knn", "ann", "svm", "gbm", "rf"],
                        "default": "base",
                        "description": "CondiS base or ML refinement learner.",
                    },
                    "horizon": {
                        "type": ["number", "null"],
                        "exclusiveMinimum": 0.0,
                        "default": None,
                        "description": "Optional upper survival horizon tau.",
                    },
                    "interpolation": {
                        "type": "string",
                        "enum": ["linear", "step"],
                        "default": "linear",
                        "description": "KM curve interpolation scheme.",
                    },
                    "enforce_censoring": {
                        "type": "boolean",
                        "default": False,
                        "description": "Clamp refined predictions to stay >= censoring time.",
                    },
                    "folds": {"type": "integer", "minimum": 2, "maximum": 20, "default": 5},
                    "random_state": {"type": "integer", "minimum": 0, "default": 0},
                    "evaluate_prediction": {
                        "type": "boolean",
                        "default": False,
                        "description": (
                            "Run leakage-free train/test split evaluation (needs covariates)."
                        ),
                    },
                    "test_fraction": {
                        "type": "number",
                        "exclusiveMinimum": 0.0,
                        "exclusiveMaximum": 0.8,
                        "default": 0.25,
                        "description": "Holdout fraction when evaluate_prediction=true.",
                    },
                    "title": {
                        "type": "string",
                        "minLength": 1,
                        "default": "CondiS survival imputation study",
                    },
                },
                required=("observed_time", "status"),
            ),
            caveats=(
                "Uncensored event times are always preserved exactly; train/test evaluation fits "
                "both CondiS imputation and IPCW censoring weights strictly on the training split.",
            ),
            citations=(
                "Wang L, Ning J, Yuan Y (2023). CondiS: Imputation of Censored Lifetimes for "
                "Machine Learning-Based Survival Analysis.",
            ),
            returns_html=True,
            runner=_run_condis_study,
        ),
        _WorkflowSpec(
            name="merit_design",
            title="MERIT Randomized Phase II Dose-Optimization Design",
            category="phase2_dose_optimization",
            catalog_ids=(160,),
            description=(
                "Determine sample size per arm and toxicity/efficacy decision cutoffs for a "
                "multi-dose randomized Phase II MERIT dose-optimization trial."
            ),
            input_schema=_schema_object(
                {
                    "toxicity_null": {
                        "type": "number",
                        "exclusiveMinimum": 0.0,
                        "exclusiveMaximum": 1.0,
                        "description": "Unacceptable (null) toxicity rate.",
                    },
                    "toxicity_alternative": {
                        "type": "number",
                        "exclusiveMinimum": 0.0,
                        "exclusiveMaximum": 1.0,
                        "description": "Desirable (alternative) toxicity rate (< toxicity_null).",
                    },
                    "efficacy_null": {
                        "type": "number",
                        "exclusiveMinimum": 0.0,
                        "exclusiveMaximum": 1.0,
                        "description": "Unacceptable (null) efficacy rate.",
                    },
                    "efficacy_alternative": {
                        "type": "number",
                        "exclusiveMinimum": 0.0,
                        "exclusiveMaximum": 1.0,
                        "description": "Desirable (alternative) efficacy rate (> efficacy_null).",
                    },
                    "doses": {
                        "type": "integer",
                        "minimum": 2,
                        "maximum": 5,
                        "default": 2,
                        "description": "Number of randomized doses.",
                    },
                    "alpha": {
                        "type": "number",
                        "exclusiveMinimum": 0.0,
                        "exclusiveMaximum": 0.5,
                        "default": 0.1,
                        "description": "Global Type I error target.",
                    },
                    "power": {
                        "type": "number",
                        "exclusiveMinimum": 0.0,
                        "exclusiveMaximum": 1.0,
                        "default": 0.8,
                        "description": "Global power target.",
                    },
                    "power_definition": {
                        "type": "integer",
                        "enum": [1, 2],
                        "default": 2,
                        "description": "MERIT power definition (1 or 2).",
                    },
                    "max_patients_per_arm": {
                        "type": "integer",
                        "minimum": 5,
                        "maximum": 200,
                        "default": 60,
                        "description": "Maximum per-arm sample size search cap.",
                    },
                    "trials": {
                        "type": "integer",
                        "minimum": 50,
                        "maximum": 50000,
                        "default": 500,
                        "description": "Simulation replicates per search evaluation.",
                    },
                    "correlation": {
                        "type": "number",
                        "minimum": -1.0,
                        "maximum": 1.0,
                        "default": 0.5,
                        "description": "Latent efficacy-toxicity correlation.",
                    },
                    "isotonic_toxicity": {"type": "boolean", "default": True},
                    "isotonic_efficacy": {"type": "boolean", "default": True},
                    "seed": {"type": "integer", "minimum": 0, "default": 42},
                },
                required=(
                    "toxicity_null",
                    "toxicity_alternative",
                    "efficacy_null",
                    "efficacy_alternative",
                ),
            ),
            caveats=(
                "Use trials >= 5000 for final protocol sizing to minimize Monte Carlo variance.",
            ),
            citations=(
                "Yang P, Li D, Yuan Y (2024). MERIT: Multiple-Dose Randomized Phase II Trial "
                "Design for Dose Optimization. Project Optimus.",
            ),
            returns_html=False,
            runner=_run_merit_design,
        ),
        _WorkflowSpec(
            name="bayes_ess",
            title="BayesESS Prior Effective Sample Size Study",
            category="prior_elicitation",
            catalog_ids=(154,),
            description=(
                "Compute Morita prior effective sample size (ESS) for conjugate, linear/logistic "
                "regression, or survival models with structured and HTML reports."
            ),
            input_schema=_schema_object(
                {
                    "model": {
                        "type": "string",
                        "enum": [
                            "beta_binomial",
                            "gamma_exponential",
                            "gamma_poisson",
                            "dirichlet_multinomial",
                            "normal_normal",
                            "inverse_chi_squared_normal",
                            "inverse_gamma_normal",
                            "linear_regression",
                            "logistic_regression",
                            "survival",
                        ],
                        "description": "BayesESS prior-likelihood model.",
                    },
                    "convention": {
                        "type": "string",
                        "enum": ["information", "native"],
                        "default": "information",
                        "description": "Information-matrix or native BayesESS convention.",
                    },
                    "parameters": {
                        "type": ["array", "null"],
                        "items": {"type": "number"},
                        "default": None,
                        "description": "Hyperparameter vector for conjugate models.",
                    },
                    "coefficient_priors": {
                        "type": ["array", "null"],
                        "items": prior_dist_schema,
                        "default": None,
                        "description": "Prior distributions for regression/survival coefficients.",
                    },
                    "precision_prior": {
                        "anyOf": [prior_dist_schema, {"type": "null"}],
                        "default": None,
                        "description": "Precision prior (for linear_regression).",
                    },
                    "covariate_second_moments": {
                        "type": ["array", "null"],
                        "items": {"type": "number", "exclusiveMinimum": 0.0},
                        "default": None,
                        "description": "Covariate second moments E[X_j^2] for regression ESS.",
                    },
                    "censoring_time": {
                        "type": "number",
                        "exclusiveMinimum": 0.0,
                        "default": 3.0,
                        "description": "Administrative censoring time for survival ESS.",
                    },
                    "max_patients": {
                        "type": "integer",
                        "minimum": 2,
                        "maximum": 5000,
                        "default": 100,
                        "description": "Search grid maximum N for survival ESS.",
                    },
                    "title": {
                        "type": "string",
                        "minLength": 1,
                        "default": "BayesESS Study",
                    },
                },
                required=("model",),
            ),
            caveats=(
                "Unknown-mean normal variance models remain intentionally unsupported due to "
                "unresolved upstream source conventions.",
            ),
            citations=(
                "Morita S, Thall PF, Mueller P (2008). Determining the Effective Sample Size of "
                "a Parametric Prior. Biometrics 64(2):595-602.",
            ),
            returns_html=True,
            runner=_run_bayes_ess,
        ),
        _WorkflowSpec(
            name="simon_two_stage",
            title="Simon's Optimal & Minimax Two-Stage Phase II Design",
            category="phase2_monitoring",
            catalog_ids=(113,),
            description=(
                "Find exact Simon optimal and minimax two-stage single-arm Phase II clinical trial "
                "designs with exact operating characteristics under null and alternative rates."
            ),
            input_schema=_schema_object(
                {
                    "null_rate": {
                        "type": "number",
                        "exclusiveMinimum": 0.0,
                        "exclusiveMaximum": 1.0,
                        "description": "Uninteresting response rate p0.",
                    },
                    "alternative_rate": {
                        "type": "number",
                        "exclusiveMinimum": 0.0,
                        "exclusiveMaximum": 1.0,
                        "description": "Target response rate p1 (> null_rate).",
                    },
                    "alpha": {
                        "type": "number",
                        "exclusiveMinimum": 0.0,
                        "exclusiveMaximum": 0.5,
                        "default": 0.05,
                        "description": "One-sided Type I error bound.",
                    },
                    "power": {
                        "type": "number",
                        "exclusiveMinimum": 0.0,
                        "exclusiveMaximum": 1.0,
                        "default": 0.8,
                        "description": "Minimum statistical power.",
                    },
                    "max_n": {
                        "type": "integer",
                        "minimum": 2,
                        "maximum": 500,
                        "default": 100,
                        "description": "Maximum total sample size to search.",
                    },
                },
                required=("null_rate", "alternative_rate"),
            ),
            caveats=(
                "Returns None for optimal/minimax if no feasible design exists within max_n.",
            ),
            citations=(
                "Simon R (1989). Optimal Two-Stage Designs for Phase II Clinical Trials. "
                "Controlled Clinical Trials 10(1):1-10.",
            ),
            returns_html=False,
            runner=_run_simon_two_stage,
        ),
        _WorkflowSpec(
            name="binary_sample_size",
            title="One- or Two-Sample Binary Endpoint Sample Size",
            category="sample_size",
            catalog_ids=(139,),
            description=(
                "Compute required sample size and exact achieved power for one-sample or "
                "two-sample binary proportion equality, superiority, non-inferiority, or "
                "equivalence trials."
            ),
            input_schema=_schema_object(
                {
                    "control_rate": {
                        "type": "number",
                        "exclusiveMinimum": 0.0,
                        "exclusiveMaximum": 1.0,
                        "description": "Control (or null) proportion.",
                    },
                    "treatment_rate": {
                        "type": "number",
                        "exclusiveMinimum": 0.0,
                        "exclusiveMaximum": 1.0,
                        "description": "Treatment (or alternative) proportion.",
                    },
                    "allocation_ratio": {
                        "type": ["number", "null"],
                        "exclusiveMinimum": 0.0,
                        "default": None,
                        "description": "n_treatment / n_control ratio; null for one-sample design.",
                    },
                    "objective": {
                        "type": "string",
                        "enum": ["equality", "equivalence", "noninferiority", "superiority"],
                        "default": "equality",
                        "description": "Hypothesis objective.",
                    },
                    "margin": {
                        "type": "number",
                        "minimum": -0.99,
                        "maximum": 0.99,
                        "default": 0.0,
                        "description": (
                            "Clinical margin for non-inferiority/superiority/equivalence."
                        ),
                    },
                    "method": {
                        "type": "string",
                        "enum": ["wald", "score", "score-continuity"],
                        "default": "wald",
                        "description": "Normal approximation test statistic.",
                    },
                    "alpha": {
                        "type": "number",
                        "exclusiveMinimum": 0.0,
                        "exclusiveMaximum": 0.5,
                        "default": 0.05,
                        "description": "Significance level.",
                    },
                    "sides": {
                        "type": "integer",
                        "enum": [1, 2],
                        "default": 2,
                        "description": "One-sided (1) or two-sided (2) test.",
                    },
                    "target_power": {
                        "type": "number",
                        "exclusiveMinimum": 0.0,
                        "exclusiveMaximum": 1.0,
                        "default": 0.8,
                        "description": "Desired statistical power.",
                    },
                },
                required=("control_rate", "treatment_rate"),
            ),
            caveats=("Uses asymptotic Wald, score, or continuity-corrected score formulas.",),
            citations=(
                "MD Anderson Biostatistics Online Sample Size Calculator — Binary Endpoint.",
            ),
            returns_html=False,
            runner=_run_binary_sample_size,
        ),
        _WorkflowSpec(
            name="survival_sample_size",
            title="Time-to-Event Survival Sample Size Calculation",
            category="sample_size",
            catalog_ids=(138,),
            description=(
                "Compute required sample size, event probabilities, and expected events for "
                "one- or two-sample exponential time-to-event trials with accrual and follow-up."
            ),
            input_schema=_schema_object(
                {
                    "control": {
                        "type": "number",
                        "exclusiveMinimum": 0.0,
                        "description": "Control median survival or hazard rate.",
                    },
                    "treatment": {
                        "type": "number",
                        "exclusiveMinimum": 0.0,
                        "description": "Treatment median survival or hazard rate.",
                    },
                    "accrual": {
                        "type": "number",
                        "minimum": 0.0,
                        "description": "Uniform accrual duration.",
                    },
                    "followup": {
                        "type": "number",
                        "minimum": 0.0,
                        "description": "Additional follow-up duration after accrual ends.",
                    },
                    "parameter": {
                        "type": "string",
                        "enum": ["median", "hazard"],
                        "default": "median",
                        "description": "Whether control/treatment are medians or hazard rates.",
                    },
                    "allocation_ratio": {
                        "type": ["number", "null"],
                        "exclusiveMinimum": 0.0,
                        "default": None,
                        "description": "Treatment-to-control ratio; null for one-sample.",
                    },
                    "objective": {
                        "type": "string",
                        "enum": ["equality", "equivalence", "noninferiority", "superiority"],
                        "default": "equality",
                    },
                    "margin": {
                        "type": "number",
                        "minimum": 0.0,
                        "default": 0.0,
                        "description": "Hazard-ratio / log-median margin.",
                    },
                    "alpha": {
                        "type": "number",
                        "exclusiveMinimum": 0.0,
                        "exclusiveMaximum": 0.5,
                        "default": 0.05,
                    },
                    "sides": {"type": "integer", "enum": [1, 2], "default": 2},
                    "target_power": {
                        "type": "number",
                        "exclusiveMinimum": 0.0,
                        "exclusiveMaximum": 1.0,
                        "default": 0.8,
                    },
                    "event_method": {
                        "type": "string",
                        "enum": ["source", "uniform"],
                        "default": "source",
                    },
                    "equivalence": {
                        "type": "string",
                        "enum": ["conservative", "joint"],
                        "default": "conservative",
                    },
                },
                required=("control", "treatment", "accrual", "followup"),
            ),
            caveats=(
                "Assumes exponential failure times and uniform accrual without loss to follow-up.",
            ),
            citations=(
                "MD Anderson Biostatistics Online Sample Size Calculator — Time-to-Event Endpoint.",
            ),
            returns_html=False,
            runner=_run_survival_sample_size,
        ),
        _WorkflowSpec(
            name="survival_contour_study",
            title="SurvivalContour Multi-Family Survival Surface Study",
            category="survival_analysis",
            catalog_ids=(166,),
            description=(
                "Fit any of 10 survival/competing-risks models (Cox, stratified Cox, Fine-Gray, "
                "AFT, generalized gamma, spline, RSF, and interval-censored models) and summarize "
                "predicted survival contours across a continuous covariate."
            ),
            input_schema=_schema_object(
                {
                    "family": {
                        "type": "string",
                        "enum": [
                            "cox",
                            "stratified_cox",
                            "fine_gray",
                            "aft",
                            "generalized_gamma",
                            "spline",
                            "rsf",
                            "interval_ph",
                            "stratified_interval_ph",
                            "interval_competing_risk",
                        ],
                        "description": "SurvivalContour model family.",
                    },
                    "covariates": {
                        "type": "object",
                        "minProperties": 1,
                        "additionalProperties": {"type": "array", "minItems": 4},
                        "description": "Column-oriented covariate table.",
                    },
                    "continuous_covariate": {
                        "type": "string",
                        "minLength": 1,
                        "description": "Name of the continuous covariate for the contour axis.",
                    },
                    "categorical_columns": {
                        "type": "array",
                        "items": {"type": "string"},
                        "default": [],
                        "description": "Names of categorical covariate columns.",
                    },
                    "adjustment": {
                        "type": ["object", "null"],
                        "default": None,
                        "description": "Optional fixed covariate adjustment values.",
                    },
                    "time": {
                        "type": ["array", "null"],
                        "items": {"type": "number", "minimum": 0.0},
                        "default": None,
                        "description": "Observed times (for right-censored families).",
                    },
                    "event": {
                        "type": ["array", "null"],
                        "items": {"type": "integer", "enum": [0, 1]},
                        "default": None,
                        "description": "Binary event indicators (1=event, 0=censored).",
                    },
                    "status": {
                        "type": ["array", "null"],
                        "items": {"type": "integer", "minimum": 0},
                        "default": None,
                        "description": (
                            "Competing-risk status codes (0=censored, 1=primary, 2+=competing)."
                        ),
                    },
                    "lower": {
                        "type": ["array", "null"],
                        "items": {"type": "number", "minimum": 0.0},
                        "default": None,
                        "description": "Interval-censoring lower bounds.",
                    },
                    "upper": {
                        "type": ["array", "null"],
                        "items": {
                            "anyOf": [
                                {"type": "number", "minimum": 0.0},
                                {"type": "string", "enum": ["inf"]},
                            ]
                        },
                        "default": None,
                        "description": "Interval-censoring upper bounds.",
                    },
                    "strata": {
                        "type": ["array", "null"],
                        "default": None,
                        "description": "Stratum labels for stratified families.",
                    },
                    "distribution": {
                        "type": ["string", "null"],
                        "default": None,
                        "description": (
                            "Optional parametric distribution (e.g., weibull, lognormal)."
                        ),
                    },
                    "n_grid": {
                        "type": "integer",
                        "minimum": 3,
                        "maximum": 100,
                        "default": 15,
                        "description": "Grid resolution along the continuous covariate.",
                    },
                    "confidence": {
                        "type": "number",
                        "exclusiveMinimum": 0.0,
                        "exclusiveMaximum": 1.0,
                        "default": 0.95,
                    },
                    "title": {
                        "type": "string",
                        "minLength": 1,
                        "default": "SurvivalContour Study",
                    },
                },
                required=("family", "covariates", "continuous_covariate"),
            ),
            caveats=(
                "Categorical covariates use sorted reference-level contrast encoding.",
                "Right-censored interval upper bounds are encoded as 'inf' for strict JSON.",
            ),
            citations=(
                "Xu Y, Sun L, Huang X (2024). SurvivalContour: Show Survival Prediction in "
                "Contour Plot.",
            ),
            returns_html=True,
            runner=_run_survival_contour_study,
        ),
        _WorkflowSpec(
            name="bcstte_compare",
            title="BCSTTE Multi-Family Bayesian Chi-Square Goodness-of-Fit",
            category="goodness_of_fit",
            catalog_ids=(66,),
            description=(
                "Compare up to seven parametric time-to-event families (exponential, gamma, "
                "inverse_gamma, weibull, lognormal, log_logistic, log_odds_rate) via Bayesian "
                "chi-square goodness-of-fit for complete or rounded-time observations."
            ),
            input_schema=_schema_object(
                {
                    "priors": {
                        "type": "object",
                        "minProperties": 1,
                        "additionalProperties": {"type": "object"},
                        "description": (
                            "Explicit per-family prior specs (e.g. {'exponential': "
                            "{'prior_shape': 1.0, 'prior_rate': 0.1}, 'weibull': "
                            "{'prior_mean': [0.0, 1.5], 'prior_covariance': [[1,0],[0,1]]}})."
                        ),
                    },
                    "mode": {
                        "type": "string",
                        "enum": ["complete", "rounded"],
                        "default": "complete",
                        "description": "Complete continuous times or rounded interval bounds.",
                    },
                    "times": {
                        "type": ["array", "null"],
                        "items": {"type": "number", "exclusiveMinimum": 0.0},
                        "default": None,
                        "description": "Complete positive survival times (mode='complete').",
                    },
                    "lower": {
                        "type": ["array", "null"],
                        "items": {"type": "number", "minimum": 0.0},
                        "default": None,
                        "description": "Rounded interval lower bounds (mode='rounded').",
                    },
                    "upper": {
                        "type": ["array", "null"],
                        "items": {"type": "number", "exclusiveMinimum": 0.0},
                        "default": None,
                        "description": "Rounded interval upper bounds (mode='rounded').",
                    },
                    "families": {
                        "type": ["array", "null"],
                        "items": {"type": "string", "enum": list(BCSTTE_FAMILIES)},
                        "default": None,
                        "description": "Subset of families to compare (defaults to priors keys).",
                    },
                    "draws": {"type": "integer", "minimum": 10, "maximum": 5000, "default": 100},
                    "warmup": {"type": "integer", "minimum": 10, "maximum": 5000, "default": 100},
                    "chains": {"type": "integer", "minimum": 1, "maximum": 8, "default": 2},
                    "bins": {"type": ["integer", "null"], "minimum": 2, "default": None},
                    "seed": {"type": "integer", "minimum": 0, "default": 0},
                    "title": {
                        "type": "string",
                        "minLength": 1,
                        "default": "BCSTTE Multi-Family Goodness-of-Fit Comparison",
                    },
                },
                required=("priors",),
            ),
            caveats=(
                "All priors must be explicitly specified; no unrecovered native BCSTTE fallback "
                "priors are invented.",
                "Right-censored observations are not accepted by Johnson's complete/rounded "
                "chi-square transform.",
            ),
            citations=(
                "Yuan Y, Johnson VE (2012). Goodness-of-Fit Diagnostics for Bayesian Hierarchical "
                "Models. Biometrics 68(1):156-164.",
            ),
            returns_html=True,
            runner=_run_bcstte_compare,
        ),
        _WorkflowSpec(
            name="synergy_interaction_index",
            title="Loewe Interaction Index & Fixed-Ray Drug Synergy",
            category="drug_combination_synergy",
            catalog_ids=(65, 18),
            description=(
                "Fit median-effect dose-response curves for single agents and compute the Loewe "
                "interaction index with delta-method confidence intervals (fixed-ray or pointwise)."
            ),
            input_schema=_schema_object(
                {
                    "single_agents": {
                        "type": "array",
                        "minItems": 2,
                        "items": dose_effect_schema,
                        "description": "Single-agent dose-effect datasets (at least 2 drugs).",
                    },
                    "mode": {
                        "type": "string",
                        "enum": ["ray", "pointwise"],
                        "default": "ray",
                        "description": (
                            "Fixed-ray combination fit ('ray') or pointwise doses ('pointwise')."
                        ),
                    },
                    "combination": {
                        "anyOf": [dose_effect_schema, {"type": "null"}],
                        "default": None,
                        "description": "Fixed-ray combination dose-effect dataset (mode='ray').",
                    },
                    "proportions": {
                        "type": ["array", "null"],
                        "items": {
                            "type": "number",
                            "exclusiveMinimum": 0.0,
                            "exclusiveMaximum": 1.0,
                        },
                        "minItems": 2,
                        "default": None,
                        "description": "Fixed-ray dose proportions summing to 1 (mode='ray').",
                    },
                    "effects": {
                        "type": "array",
                        "items": {
                            "type": "number",
                            "exclusiveMinimum": 0.0,
                            "exclusiveMaximum": 1.0,
                        },
                        "minItems": 1,
                        "default": [0.25, 0.5, 0.75],
                        "description": "Target fractional effects for ray evaluation.",
                    },
                    "combination_doses": {
                        "type": ["array", "null"],
                        "items": {
                            "type": "array",
                            "items": {"type": "number", "minimum": 0.0},
                            "minItems": 2,
                        },
                        "default": None,
                        "description": "2D dose combinations (mode='pointwise').",
                    },
                    "combination_effects": {
                        "type": ["array", "null"],
                        "items": {
                            "type": "number",
                            "exclusiveMinimum": 0.0,
                            "exclusiveMaximum": 1.0,
                        },
                        "default": None,
                        "description": "Observed combination effects (mode='pointwise').",
                    },
                    "confidence": {
                        "type": "number",
                        "exclusiveMinimum": 0.0,
                        "exclusiveMaximum": 1.0,
                        "default": 0.95,
                        "description": "Confidence level for interaction index intervals.",
                    },
                },
                required=("single_agents",),
            ),
            caveats=(
                "Interaction index < 1 indicates synergy, > 1 indicates antagonism, and intervals "
                "spanning 1 are classified as additive_or_indeterminate.",
            ),
            citations=(
                "Lee JJ, Kong M, Ayers GD, Lotan R (2007). Interaction Index and Different "
                "Methods for Determining Drug Interaction in Combination Therapy. J Biopharm Stat "
                "17(3):461-480.",
            ),
            returns_html=False,
            runner=_run_synergy_interaction_index,
        ),
    ]
    return {spec.name: spec for spec in specs}


_WORKFLOW_REGISTRY: dict[str, _WorkflowSpec] = _build_workflow_registry()


# ---------------------------------------------------------------------------
# Public workflow discovery & execution functions
# ---------------------------------------------------------------------------


def list_workflows(*, category: str | None = None) -> list[dict[str, Any]]:
    """Return metadata and JSON schemas for registered executable workflows."""
    if category is not None and (not isinstance(category, str) or not category.strip()):
        raise ValueError("category must be a non-empty string or None")

    cat_filter = category.strip().lower() if category is not None else None
    results: list[dict[str, Any]] = []
    for spec in _WORKFLOW_REGISTRY.values():
        if cat_filter is not None and spec.category.lower() != cat_filter:
            continue
        results.append(spec.to_metadata())
    return results


def get_workflow_schema(name: str) -> dict[str, Any]:
    """Return the full workflow specification, JSON Schema, and linked formal proofs."""
    if not isinstance(name, str) or name not in _WORKFLOW_REGISTRY:
        raise KeyError(f"Unknown workflow: {name!r}")
    spec = _WORKFLOW_REGISTRY[name]
    meta = spec.to_metadata()
    cids = set(spec.catalog_ids)
    meta["formal_proofs"] = [
        {
            "module": proof["module"],
            "lean_file": proof["lean_file"],
            "theorem_count": proof["theorem_count"],
        }
        for proof in list_formal_proofs()
        if any(cid in cids for cid in proof["catalog_ids"])
    ]
    return meta


def run_workflow(name: str, params: dict[str, Any]) -> dict[str, Any]:
    """Validate params, run a registered statistical workflow, and return JSON-safe output."""
    if not isinstance(name, str) or name not in _WORKFLOW_REGISTRY:
        raise KeyError(f"Unknown workflow: {name!r}")
    if not isinstance(params, Mapping):
        raise ValueError("params must be a mapping/dict")

    spec = _WORKFLOW_REGISTRY[name]
    validated_inputs = cast(dict[str, Any], _validate_value(params, spec.input_schema, "params"))

    raw_outputs, html = spec.runner(validated_inputs)
    sanitized_outputs = _to_json_safe(raw_outputs)
    result: dict[str, Any] = {
        "workflow": spec.name,
        "catalog_ids": list(spec.catalog_ids),
        "inputs": _to_json_safe(validated_inputs),
        "outputs": sanitized_outputs,
        "caveats": list(spec.caveats),
        "citations": list(spec.citations),
    }
    if html is not None:
        result["html"] = str(html)

    # Guarantee strict RFC 8259 JSON serializability (no NaN/Inf).
    json.dumps(result, allow_nan=False)
    return result
