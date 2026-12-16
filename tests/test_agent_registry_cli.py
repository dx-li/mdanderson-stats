"""Comprehensive tests for the agent capability registry and structured CLI."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest

from mdanderson_stats.agent import (
    get_software_entry,
    get_workflow_schema,
    list_formal_proofs,
    list_workflows,
    main,
    run_workflow,
    search_catalog,
)
from mdanderson_stats.agent import registry as registry_mod

# ---------------------------------------------------------------------------
# Fixtures: valid real inputs for ALL 22 registered workflows
# ---------------------------------------------------------------------------

WORKFLOW_TEST_INPUTS: dict[str, dict[str, Any]] = {
    "boin_boundaries": {
        "target": 0.3,
        "max_patients": 12,
    },
    "boin_simulate": {
        "true_toxicity": [0.10, 0.20, 0.30, 0.45],
        "target": 0.30,
        "cohorts": 5,
        "cohort_size": 3,
        "trials": 30,
        "seed": 7,
    },
    "tite_boin_simulate": {
        "true_toxicity": [0.10, 0.20, 0.30, 0.45],
        "target": 0.30,
        "window": 3.0,
        "accrual_rate": 2.0,
        "cohorts": 5,
        "cohort_size": 3,
        "trials": 20,
        "true_mtd": 3,
        "seed": 7,
    },
    "keyboard_boundaries": {
        "target": 0.30,
        "max_patients": 12,
    },
    "keyboard_combination_report": {
        "target": 0.30,
        "scenarios": [
            {
                "label": "Scenario 1",
                "true_toxicity": [[0.10, 0.20], [0.20, 0.30]],
            }
        ],
        "cohorts": 4,
        "cohort_size": 3,
        "trials": 15,
        "seed": 11,
    },
    "boin_combination_desirability": {
        "target": 0.30,
        "sample_sizes": [3, 6],
    },
    "boin12_design": {
        "toxicity_limit": 0.35,
        "efficacy_limit": 0.25,
        "sample_sizes": [3, 6],
    },
    "uboin_report": {
        "scenarios": [
            {
                "label": "Scenario 1",
                "joint_probabilities": [
                    [[0.40, 0.40], [0.10, 0.10]],
                    [[0.20, 0.60], [0.10, 0.10]],
                ],
            }
        ],
        "s1": 6,
        "s2": 9,
        "max_patients": 18,
        "cohort_size": 3,
        "trials": 15,
        "seed": 142,
    },
    "bfmonitor_calibrate": {
        "null_rate": 0.20,
        "mode": 0.40,
        "target_ess": 5.0,
    },
    "bfmonitor_report": {
        "max_subjects": 20,
        "null_rate": 0.20,
        "alternative_mode": 0.40,
        "purpose": "superiority_only",
        "superiority_bf_cutoff": 4.0,
        "target_ess": 5.0,
        "scenarios": [0.20, 0.40],
        "n_trials": 40,
        "seed": 1,
    },
    "rbop2_binary_calibrate": {
        "looks": [[10, 10], [20, 20]],
        "control_rate": 0.20,
        "alternative_experimental_rate": 0.50,
        "alpha": 0.10,
        "lam_grid": [0.85, 0.90, 0.95],
        "gamma_grid": [0.5, 1.0],
    },
    "rbop2_paired_design": {
        "looks": [[8, 8], [16, 16]],
        "endpoint": "co_primary_efficacy",
        "lower_cutoffs": [0.30, 0.85],
        "upper_cutoffs": [0.95, 0.85],
        "experimental_probs": [0.40, 0.20, 0.20, 0.20],
        "control_probs": [0.10, 0.20, 0.20, 0.50],
        "method": "exact",
    },
    "bmacrm_calibrate": {
        "scenarios": [
            [0.05, 0.15, 0.30, 0.45],
            [0.15, 0.30, 0.45, 0.60],
        ],
        "target": 0.30,
        "n_skeletons": 2,
        "halfwidths": [0.04, 0.06, 0.08],
        "top_n": 2,
        "cohorts": 5,
        "cohort_size": 3,
        "trials": 10,
        "seed": 1,
    },
    "condis_study": {
        "observed_time": [1.0, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 10.0],
        "status": [1, 0, 1, 0, 1, 1, 0, 1, 0, 1],
        "method": "base",
    },
    "merit_design": {
        "toxicity_null": 0.35,
        "toxicity_alternative": 0.15,
        "efficacy_null": 0.20,
        "efficacy_alternative": 0.45,
        "doses": 2,
        "alpha": 0.10,
        "power": 0.80,
        "max_patients_per_arm": 40,
        "trials": 150,
        "seed": 1,
    },
    "bayes_ess": {
        "model": "beta_binomial",
        "parameters": [2.0, 8.0],
    },
    "simon_two_stage": {
        "null_rate": 0.10,
        "alternative_rate": 0.30,
        "alpha": 0.05,
        "power": 0.80,
        "max_n": 60,
    },
    "binary_sample_size": {
        "control_rate": 0.20,
        "treatment_rate": 0.40,
        "allocation_ratio": 1.0,
        "alpha": 0.05,
        "sides": 2,
        "target_power": 0.80,
    },
    "survival_sample_size": {
        "control": 12.0,
        "treatment": 18.0,
        "accrual": 24.0,
        "followup": 12.0,
        "alpha": 0.05,
        "sides": 2,
        "target_power": 0.80,
    },
    "survival_contour_study": {
        "family": "cox",
        "covariates": {
            "age": [45, 50, 55, 60, 62, 65, 68, 70, 72, 75, 52, 58, 63, 67, 71, 48],
        },
        "continuous_covariate": "age",
        "time": [5, 8, 12, 10, 6, 9, 14, 4, 7, 3, 15, 11, 8, 6, 5, 16],
        "event": [1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 1, 0],
        "n_grid": 5,
    },
    "bcstte_compare": {
        "mode": "complete",
        "times": [1.2, 2.5, 3.1, 4.4, 5.2, 6.8, 7.1, 8.9, 10.2, 12.5, 14.0, 16.1],
        "priors": {
            "exponential": {"prior_shape": 1.0, "prior_rate": 0.1},
            "weibull": {
                "prior_mean": [0.0, 1.5],
                "prior_covariance": [[1.0, 0.0], [0.0, 1.0]],
            },
        },
        "families": ["exponential", "weibull"],
        "draws": 30,
        "warmup": 30,
        "chains": 2,
        "seed": 1,
    },
    "synergy_interaction_index": {
        "mode": "ray",
        "single_agents": [
            {"dose": [0.5, 1.0, 2.0, 4.0], "effect": [0.20, 0.40, 0.65, 0.85]},
            {"dose": [0.5, 1.0, 2.0, 4.0], "effect": [0.15, 0.35, 0.60, 0.82]},
        ],
        "combination": {
            "dose": [0.5, 1.0, 2.0, 4.0],
            "effect": [0.30, 0.55, 0.78, 0.92],
        },
        "proportions": [0.5, 0.5],
        "effects": [0.25, 0.50, 0.75],
    },
}


# ---------------------------------------------------------------------------
# Catalog tests
# ---------------------------------------------------------------------------


def test_search_catalog_basic_and_filters() -> None:
    all_entries = search_catalog("", limit=200)
    assert len(all_entries) >= 130
    required_keys = {
        "id",
        "name",
        "kind",
        "status",
        "detail_url",
        "application_url",
        "implemented_features",
        "validation",
        "references",
    }
    assert required_keys.issubset(all_entries[0].keys())

    boin_hits = search_catalog("BOIN", status="implemented", kind="online", limit=10)
    assert len(boin_hits) >= 1
    assert all(e["status"] == "implemented" and e["kind"] == "online" for e in boin_hits)
    assert any(e["id"] == 120 for e in boin_hits)

    # Multi-token search across features and name
    condis_hits = search_catalog("censored survival condis")
    assert any(e["id"] == 157 for e in condis_hits)

    # Exact ID search ranks top
    by_id = search_catalog("150")
    assert by_id and by_id[0]["id"] == 150


def test_search_catalog_validation_errors() -> None:
    with pytest.raises(ValueError, match="status"):
        search_catalog("", status="unknown")
    with pytest.raises(ValueError, match="kind"):
        search_catalog("", kind="mobile")
    with pytest.raises(ValueError, match="limit"):
        search_catalog("", limit=0)
    with pytest.raises(ValueError, match="limit"):
        search_catalog("", limit=True)


def test_get_software_entry_links_workflows_and_proofs() -> None:
    entry = get_software_entry(120)
    assert entry["id"] == 120
    assert "boin_boundaries" in entry["workflows"]
    assert "boin_simulate" in entry["workflows"]
    proof_modules = {p["module"] for p in entry["formal_proofs"]}
    assert "BOIN" in proof_modules
    assert "Isotonic" in proof_modules

    with pytest.raises(KeyError):
        get_software_entry(999999)
    with pytest.raises(ValueError):
        get_software_entry(True)


# ---------------------------------------------------------------------------
# Formal proofs traceability tests
# ---------------------------------------------------------------------------


def test_list_formal_proofs_live_and_wheel_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    proofs = list_formal_proofs()
    modules = {p["module"] for p in proofs}
    expected = {"Core", "BOIN", "Isotonic", "RBOP2", "CondiS", "ConjugateESS"}
    assert expected.issubset(modules)
    for p in proofs:
        assert p["theorem_count"] > 0
        assert len(p["theorems"]) == p["theorem_count"]
        json.dumps(p, allow_nan=False)

    # Filter case-insensitively
    boin_only = list_formal_proofs(module="boin")
    assert len(boin_only) == 1
    assert boin_only[0]["module"] == "BOIN"

    # Simulate installed wheel (no lean/ checkout directory)
    monkeypatch.setattr(registry_mod, "_find_lean_dir", lambda: None)
    fallback_proofs = list_formal_proofs()
    assert expected.issubset({p["module"] for p in fallback_proofs})
    assert all(p["source"] == "embedded_manifest" for p in fallback_proofs)


# ---------------------------------------------------------------------------
# Workflow registry & end-to-end execution of ALL 22 workflows
# ---------------------------------------------------------------------------


def test_list_workflows_metadata_and_schema_coverage() -> None:
    wfs = list_workflows()
    assert len(wfs) == 22
    names = {w["name"] for w in wfs}
    assert names == set(WORKFLOW_TEST_INPUTS.keys())

    for wf in wfs:
        schema = wf["input_schema"]
        assert schema["$schema"] == "https://json-schema.org/draft/2020-12/schema"
        assert schema["type"] == "object"
        assert schema["additionalProperties"] is False
        assert wf["title"]
        assert wf["description"]
        assert wf["catalog_ids"]
        assert wf["caveats"]
        assert wf["citations"]
        assert isinstance(wf["returns_html"], bool)
        json.dumps(wf, allow_nan=False)

    # Category filter
    phase1 = list_workflows(category="phase1_dose_finding")
    assert len(phase1) >= 4
    assert all(w["category"] == "phase1_dose_finding" for w in phase1)

    # Single schema lookup
    boin_schema = get_workflow_schema("boin_boundaries")
    assert boin_schema["name"] == "boin_boundaries"
    assert any(p["module"] == "BOIN" for p in boin_schema["formal_proofs"])

    with pytest.raises(KeyError):
        get_workflow_schema("nonexistent_workflow")


@pytest.mark.parametrize("workflow_name", sorted(WORKFLOW_TEST_INPUTS.keys()))
def test_all_22_workflows_execute_end_to_end(workflow_name: str) -> None:
    spec = get_workflow_schema(workflow_name)
    params = WORKFLOW_TEST_INPUTS[workflow_name]
    result = run_workflow(workflow_name, params)

    assert result["workflow"] == workflow_name
    assert result["catalog_ids"] == spec["catalog_ids"]
    assert isinstance(result["inputs"], dict)
    assert isinstance(result["outputs"], dict)
    assert len(result["caveats"]) >= 1
    assert len(result["citations"]) >= 1

    if spec["returns_html"]:
        assert isinstance(result.get("html"), str)
        assert "<html" in result["html"].lower() or "<table" in result["html"].lower()
    else:
        assert "html" not in result

    # Strictly RFC 8259 JSON serializable (no NaN / Inf)
    encoded = json.dumps(result, allow_nan=False)
    assert isinstance(encoded, str) and len(encoded) > 20


def test_workflow_specific_numerical_sanity() -> None:
    # Simon optimal n <= minimax n? No: minimax n <= optimal n, optimal E[N|p0] <= minimax E[N|p0]
    simon_res = run_workflow("simon_two_stage", WORKFLOW_TEST_INPUTS["simon_two_stage"])
    opt = simon_res["outputs"]["optimal"]
    mmx = simon_res["outputs"]["minimax"]
    assert mmx["n"] <= opt["n"]
    assert opt["null_oc"]["expected_sample_size"] <= mmx["null_oc"]["expected_sample_size"]

    # BayesESS Beta(2, 8) has exact Morita ESS = 10.0
    ess_res = run_workflow("bayes_ess", {"model": "beta_binomial", "parameters": [2.0, 8.0]})
    assert math.isclose(ess_res["outputs"]["ess"], 10.0, rel_tol=1e-9)

    # CondiS with covariates and leakage-free prediction evaluation
    condis_res = run_workflow(
        "condis_study",
        {
            "observed_time": [1.0, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 12.0],
            "status": [1, 0, 1, 0, 1, 1, 0, 1, 0, 1, 1, 0],
            "covariates": [[float(i), float(i % 3)] for i in range(12)],
            "method": "glm",
            "folds": 3,
            "evaluate_prediction": True,
            "test_fraction": 0.25,
        },
    )
    pred = condis_res["outputs"]["prediction_evaluation"]
    assert pred["train_test_disjoint"] is True
    assert pred["imputation_fitted_on_train_only"] is True
    assert pred["censoring_weights_fitted_on_train_only"] is True
    assert pred["status_excluded_from_predictors"] is True

    # Synergy interaction index indicates synergy (< 1)
    syn_res = run_workflow(
        "synergy_interaction_index", WORKFLOW_TEST_INPUTS["synergy_interaction_index"]
    )
    assert all(idx < 1.0 for idx in syn_res["outputs"]["interaction_index"])
    assert all(cls == "synergistic" for cls in syn_res["outputs"]["classification"])

    # BOIN12 with optional scenario simulation produces scenario_summaries and HTML
    boin12_res = run_workflow(
        "boin12_design",
        {
            "toxicity_limit": 0.35,
            "efficacy_limit": 0.25,
            "sample_sizes": [3],
            "scenarios": [
                {
                    "label": "S1",
                    "joint_probability": [
                        [0.20, 0.70, 0.05, 0.05],
                        [0.45, 0.35, 0.10, 0.10],
                    ],
                }
            ],
            "cohorts": 4,
            "cohort_size": 3,
            "trials": 15,
            "seed": 7,
        },
    )
    assert len(boin12_res["outputs"]["scenario_summaries"]) == 1
    assert isinstance(boin12_res.get("html"), str)


def test_run_workflow_strict_input_validation() -> None:
    with pytest.raises(KeyError):
        run_workflow("does_not_exist", {})

    # Unknown parameter
    with pytest.raises(ValueError, match="unknown parameter"):
        run_workflow("boin_boundaries", {"target": 0.3, "bogus": 1})

    # Missing required parameter
    with pytest.raises(ValueError, match="required"):
        run_workflow("simon_two_stage", {"null_rate": 0.1})

    # Boolean rejected for integer / number
    with pytest.raises(ValueError, match="integer"):
        run_workflow("boin_boundaries", {"max_patients": True})
    with pytest.raises(ValueError, match="finite number"):
        run_workflow("boin_boundaries", {"target": True})

    # Non-finite float rejected
    with pytest.raises(ValueError, match="finite number"):
        run_workflow("boin_boundaries", {"target": float("nan")})
    with pytest.raises(ValueError, match="finite number"):
        run_workflow("boin_boundaries", {"target": float("inf")})

    # Out of range / invalid enum rejected
    with pytest.raises(ValueError):
        run_workflow("boin_boundaries", {"target": 1.5})
    with pytest.raises(ValueError, match="enum"):
        run_workflow("keyboard_boundaries", {"edge_rule": "invalid"})


# ---------------------------------------------------------------------------
# CLI tests via main([...])
# ---------------------------------------------------------------------------


def test_cli_catalog_workflows_formal_and_bundles(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # catalog list --json
    assert main(["catalog", "list", "--status", "implemented", "--limit", "5", "--json"]) == 0
    cat_list = json.loads(capsys.readouterr().out)
    assert len(cat_list) == 5
    assert all(e["status"] == "implemented" for e in cat_list)

    # catalog search --json
    assert main(["catalog", "search", "BOIN", "--limit", "5", "--json"]) == 0
    cat_hits = json.loads(capsys.readouterr().out)
    assert any(e["id"] == 120 for e in cat_hits)

    # catalog show --json
    assert main(["catalog", "show", "120", "--json"]) == 0
    entry = json.loads(capsys.readouterr().out)
    assert entry["id"] == 120
    assert "boin_boundaries" in entry["workflows"]

    # workflows list --json
    assert main(["workflows", "list", "--json"]) == 0
    wfs = json.loads(capsys.readouterr().out)
    assert len(wfs) == 22

    # workflows schema --json
    assert main(["workflows", "schema", "simon_two_stage", "--json"]) == 0
    schema = json.loads(capsys.readouterr().out)
    assert schema["name"] == "simon_two_stage"

    # workflows run with --params --json
    assert (
        main(
            [
                "workflows",
                "run",
                "bayes_ess",
                "--params",
                json.dumps({"model": "beta_binomial", "parameters": [2.0, 8.0]}),
                "--json",
            ]
        )
        == 0
    )
    run_out = json.loads(capsys.readouterr().out)
    assert math.isclose(run_out["outputs"]["ess"], 10.0, rel_tol=1e-9)

    # workflows run with --params-file
    params_file = tmp_path / "params.json"
    params_file.write_text(json.dumps({"target": 0.25, "max_patients": 6}), encoding="utf-8")
    assert main(["workflows", "run", "boin_boundaries", "--params-file", str(params_file)]) == 0
    assert "boin_boundaries" in capsys.readouterr().out

    # bundle create / verify / inspect
    bundle_dir = tmp_path / "cli_bundle"
    assert (
        main(
            [
                "bundle",
                "create",
                "boin_boundaries",
                "--output",
                str(bundle_dir),
                "--params",
                json.dumps({"target": 0.3, "max_patients": 9}),
                "--title",
                "CLI Test Bundle",
                "--notes",
                "Automated verification",
                "--json",
            ]
        )
        == 0
    )
    created = json.loads(capsys.readouterr().out)
    assert created["workflow"] == "boin_boundaries"

    assert main(["bundle", "verify", str(bundle_dir), "--json"]) == 0
    verified = json.loads(capsys.readouterr().out)
    assert verified["valid"] is True

    assert main(["bundle", "inspect", str(bundle_dir), "--json"]) == 0
    inspected = json.loads(capsys.readouterr().out)
    assert inspected["verification"]["valid"] is True
    assert inspected["manifest"]["title"] == "CLI Test Bundle"

    # formal list --json
    assert main(["formal", "list", "--module", "RBOP2", "--json"]) == 0
    formal = json.loads(capsys.readouterr().out)
    assert len(formal) == 1
    assert formal[0]["module"] == "RBOP2"


def test_cli_error_handling_and_mcp_dispatch(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    # Unknown workflow returns exit code 1
    assert main(["workflows", "schema", "no_such_workflow"]) == 1
    assert "Error:" in capsys.readouterr().err

    # Unknown catalog ID returns exit code 1
    assert main(["catalog", "show", "999999"]) == 1
    assert "Error:" in capsys.readouterr().err

    # Invalid JSON in --params returns exit code 1
    assert main(["workflows", "run", "boin_boundaries", "--params", "{not-json"]) == 1
    assert "Error:" in capsys.readouterr().err

    # Verifying missing bundle returns exit code 1
    assert main(["bundle", "verify", str(tmp_path / "missing_bundle"), "--json"]) == 1
    bad_verify = json.loads(capsys.readouterr().out)
    assert bad_verify["valid"] is False

    # mcp subcommand lazily invokes mdanderson_stats.agent.mcp_server.serve_stdio()
    called: list[bool] = []

    def _fake_serve_stdio() -> int:
        called.append(True)
        return 0

    import mdanderson_stats.agent.mcp_server as mcp_mod

    monkeypatch.setattr(mcp_mod, "serve_stdio", _fake_serve_stdio)
    assert main(["mcp"]) == 0
    assert called == [True]
