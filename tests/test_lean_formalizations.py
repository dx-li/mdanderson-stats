"""Verification bridge between Python implementations and Lean 4 formalizations."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from mdanderson_stats.beta_binomial import BetaBinomialPosterior
from mdanderson_stats.condis import condis_impute
from mdanderson_stats.conjugate_ess import conjugate_prior_ess
from mdanderson_stats.rbop2_binary import rbop2_binary_design

REPO_ROOT = Path(__file__).resolve().parent.parent
LEAN_DIR = REPO_ROOT / "lean"
LEAN_MODULES_DIR = LEAN_DIR / "MDAndersonStats"
DOCS_PATH = REPO_ROOT / "docs" / "lean-formalizations.md"

THEOREM_PATTERN = re.compile(r"(?m)^\s*(?:private\s+|protected\s+)?theorem\s+([A-Za-z0-9_'.]+)")
AXIOM_PATTERN = re.compile(r"(?m)^\s*(?:private\s+|protected\s+)?axiom\s+")
SORRY_OR_ADMIT_PATTERN = re.compile(r"\b(?:sorry|admit)\b")


def _strip_lean_comments(source: str) -> str:
    """Remove Lean 4 line (`--`) and nested block (`/- ... -/`) comments."""
    out: list[str] = []
    i = 0
    n = len(source)
    block_depth = 0
    in_string = False

    while i < n:
        ch = source[i]
        nxt = source[i + 1] if i + 1 < n else ""

        if block_depth > 0:
            if ch == "/" and nxt == "-":
                block_depth += 1
                i += 2
                continue
            if ch == "-" and nxt == "/":
                block_depth -= 1
                i += 2
                continue
            if ch == "\n":
                out.append("\n")
            i += 1
            continue

        if in_string:
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(nxt)
                i += 2
                continue
            if ch == '"':
                in_string = False
            i += 1
            continue

        if ch == '"':
            in_string = True
            out.append(ch)
            i += 1
            continue

        if ch == "/" and nxt == "-":
            block_depth = 1
            i += 2
            continue

        if ch == "-" and nxt == "-":
            while i < n and source[i] != "\n":
                i += 1
            continue

        out.append(ch)
        i += 1

    return "".join(out)


def _lean_module_files() -> list[Path]:
    return sorted(LEAN_MODULES_DIR.glob("*.lean"))


def _find_lake_executable() -> Path | None:
    on_path = shutil.which("lake")
    if on_path is not None:
        return Path(on_path)
    elan_lake = Path.home() / ".elan" / "bin" / "lake"
    if elan_lake.is_file() and os.access(elan_lake, os.X_OK):
        return elan_lake
    return None


def test_lean_project_layout_and_docs_exist() -> None:
    assert (LEAN_DIR / "lean-toolchain").is_file()
    assert (LEAN_DIR / "lakefile.toml").is_file()
    assert DOCS_PATH.is_file()
    for module_name in ("Core.lean", "RBOP2.lean", "CondiS.lean", "ConjugateESS.lean"):
        assert (LEAN_MODULES_DIR / module_name).is_file()


def test_lean_zero_sorry_or_admit() -> None:
    files = _lean_module_files()
    assert files, "Expected Lean modules under lean/MDAndersonStats/"
    for path in files:
        stripped = _strip_lean_comments(path.read_text(encoding="utf-8"))
        match = SORRY_OR_ADMIT_PATTERN.search(stripped)
        assert match is None, f"Forbidden `{match.group(0)}` found in {path}"


def test_lean_zero_custom_axioms() -> None:
    files = _lean_module_files()
    assert files, "Expected Lean modules under lean/MDAndersonStats/"
    for path in files:
        stripped = _strip_lean_comments(path.read_text(encoding="utf-8"))
        match = AXIOM_PATTERN.search(stripped)
        assert match is None, f"Forbidden custom `axiom` declaration found in {path}"


def test_lean_minimum_proved_theorems_and_required_symbols() -> None:
    theorems_by_file: dict[str, set[str]] = {}
    total_theorems = 0
    for path in _lean_module_files():
        stripped = _strip_lean_comments(path.read_text(encoding="utf-8"))
        names = set(THEOREM_PATTERN.findall(stripped))
        theorems_by_file[path.name] = names
        total_theorems += len(names)

    assert total_theorems >= 20, f"Expected at least 20 proved theorems, found {total_theorems}"

    required_symbols = {
        "RBOP2.lean": {
            "upper_one_never_triggers_superiority",
            "lower_zero_never_triggers_futility",
            "futility_superiority_exclusive",
            "stoppingDistribution_isSimplex",
            "stoppingDistribution_bounds",
            "futility_only_complement_efficacy",
            "futility_cutoff_monotone",
            "armSplit_conservation",
        },
        "CondiS.lean": {
            "condis_preserves_observed_events",
            "condis_censoring_lower_bound",
            "condis_nonneg",
            "kmUpdate_monotone",
            "kmCurve_antitone",
            "train_only_leakage_free",
        },
        "ConjugateESS.lean": {
            "betaMean_is_strict_prob",
            "betaESS_additive",
            "betaPosteriorMean_convex_combination",
            "betaPosteriorMean_monotone_in_successes",
            "betaPosteriorMean_strict_monotone_in_successes",
            "betaPosteriorMean_bounds",
            "dirichletMeans_isSimplex",
        },
    }
    for filename, expected in required_symbols.items():
        missing = expected - theorems_by_file.get(filename, set())
        assert not missing, f"Missing required theorems in {filename}: {sorted(missing)}"


def test_lean_lake_build() -> None:
    lake = _find_lake_executable()
    if lake is None:
        pytest.skip("Lean 4 `lake` executable not found on PATH or in ~/.elan/bin")

    env = os.environ.copy()
    elan_bin = str(lake.parent)
    env["PATH"] = f"{elan_bin}{os.pathsep}{env.get('PATH', '')}"

    result = subprocess.run(
        [
            str(lake),
            "build",
            "MDAndersonStats.Core",
            "MDAndersonStats.RBOP2",
            "MDAndersonStats.CondiS",
            "MDAndersonStats.ConjugateESS",
        ],
        cwd=LEAN_DIR,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, (
        f"lake build failed (exit {result.returncode}):\n"
        f"STDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
    )


def test_python_matches_formalized_invariants() -> None:
    # RBOP2 open-support endpoint invariant: pL = 0 never triggers futility,
    # pU = 1 never triggers superiority when posterior is strictly in (0, 1).
    design = rbop2_binary_design(
        looks=[[5, 5], [10, 10]],
        prior=[[1.0, 1.0], [1.0, 1.0]],
        endpoint="efficacy",
        margin=0.0,
        lower_cutoffs=[0.0, 0.5],
        upper_cutoffs=[1.0, 0.5],
    )
    interim_zero = design.monitor(0, 5, [5, 5])
    interim_all = design.monitor(5, 0, [5, 5])
    assert interim_zero.decision == "continue"
    assert interim_all.decision == "continue"

    # CondiS invariants: observed events preserved, censoring lower bound, non-negative,
    # and Kaplan-Meier survival curve non-increasing in [0, 1].
    times = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    status = np.array([1, 0, 1, 0, 1])
    imp = condis_impute(times, status)
    assert np.all(imp.imputed_time[status == 1] == times[status == 1])
    assert np.all(imp.imputed_time >= times)
    assert np.all(imp.imputed_time >= 0.0)
    assert np.all(imp.curve.survival >= 0.0)
    assert np.all(imp.curve.survival <= 1.0)
    assert np.all(np.diff(imp.curve.survival) <= 1e-12)

    # ConjugateESS invariants: ESS additivity, convex-combination posterior mean,
    # monotonicity in successes, and Dirichlet-Multinomial simplex conservation.
    a, b, y, n = 2.5, 1.5, 7, 10
    prior_ess = float(conjugate_prior_ess("beta_binomial", [a, b]))
    post_ess = float(conjugate_prior_ess("beta_binomial", [a + y, b + (n - y)]))
    assert np.isclose(post_ess, prior_ess + n)

    prior = BetaBinomialPosterior(a, b)
    post = prior.update(y, n - y)
    expected_mean = (prior_ess / (prior_ess + n)) * float(prior.mean) + (n / (prior_ess + n)) * (
        y / n
    )
    assert np.isclose(float(post.mean), expected_mean)
    assert min(float(prior.mean), y / n) <= float(post.mean) <= max(float(prior.mean), y / n)

    alphas = np.array([1.5, 2.5, 4.0])
    dir_ess = float(conjugate_prior_ess("dirichlet_multinomial", alphas))
    dir_means = alphas / dir_ess
    assert np.all(dir_means > 0.0)
    assert np.isclose(float(dir_means.sum()), 1.0)
