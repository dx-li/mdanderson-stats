"""Captured-input, bounded serial protocol and simulation reports for KeyboardComb.

Covers the four calculation workflows of the live KeyboardComb V1.2.3.0
application (Trial Setting & Decision Boundary Table, multi-scenario
operating-characteristic simulation, Get Next Dose conduct snapshot, and
Select MTD summary) across the audited CRAN ``Keyboard`` 0.1.3 ``key1``
algorithm and the published Pan et al. (2020) ``key2``--``key4`` movement
variants.

This module produces versioned JSON snapshots and self-contained UTF-8 HTML
reports. It does not reproduce native Word ``.docx`` templates, native R RNG
streams, paper ``key5``, or the Section 4.1 random-matrix scenario generator.
"""

from __future__ import annotations

import json
import math
import os
import tempfile
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from html import escape
from pathlib import Path
from typing import Any, NoReturn

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ._validation import FloatArray, finite, scalar
from .boin import _owned
from .keyboard_combination import (
    BoolMatrix,
    DoseCombination,
    KeyboardCombBoundaryTable,
    KeyboardCombDesign,
)
from .keyboard_combination_simulation import (
    KeyboardCombinationSimulation,
    simulate_keyboard_combination,
)

KEYBOARD_COMB_REPORT_SCHEMA = "mdanderson-stats.keyboard-combination-report"
KEYBOARD_COMB_REPORT_VERSION = 1

_MAX_SCENARIOS = 20
_MAX_DOSES_PER_DRUG = 20
_MAX_PLANNED_PATIENTS = 150
_MAX_CONDUCT_PATIENTS = 200
_MAX_SCENARIO_TRIAL_DOSE_CELLS = 1_000_000
_MAX_TOTAL_PATIENT_REPLICATIONS = 2_000_000
_MAX_LABEL_CHARS = 120
_MAX_JSON_CHARS = 2_000_000
_MAX_REPORT_CHARS = 4_000_000
_STOP_REASONS = ("max_cohorts", "stop_safety", "stop_precision")
_MOVEMENT_ALGORITHMS = ("key1", "key2", "key3", "key4")


def _label(value: object, name: str, maximum: int = _MAX_LABEL_CHARS) -> str:
    if not isinstance(value, str) or not value.strip() or len(value) > maximum:
        raise ValueError(f"{name} must be a nonempty string of at most {maximum} characters")
    if any(ord(char) < 32 or ord(char) == 127 for char in value):
        raise ValueError(f"{name} must not contain control characters")
    return value


def _int_in_range(value: object, name: str, minimum: int, maximum: int) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer in [{minimum}, {maximum}]")
    result = int(value)
    if not minimum <= result <= maximum:
        raise ValueError(f"{name} must be an integer in [{minimum}, {maximum}]")
    return result


def _seed(value: object, name: str = "seed") -> int:
    return _int_in_range(value, name, 0, 2**32 - 1)


def _dose_pair(value: object, name: str, rows: int, cols: int) -> DoseCombination:
    if isinstance(value, np.ndarray):
        if value.ndim != 1 or value.size != 2 or value.dtype.kind not in "iu":
            raise ValueError(f"{name} must contain two one-based integer dose indices")
        raw: Sequence[object] = tuple(value.tolist())
    elif isinstance(value, (list, tuple)):
        if len(value) != 2:
            raise ValueError(f"{name} must contain two one-based integer dose indices")
        raw = value
    else:
        raise ValueError(f"{name} must contain two one-based integer dose indices")
    first = _int_in_range(raw[0], f"{name}[0]", 1, rows)
    second = _int_in_range(raw[1], f"{name}[1]", 1, cols)
    return (first, second)


def _preflight_2d_numeric(value: ArrayLike, name: str) -> tuple[int, int]:
    """Check dimensions and scalar types of a bounded 2D input before copying."""
    if isinstance(value, np.ndarray):
        if value.ndim != 2:
            raise ValueError(f"{name} must be a 2D matrix")
        if value.dtype.kind not in "iuf" or np.iscomplexobj(value):
            raise ValueError(f"{name} must contain real numeric entries (not booleans)")
        rows, cols = int(value.shape[0]), int(value.shape[1])
    elif isinstance(value, (list, tuple)):
        rows = len(value)
        if not 2 <= rows <= _MAX_DOSES_PER_DRUG:
            raise ValueError(f"{name} must have 2..{_MAX_DOSES_PER_DRUG} rows")
        first = value[0]
        if isinstance(first, np.ndarray):
            if first.ndim != 1:
                raise ValueError(f"{name} must be a 2D matrix")
            cols = int(first.size)
        elif isinstance(first, (list, tuple)):
            cols = len(first)
        else:
            raise ValueError(f"{name} must be a 2D matrix")
        if not 2 <= cols <= _MAX_DOSES_PER_DRUG:
            raise ValueError(f"{name} must have 2..{_MAX_DOSES_PER_DRUG} columns")
        for row in value:
            entries: Sequence[object] | np.ndarray
            if isinstance(row, np.ndarray):
                if row.ndim != 1 or row.size != cols or row.dtype.kind not in "iuf":
                    raise ValueError(f"{name} rows must match length and contain real numbers")
                entries = row
            elif isinstance(row, (list, tuple)):
                if len(row) != cols:
                    raise ValueError(f"{name} must be rectangular")
                entries = row
            else:
                raise ValueError(f"{name} must be a 2D matrix")
            for item in entries:
                if isinstance(
                    item,
                    (bool, np.bool_, list, tuple, np.ndarray, complex, np.complexfloating),
                ) or not isinstance(item, (int, float, np.integer, np.floating)):
                    raise ValueError(f"{name} must contain real numeric scalars (not booleans)")
    else:
        raise ValueError(f"{name} must be a 2D array or nested sequence")
    if not (2 <= rows <= _MAX_DOSES_PER_DRUG and 2 <= cols <= _MAX_DOSES_PER_DRUG):
        raise ValueError(f"{name} dimensions must be in 2..{_MAX_DOSES_PER_DRUG} for both drugs")
    if rows > cols:
        raise ValueError(f"{name} must have drug A rows <= drug B columns")
    return rows, cols


def _probability_matrix(value: ArrayLike, name: str) -> FloatArray:
    _preflight_2d_numeric(value, name)
    matrix = finite(np.array(value, dtype=np.float64, copy=True), name)
    if np.any((matrix < 0.0) | (matrix > 1.0)):
        raise ValueError(f"{name} probabilities must lie in [0, 1]")
    return _owned(matrix)


def _count_matrix(value: ArrayLike, name: str) -> NDArray[np.int64]:
    _preflight_2d_numeric(value, name)
    arr = np.array(value, dtype=np.float64, copy=True)
    if not np.all(np.isfinite(arr)) or np.any(arr < 0) or np.any(arr != np.floor(arr)):
        raise ValueError(f"{name} must contain finite nonnegative integer counts")
    if float(np.sum(arr)) > _MAX_CONDUCT_PATIENTS:
        raise ValueError(f"{name} total count must not exceed {_MAX_CONDUCT_PATIENTS}")
    return _owned(arr.astype(np.int64))


def _bool_matrix(
    value: ArrayLike | None,
    name: str,
    shape: tuple[int, int],
) -> BoolMatrix | None:
    if value is None:
        return None
    if isinstance(value, np.ndarray):
        if value.ndim != 2 or value.shape != shape or value.dtype != np.bool_:
            raise ValueError(f"{name} must be a boolean matrix with shape {shape}")
        return _owned(np.array(value, dtype=np.bool_, copy=True))
    if isinstance(value, (list, tuple)):
        if len(value) != shape[0]:
            raise ValueError(f"{name} must be a boolean matrix with shape {shape}")
        rows_out: list[list[bool]] = []
        for row in value:
            if isinstance(row, np.ndarray):
                if row.ndim != 1 or row.size != shape[1] or row.dtype != np.bool_:
                    raise ValueError(f"{name} must be a boolean matrix with shape {shape}")
                rows_out.append([bool(item) for item in row.tolist()])
            elif isinstance(row, (list, tuple)):
                if len(row) != shape[1] or any(
                    not isinstance(item, (bool, np.bool_)) for item in row
                ):
                    raise ValueError(f"{name} must contain boolean entries with shape {shape}")
                rows_out.append([bool(item) for item in row])
            else:
                raise ValueError(f"{name} must be a boolean matrix with shape {shape}")
        return _owned(np.asarray(rows_out, dtype=np.bool_))
    raise ValueError(f"{name} must be a boolean matrix with shape {shape}")


def _copy_design(
    design: KeyboardCombDesign,
    *,
    movement_algorithm: str | None = None,
) -> KeyboardCombDesign:
    if not isinstance(design, KeyboardCombDesign):
        raise TypeError("design must be a KeyboardCombDesign")
    algorithm = design.movement_algorithm if movement_algorithm is None else movement_algorithm
    if not isinstance(algorithm, str) or algorithm not in _MOVEMENT_ALGORITHMS:
        raise ValueError("movement_algorithm must be one of 'key1', 'key2', 'key3', or 'key4'")
    snapshot = KeyboardCombDesign(
        target=design.target,
        margin_left=design.margin_left,
        margin_right=design.margin_right,
        cutoff_eli=design.cutoff_eli,
        extra_safe=design.extra_safe,
        safety_offset=design.safety_offset,
        early_stop_patients=design.early_stop_patients,
        movement_algorithm=algorithm,
    )
    intervals = finite(design.intervals, "design.intervals")
    if intervals.shape != snapshot.intervals.shape or not np.array_equal(
        intervals, snapshot.intervals
    ):
        raise ValueError("design intervals do not match its captured key settings")
    if design.target_key != snapshot.target_key:
        raise ValueError("design target_key does not match its captured key settings")
    return snapshot


def _to_float_grid(matrix: FloatArray) -> tuple[tuple[float, ...], ...]:
    return tuple(tuple(float(cell) for cell in row) for row in matrix)


def _to_int_grid(matrix: NDArray[np.int64]) -> tuple[tuple[int, ...], ...]:
    return tuple(tuple(int(cell) for cell in row) for row in matrix)


def _to_bool_grid(matrix: BoolMatrix) -> tuple[tuple[bool, ...], ...]:
    return tuple(tuple(bool(cell) for cell in row) for row in matrix)


def _to_optional_float_grid(matrix: FloatArray) -> tuple[tuple[float | None, ...], ...]:
    rows: list[tuple[float | None, ...]] = []
    for row in matrix:
        cells: list[float | None] = []
        for value in row:
            number = float(value)
            cells.append(None if math.isnan(number) else number)
        rows.append(tuple(cells))
    return tuple(rows)


def _atomic_write_text(path: str | Path, content: str) -> Path:
    destination = Path(path)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=destination.parent,
            prefix=f".{destination.name}.",
            suffix=".tmp",
            delete=False,
        ) as stream:
            temporary = Path(stream.name)
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, destination)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return destination


def _number(value: float | int | None) -> str:
    if value is None:
        return "—"
    return format(float(value), ".17g")


def _setting(value: object) -> str:
    if isinstance(value, (bool, np.bool_)):
        return "Yes" if value else "No"
    if value is None:
        return "None"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        return format(float(value), ".17g")
    return str(value)


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key!r}")
        result[key] = value
    return result


def _reject_json_constant(token: str) -> NoReturn:
    raise ValueError(f"non-standard JSON numeric constant is not allowed: {token!r}")


def _expect_keys(obj: object, expected: set[str], name: str) -> dict[str, Any]:
    if not isinstance(obj, dict):
        raise ValueError(f"{name} must be a JSON object")
    keys = set(obj.keys())
    if keys != expected:
        missing = sorted(expected - keys)
        extra = sorted(keys - expected)
        raise ValueError(f"{name} keys mismatch (missing={missing}, extra={extra})")
    return obj


def _json_float(
    value: object, name: str, *, low: float | None = None, high: float | None = None
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number")
    result = float(scalar(value, name))
    if low is not None and result < low:
        raise ValueError(f"{name} must be >= {low}")
    if high is not None and result > high:
        raise ValueError(f"{name} must be <= {high}")
    return result


def _json_float_matrix(
    value: object,
    name: str,
    shape: tuple[int, int],
    *,
    low: float | None = None,
    high: float | None = None,
) -> tuple[tuple[float, ...], ...]:
    if not isinstance(value, list) or len(value) != shape[0]:
        raise ValueError(f"{name} must be a {shape[0]}x{shape[1]} numeric matrix")
    rows: list[tuple[float, ...]] = []
    for r_idx, row in enumerate(value):
        if not isinstance(row, list) or len(row) != shape[1]:
            raise ValueError(f"{name} row {r_idx} must have length {shape[1]}")
        rows.append(
            tuple(
                _json_float(cell, f"{name}[{r_idx}][{c_idx}]", low=low, high=high)
                for c_idx, cell in enumerate(row)
            )
        )
    return tuple(rows)


def _json_optional_float_matrix(
    value: object,
    name: str,
    shape: tuple[int, int],
    *,
    low: float | None = None,
    high: float | None = None,
) -> tuple[tuple[float | None, ...], ...]:
    if not isinstance(value, list) or len(value) != shape[0]:
        raise ValueError(f"{name} must be a {shape[0]}x{shape[1]} nullable numeric matrix")
    rows: list[tuple[float | None, ...]] = []
    for r_idx, row in enumerate(value):
        if not isinstance(row, list) or len(row) != shape[1]:
            raise ValueError(f"{name} row {r_idx} must have length {shape[1]}")
        cells: list[float | None] = []
        for c_idx, cell in enumerate(row):
            if cell is None:
                cells.append(None)
            else:
                cells.append(_json_float(cell, f"{name}[{r_idx}][{c_idx}]", low=low, high=high))
        rows.append(tuple(cells))
    return tuple(rows)


def _json_int_matrix(
    value: object,
    name: str,
    shape: tuple[int, int],
    *,
    minimum: int = 0,
    maximum: int = _MAX_CONDUCT_PATIENTS,
) -> tuple[tuple[int, ...], ...]:
    if not isinstance(value, list) or len(value) != shape[0]:
        raise ValueError(f"{name} must be a {shape[0]}x{shape[1]} integer matrix")
    rows: list[tuple[int, ...]] = []
    for r_idx, row in enumerate(value):
        if not isinstance(row, list) or len(row) != shape[1]:
            raise ValueError(f"{name} row {r_idx} must have length {shape[1]}")
        rows.append(
            tuple(
                _int_in_range(cell, f"{name}[{r_idx}][{c_idx}]", minimum, maximum)
                for c_idx, cell in enumerate(row)
            )
        )
    return tuple(rows)


def _json_bool_matrix(
    value: object,
    name: str,
    shape: tuple[int, int],
) -> tuple[tuple[bool, ...], ...]:
    if not isinstance(value, list) or len(value) != shape[0]:
        raise ValueError(f"{name} must be a {shape[0]}x{shape[1]} boolean matrix")
    rows: list[tuple[bool, ...]] = []
    for r_idx, row in enumerate(value):
        if not isinstance(row, list) or len(row) != shape[1]:
            raise ValueError(f"{name} row {r_idx} must have length {shape[1]}")
        if any(not isinstance(cell, bool) for cell in row):
            raise ValueError(f"{name} row {r_idx} must contain booleans")
        rows.append(tuple(bool(cell) for cell in row))
    return tuple(rows)


@dataclass(frozen=True, slots=True)
class KeyboardCombReportScenario:
    """One named 2D true toxicity matrix for a bounded KeyboardComb report."""

    label: str
    true_toxicity: ArrayLike = field(compare=False)
    _probabilities: tuple[tuple[float, ...], ...] = field(init=False, repr=False, compare=True)

    def __post_init__(self) -> None:
        clean_label = _label(self.label, "scenario label")
        owned = _probability_matrix(self.true_toxicity, "true_toxicity")
        object.__setattr__(self, "label", clean_label)
        object.__setattr__(self, "true_toxicity", owned)
        object.__setattr__(self, "_probabilities", _to_float_grid(owned))

    @property
    def shape(self) -> tuple[int, int]:
        """Grid dimensions ``(drug_a_doses, drug_b_doses)``."""
        return (len(self._probabilities), len(self._probabilities[0]))


@dataclass(frozen=True, slots=True)
class KeyboardCombConductInput:
    """Captured interim count matrices and explicit seed for ``Get Next Dose``."""

    patients: ArrayLike = field(compare=False)
    toxicities: ArrayLike = field(compare=False)
    current_dose: DoseCombination
    seed: int
    eliminated: ArrayLike | None = field(default=None, compare=False)
    label: str = "Interim conduct check"
    _patients_tuple: tuple[tuple[int, ...], ...] = field(init=False, repr=False, compare=True)
    _toxicities_tuple: tuple[tuple[int, ...], ...] = field(init=False, repr=False, compare=True)
    _eliminated_tuple: tuple[tuple[bool, ...], ...] | None = field(
        init=False, repr=False, compare=True
    )

    def __post_init__(self) -> None:
        clean_label = _label(self.label, "conduct label")
        n = _count_matrix(self.patients, "patients")
        y = _count_matrix(self.toxicities, "toxicities")
        if y.shape != n.shape:
            raise ValueError("patients and toxicities must have matching shapes")
        if np.any(y > n):
            raise ValueError("toxicities must not exceed patients in any cell")
        rows, cols = int(n.shape[0]), int(n.shape[1])
        dose = _dose_pair(self.current_dose, "current_dose", rows, cols)
        if int(n[dose[0] - 1, dose[1] - 1]) < 1:
            raise ValueError("current_dose must have at least one evaluated patient")
        seed_value = _seed(self.seed, "conduct seed")
        elim = _bool_matrix(self.eliminated, "eliminated", (rows, cols))
        object.__setattr__(self, "label", clean_label)
        object.__setattr__(self, "patients", n)
        object.__setattr__(self, "toxicities", y)
        object.__setattr__(self, "current_dose", dose)
        object.__setattr__(self, "seed", seed_value)
        object.__setattr__(self, "eliminated", elim)
        object.__setattr__(self, "_patients_tuple", _to_int_grid(n))
        object.__setattr__(self, "_toxicities_tuple", _to_int_grid(y))
        object.__setattr__(self, "_eliminated_tuple", None if elim is None else _to_bool_grid(elim))

    @property
    def shape(self) -> tuple[int, int]:
        """Grid dimensions ``(drug_a_doses, drug_b_doses)``."""
        return (len(self._patients_tuple), len(self._patients_tuple[0]))


@dataclass(frozen=True, slots=True)
class KeyboardCombSelectionInput:
    """Captured end-of-trial count matrices for ``Select MTD``."""

    patients: ArrayLike = field(compare=False)
    toxicities: ArrayLike = field(compare=False)
    eliminated: ArrayLike | None = field(default=None, compare=False)
    label: str = "Final MTD selection"
    _patients_tuple: tuple[tuple[int, ...], ...] = field(init=False, repr=False, compare=True)
    _toxicities_tuple: tuple[tuple[int, ...], ...] = field(init=False, repr=False, compare=True)
    _eliminated_tuple: tuple[tuple[bool, ...], ...] | None = field(
        init=False, repr=False, compare=True
    )

    def __post_init__(self) -> None:
        clean_label = _label(self.label, "selection label")
        n = _count_matrix(self.patients, "patients")
        y = _count_matrix(self.toxicities, "toxicities")
        if y.shape != n.shape:
            raise ValueError("patients and toxicities must have matching shapes")
        if np.any(y > n):
            raise ValueError("toxicities must not exceed patients in any cell")
        rows, cols = int(n.shape[0]), int(n.shape[1])
        elim = _bool_matrix(self.eliminated, "eliminated", (rows, cols))
        object.__setattr__(self, "label", clean_label)
        object.__setattr__(self, "patients", n)
        object.__setattr__(self, "toxicities", y)
        object.__setattr__(self, "eliminated", elim)
        object.__setattr__(self, "_patients_tuple", _to_int_grid(n))
        object.__setattr__(self, "_toxicities_tuple", _to_int_grid(y))
        object.__setattr__(self, "_eliminated_tuple", None if elim is None else _to_bool_grid(elim))

    @property
    def shape(self) -> tuple[int, int]:
        """Grid dimensions ``(drug_a_doses, drug_b_doses)``."""
        return (len(self._patients_tuple), len(self._patients_tuple[0]))


@dataclass(frozen=True, slots=True)
class KeyboardCombConductSnapshot:
    """Immutable ``Get Next Dose`` snapshot with captured inputs and recommendation."""

    label: str
    patients: tuple[tuple[int, ...], ...]
    toxicities: tuple[tuple[int, ...], ...]
    input_eliminated: tuple[tuple[bool, ...], ...] | None
    current_dose: DoseCombination
    seed: int
    action: str
    next_dose: DoseCombination | None
    eliminated: tuple[tuple[bool, ...], ...]
    overdose_probability: tuple[tuple[float, ...], ...]
    candidate_doses: tuple[DoseCombination, ...]
    candidate_probabilities: tuple[float, ...] | None

    def to_dict(self) -> dict[str, object]:
        """Convert to a JSON-serializable dictionary."""
        return {
            "label": self.label,
            "patients": [list(row) for row in self.patients],
            "toxicities": [list(row) for row in self.toxicities],
            "input_eliminated": (
                None
                if self.input_eliminated is None
                else [list(row) for row in self.input_eliminated]
            ),
            "current_dose": list(self.current_dose),
            "seed": self.seed,
            "action": self.action,
            "next_dose": None if self.next_dose is None else list(self.next_dose),
            "eliminated": [list(row) for row in self.eliminated],
            "overdose_probability": [list(row) for row in self.overdose_probability],
            "candidate_doses": [list(pair) for pair in self.candidate_doses],
            "candidate_probabilities": (
                None if self.candidate_probabilities is None else list(self.candidate_probabilities)
            ),
        }

    @classmethod
    def _from_dict(cls, data: object, shape: tuple[int, int]) -> KeyboardCombConductSnapshot:
        expected = {
            "label",
            "patients",
            "toxicities",
            "input_eliminated",
            "current_dose",
            "seed",
            "action",
            "next_dose",
            "eliminated",
            "overdose_probability",
            "candidate_doses",
            "candidate_probabilities",
        }
        obj = _expect_keys(data, expected, "conduct")
        label = _label(obj["label"], "conduct.label")
        patients = _json_int_matrix(obj["patients"], "conduct.patients", shape)
        toxicities = _json_int_matrix(obj["toxicities"], "conduct.toxicities", shape)
        if sum(sum(row) for row in patients) > _MAX_CONDUCT_PATIENTS:
            raise ValueError("conduct.patients total exceeds 200")
        for r_idx in range(shape[0]):
            for c_idx in range(shape[1]):
                if toxicities[r_idx][c_idx] > patients[r_idx][c_idx]:
                    raise ValueError("conduct.toxicities must not exceed conduct.patients")
        raw_input_elim = obj["input_eliminated"]
        input_elim = (
            None
            if raw_input_elim is None
            else _json_bool_matrix(raw_input_elim, "conduct.input_eliminated", shape)
        )
        current_dose = _dose_pair(obj["current_dose"], "conduct.current_dose", *shape)
        if patients[current_dose[0] - 1][current_dose[1] - 1] < 1:
            raise ValueError("conduct.current_dose must have evaluated patients")
        seed = _seed(obj["seed"], "conduct.seed")
        action = obj["action"]
        if not isinstance(action, str) or action not in (
            "escalate",
            "stay",
            "deescalate",
            "stop_safety",
            "stop_precision",
        ):
            raise ValueError("conduct.action is invalid")
        next_dose = (
            None
            if obj["next_dose"] is None
            else _dose_pair(obj["next_dose"], "conduct.next_dose", *shape)
        )
        if action in ("stop_safety", "stop_precision") and next_dose is not None:
            raise ValueError("conduct.next_dose must be null when action stops the trial")
        if action in ("escalate", "stay", "deescalate") and next_dose is None:
            raise ValueError("conduct.next_dose must be present when action continues the trial")
        eliminated = _json_bool_matrix(obj["eliminated"], "conduct.eliminated", shape)
        overdose = _json_float_matrix(
            obj["overdose_probability"], "conduct.overdose_probability", shape, low=0.0, high=1.0
        )
        raw_candidates = obj["candidate_doses"]
        if not isinstance(raw_candidates, list) or len(raw_candidates) > 4:
            raise ValueError("conduct.candidate_doses must be a list of at most 4 dose pairs")
        candidates = tuple(
            _dose_pair(pair, f"conduct.candidate_doses[{idx}]", *shape)
            for idx, pair in enumerate(raw_candidates)
        )
        raw_probs = obj["candidate_probabilities"]
        if raw_probs is None:
            candidate_probs: tuple[float, ...] | None = None
        else:
            if not isinstance(raw_probs, list) or len(raw_probs) != len(candidates):
                raise ValueError(
                    "conduct.candidate_probabilities must match conduct.candidate_doses length"
                )
            candidate_probs = tuple(
                _json_float(val, f"conduct.candidate_probabilities[{idx}]", low=0.0, high=1.0)
                for idx, val in enumerate(raw_probs)
            )
        return cls(
            label=label,
            patients=patients,
            toxicities=toxicities,
            input_eliminated=input_elim,
            current_dose=current_dose,
            seed=seed,
            action=action,
            next_dose=next_dose,
            eliminated=eliminated,
            overdose_probability=overdose,
            candidate_doses=candidates,
            candidate_probabilities=candidate_probs,
        )


@dataclass(frozen=True, slots=True)
class KeyboardCombSelectionSnapshot:
    """Immutable ``Select MTD`` snapshot with captured inputs and isotonic fit."""

    label: str
    patients: tuple[tuple[int, ...], ...]
    toxicities: tuple[tuple[int, ...], ...]
    input_eliminated: tuple[tuple[bool, ...], ...] | None
    dose: DoseCombination | None
    eliminated: tuple[tuple[bool, ...], ...]
    isotonic_mean: tuple[tuple[float | None, ...], ...]
    report_overdose_probability: tuple[tuple[float | None, ...], ...]
    safety_overdose_probability: tuple[tuple[float, ...], ...]

    def to_dict(self) -> dict[str, object]:
        """Convert to a JSON-serializable dictionary (``null`` denotes unestimated cells)."""
        return {
            "label": self.label,
            "patients": [list(row) for row in self.patients],
            "toxicities": [list(row) for row in self.toxicities],
            "input_eliminated": (
                None
                if self.input_eliminated is None
                else [list(row) for row in self.input_eliminated]
            ),
            "dose": None if self.dose is None else list(self.dose),
            "eliminated": [list(row) for row in self.eliminated],
            "isotonic_mean": [list(row) for row in self.isotonic_mean],
            "report_overdose_probability": [list(row) for row in self.report_overdose_probability],
            "safety_overdose_probability": [list(row) for row in self.safety_overdose_probability],
        }

    @classmethod
    def _from_dict(cls, data: object, shape: tuple[int, int]) -> KeyboardCombSelectionSnapshot:
        expected = {
            "label",
            "patients",
            "toxicities",
            "input_eliminated",
            "dose",
            "eliminated",
            "isotonic_mean",
            "report_overdose_probability",
            "safety_overdose_probability",
        }
        obj = _expect_keys(data, expected, "selection")
        label = _label(obj["label"], "selection.label")
        patients = _json_int_matrix(obj["patients"], "selection.patients", shape)
        toxicities = _json_int_matrix(obj["toxicities"], "selection.toxicities", shape)
        if sum(sum(row) for row in patients) > _MAX_CONDUCT_PATIENTS:
            raise ValueError("selection.patients total exceeds 200")
        for r_idx in range(shape[0]):
            for c_idx in range(shape[1]):
                if toxicities[r_idx][c_idx] > patients[r_idx][c_idx]:
                    raise ValueError("selection.toxicities must not exceed selection.patients")
        raw_input_elim = obj["input_eliminated"]
        input_elim = (
            None
            if raw_input_elim is None
            else _json_bool_matrix(raw_input_elim, "selection.input_eliminated", shape)
        )
        dose = None if obj["dose"] is None else _dose_pair(obj["dose"], "selection.dose", *shape)
        eliminated = _json_bool_matrix(obj["eliminated"], "selection.eliminated", shape)
        isotonic = _json_optional_float_matrix(
            obj["isotonic_mean"], "selection.isotonic_mean", shape, low=0.0, high=1.0
        )
        report_od = _json_optional_float_matrix(
            obj["report_overdose_probability"],
            "selection.report_overdose_probability",
            shape,
            low=0.0,
            high=1.0,
        )
        safety_od = _json_float_matrix(
            obj["safety_overdose_probability"],
            "selection.safety_overdose_probability",
            shape,
            low=0.0,
            high=1.0,
        )
        return cls(
            label=label,
            patients=patients,
            toxicities=toxicities,
            input_eliminated=input_elim,
            dose=dose,
            eliminated=eliminated,
            isotonic_mean=isotonic,
            report_overdose_probability=report_od,
            safety_overdose_probability=safety_od,
        )


@dataclass(frozen=True, slots=True)
class KeyboardCombScenarioSummary:
    """Compact immutable operating-characteristic snapshot for one 2D scenario."""

    label: str
    true_toxicity: tuple[tuple[float, ...], ...]
    selection_probability: tuple[tuple[float, ...], ...]
    selection_mcse: tuple[tuple[float, ...], ...]
    no_mtd_probability: float
    no_mtd_mcse: float
    target_key_selection_probability: float
    target_key_selection_mcse: float
    mean_patients: tuple[tuple[float, ...], ...]
    mean_toxicities: tuple[tuple[float, ...], ...]
    mean_total_patients: float
    mean_total_toxicities: float
    stop_frequency: tuple[tuple[str, float], ...]

    def to_dict(self) -> dict[str, object]:
        """Convert to a JSON-serializable dictionary."""
        return {
            "label": self.label,
            "true_toxicity": [list(row) for row in self.true_toxicity],
            "selection_probability": [list(row) for row in self.selection_probability],
            "selection_mcse": [list(row) for row in self.selection_mcse],
            "no_mtd_probability": self.no_mtd_probability,
            "no_mtd_mcse": self.no_mtd_mcse,
            "target_key_selection_probability": self.target_key_selection_probability,
            "target_key_selection_mcse": self.target_key_selection_mcse,
            "mean_patients": [list(row) for row in self.mean_patients],
            "mean_toxicities": [list(row) for row in self.mean_toxicities],
            "mean_total_patients": self.mean_total_patients,
            "mean_total_toxicities": self.mean_total_toxicities,
            "stop_frequency": {reason: freq for reason, freq in self.stop_frequency},
        }

    @classmethod
    def _from_dict(
        cls,
        data: object,
        shape: tuple[int, int],
        planned_patients: int,
    ) -> KeyboardCombScenarioSummary:
        expected = {
            "label",
            "true_toxicity",
            "selection_probability",
            "selection_mcse",
            "no_mtd_probability",
            "no_mtd_mcse",
            "target_key_selection_probability",
            "target_key_selection_mcse",
            "mean_patients",
            "mean_toxicities",
            "mean_total_patients",
            "mean_total_toxicities",
            "stop_frequency",
        }
        obj = _expect_keys(data, expected, "scenario")
        sel_shape = (shape[0] + 1, shape[1] + 1)
        label = _label(obj["label"], "scenario.label")
        true_tox = _json_float_matrix(
            obj["true_toxicity"], "scenario.true_toxicity", shape, low=0.0, high=1.0
        )
        sel_prob = _json_float_matrix(
            obj["selection_probability"],
            "scenario.selection_probability",
            sel_shape,
            low=0.0,
            high=1.0,
        )
        sel_mcse = _json_float_matrix(
            obj["selection_mcse"], "scenario.selection_mcse", sel_shape, low=0.0, high=0.5
        )
        no_mtd_prob = _json_float(
            obj["no_mtd_probability"], "scenario.no_mtd_probability", low=0.0, high=1.0
        )
        no_mtd_mcse = _json_float(obj["no_mtd_mcse"], "scenario.no_mtd_mcse", low=0.0, high=0.5)
        if not math.isclose(no_mtd_prob, sel_prob[0][0], rel_tol=0.0, abs_tol=1e-12):
            raise ValueError("scenario.no_mtd_probability must match selection_probability[0][0]")
        if not math.isclose(no_mtd_mcse, sel_mcse[0][0], rel_tol=0.0, abs_tol=1e-12):
            raise ValueError("scenario.no_mtd_mcse must match selection_mcse[0][0]")
        tk_prob = _json_float(
            obj["target_key_selection_probability"],
            "scenario.target_key_selection_probability",
            low=0.0,
            high=1.0,
        )
        tk_mcse = _json_float(
            obj["target_key_selection_mcse"],
            "scenario.target_key_selection_mcse",
            low=0.0,
            high=0.5,
        )
        mean_pts = _json_float_matrix(
            obj["mean_patients"],
            "scenario.mean_patients",
            shape,
            low=0.0,
            high=float(planned_patients),
        )
        mean_tox = _json_float_matrix(
            obj["mean_toxicities"],
            "scenario.mean_toxicities",
            shape,
            low=0.0,
            high=float(planned_patients),
        )
        mean_total_pts = _json_float(
            obj["mean_total_patients"],
            "scenario.mean_total_patients",
            low=0.0,
            high=float(planned_patients),
        )
        mean_total_tox = _json_float(
            obj["mean_total_toxicities"],
            "scenario.mean_total_toxicities",
            low=0.0,
            high=float(planned_patients),
        )
        stop_obj = _expect_keys(
            obj["stop_frequency"], set(_STOP_REASONS), "scenario.stop_frequency"
        )
        stop_freq = tuple(
            (
                reason,
                _json_float(
                    stop_obj[reason], f"scenario.stop_frequency.{reason}", low=0.0, high=1.0
                ),
            )
            for reason in _STOP_REASONS
        )
        return cls(
            label=label,
            true_toxicity=true_tox,
            selection_probability=sel_prob,
            selection_mcse=sel_mcse,
            no_mtd_probability=no_mtd_prob,
            no_mtd_mcse=no_mtd_mcse,
            target_key_selection_probability=tk_prob,
            target_key_selection_mcse=tk_mcse,
            mean_patients=mean_pts,
            mean_toxicities=mean_tox,
            mean_total_patients=mean_total_pts,
            mean_total_toxicities=mean_total_tox,
            stop_frequency=stop_freq,
        )


def _design_fields(design: KeyboardCombDesign) -> tuple[object, ...]:
    return (
        design.target,
        design.margin_left,
        design.margin_right,
        design.cutoff_eli,
        design.extra_safe,
        design.safety_offset,
        design.early_stop_patients,
        design.movement_algorithm,
    )


def _boundaries_equal(left: KeyboardCombBoundaryTable, right: KeyboardCombBoundaryTable) -> bool:
    return (
        np.array_equal(left.patients, right.patients)
        and np.array_equal(left.escalate_max, right.escalate_max)
        and np.array_equal(left.deescalate_min, right.deescalate_min)
        and np.array_equal(left.eliminate_min, right.eliminate_min)
        and np.array_equal(left.lowest_stop_min, right.lowest_stop_min)
    )


def _matrix_html(
    caption: str,
    matrix: Sequence[Sequence[object]],
    *,
    formatter: Any = _number,
) -> str:
    cols = len(matrix[0])
    header = (
        "<tr><th>Drug A \\ Drug B</th>"
        + "".join(f"<th>B{col}</th>" for col in range(1, cols + 1))
        + "</tr>"
    )
    body_rows: list[str] = []
    for row_idx, row in enumerate(matrix, start=1):
        cells = "".join(f"<td>{escape(str(formatter(cell)))}</td>" for cell in row)
        body_rows.append(f'<tr><th scope="row">A{row_idx}</th>{cells}</tr>')
    return (
        f"<table><caption>{escape(caption)}</caption>"
        f"<thead>{header}</thead><tbody>{''.join(body_rows)}</tbody></table>"
    )


def _bool_cell(value: object) -> str:
    return "Eliminated" if bool(value) else "Admissible"


@dataclass(frozen=True, slots=True)
class KeyboardCombProtocolReport:
    """Immutable KeyboardComb protocol, boundary, simulation, conduct and selection report."""

    design: KeyboardCombDesign
    drug_a_doses: int
    drug_b_doses: int
    cohort_size: int
    cohorts: int
    start_dose: DoseCombination
    trials: int
    seed: int
    boundaries: KeyboardCombBoundaryTable
    scenarios: tuple[KeyboardCombScenarioSummary, ...]
    conduct: KeyboardCombConductSnapshot | None
    selection: KeyboardCombSelectionSnapshot | None
    title: str

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, KeyboardCombProtocolReport):
            return NotImplemented
        return (
            _design_fields(self.design) == _design_fields(other.design)
            and self.drug_a_doses == other.drug_a_doses
            and self.drug_b_doses == other.drug_b_doses
            and self.cohort_size == other.cohort_size
            and self.cohorts == other.cohorts
            and self.start_dose == other.start_dose
            and self.trials == other.trials
            and self.seed == other.seed
            and _boundaries_equal(self.boundaries, other.boundaries)
            and self.scenarios == other.scenarios
            and self.conduct == other.conduct
            and self.selection == other.selection
            and self.title == other.title
        )

    @property
    def planned_patients(self) -> int:
        """Maximum planned enrollment ``cohort_size * cohorts``."""
        return self.cohort_size * self.cohorts

    def to_dict(self) -> dict[str, object]:
        """Return a versioned, JSON-serializable snapshot dictionary."""
        design = self.design
        return {
            "schema": KEYBOARD_COMB_REPORT_SCHEMA,
            "version": KEYBOARD_COMB_REPORT_VERSION,
            "title": self.title,
            "design": {
                "target": design.target,
                "margin_left": design.margin_left,
                "margin_right": design.margin_right,
                "cutoff_eli": design.cutoff_eli,
                "extra_safe": bool(design.extra_safe),
                "safety_offset": design.safety_offset,
                "early_stop_patients": design.early_stop_patients,
                "movement_algorithm": design.movement_algorithm,
            },
            "trial": {
                "drug_a_doses": self.drug_a_doses,
                "drug_b_doses": self.drug_b_doses,
                "cohort_size": self.cohort_size,
                "cohorts": self.cohorts,
                "start_dose": list(self.start_dose),
                "trials": self.trials,
                "seed": self.seed,
            },
            "boundaries": {
                "patients": [int(x) for x in self.boundaries.patients.tolist()],
                "escalate_max": [int(x) for x in self.boundaries.escalate_max.tolist()],
                "deescalate_min": [int(x) for x in self.boundaries.deescalate_min.tolist()],
                "eliminate_min": [int(x) for x in self.boundaries.eliminate_min.tolist()],
                "lowest_stop_min": [int(x) for x in self.boundaries.lowest_stop_min.tolist()],
            },
            "scenarios": [scenario.to_dict() for scenario in self.scenarios],
            "conduct": None if self.conduct is None else self.conduct.to_dict(),
            "selection": None if self.selection is None else self.selection.to_dict(),
            "conventions": {
                "rng_policy": "numpy_default_rng_serial_scenarios",
                "native_rng_parity": False,
                "native_docx_template_parity": False,
                "documented_limits": [
                    "paper_key5_self_contradictory_2_of_3_rule",
                    "paper_section_4_1_random_matrix_generator_var_mu_1_minus_mu",
                    "native_word_docx_templates",
                    "native_r_rng_stream_identity",
                ],
            },
        }

    def to_json(self) -> str:
        """Serialize the report to strict RFC 8259 versioned UTF-8 JSON."""
        text = json.dumps(self.to_dict(), indent=2, allow_nan=False, ensure_ascii=False) + "\n"
        if len(text) > _MAX_JSON_CHARS:
            raise ValueError("serialized JSON report exceeds the size limit")
        return text

    @classmethod
    def from_json(cls, text: str) -> KeyboardCombProtocolReport:
        """Validate and deserialize a versioned JSON report snapshot."""
        if not isinstance(text, str) or not text.strip():
            raise ValueError("JSON input must be a nonempty string")
        if len(text) > _MAX_JSON_CHARS:
            raise ValueError("JSON input exceeds the size limit")
        try:
            raw = json.loads(
                text,
                object_pairs_hook=_reject_duplicate_keys,
                parse_constant=_reject_json_constant,
            )
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid KeyboardComb report JSON: {exc}") from exc

        root = _expect_keys(
            raw,
            {
                "schema",
                "version",
                "title",
                "design",
                "trial",
                "boundaries",
                "scenarios",
                "conduct",
                "selection",
                "conventions",
            },
            "report",
        )
        if root["schema"] != KEYBOARD_COMB_REPORT_SCHEMA:
            raise ValueError(f"unsupported report schema: {root['schema']!r}")
        if (
            isinstance(root["version"], bool)
            or not isinstance(root["version"], int)
            or root["version"] != KEYBOARD_COMB_REPORT_VERSION
        ):
            raise ValueError(f"unsupported report version: {root['version']!r}")

        title = _label(root["title"], "title")
        design_obj = _expect_keys(
            root["design"],
            {
                "target",
                "margin_left",
                "margin_right",
                "cutoff_eli",
                "extra_safe",
                "safety_offset",
                "early_stop_patients",
                "movement_algorithm",
            },
            "design",
        )
        if not isinstance(design_obj["extra_safe"], bool):
            raise ValueError("design.extra_safe must be boolean")
        early_stop_raw = design_obj["early_stop_patients"]
        early_stop = (
            None
            if early_stop_raw is None
            else _int_in_range(early_stop_raw, "design.early_stop_patients", 1, 10_000)
        )
        algorithm = design_obj["movement_algorithm"]
        if not isinstance(algorithm, str) or algorithm not in _MOVEMENT_ALGORITHMS:
            raise ValueError("design.movement_algorithm must be one of key1..key4")
        design = KeyboardCombDesign(
            target=_json_float(design_obj["target"], "design.target"),
            margin_left=_json_float(design_obj["margin_left"], "design.margin_left"),
            margin_right=_json_float(design_obj["margin_right"], "design.margin_right"),
            cutoff_eli=_json_float(design_obj["cutoff_eli"], "design.cutoff_eli"),
            extra_safe=design_obj["extra_safe"],
            safety_offset=_json_float(design_obj["safety_offset"], "design.safety_offset"),
            early_stop_patients=early_stop,
            movement_algorithm=algorithm,
        )

        trial_obj = _expect_keys(
            root["trial"],
            {
                "drug_a_doses",
                "drug_b_doses",
                "cohort_size",
                "cohorts",
                "start_dose",
                "trials",
                "seed",
            },
            "trial",
        )
        rows = _int_in_range(
            trial_obj["drug_a_doses"], "trial.drug_a_doses", 2, _MAX_DOSES_PER_DRUG
        )
        cols = _int_in_range(
            trial_obj["drug_b_doses"], "trial.drug_b_doses", 2, _MAX_DOSES_PER_DRUG
        )
        if rows > cols:
            raise ValueError("trial.drug_a_doses must be <= trial.drug_b_doses")
        cohort_size = _int_in_range(
            trial_obj["cohort_size"], "trial.cohort_size", 1, _MAX_PLANNED_PATIENTS
        )
        cohorts = _int_in_range(trial_obj["cohorts"], "trial.cohorts", 1, _MAX_PLANNED_PATIENTS)
        planned_patients = cohort_size * cohorts
        if planned_patients > _MAX_PLANNED_PATIENTS:
            raise ValueError(f"planned enrollment must not exceed {_MAX_PLANNED_PATIENTS} patients")
        start_dose = _dose_pair(trial_obj["start_dose"], "trial.start_dose", rows, cols)
        trials = _int_in_range(
            trial_obj["trials"], "trial.trials", 1, _MAX_SCENARIO_TRIAL_DOSE_CELLS
        )
        seed = _seed(trial_obj["seed"], "trial.seed")

        raw_scenarios = root["scenarios"]
        if not isinstance(raw_scenarios, list) or not 1 <= len(raw_scenarios) <= _MAX_SCENARIOS:
            raise ValueError(f"scenarios must be a list of 1..{_MAX_SCENARIOS} entries")
        if trials * rows * cols > _MAX_SCENARIO_TRIAL_DOSE_CELLS:
            raise ValueError("trials times dose cells exceeds the per-scenario limit")
        if len(raw_scenarios) * trials * planned_patients > _MAX_TOTAL_PATIENT_REPLICATIONS:
            raise ValueError("aggregate patient replications exceed the report limit")
        scenarios = tuple(
            KeyboardCombScenarioSummary._from_dict(item, (rows, cols), planned_patients)
            for item in raw_scenarios
        )
        labels = [item.label for item in scenarios]
        if len(set(labels)) != len(labels):
            raise ValueError("scenario labels must be unique")

        boundaries_obj = _expect_keys(
            root["boundaries"],
            {"patients", "escalate_max", "deescalate_min", "eliminate_min", "lowest_stop_min"},
            "boundaries",
        )
        expected_boundaries = design.boundary_table(planned_patients)
        for field_name in (
            "patients",
            "escalate_max",
            "deescalate_min",
            "eliminate_min",
            "lowest_stop_min",
        ):
            raw_vec = boundaries_obj[field_name]
            if not isinstance(raw_vec, list) or len(raw_vec) != planned_patients:
                raise ValueError(f"boundaries.{field_name} must have length {planned_patients}")
            if any(isinstance(v, bool) or not isinstance(v, int) for v in raw_vec):
                raise ValueError(f"boundaries.{field_name} must contain integers")
            parsed_vec = np.asarray(raw_vec, dtype=np.int64)
            if not np.array_equal(parsed_vec, getattr(expected_boundaries, field_name)):
                raise ValueError(f"boundaries.{field_name} does not match the captured design")

        conduct = (
            None
            if root["conduct"] is None
            else KeyboardCombConductSnapshot._from_dict(root["conduct"], (rows, cols))
        )
        selection = (
            None
            if root["selection"] is None
            else KeyboardCombSelectionSnapshot._from_dict(root["selection"], (rows, cols))
        )
        _expect_keys(
            root["conventions"],
            {
                "rng_policy",
                "native_rng_parity",
                "native_docx_template_parity",
                "documented_limits",
            },
            "conventions",
        )

        return cls(
            design=design,
            drug_a_doses=rows,
            drug_b_doses=cols,
            cohort_size=cohort_size,
            cohorts=cohorts,
            start_dose=start_dose,
            trials=trials,
            seed=seed,
            boundaries=expected_boundaries,
            scenarios=scenarios,
            conduct=conduct,
            selection=selection,
            title=title,
        )

    def write_json(self, path: str | Path) -> Path:
        """Atomically write the versioned UTF-8 JSON report snapshot."""
        return _atomic_write_text(path, self.to_json())

    @classmethod
    def read_json(cls, path: str | Path) -> KeyboardCombProtocolReport:
        """Read and validate a saved UTF-8 JSON report snapshot."""
        source = Path(path)
        size = source.stat().st_size
        if size > _MAX_JSON_CHARS * 4:
            raise ValueError("JSON report file exceeds the maximum allowed size")
        return cls.from_json(source.read_text(encoding="utf-8"))

    def to_html(self) -> str:
        """Render a self-contained, escaped UTF-8 HTML protocol and OC report."""
        clean_title = escape(_label(self.title, "title"))
        design = self.design
        lower = design.target - design.margin_left
        upper = design.target + design.margin_right
        settings = (
            ("Target toxicity probability", design.target),
            ("Target key interval", f"[{_number(lower)}, {_number(upper)}]"),
            (
                "Left / right margins",
                f"{_number(design.margin_left)} / {_number(design.margin_right)}",
            ),
            ("Movement algorithm", design.movement_algorithm),
            ("Safety elimination cutoff", design.cutoff_eli),
            ("Extra-safe lowest-dose stop", design.extra_safe),
            ("Extra-safe offset", design.safety_offset),
            ("Early precision stop at current combination", design.early_stop_patients),
            ("Dose grid (Drug A × Drug B)", f"{self.drug_a_doses} × {self.drug_b_doses}"),
            ("Starting combination (1-based)", f"({self.start_dose[0]}, {self.start_dose[1]})"),
            ("Cohort size", self.cohort_size),
            ("Maximum cohorts", self.cohorts),
            ("Maximum planned enrollment", self.planned_patients),
            ("Simulation trials per scenario", self.trials),
            ("Simulation NumPy seed (serial stream)", self.seed),
        )
        settings_rows = "\n".join(
            f'<tr><th scope="row">{escape(name)}</th><td>{escape(_setting(val))}</td></tr>'
            for name, val in settings
        )

        boundary_rows = "\n".join(
            "<tr>"
            f"<td>{int(self.boundaries.patients[idx])}</td>"
            f"<td>{int(self.boundaries.escalate_max[idx])}</td>"
            f"<td>{int(self.boundaries.deescalate_min[idx])}</td>"
            f"<td>{int(self.boundaries.eliminate_min[idx])}</td>"
            f"<td>{int(self.boundaries.lowest_stop_min[idx])}</td>"
            "</tr>"
            for idx in range(len(self.boundaries.patients))
        )

        overview_rows: list[str] = []
        scenario_sections: list[str] = []
        for idx, scenario in enumerate(self.scenarios, start=1):
            stop_map = dict(scenario.stop_frequency)
            overview_rows.append(
                "<tr>"
                f'<th scope="row">{escape(scenario.label)}</th>'
                f"<td>{_number(scenario.target_key_selection_probability)} "
                f"(SE {_number(scenario.target_key_selection_mcse)})</td>"
                f"<td>{_number(scenario.no_mtd_probability)} "
                f"(SE {_number(scenario.no_mtd_mcse)})</td>"
                f"<td>{_number(scenario.mean_total_patients)}</td>"
                f"<td>{_number(scenario.mean_total_toxicities)}</td>"
                f"<td>{_number(stop_map.get('stop_safety', 0.0))}</td>"
                f"<td>{_number(stop_map.get('stop_precision', 0.0))}</td>"
                f"<td>{_number(stop_map.get('max_cohorts', 0.0))}</td>"
                "</tr>"
            )

            dose_sel_prob = tuple(row[1:] for row in scenario.selection_probability[1:])
            dose_sel_mcse = tuple(row[1:] for row in scenario.selection_mcse[1:])
            stop_rows = "".join(
                f'<tr><th scope="row">{escape(reason)}</th><td>{_number(freq)}</td></tr>'
                for reason, freq in scenario.stop_frequency
            )
            scenario_sections.append(
                f"<section><h3>Scenario {idx}: {escape(scenario.label)}</h3>"
                f"<p>No-MTD selection probability: {_number(scenario.no_mtd_probability)} "
                f"(MCSE {_number(scenario.no_mtd_mcse)}). "
                f"Target-key selection probability (combinations in "
                f"[{_number(lower)}, {_number(upper)}]): "
                f"{_number(scenario.target_key_selection_probability)} "
                f"(MCSE {_number(scenario.target_key_selection_mcse)}). "
                f"Mean total patients: {_number(scenario.mean_total_patients)}; "
                f"mean total DLTs: {_number(scenario.mean_total_toxicities)}.</p>"
                + _matrix_html("True toxicity probability", scenario.true_toxicity)
                + _matrix_html("MTD selection probability (1-based doses)", dose_sel_prob)
                + _matrix_html("MTD selection Monte Carlo SE (1-based doses)", dose_sel_mcse)
                + _matrix_html("Mean patients treated", scenario.mean_patients)
                + _matrix_html("Mean observed DLTs", scenario.mean_toxicities)
                + "<table><caption>Trial stopping frequency</caption>"
                "<thead><tr><th>Reason</th><th>Frequency</th></tr></thead>"
                f"<tbody>{stop_rows}</tbody></table></section>"
            )

        if self.conduct is None:
            conduct_html = (
                "<section><h2>Get Next Dose (Conduct Snapshot)</h2>"
                "<p>No interim conduct snapshot was supplied for this report.</p></section>"
            )
        else:
            c = self.conduct
            next_text = (
                "Stop / None" if c.next_dose is None else f"({c.next_dose[0]}, {c.next_dose[1]})"
            )
            candidate_block = ""
            if c.candidate_doses:
                probs = c.candidate_probabilities or tuple(math.nan for _ in c.candidate_doses)
                cand_rows = "".join(
                    f"<tr><td>({pair[0]}, {pair[1]})</td>"
                    f"<td>{_number(None if math.isnan(prob) else prob)}</td></tr>"
                    for pair, prob in zip(c.candidate_doses, probs, strict=True)
                )
                candidate_block = (
                    "<table><caption>Candidate combinations and movement probabilities</caption>"
                    "<thead><tr><th>Combination</th><th>Selection probability</th></tr></thead>"
                    f"<tbody>{cand_rows}</tbody></table>"
                )
            prior_elim_html = (
                ""
                if c.input_eliminated is None
                else _matrix_html(
                    "Prior elimination mask", c.input_eliminated, formatter=_bool_cell
                )
            )
            conduct_html = (
                f"<section><h2>Get Next Dose (Conduct Snapshot): {escape(c.label)}</h2>"
                f"<p>Current combination: ({c.current_dose[0]}, {c.current_dose[1]}); "
                f"conduct seed: {c.seed}; action: <strong>{escape(c.action)}</strong>; "
                f"recommended next combination: <strong>{escape(next_text)}</strong>.</p>"
                + _matrix_html("Observed patients treated", c.patients, formatter=int)
                + _matrix_html("Observed DLTs", c.toxicities, formatter=int)
                + prior_elim_html
                + _matrix_html(
                    "Updated safety elimination mask (rectangular closure)",
                    c.eliminated,
                    formatter=_bool_cell,
                )
                + _matrix_html(
                    "Posterior overdose probability Pr(p > target | data)", c.overdose_probability
                )
                + candidate_block
                + "</section>"
            )

        if self.selection is None:
            selection_html = (
                "<section><h2>Select MTD (Final Selection Snapshot)</h2>"
                "<p>No end-of-trial MTD selection snapshot was supplied for this report.</p>"
                "</section>"
            )
        else:
            s = self.selection
            mtd_text = "No MTD selected" if s.dose is None else f"({s.dose[0]}, {s.dose[1]})"
            prior_sel_elim = (
                ""
                if s.input_eliminated is None
                else _matrix_html(
                    "Prior elimination mask", s.input_eliminated, formatter=_bool_cell
                )
            )
            selection_html = (
                f"<section><h2>Select MTD (Final Selection Snapshot): {escape(s.label)}</h2>"
                f"<p>Selected MTD: <strong>{escape(mtd_text)}</strong>.</p>"
                + _matrix_html("Final patients treated", s.patients, formatter=int)
                + _matrix_html("Final DLTs observed", s.toxicities, formatter=int)
                + prior_sel_elim
                + _matrix_html(
                    "Final safety elimination mask (cross closure)",
                    s.eliminated,
                    formatter=_bool_cell,
                )
                + _matrix_html(
                    "Bivariate isotonic toxicity estimate (untreated cells shown as —)",
                    s.isotonic_mean,
                )
                + _matrix_html(
                    "Reporting overdose probability Beta(y+0.05, n-y+0.05) (eliminated shown as —)",
                    s.report_overdose_probability,
                )
                + _matrix_html(
                    "Safety overdose probability Beta(y+1, n-y+1)",
                    s.safety_overdose_probability,
                )
                + "</section>"
            )

        content = (
            '<!doctype html>\n<html lang="en"><head><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width,initial-scale=1">'
            f"<title>{clean_title}</title>"
            "<style>body{font:16px system-ui,sans-serif;max-width:1180px;margin:2em auto;"
            "padding:0 1em;color:#202124}table{border-collapse:collapse;margin:1em 0 1.8em;"
            "width:100%}th,td{border:1px solid #b8bec5;padding:.42em .62em;text-align:left}"
            "th{background:#f3f5f7}caption{text-align:left;font-weight:700;margin-bottom:.45em}"
            "section{border-top:2px solid #ddd;margin-top:1.8em;padding-top:.6em}</style>"
            "</head><body>\n"
            f"<h1>{clean_title}</h1>\n"
            "<p>Static Python KeyboardComb protocol and operating-characteristic report covering "
            "live application V1.2.3.0 calculation workflows (Trial Setting, Decision Boundary "
            "Table, Multi-Scenario Simulation, Get Next Dose, and Select MTD). This static "
            "snapshot records captured settings and summaries; it is not the native app's Word "
            "(.docx) or Shiny HTML template.</p>\n"
            "<section><h2>Trial Setting and Decision Boundary Table</h2>"
            "<table><caption>Design and simulation settings</caption>"
            f"<tbody>{settings_rows}</tbody></table>"
            "<h3>Conduct and selection rules</h3><ul>"
            "<li>Current-combination escalation, retention, and de-escalation boundaries use "
            "the uniform Beta(1,1) posterior over endpoint-compensated keys around the target "
            "key.</li>"
            "<li>Default movement algorithm <code>key1</code> follows CRAN Keyboard 0.1.3 "
            "non-diagonal neighbors scored by Beta(0.5,0.5) target-key mass plus "
            "0.0005 × patients; paper variants <code>key2</code>–<code>key4</code> score "
            "candidate sets using raw Beta(1,1) target-key masses.</li>"
            "<li>Safety elimination requires at least three treated patients at a combination "
            "and checks Pr(p &gt; target | Beta(y+1, n-y+1)) &gt; cutoff_eli; conduct applies "
            "rectangular southeast closure, while final selection applies cross closure and "
            "retains supplied exclusions.</li>"
            "<li>Final MTD estimation fits weighted bivariate isotonic regression to "
            "(y + 0.05) / (n + 0.1) with weights n + 0.1 and selects among treated admissible "
            "combinations.</li></ul>"
            "<table><caption>Inclusive decision cutoffs by treated patient count at current "
            "combination</caption>"
            "<thead><tr><th>Patients</th><th>Escalate if DLTs ≤</th>"
            "<th>De-escalate if DLTs ≥</th><th>Eliminate if DLTs ≥</th>"
            "<th>Extra-safe lowest-dose stop if enabled, DLTs ≥</th></tr></thead>"
            f"<tbody>{boundary_rows}</tbody></table>"
            "<p>In the cutoff table, −1 means escalation is impossible at that sample size; "
            "n+1 means de-escalation, elimination, or lowest-dose stopping cannot be reached "
            "with n patients.</p></section>\n"
            "<section><h2>Simulation Operating Characteristics</h2>"
            "<table><caption>Cross-scenario summary</caption>"
            "<thead><tr><th>Scenario</th><th>Target-key selection (MCSE)</th>"
            "<th>No-MTD (MCSE)</th><th>Mean total patients</th><th>Mean total DLTs</th>"
            "<th>Safety stop</th><th>Precision stop</th><th>Max cohorts</th></tr></thead>"
            f"<tbody>{''.join(overview_rows)}</tbody></table>"
            f"{''.join(scenario_sections)}</section>\n"
            f"{conduct_html}\n"
            f"{selection_html}\n"
            "<section><h2>Reproducibility and Documented Limits</h2><ul>"
            "<li>Scenarios are executed serially in listed order from one explicitly seeded "
            "NumPy generator (default_rng). This documents Python reproducibility and does not "
            "claim native R random-number stream identity.</li>"
            "<li>Live app V1.2.3.0 (Keyboard 0.1.3 key1) and published Pan et al. (2020) "
            "movement variants key2–key4 are covered.</li>"
            "<li>Documented limits: paper-only key5 (whose text specifies randomizing among two "
            "candidates while its diagonal candidate set contains three), the Section 4.1 "
            "random-matrix scenario generator (which specifies a Beta upper-bound distribution "
            "with Var = mu*(1-mu)), native Word (.docx) protocol templates, and native R RNG "
            "identity are intentionally not implemented.</li>"
            "</ul></section>\n"
            "</body></html>\n"
        )
        if len(content) > _MAX_REPORT_CHARS:
            raise ValueError("rendered HTML report exceeds the four-million-character limit")
        return content

    def write_html(self, path: str | Path) -> Path:
        """Atomically write the rendered report as UTF-8 HTML."""
        return _atomic_write_text(path, self.to_html())


def keyboard_combination_conduct_snapshot(
    design: KeyboardCombDesign,
    patients: ArrayLike,
    toxicities: ArrayLike,
    current_dose: DoseCombination,
    *,
    eliminated: ArrayLike | None = None,
    seed: int,
    label: str = "Interim conduct check",
) -> KeyboardCombConductSnapshot:
    """Evaluate one reproducible ``Get Next Dose`` conduct snapshot."""
    validated_design = _copy_design(design)
    captured = KeyboardCombConductInput(
        patients=patients,
        toxicities=toxicities,
        current_dose=current_dose,
        seed=seed,
        eliminated=eliminated,
        label=label,
    )
    return _run_conduct_snapshot(validated_design, captured)


def _run_conduct_snapshot(
    design: KeyboardCombDesign,
    captured: KeyboardCombConductInput,
) -> KeyboardCombConductSnapshot:
    decision = design.next_dose(
        captured.patients,
        captured.toxicities,
        captured.current_dose,
        eliminated=captured.eliminated,
        rng=captured.seed,
    )
    return KeyboardCombConductSnapshot(
        label=captured.label,
        patients=captured._patients_tuple,
        toxicities=captured._toxicities_tuple,
        input_eliminated=captured._eliminated_tuple,
        current_dose=captured.current_dose,
        seed=captured.seed,
        action=decision.action,
        next_dose=decision.next_dose,
        eliminated=_to_bool_grid(decision.eliminated),
        overdose_probability=_to_float_grid(decision.overdose_probability),
        candidate_doses=decision.candidate_doses,
        candidate_probabilities=(
            None
            if decision.candidate_probabilities is None
            else tuple(float(value) for value in decision.candidate_probabilities)
        ),
    )


def keyboard_combination_selection_snapshot(
    design: KeyboardCombDesign,
    patients: ArrayLike,
    toxicities: ArrayLike,
    *,
    eliminated: ArrayLike | None = None,
    label: str = "Final MTD selection",
) -> KeyboardCombSelectionSnapshot:
    """Evaluate one deterministic ``Select MTD`` summary snapshot."""
    validated_design = _copy_design(design)
    captured = KeyboardCombSelectionInput(
        patients=patients,
        toxicities=toxicities,
        eliminated=eliminated,
        label=label,
    )
    return _run_selection_snapshot(validated_design, captured)


def _run_selection_snapshot(
    design: KeyboardCombDesign,
    captured: KeyboardCombSelectionInput,
) -> KeyboardCombSelectionSnapshot:
    result = design.select_mtd(
        captured.patients,
        captured.toxicities,
        eliminated=captured.eliminated,
    )
    return KeyboardCombSelectionSnapshot(
        label=captured.label,
        patients=captured._patients_tuple,
        toxicities=captured._toxicities_tuple,
        input_eliminated=captured._eliminated_tuple,
        dose=result.dose,
        eliminated=_to_bool_grid(result.eliminated),
        isotonic_mean=_to_optional_float_grid(result.isotonic_mean),
        report_overdose_probability=_to_optional_float_grid(result.report_overdose_probability),
        safety_overdose_probability=_to_float_grid(result.safety_overdose_probability),
    )


def keyboard_combination_report(
    design: KeyboardCombDesign,
    scenarios: Sequence[KeyboardCombReportScenario],
    *,
    cohort_size: int = 3,
    cohorts: int = 10,
    start_dose: Sequence[int] = (1, 1),
    trials: int = 1000,
    seed: int,
    movement_algorithm: str | None = None,
    conduct: KeyboardCombConductInput | None = None,
    selection: KeyboardCombSelectionInput | None = None,
    title: str = "KeyboardComb trial protocol and operating-characteristic report",
) -> KeyboardCombProtocolReport:
    """Compute a bounded, serial KeyboardComb protocol and simulation report.

    All inputs, dimensions, and workload limits are validated before creating
    any random-number generator or running any simulation. Scenarios are
    simulated serially in input order using one NumPy generator seeded with
    ``seed``. Optional ``conduct`` (``Get Next Dose``) and ``selection``
    (``Select MTD``) inputs are evaluated with the same captured design;
    ``conduct`` uses its own explicit seed so it never perturbs the simulation
    RNG stream.
    """
    validated_design = _copy_design(design, movement_algorithm=movement_algorithm)
    title_value = _label(title, "title")

    if not isinstance(scenarios, (list, tuple)) or not 1 <= len(scenarios) <= _MAX_SCENARIOS:
        raise ValueError(f"scenarios must be a list or tuple containing 1..{_MAX_SCENARIOS} items")
    if any(not isinstance(item, KeyboardCombReportScenario) for item in scenarios):
        raise TypeError("every scenario must be a KeyboardCombReportScenario")

    rows, cols = scenarios[0].shape
    if any(item.shape != (rows, cols) for item in scenarios):
        raise ValueError("all scenarios must have the same dose grid dimensions")
    labels = [item.label for item in scenarios]
    if len(set(labels)) != len(labels):
        raise ValueError("scenario labels must be unique")

    size = _int_in_range(cohort_size, "cohort_size", 1, _MAX_PLANNED_PATIENTS)
    cohort_count = _int_in_range(cohorts, "cohorts", 1, _MAX_PLANNED_PATIENTS)
    planned_patients = size * cohort_count
    if planned_patients > _MAX_PLANNED_PATIENTS:
        raise ValueError(f"cohort_size * cohorts must not exceed {_MAX_PLANNED_PATIENTS} patients")
    start = _dose_pair(start_dose, "start_dose", rows, cols)
    repetition_count = _int_in_range(trials, "trials", 1, _MAX_SCENARIO_TRIAL_DOSE_CELLS)
    seed_value = _seed(seed, "seed")

    if repetition_count * rows * cols > _MAX_SCENARIO_TRIAL_DOSE_CELLS:
        raise ValueError("trials times dose cells exceeds the per-scenario work limit")
    aggregate_work = len(scenarios) * repetition_count * planned_patients
    if aggregate_work > _MAX_TOTAL_PATIENT_REPLICATIONS:
        raise ValueError("aggregate simulated patient replications exceed the report limit")

    if conduct is not None:
        if not isinstance(conduct, KeyboardCombConductInput):
            raise TypeError("conduct must be a KeyboardCombConductInput or None")
        if conduct.shape != (rows, cols):
            raise ValueError("conduct count matrices must match the scenario dose grid shape")
    if selection is not None:
        if not isinstance(selection, KeyboardCombSelectionInput):
            raise TypeError("selection must be a KeyboardCombSelectionInput or None")
        if selection.shape != (rows, cols):
            raise ValueError("selection count matrices must match the scenario dose grid shape")

    boundaries = validated_design.boundary_table(planned_patients)
    lower = validated_design.target - validated_design.margin_left
    upper = validated_design.target + validated_design.margin_right
    tol = 1e-12

    generator = np.random.default_rng(seed_value)
    summaries: list[KeyboardCombScenarioSummary] = []
    for scenario in scenarios:
        truth = np.asarray(scenario._probabilities, dtype=np.float64)
        result: KeyboardCombinationSimulation = simulate_keyboard_combination(
            validated_design,
            truth,
            cohorts=cohort_count,
            cohort_size=size,
            trials=repetition_count,
            start_dose=start,
            rng=generator,
        )
        in_target_mask = (truth >= lower - tol) & (truth <= upper + tol)
        selected = result.selected_dose
        has_selection = (selected[:, 0] > 0) & (selected[:, 1] > 0)
        selected_in_target = np.zeros(repetition_count, dtype=bool)
        if np.any(has_selection):
            selected_in_target[has_selection] = in_target_mask[
                selected[has_selection, 0] - 1,
                selected[has_selection, 1] - 1,
            ]
        tk_prob = float(selected_in_target.mean())
        tk_mcse = math.sqrt(tk_prob * (1.0 - tk_prob) / repetition_count)
        stop_counts = Counter(result.stop_reason)
        summaries.append(
            KeyboardCombScenarioSummary(
                label=scenario.label,
                true_toxicity=scenario._probabilities,
                selection_probability=_to_float_grid(result.selection_probability),
                selection_mcse=_to_float_grid(result.selection_mcse),
                no_mtd_probability=float(result.selection_probability[0, 0]),
                no_mtd_mcse=float(result.selection_mcse[0, 0]),
                target_key_selection_probability=tk_prob,
                target_key_selection_mcse=tk_mcse,
                mean_patients=_to_float_grid(result.mean_patients),
                mean_toxicities=_to_float_grid(result.mean_toxicities),
                mean_total_patients=float(result.patients.sum(axis=(1, 2)).mean()),
                mean_total_toxicities=float(result.toxicities.sum(axis=(1, 2)).mean()),
                stop_frequency=tuple(
                    (reason, stop_counts[reason] / repetition_count) for reason in _STOP_REASONS
                ),
            )
        )
        del result

    conduct_snapshot = None if conduct is None else _run_conduct_snapshot(validated_design, conduct)
    selection_snapshot = (
        None if selection is None else _run_selection_snapshot(validated_design, selection)
    )

    return KeyboardCombProtocolReport(
        design=validated_design,
        drug_a_doses=rows,
        drug_b_doses=cols,
        cohort_size=size,
        cohorts=cohort_count,
        start_dose=start,
        trials=repetition_count,
        seed=seed_value,
        boundaries=boundaries,
        scenarios=tuple(summaries),
        conduct=conduct_snapshot,
        selection=selection_snapshot,
        title=title_value,
    )
