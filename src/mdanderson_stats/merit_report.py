"""Captured-input JSON and HTML protocol/scenario reports for MERIT."""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass, field
from html import escape
from numbers import Real
from pathlib import Path
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ._validation import FloatArray, finite, scalar
from .merit import MERITDesign
from .merit_interim_search import MERITInterimSearch
from .merit_interims import MERITInterims
from .merit_search import MERITSearch
from .merit_simulation import _correlation, _rates, simulate_merit
from .merit_trial import StoppedArmPooling, _validate_stopped_arm_pooling, simulate_merit_interims

_FORMAT_VERSION = 1
_MAX_JSON_BYTES = 4_194_304
_MAX_LABEL = 160
_MAX_SCENARIOS = 40
_MAX_TRIALS = 1_000_000

_DEFAULT_NOTES: tuple[str, ...] = (
    "MERIT outputs an admissible dose set rather than a single final optimal biological dose; "
    "final dose selection requires clinical benefit-risk review.",
    "Interim monitoring applies arm-specific unpooled Beta posterior stopping rules on explicit "
    "integer patient counts; stopped arms are permanently ineligible for selection and unused "
    "enrollment is not reallocated.",
    "The caller explicitly selects stopped_arm_pooling ('exclude' pools surviving arms only; "
    "'weighted_pava' pools all arms' observed rates weighted by actual enrollment before "
    "evaluating surviving arms). Neither convention claims parity with the current native "
    "MERIT Shiny application's unresolved interim internals.",
    "Search corner errors and powers are Monte Carlo estimates over the paper's ordered corners; "
    "validate selected designs with independent high-precision scenario simulations.",
)


def _readonly_float(values: ArrayLike) -> FloatArray:
    arr = np.array(values, dtype=np.float64, copy=True)
    arr.setflags(write=False)
    return arr


def _readonly_bool(values: ArrayLike) -> NDArray[np.bool_]:
    arr = np.array(values, dtype=bool, copy=True)
    arr.setflags(write=False)
    return arr


def _label(value: object, name: str) -> str:
    if not isinstance(value, str) or not value or len(value) > _MAX_LABEL:
        raise ValueError(f"{name} must be a nonempty string of at most {_MAX_LABEL} characters")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in value):
        raise ValueError(f"{name} must not contain control characters")
    return value


def _strict_int(value: object, name: str, minimum: int, maximum: int) -> int:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be an integer in [{minimum}, {maximum}]")
    if isinstance(value, np.ndarray):
        if value.ndim != 0 or value.dtype.kind not in "iu":
            raise ValueError(f"{name} must be an integer in [{minimum}, {maximum}]")
        raw = int(value.item())
    elif isinstance(value, (int, np.integer)):
        raw = int(value)
    else:
        raise ValueError(f"{name} must be an integer in [{minimum}, {maximum}]")
    if not minimum <= raw <= maximum:
        raise ValueError(f"{name} must be an integer in [{minimum}, {maximum}]")
    return raw


def _strict_float(value: object, name: str) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a finite real number")
    if isinstance(value, np.ndarray):
        if value.ndim != 0 or value.dtype.kind not in "iuf":
            raise ValueError(f"{name} must be a finite real number")
        return scalar(float(value.item()), name)
    if not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite real number")
    return scalar(float(value), name)


def _write_text_atomic(path: str | Path, text: str) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(destination.parent),
        prefix=f".{destination.name}.",
        suffix=".tmp",
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
        os.replace(tmp_name, destination)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    return destination


def _duplicate_safe_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, val in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = val
    return result


def _require_keys(mapping: object, expected: set[str], name: str) -> dict[str, Any]:
    if not isinstance(mapping, dict) or set(mapping) != expected:
        raise ValueError(f"{name} has missing or unexpected fields")
    return mapping


def _fmt(value: float | int | None) -> str:
    if value is None:
        return "—"
    return format(float(value), ".5g")


def _fmt_pct(value: float | None) -> str:
    if value is None:
        return "—"
    return f"{100.0 * float(value):.1f}%"


def _design_to_dict(design: MERITDesign) -> dict[str, Any]:
    return {
        "patients_per_arm": int(design.patients_per_arm),
        "toxicity_max": int(design.toxicity_max),
        "efficacy_min": int(design.efficacy_min),
        "doses": int(design.doses),
        "isotonic_toxicity": bool(design.isotonic_toxicity),
        "isotonic_efficacy": bool(design.isotonic_efficacy),
    }


def _design_from_dict(payload: object) -> MERITDesign:
    keys = {
        "patients_per_arm",
        "toxicity_max",
        "efficacy_min",
        "doses",
        "isotonic_toxicity",
        "isotonic_efficacy",
    }
    data = _require_keys(payload, keys, "design")
    return MERITDesign(
        patients_per_arm=data["patients_per_arm"],
        toxicity_max=data["toxicity_max"],
        efficacy_min=data["efficacy_min"],
        doses=data["doses"],
        isotonic_toxicity=data["isotonic_toxicity"],
        isotonic_efficacy=data["isotonic_efficacy"],
    )


def _interims_to_dict(interims: MERITInterims | None) -> dict[str, Any] | None:
    if interims is None:
        return None
    return {
        "toxicity_target": float(interims.toxicity_target),
        "efficacy_target": float(interims.efficacy_target),
        "toxicity_looks": [int(x) for x in np.asarray(interims.toxicity_looks)],
        "efficacy_looks": [int(x) for x in np.asarray(interims.efficacy_looks)],
        "toxicity_cutoff": float(interims.toxicity_cutoff),
        "efficacy_cutoff": float(interims.efficacy_cutoff),
        "prior": [float(x) for x in np.asarray(interims.prior)],
    }


def _interims_from_dict(payload: object) -> MERITInterims | None:
    if payload is None:
        return None
    keys = {
        "toxicity_target",
        "efficacy_target",
        "toxicity_looks",
        "efficacy_looks",
        "toxicity_cutoff",
        "efficacy_cutoff",
        "prior",
    }
    data = _require_keys(payload, keys, "interims")
    return MERITInterims(
        toxicity_target=data["toxicity_target"],
        efficacy_target=data["efficacy_target"],
        toxicity_looks=data["toxicity_looks"],
        efficacy_looks=data["efficacy_looks"],
        toxicity_cutoff=data["toxicity_cutoff"],
        efficacy_cutoff=data["efficacy_cutoff"],
        prior=data["prior"],
    )


@dataclass(frozen=True, slots=True)
class MERITReportScenario:
    """One dose-response operating-characteristic scenario for MERIT reporting."""

    label: str
    toxicity_rates: FloatArray
    efficacy_rates: FloatArray
    truly_admissible: NDArray[np.bool_] | None = None
    correlation: float = 0.5

    def __post_init__(self) -> None:
        label = _label(self.label, "scenario label")
        tox = finite(self.toxicity_rates, "toxicity_rates")
        if tox.ndim != 1 or not 2 <= tox.size <= 4:
            raise ValueError("toxicity_rates must be a 1-D vector of length 2..4")
        doses = int(tox.size)
        tox = _rates(tox, doses, "toxicity_rates")
        eff = _rates(self.efficacy_rates, doses, "efficacy_rates")
        rho = _correlation(self.correlation)
        truth: NDArray[np.bool_] | None = None
        if self.truly_admissible is not None:
            raw = np.asarray(self.truly_admissible)
            if raw.shape != (doses,) or raw.dtype != bool:
                raise ValueError("truly_admissible must be a boolean vector matching dose count")
            truth = _readonly_bool(raw)
        object.__setattr__(self, "label", label)
        object.__setattr__(self, "toxicity_rates", _readonly_float(tox))
        object.__setattr__(self, "efficacy_rates", _readonly_float(eff))
        object.__setattr__(self, "truly_admissible", truth)
        object.__setattr__(self, "correlation", rho)


@dataclass(frozen=True, slots=True)
class MERITScenarioSummary:
    """Immutable operating-characteristic summary for one MERIT scenario."""

    label: str
    toxicity_rates: FloatArray
    efficacy_rates: FloatArray
    truly_admissible: NDArray[np.bool_] | None
    correlation: float
    trials: int
    seed: int
    uses_interims: bool
    stopped_arm_pooling: StoppedArmPooling
    mean_patients: FloatArray
    selection_probability: FloatArray
    selection_mcse: FloatArray
    any_selection_probability: float
    stopped_toxicity_probability: FloatArray
    stopped_futility_probability: FloatArray
    power_one: float | None
    power_two: float | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "toxicity_rates": [float(v) for v in self.toxicity_rates],
            "efficacy_rates": [float(v) for v in self.efficacy_rates],
            "truly_admissible": (
                None if self.truly_admissible is None else [bool(v) for v in self.truly_admissible]
            ),
            "correlation": float(self.correlation),
            "trials": int(self.trials),
            "seed": int(self.seed),
            "uses_interims": bool(self.uses_interims),
            "stopped_arm_pooling": self.stopped_arm_pooling,
            "mean_patients": [float(v) for v in self.mean_patients],
            "selection_probability": [float(v) for v in self.selection_probability],
            "selection_mcse": [float(v) for v in self.selection_mcse],
            "any_selection_probability": float(self.any_selection_probability),
            "stopped_toxicity_probability": [float(v) for v in self.stopped_toxicity_probability],
            "stopped_futility_probability": [float(v) for v in self.stopped_futility_probability],
            "power_one": None if self.power_one is None else float(self.power_one),
            "power_two": None if self.power_two is None else float(self.power_two),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any], doses: int) -> MERITScenarioSummary:
        keys = {
            "label",
            "toxicity_rates",
            "efficacy_rates",
            "truly_admissible",
            "correlation",
            "trials",
            "seed",
            "uses_interims",
            "stopped_arm_pooling",
            "mean_patients",
            "selection_probability",
            "selection_mcse",
            "any_selection_probability",
            "stopped_toxicity_probability",
            "stopped_futility_probability",
            "power_one",
            "power_two",
        }
        data = _require_keys(payload, keys, "merit scenario summary")
        if not isinstance(data["uses_interims"], bool):
            raise ValueError("uses_interims must be boolean")
        pooling = _validate_stopped_arm_pooling(data["stopped_arm_pooling"])

        def _vec(name: str) -> FloatArray:
            arr = finite(np.asarray(data[name], dtype=np.float64), name)
            if arr.shape != (doses,):
                raise ValueError(f"{name} must have length {doses}")
            return _readonly_float(arr)

        ta_raw = data["truly_admissible"]
        ta: NDArray[np.bool_] | None = None
        if ta_raw is not None:
            if (
                not isinstance(ta_raw, list)
                or len(ta_raw) != doses
                or any(not isinstance(v, bool) for v in ta_raw)
            ):
                raise ValueError(f"truly_admissible must be null or {doses} booleans")
            ta = _readonly_bool(ta_raw)

        return cls(
            label=_label(data["label"], "label"),
            toxicity_rates=_vec("toxicity_rates"),
            efficacy_rates=_vec("efficacy_rates"),
            truly_admissible=ta,
            correlation=_correlation(_strict_float(data["correlation"], "correlation")),
            trials=_strict_int(data["trials"], "trials", 1, _MAX_TRIALS),
            seed=_strict_int(data["seed"], "seed", 0, 2**63 - 1),
            uses_interims=data["uses_interims"],
            stopped_arm_pooling=pooling,
            mean_patients=_vec("mean_patients"),
            selection_probability=_vec("selection_probability"),
            selection_mcse=_vec("selection_mcse"),
            any_selection_probability=_strict_float(
                data["any_selection_probability"], "any_selection_probability"
            ),
            stopped_toxicity_probability=_vec("stopped_toxicity_probability"),
            stopped_futility_probability=_vec("stopped_futility_probability"),
            power_one=(
                None if data["power_one"] is None else _strict_float(data["power_one"], "power_one")
            ),
            power_two=(
                None if data["power_two"] is None else _strict_float(data["power_two"], "power_two")
            ),
        )


@dataclass(frozen=True, slots=True)
class MERITSearchSummary:
    """Immutable serializable summary of a fixed-size or interim MERIT sample-size search."""

    kind: Literal["fixed", "interim"]
    global_type_one_error: float
    global_power_one: float
    global_power_two: float
    null_error: FloatArray
    alternative_power_one: FloatArray
    alternative_power_two: FloatArray
    null_rates: FloatArray
    alternative_rates: FloatArray
    trials: int
    correlation: float
    power_definition: int
    stopped_arm_pooling: StoppedArmPooling = "exclude"
    null_error_mcse: FloatArray | None = None
    alternative_power_one_mcse: FloatArray | None = None
    alternative_power_two_mcse: FloatArray | None = None
    mean_enrolled_null: FloatArray | None = None
    mean_enrolled_alternative: FloatArray | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "global_type_one_error": float(self.global_type_one_error),
            "global_power_one": float(self.global_power_one),
            "global_power_two": float(self.global_power_two),
            "null_error": [float(v) for v in self.null_error],
            "alternative_power_one": [float(v) for v in self.alternative_power_one],
            "alternative_power_two": [float(v) for v in self.alternative_power_two],
            "null_rates": self.null_rates.tolist(),
            "alternative_rates": self.alternative_rates.tolist(),
            "trials": int(self.trials),
            "correlation": float(self.correlation),
            "power_definition": int(self.power_definition),
            "stopped_arm_pooling": self.stopped_arm_pooling,
            "null_error_mcse": (
                None if self.null_error_mcse is None else [float(v) for v in self.null_error_mcse]
            ),
            "alternative_power_one_mcse": (
                None
                if self.alternative_power_one_mcse is None
                else [float(v) for v in self.alternative_power_one_mcse]
            ),
            "alternative_power_two_mcse": (
                None
                if self.alternative_power_two_mcse is None
                else [float(v) for v in self.alternative_power_two_mcse]
            ),
            "mean_enrolled_null": (
                None if self.mean_enrolled_null is None else self.mean_enrolled_null.tolist()
            ),
            "mean_enrolled_alternative": (
                None
                if self.mean_enrolled_alternative is None
                else self.mean_enrolled_alternative.tolist()
            ),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> MERITSearchSummary:
        keys = {
            "kind",
            "global_type_one_error",
            "global_power_one",
            "global_power_two",
            "null_error",
            "alternative_power_one",
            "alternative_power_two",
            "null_rates",
            "alternative_rates",
            "trials",
            "correlation",
            "power_definition",
            "stopped_arm_pooling",
            "null_error_mcse",
            "alternative_power_one_mcse",
            "alternative_power_two_mcse",
            "mean_enrolled_null",
            "mean_enrolled_alternative",
        }
        data = _require_keys(payload, keys, "merit search summary")
        if data["kind"] not in {"fixed", "interim"}:
            raise ValueError("search.kind must be 'fixed' or 'interim'")
        pooling = _validate_stopped_arm_pooling(data["stopped_arm_pooling"])

        def _opt_arr(name: str) -> FloatArray | None:
            return None if data[name] is None else _readonly_float(finite(data[name], name))

        return cls(
            kind=data["kind"],
            global_type_one_error=_strict_float(
                data["global_type_one_error"], "global_type_one_error"
            ),
            global_power_one=_strict_float(data["global_power_one"], "global_power_one"),
            global_power_two=_strict_float(data["global_power_two"], "global_power_two"),
            null_error=_readonly_float(finite(data["null_error"], "null_error")),
            alternative_power_one=_readonly_float(
                finite(data["alternative_power_one"], "alternative_power_one")
            ),
            alternative_power_two=_readonly_float(
                finite(data["alternative_power_two"], "alternative_power_two")
            ),
            null_rates=_readonly_float(finite(data["null_rates"], "null_rates")),
            alternative_rates=_readonly_float(
                finite(data["alternative_rates"], "alternative_rates")
            ),
            trials=_strict_int(data["trials"], "trials", 1, _MAX_TRIALS),
            correlation=_correlation(_strict_float(data["correlation"], "correlation")),
            power_definition=_strict_int(data["power_definition"], "power_definition", 1, 2),
            stopped_arm_pooling=pooling,
            null_error_mcse=_opt_arr("null_error_mcse"),
            alternative_power_one_mcse=_opt_arr("alternative_power_one_mcse"),
            alternative_power_two_mcse=_opt_arr("alternative_power_two_mcse"),
            mean_enrolled_null=_opt_arr("mean_enrolled_null"),
            mean_enrolled_alternative=_opt_arr("mean_enrolled_alternative"),
        )


def summarize_merit_search(result: MERITSearch | MERITInterimSearch) -> MERITSearchSummary:
    """Convert a fixed-size or interim MERIT search object to a serializable summary."""
    if isinstance(result, MERITInterimSearch):
        return MERITSearchSummary(
            kind="interim",
            global_type_one_error=result.global_type_one_error,
            global_power_one=result.global_power_one,
            global_power_two=result.global_power_two,
            null_error=_readonly_float(result.null_error),
            alternative_power_one=_readonly_float(result.alternative_power_one),
            alternative_power_two=_readonly_float(result.alternative_power_two),
            null_rates=_readonly_float(result.null_rates),
            alternative_rates=_readonly_float(result.alternative_rates),
            trials=result.trials,
            correlation=result.correlation,
            power_definition=result.power_definition,
            stopped_arm_pooling=result.stopped_arm_pooling,
            null_error_mcse=_readonly_float(result.null_error_mcse),
            alternative_power_one_mcse=_readonly_float(result.alternative_power_one_mcse),
            alternative_power_two_mcse=_readonly_float(result.alternative_power_two_mcse),
            mean_enrolled_null=_readonly_float(result.mean_enrolled_null),
            mean_enrolled_alternative=_readonly_float(result.mean_enrolled_alternative),
        )
    if isinstance(result, MERITSearch):
        return MERITSearchSummary(
            kind="fixed",
            global_type_one_error=result.global_type_one_error,
            global_power_one=result.global_power_one,
            global_power_two=result.global_power_two,
            null_error=_readonly_float(result.null_error),
            alternative_power_one=_readonly_float(result.alternative_power_one),
            alternative_power_two=_readonly_float(result.alternative_power_two),
            null_rates=_readonly_float(result.null_rates),
            alternative_rates=_readonly_float(result.alternative_rates),
            trials=result.trials,
            correlation=result.correlation,
            power_definition=result.power_definition,
            stopped_arm_pooling="exclude",
        )
    raise TypeError("result must be a MERITSearch or MERITInterimSearch")


@dataclass(frozen=True, slots=True)
class MERITProtocolReport:
    """Captured-input MERIT protocol, interim boundary, search, and scenario report."""

    title: str
    design: MERITDesign
    interims: MERITInterims | None = None
    stopped_arm_pooling: StoppedArmPooling = "exclude"
    dose_labels: tuple[str, ...] | None = None
    search: MERITSearchSummary | None = None
    scenarios: tuple[MERITScenarioSummary, ...] = ()
    notes: tuple[str, ...] = field(default_factory=lambda: _DEFAULT_NOTES)

    def __post_init__(self) -> None:
        title = _label(self.title, "title")
        if not isinstance(self.design, MERITDesign):
            raise TypeError("design must be a MERITDesign")
        if self.interims is not None:
            if not isinstance(self.interims, MERITInterims):
                raise TypeError("interims must be a MERITInterims or None")
            # Validate schedule precedes patients_per_arm.
            self.interims.boundaries(self.design.patients_per_arm)
        pooling = _validate_stopped_arm_pooling(self.stopped_arm_pooling)
        labels: tuple[str, ...] | None = None
        if self.dose_labels is not None:
            if (
                not isinstance(self.dose_labels, (tuple, list))
                or len(self.dose_labels) != self.design.doses
            ):
                raise ValueError(f"dose_labels must contain {self.design.doses} strings")
            labels = tuple(_label(x, "dose_label") for x in self.dose_labels)
        if len(self.scenarios) > _MAX_SCENARIOS:
            raise ValueError(f"scenarios may contain at most {_MAX_SCENARIOS} entries")
        object.__setattr__(self, "title", title)
        object.__setattr__(self, "stopped_arm_pooling", pooling)
        object.__setattr__(self, "dose_labels", labels)
        object.__setattr__(self, "scenarios", tuple(self.scenarios))
        object.__setattr__(self, "notes", tuple(str(n) for n in self.notes))

    def resolved_dose_labels(self) -> tuple[str, ...]:
        if self.dose_labels is not None:
            return self.dose_labels
        return tuple(f"Dose {i + 1}" for i in range(self.design.doses))

    def to_dict(self) -> dict[str, Any]:
        return {
            "format": "mdanderson-stats.merit-protocol-report",
            "format_version": _FORMAT_VERSION,
            "title": self.title,
            "design": _design_to_dict(self.design),
            "interims": _interims_to_dict(self.interims),
            "stopped_arm_pooling": self.stopped_arm_pooling,
            "dose_labels": None if self.dose_labels is None else list(self.dose_labels),
            "search": None if self.search is None else self.search.to_dict(),
            "scenarios": [s.to_dict() for s in self.scenarios],
            "notes": list(self.notes),
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, allow_nan=False) + "\n"

    def save_json(self, path: str | Path) -> Path:
        return _write_text_atomic(path, self.to_json())

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> MERITProtocolReport:
        keys = {
            "format",
            "format_version",
            "title",
            "design",
            "interims",
            "stopped_arm_pooling",
            "dose_labels",
            "search",
            "scenarios",
            "notes",
        }
        data = _require_keys(payload, keys, "merit protocol report")
        if data["format"] != "mdanderson-stats.merit-protocol-report":
            raise ValueError("unexpected MERIT protocol report format identifier")
        if data["format_version"] != _FORMAT_VERSION:
            raise ValueError(f"unsupported format_version: {data['format_version']}")
        design = _design_from_dict(data["design"])
        interims = _interims_from_dict(data["interims"])
        pooling = _validate_stopped_arm_pooling(data["stopped_arm_pooling"])
        labels_raw = data["dose_labels"]
        search_raw = data["search"]
        search = None if search_raw is None else MERITSearchSummary.from_dict(search_raw)
        raw_scenarios = data["scenarios"]
        if not isinstance(raw_scenarios, list) or len(raw_scenarios) > _MAX_SCENARIOS:
            raise ValueError(f"scenarios must be a list of at most {_MAX_SCENARIOS} entries")
        scenarios = tuple(MERITScenarioSummary.from_dict(s, design.doses) for s in raw_scenarios)
        raw_notes = data["notes"]
        if not isinstance(raw_notes, list) or any(not isinstance(n, str) for n in raw_notes):
            raise ValueError("notes must be a list of strings")
        return cls(
            title=data["title"],
            design=design,
            interims=interims,
            stopped_arm_pooling=pooling,
            dose_labels=None if labels_raw is None else tuple(labels_raw),
            search=search,
            scenarios=scenarios,
            notes=tuple(raw_notes),
        )

    def to_html(self) -> str:
        """Render an escaped self-contained MERIT protocol and scenario HTML report."""
        d = self.design
        labels = self.resolved_dose_labels()
        design_rows = "".join(
            f'<tr><th scope="row">{escape(k)}</th><td>{escape(v)}</td></tr>'
            for k, v in (
                ("Doses (J)", f"{d.doses} ({', '.join(labels)})"),
                ("Patients per arm (N)", str(d.patients_per_arm)),
                ("Final toxicity boundary (m_T, max)", str(d.toxicity_max)),
                ("Final efficacy boundary (m_E, min)", str(d.efficacy_min)),
                (
                    "Isotonic pooling (toxicity / efficacy)",
                    f"{d.isotonic_toxicity} / {d.isotonic_efficacy}",
                ),
                ("Stopped-arm pooling policy", self.stopped_arm_pooling),
            )
        )

        interims_html = ""
        if self.interims is not None:
            table = self.interims.boundaries(d.patients_per_arm)
            prior_arr = np.asarray(self.interims.prior)
            meta = (
                f"Targets: toxicity={_fmt(self.interims.toxicity_target)}, "
                f"efficacy={_fmt(self.interims.efficacy_target)} | "
                f"Cutoffs: toxicity={_fmt(self.interims.toxicity_cutoff)}, "
                f"efficacy={_fmt(self.interims.efficacy_cutoff)} | "
                f"Prior: Beta({_fmt(float(prior_arr[0]))}, {_fmt(float(prior_arr[1]))})"
            )
            if table.patients.size:
                b_rows = "".join(
                    "<tr>"
                    f"<td>{int(n)}</td>"
                    f"<td>{int(ts) if at and ts <= n else '—'}</td>"
                    f"<td>{int(es) if ae and es >= 0 else '—'}</td>"
                    "</tr>"
                    for n, ts, es, at, ae in zip(
                        table.patients,
                        table.toxicity_stop_min,
                        table.efficacy_stop_max,
                        table.assess_toxicity,
                        table.assess_efficacy,
                        strict=True,
                    )
                )
                interims_html = (
                    "<h2>Interim Monitoring Boundaries (Unpooled Per-Arm Counts)</h2>"
                    f"<p>{escape(meta)}</p>"
                    "<table><thead><tr>"
                    "<th>Patients per Arm</th><th>Stop Toxicity (≥)</th><th>Stop Futility (≤)</th>"
                    f"</tr></thead><tbody>{b_rows}</tbody></table>"
                )
            else:
                interims_html = (
                    "<h2>Interim Monitoring</h2>"
                    f"<p>{escape(meta)} — no scheduled interim looks.</p>"
                )

        search_html = ""
        if self.search is not None:
            s = self.search
            search_html = (
                f"<h2>Sample-Size Calibration Summary ({escape(s.kind)})</h2>"
                "<p>"
                f"Replicates: {s.trials} | Latent correlation: {_fmt(s.correlation)} | "
                f"Power definition: Power {'I' if s.power_definition == 1 else 'II'} | "
                f"Stopped-arm pooling: {escape(s.stopped_arm_pooling)} | "
                f"Global Type I error: {_fmt_pct(s.global_type_one_error)} | "
                f"Global Power I: {_fmt_pct(s.global_power_one)} | "
                f"Global Power II: {_fmt_pct(s.global_power_two)}"
                "</p>"
            )

        scenario_blocks: list[str] = []
        for sc in self.scenarios:
            rows_list: list[str] = []
            for i in range(d.doses):
                adm_text = (
                    "—"
                    if sc.truly_admissible is None
                    else ("Yes" if sc.truly_admissible[i] else "No")
                )
                rows_list.append(
                    "<tr>"
                    f"<td>{escape(labels[i])}</td>"
                    f"<td>{_fmt(float(sc.toxicity_rates[i]))}</td>"
                    f"<td>{_fmt(float(sc.efficacy_rates[i]))}</td>"
                    f"<td>{adm_text}</td>"
                    f"<td>{_fmt(float(sc.mean_patients[i]))}</td>"
                    f"<td>{_fmt_pct(float(sc.selection_probability[i]))}</td>"
                    f"<td>{_fmt(float(sc.selection_mcse[i]))}</td>"
                    f"<td>{_fmt_pct(float(sc.stopped_toxicity_probability[i]))}</td>"
                    f"<td>{_fmt_pct(float(sc.stopped_futility_probability[i]))}</td>"
                    "</tr>"
                )
            rows = "".join(rows_list)
            scenario_blocks.append(
                "<section>"
                f"<h3>{escape(sc.label)}</h3>"
                "<p>"
                f"Trials: {sc.trials} (seed {sc.seed}, rho={_fmt(sc.correlation)}, "
                f"interims={'yes' if sc.uses_interims else 'no'}, "
                f"pooling={escape(sc.stopped_arm_pooling)}) | "
                f"Any selection: {_fmt_pct(sc.any_selection_probability)} | "
                f"Power I: {_fmt_pct(sc.power_one)} | Power II: {_fmt_pct(sc.power_two)}"
                "</p>"
                "<table><thead><tr>"
                "<th>Dose</th><th>True Tox</th><th>True Eff</th><th>Truly Adm</th>"
                "<th>Mean N</th><th>Select %</th><th>MCSE</th>"
                "<th>Stop Tox %</th><th>Stop Fut %</th>"
                f"</tr></thead><tbody>{rows}</tbody></table></section>"
            )

        scenarios_html = (
            f"<h2>Operating Characteristic Scenarios</h2>{''.join(scenario_blocks)}"
            if scenario_blocks
            else ""
        )
        notes_html = "".join(f"<li>{escape(n)}</li>" for n in self.notes)
        return (
            "<!DOCTYPE html>\n"
            '<html lang="en"><head><meta charset="utf-8">'
            f"<title>{escape(self.title)}</title>"
            "<style>"
            "body{font-family:system-ui,sans-serif;max-width:1040px;margin:2rem auto;"
            "padding:0 1rem;color:#1f2937;line-height:1.5}"
            "table{border-collapse:collapse;width:100%;margin:1rem 0}"
            "th,td{border:1px solid #d1d5db;padding:0.4rem 0.55rem;text-align:right}"
            "th:first-child,td:first-child{text-align:left}"
            "thead th{background:#f3f4f6}"
            "</style></head><body>"
            f"<h1>{escape(self.title)}</h1>"
            "<h2>Design Specification</h2>"
            f"<table><tbody>{design_rows}</tbody></table>"
            f"{interims_html}"
            f"{search_html}"
            f"{scenarios_html}"
            "<h2>Scope and Methodological Notes</h2>"
            f"<ul>{notes_html}</ul>"
            "</body></html>\n"
        )

    def save_html(self, path: str | Path) -> Path:
        return _write_text_atomic(path, self.to_html())


def build_merit_report(
    design: MERITDesign,
    *,
    interims: MERITInterims | None = None,
    scenarios: Sequence[MERITReportScenario] = (),
    search: MERITSearch | MERITInterimSearch | None = None,
    trials: int = 10_000,
    seed: int = 0,
    stopped_arm_pooling: StoppedArmPooling = "exclude",
    dose_labels: Sequence[str] | None = None,
    title: str = "MERIT Dose-Optimization Protocol Report",
) -> MERITProtocolReport:
    """Assemble a captured-input MERIT protocol report from design, search, and scenarios."""
    if not isinstance(design, MERITDesign):
        raise TypeError("design must be a MERITDesign")
    pooling = _validate_stopped_arm_pooling(stopped_arm_pooling)
    if interims is not None:
        if not isinstance(interims, MERITInterims):
            raise TypeError("interims must be a MERITInterims or None")
        interims.boundaries(design.patients_per_arm)
    if len(scenarios) > _MAX_SCENARIOS:
        raise ValueError(f"scenarios may contain at most {_MAX_SCENARIOS} entries")

    search_summary: MERITSearchSummary | None = None
    if search is not None:
        if search.design != design:
            raise ValueError("search.design must match the report design")
        if isinstance(search, MERITInterimSearch):
            if interims is None:
                interims = search.interims
            elif search.interims != interims:
                raise ValueError("search.interims must match the supplied interims")
            if search.stopped_arm_pooling != pooling:
                raise ValueError("search.stopped_arm_pooling must match stopped_arm_pooling")
        search_summary = summarize_merit_search(search)

    n_trials = _strict_int(trials, "trials", 1, _MAX_TRIALS)
    seed_val = _strict_int(seed, "seed", 0, 2**63 - 1)
    summaries: list[MERITScenarioSummary] = []

    for sc in scenarios:
        if not isinstance(sc, MERITReportScenario):
            raise TypeError("every scenario must be a MERITReportScenario")
        if sc.toxicity_rates.size != design.doses:
            raise ValueError(f"scenario {sc.label!r} dose count does not match design.doses")
        if interims is not None:
            sim_i = simulate_merit_interims(
                design,
                interims,
                sc.toxicity_rates,
                sc.efficacy_rates,
                correlation=sc.correlation,
                trials=n_trials,
                truly_admissible=sc.truly_admissible,
                rng=seed_val,
                stopped_arm_pooling=pooling,
            )
            summaries.append(
                MERITScenarioSummary(
                    label=sc.label,
                    toxicity_rates=sc.toxicity_rates,
                    efficacy_rates=sc.efficacy_rates,
                    truly_admissible=sc.truly_admissible,
                    correlation=sc.correlation,
                    trials=n_trials,
                    seed=seed_val,
                    uses_interims=True,
                    stopped_arm_pooling=pooling,
                    mean_patients=_readonly_float(sim_i.mean_patients),
                    selection_probability=_readonly_float(sim_i.selection_probability),
                    selection_mcse=_readonly_float(sim_i.selection_mcse),
                    any_selection_probability=sim_i.any_selection_probability,
                    stopped_toxicity_probability=_readonly_float(sim_i.stopped_toxicity.mean(0)),
                    stopped_futility_probability=_readonly_float(sim_i.stopped_futility.mean(0)),
                    power_one=sim_i.power_one,
                    power_two=sim_i.power_two,
                )
            )
        else:
            sim_f = simulate_merit(
                design,
                sc.toxicity_rates,
                sc.efficacy_rates,
                correlation=sc.correlation,
                trials=n_trials,
                truly_admissible=sc.truly_admissible,
                rng=seed_val,
            )
            zeros = _readonly_float(np.zeros(design.doses, dtype=np.float64))
            summaries.append(
                MERITScenarioSummary(
                    label=sc.label,
                    toxicity_rates=sc.toxicity_rates,
                    efficacy_rates=sc.efficacy_rates,
                    truly_admissible=sc.truly_admissible,
                    correlation=sc.correlation,
                    trials=n_trials,
                    seed=seed_val,
                    uses_interims=False,
                    stopped_arm_pooling=pooling,
                    mean_patients=_readonly_float(
                        np.full(design.doses, float(design.patients_per_arm))
                    ),
                    selection_probability=_readonly_float(sim_f.selection_probability),
                    selection_mcse=_readonly_float(sim_f.selection_mcse),
                    any_selection_probability=sim_f.any_selection_probability,
                    stopped_toxicity_probability=zeros,
                    stopped_futility_probability=zeros,
                    power_one=sim_f.power_one,
                    power_two=sim_f.power_two,
                )
            )

    return MERITProtocolReport(
        title=title,
        design=design,
        interims=interims,
        stopped_arm_pooling=pooling,
        dose_labels=None if dose_labels is None else tuple(dose_labels),
        search=search_summary,
        scenarios=tuple(summaries),
    )


def load_merit_report(path: str | Path) -> MERITProtocolReport:
    """Load and strictly validate a saved MERIT JSON protocol report."""
    raw_bytes = Path(path).read_bytes()
    if len(raw_bytes) > _MAX_JSON_BYTES:
        raise ValueError(f"saved MERIT report exceeds {_MAX_JSON_BYTES} bytes")
    payload = json.loads(raw_bytes.decode("utf-8"), object_pairs_hook=_duplicate_safe_object)
    if not isinstance(payload, dict):
        raise ValueError("saved MERIT report must be a JSON object")
    return MERITProtocolReport.from_dict(payload)


__all__ = [
    "MERITProtocolReport",
    "MERITReportScenario",
    "MERITScenarioSummary",
    "MERITSearchSummary",
    "build_merit_report",
    "load_merit_report",
    "summarize_merit_search",
]
