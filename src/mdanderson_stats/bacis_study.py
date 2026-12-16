"""BaCIS input-template I/O and reproducible Python study reports.

This module implements reading and writing the native ``BaCIS_InputTemplate.csv``
schema (archived from the official BaCIS Shiny app) alongside an immutable
``BaCISStudy`` workflow for JSON, CSV, and HTML reporting.

Native template settings are preserved faithfully—including automatic
``tau1=NA`` and ``tauc=NA``, the app's displayed hyperprior defaults
``alpha=50, beta=10``, graph color labels, and the native ``MCNum`` count.
Because the native JAGS iteration count (``MCNum``) is not equivalent to this
package's bounded multi-chain elliptical-slice/Gibbs sampler, ``native_mc_num``
is stored strictly as template metadata and never silently reinterpreted as
Python ``draws``, ``warmup``, or ``chains``.
"""

from __future__ import annotations

import csv
import io
import json
import zipfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from html import escape
from pathlib import Path
from typing import Any, Literal

import numpy as np

from ._validation import scalar
from .bacis_dic import BaCISClassificationDIC, bacis_classification_dic
from .bacis_trial import BaCISOneTrialResult, bacis_one_trial

_TITLE_PREFIX = (
    "Bayesian Hierarchical Classification and Information Sharing for "
    "Clinical Trials with Subgroups and Binary Outcomes v"
)
_DEFAULT_TEMPLATE_VERSION = "1.0.0.0"
_MAX_CSV_BYTES = 1_000_000
_MAX_JSON_BYTES = 16_000_000

_DEFAULT_SUBGROUP_PALETTE = (
    "brown",
    "red",
    "orange",
    "blue",
    "green",
    "purple",
    "green3",
    "dodgerblue",
    "cyan2",
    "darkred",
    "darkgreen",
    "darkorange",
    "magenta",
    "goldenrod",
    "greenyellow",
    "black",
    "yellow",
    "gray",
    "darkgray",
)

# Exact X11/R grDevices::colors() hex translations for R color names that
# appear in the BaCIS Shiny dropdown and are not standard CSS4/Matplotlib names.
_R_COLOR_MAP: dict[str, str] = {
    "green3": "#00cd00",
    "cyan2": "#00eeee",
}

_ROW_TRIAL_NAME = "Trial Name (Optional)"
_ROW_NUM_GROUPS = "Number of subgroups in the trial"
_ROW_RESPONSES = "Number of response"
_ROW_SAMPLE_SIZES = "Sample size"
_ROW_MANUAL_TAU1 = "Manually changed tau1?"
_ROW_TAU1 = "The precision parameter of subgroups clustering for the classification model (tau1)"
_ROW_TAU2 = "The precision prior for the latent variable for the classification (tau2)"
_ROW_PHI1 = "Center for the low response rate cluster (phi1)"
_ROW_PHI2 = "Center for the high response rate cluster (phi2)"
_ROW_TAU4 = (
    "The precision prior for the center of the cluster in the information borrowing model (tau4)"
)
_ROW_ALPHA = "Hyperprior parameter to control the magnitude of information borrowing model (alpha)"
_ROW_BETA = "Hyperprior parameter to control the magnitude of information borrowing model (beta)"
_ROW_MANUAL_TAUC = "Manually changed tauc?"
_ROW_TAUC = "The cutoff value of the cluster classification (tauc)"
_ROW_FINAL_CUTOFF = "The posterior cutoff value of the final inference for each subgroup"
_ROW_MCNUM = "The number of MCMC sampling iterations"
_ROW_SEED = "Random seed value"
_ROW_AUTO_GRAPH = "Auto Generated Graph Parameters"
_ROW_GROUP_COLORS = "The color for each subgroup"
_ROW_CLUSTER_COLORS = "The color for each cluster"
_ROW_PRIOR_COLOR = "The color for prior distribution"
_ROW_YMAX = "The maximum Y-axis value"

_REQUIRED_LABELS = (
    _ROW_TRIAL_NAME,
    _ROW_NUM_GROUPS,
    _ROW_RESPONSES,
    _ROW_SAMPLE_SIZES,
    _ROW_MANUAL_TAU1,
    _ROW_TAU1,
    _ROW_TAU2,
    _ROW_PHI1,
    _ROW_PHI2,
    _ROW_TAU4,
    _ROW_ALPHA,
    _ROW_BETA,
    _ROW_MANUAL_TAUC,
    _ROW_TAUC,
    _ROW_FINAL_CUTOFF,
    _ROW_MCNUM,
    _ROW_SEED,
    _ROW_AUTO_GRAPH,
    _ROW_GROUP_COLORS,
    _ROW_CLUSTER_COLORS,
    _ROW_PRIOR_COLOR,
    _ROW_YMAX,
)


def translate_r_color(color: str) -> str:
    """Translate R-specific BaCIS palette names to Matplotlib hex colors.

    Standard CSS4/Matplotlib color names and hex strings are returned unchanged.
    """
    if not isinstance(color, str) or not color.strip():
        raise ValueError("color must be a nonempty string")
    cleaned = color.strip()
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in cleaned):
        raise ValueError("color must not contain control characters")
    return _R_COLOR_MAP.get(cleaned.lower(), cleaned)


def _check_text(value: str, name: str, *, allow_empty: bool = False, max_len: int = 200) -> str:
    if not isinstance(value, str) or len(value) > max_len:
        raise ValueError(f"{name} must be a string of at most {max_len} characters")
    if not allow_empty and not value.strip():
        raise ValueError(f"{name} must be a nonempty string")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in value):
        raise ValueError(f"{name} must not contain control characters")
    return value


def _check_bool(value: object, name: str) -> bool:
    if not isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a boolean")
    return bool(value)


def _check_int(value: object, name: str, low: int, high: int) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer in [{low}, {high}]")
    ival = int(value)
    if not low <= ival <= high:
        raise ValueError(f"{name} must be an integer in [{low}, {high}]")
    return ival


def _format_number(value: float) -> str:
    if float(value).is_integer() and abs(value) < 1e15:
        return str(int(value))
    return format(float(value), ".15g")


def _default_subgroup_colors(count: int) -> tuple[str, ...]:
    return tuple(
        _DEFAULT_SUBGROUP_PALETTE[idx % len(_DEFAULT_SUBGROUP_PALETTE)] for idx in range(count)
    )


@dataclass(frozen=True)
class BaCISGraphParameters:
    """Graph parameter block from ``BaCIS_InputTemplate.csv``."""

    auto_generated: bool = True
    subgroup_colors: tuple[str, ...] = ("brown", "red", "orange", "blue", "green")
    cluster_colors: tuple[str, str] = ("magenta", "dodgerblue")
    prior_color: str = "darkgray"
    y_max: float = 22.0

    def __post_init__(self) -> None:
        auto = _check_bool(self.auto_generated, "auto_generated")
        if isinstance(self.subgroup_colors, str) or not isinstance(self.subgroup_colors, Sequence):
            raise ValueError("subgroup_colors must be a sequence of color strings")
        subgroup = tuple(_check_text(c, "subgroup color", max_len=64) for c in self.subgroup_colors)
        if not 1 <= len(subgroup) <= 100:
            raise ValueError("subgroup_colors must contain 1..100 color names")
        if isinstance(self.cluster_colors, str) or not isinstance(self.cluster_colors, Sequence):
            raise ValueError("cluster_colors must contain two color strings")
        clusters = tuple(_check_text(c, "cluster color", max_len=64) for c in self.cluster_colors)
        if len(clusters) != 2:
            raise ValueError("cluster_colors must contain exactly two color names")
        prior = _check_text(self.prior_color, "prior_color", max_len=64)
        ymax = scalar(self.y_max, "y_max")
        if not 0 < ymax <= 1e6:
            raise ValueError("y_max must lie in (0, 1e6]")
        object.__setattr__(self, "auto_generated", auto)
        object.__setattr__(self, "subgroup_colors", subgroup)
        object.__setattr__(self, "cluster_colors", (clusters[0], clusters[1]))
        object.__setattr__(self, "prior_color", prior)
        object.__setattr__(self, "y_max", ymax)

    @property
    def matplotlib_subgroup_colors(self) -> tuple[str, ...]:
        """Subgroup colors translated for Matplotlib."""
        return tuple(translate_r_color(c) for c in self.subgroup_colors)

    @property
    def matplotlib_cluster_colors(self) -> tuple[str, str]:
        """Low/high cluster colors translated for Matplotlib."""
        return (
            translate_r_color(self.cluster_colors[0]),
            translate_r_color(self.cluster_colors[1]),
        )

    @property
    def matplotlib_prior_color(self) -> str:
        """Prior overlay color translated for Matplotlib."""
        return translate_r_color(self.prior_color)


@dataclass(frozen=True)
class BaCISInputTemplate:
    """Validated representation of a native ``BaCIS_InputTemplate.csv`` file.

    Preserves native fields verbatim—including ``tau1=None`` (``NA``) and
    ``tauc=None`` (``NA``) when automatic, app hyperprior defaults
    ``alpha=50, beta=10``, and ``native_mc_num`` separate from Python MCMC
    sampling controls.
    """

    responses: tuple[int, ...]
    sample_sizes: tuple[int, ...]
    trial_name: str = ""
    template_version: str = _DEFAULT_TEMPLATE_VERSION
    manual_tau1: bool = False
    tau1: float | None = None
    tau2: float = 0.001
    phi_low: float = 0.1
    phi_high: float = 0.3
    tau4: float = 0.1
    alpha: float = 50.0
    beta: float = 10.0
    manual_tauc: bool = False
    tauc: float | None = None
    efficacy_cutoff: float = 0.92
    native_mc_num: int = 1000
    seed: int | None = 1234
    graph: BaCISGraphParameters | None = None

    def __post_init__(self) -> None:
        if isinstance(self.responses, (str, bytes)) or not isinstance(self.responses, Sequence):
            raise ValueError("responses must be a sequence of 1..100 integers")
        if isinstance(self.sample_sizes, (str, bytes)) or not isinstance(
            self.sample_sizes, Sequence
        ):
            raise ValueError("sample_sizes must be a sequence of 1..100 integers")
        if len(self.responses) != len(self.sample_sizes) or not 1 <= len(self.responses) <= 100:
            raise ValueError("responses and sample_sizes must have matching length in 1..100")
        resp = tuple(_check_int(v, "response", 0, 10_000) for v in self.responses)
        sizes = tuple(_check_int(v, "sample_size", 1, 10_000) for v in self.sample_sizes)
        if any(y > n for y, n in zip(resp, sizes, strict=True)):
            raise ValueError("each response count must not exceed its sample size")

        name = _check_text(self.trial_name, "trial_name", allow_empty=True, max_len=200)
        version = _check_text(self.template_version, "template_version", max_len=40)
        man_tau1 = _check_bool(self.manual_tau1, "manual_tau1")
        if man_tau1:
            if self.tau1 is None:
                raise ValueError("tau1 must be provided when manual_tau1 is True")
            tau1_scalar = scalar(self.tau1, "tau1")
            if not 1e-6 <= tau1_scalar <= 1e6:
                raise ValueError("tau1 must lie in [1e-6, 1e6]")
            tau1_val: float | None = tau1_scalar
        else:
            if self.tau1 is not None:
                raise ValueError("tau1 must be None (NA) when manual_tau1 is False")
            tau1_val = None

        tau2_val = scalar(self.tau2, "tau2")
        if not 0 < tau2_val <= 1e12:
            raise ValueError("tau2 must lie in (0, 1e12]")
        low = scalar(self.phi_low, "phi_low")
        high = scalar(self.phi_high, "phi_high")
        if not (0 < low < high < 1):
            raise ValueError("phi_low and phi_high must satisfy 0 < phi_low < phi_high < 1")
        tau4_val = scalar(self.tau4, "tau4")
        alpha_val = scalar(self.alpha, "alpha")
        beta_val = scalar(self.beta, "beta")
        if min(tau4_val, alpha_val, beta_val) <= 0 or max(tau4_val, alpha_val, beta_val) > 1e12:
            raise ValueError("tau4, alpha, and beta must lie in (0, 1e12]")

        man_tauc = _check_bool(self.manual_tauc, "manual_tauc")
        if man_tauc:
            if self.tauc is None:
                raise ValueError("tauc must be provided when manual_tauc is True")
            tauc_scalar = scalar(self.tauc, "tauc")
            if not 0 < tauc_scalar < 1:
                raise ValueError("tauc must lie strictly between 0 and 1")
            tauc_val: float | None = tauc_scalar
        else:
            if self.tauc is not None:
                raise ValueError("tauc must be None (NA) when manual_tauc is False")
            tauc_val = None

        eff = scalar(self.efficacy_cutoff, "efficacy_cutoff")
        if not 0 < eff < 1:
            raise ValueError("efficacy_cutoff must lie strictly between 0 and 1")
        mc_num = _check_int(self.native_mc_num, "native_mc_num", 1, 1_000_000)
        seed_val = None if self.seed is None else _check_int(self.seed, "seed", 0, 2_147_483_647)

        if self.graph is None:
            graph_val = BaCISGraphParameters(subgroup_colors=_default_subgroup_colors(len(resp)))
        else:
            if not isinstance(self.graph, BaCISGraphParameters):
                raise TypeError("graph must be a BaCISGraphParameters instance")
            if len(self.graph.subgroup_colors) != len(resp):
                raise ValueError("graph.subgroup_colors length must match the number of subgroups")
            graph_val = self.graph

        object.__setattr__(self, "responses", resp)
        object.__setattr__(self, "sample_sizes", sizes)
        object.__setattr__(self, "trial_name", name)
        object.__setattr__(self, "template_version", version)
        object.__setattr__(self, "manual_tau1", man_tau1)
        object.__setattr__(self, "tau1", tau1_val)
        object.__setattr__(self, "tau2", tau2_val)
        object.__setattr__(self, "phi_low", low)
        object.__setattr__(self, "phi_high", high)
        object.__setattr__(self, "tau4", tau4_val)
        object.__setattr__(self, "alpha", alpha_val)
        object.__setattr__(self, "beta", beta_val)
        object.__setattr__(self, "manual_tauc", man_tauc)
        object.__setattr__(self, "tauc", tauc_val)
        object.__setattr__(self, "efficacy_cutoff", eff)
        object.__setattr__(self, "native_mc_num", mc_num)
        object.__setattr__(self, "seed", seed_val)
        object.__setattr__(self, "graph", graph_val)

    @property
    def num_subgroups(self) -> int:
        return len(self.responses)

    def to_csv(self) -> str:
        """Serialize in the native ``BaCIS_InputTemplate.csv`` row layout."""
        assert self.graph is not None
        buf = io.StringIO()

        def write_quoted(row: Sequence[str]) -> None:
            writer = csv.writer(buf, quoting=csv.QUOTE_ALL, lineterminator="\n")
            writer.writerow(row)

        def write_maybe_na(label: str, value: float | int | None) -> None:
            if value is None:
                # Match the native template's unquoted NA token.
                buf.write(f'"{label}",NA\n')
            else:
                write_quoted([label, _format_number(float(value))])

        write_quoted([f"{_TITLE_PREFIX}{self.template_version}"])
        buf.write("\n")
        write_quoted([_ROW_TRIAL_NAME, self.trial_name])
        write_quoted([_ROW_NUM_GROUPS, str(self.num_subgroups)])
        write_quoted([_ROW_RESPONSES, *(str(v) for v in self.responses)])
        write_quoted([_ROW_SAMPLE_SIZES, *(str(v) for v in self.sample_sizes)])
        write_quoted([_ROW_MANUAL_TAU1, "Yes" if self.manual_tau1 else "No"])
        write_maybe_na(_ROW_TAU1, self.tau1)
        write_quoted([_ROW_TAU2, _format_number(self.tau2)])
        write_quoted([_ROW_PHI1, _format_number(self.phi_low)])
        write_quoted([_ROW_PHI2, _format_number(self.phi_high)])
        write_quoted([_ROW_TAU4, _format_number(self.tau4)])
        write_quoted([_ROW_ALPHA, _format_number(self.alpha)])
        write_quoted([_ROW_BETA, _format_number(self.beta)])
        write_quoted([_ROW_MANUAL_TAUC, "Yes" if self.manual_tauc else "No"])
        write_maybe_na(_ROW_TAUC, self.tauc)
        write_quoted([_ROW_FINAL_CUTOFF, _format_number(self.efficacy_cutoff)])
        write_quoted([_ROW_MCNUM, str(self.native_mc_num)])
        write_maybe_na(_ROW_SEED, self.seed)
        write_quoted([_ROW_AUTO_GRAPH, "TRUE" if self.graph.auto_generated else "FALSE"])
        write_quoted([_ROW_GROUP_COLORS, *self.graph.subgroup_colors])
        write_quoted([_ROW_CLUSTER_COLORS, *self.graph.cluster_colors])
        write_quoted([_ROW_PRIOR_COLOR, self.graph.prior_color])
        write_quoted([_ROW_YMAX, _format_number(self.graph.y_max)])
        return buf.getvalue()

    def write_csv(self, path: str | Path) -> None:
        """Write a UTF-8 native ``BaCIS_InputTemplate.csv`` file."""
        Path(path).write_text(self.to_csv(), encoding="utf-8")

    @classmethod
    def from_csv(cls, text: str) -> BaCISInputTemplate:
        """Parse and strictly validate a ``BaCIS_InputTemplate.csv`` string."""
        if not isinstance(text, str) or len(text.encode("utf-8")) > _MAX_CSV_BYTES:
            raise ValueError("CSV text exceeds size limit or is not a string")
        rows = list(csv.reader(io.StringIO(text.lstrip("\ufeff"))))
        nonempty = [row for row in rows if any(cell.strip() for cell in row)]
        if not nonempty:
            raise ValueError("BaCIS input template CSV is empty")

        header = nonempty[0]
        if len(header) != 1 or not header[0].startswith(_TITLE_PREFIX):
            raise ValueError("missing or invalid BaCIS input template title header")
        version = header[0][len(_TITLE_PREFIX) :].strip()
        if not version:
            raise ValueError("missing BaCIS input template version in title header")

        parsed: dict[str, list[str]] = {}
        for row in nonempty[1:]:
            label = row[0]
            if label in parsed:
                raise ValueError(f"duplicate BaCIS template row: {label!r}")
            if label not in _REQUIRED_LABELS:
                raise ValueError(f"unrecognized BaCIS template row: {label!r}")
            parsed[label] = row[1:]

        missing = [label for label in _REQUIRED_LABELS if label not in parsed]
        if missing:
            raise ValueError(f"missing required BaCIS template rows: {', '.join(missing)}")

        def single(label: str) -> str:
            values = parsed[label]
            if len(values) != 1:
                raise ValueError(f"row {label!r} must contain exactly one value")
            return values[0].strip()

        def parse_yes_no(label: str) -> bool:
            raw = single(label)
            if raw == "Yes":
                return True
            if raw == "No":
                return False
            raise ValueError(f"row {label!r} must be 'Yes' or 'No', got {raw!r}")

        def parse_r_bool(label: str) -> bool:
            raw = single(label)
            if raw == "TRUE":
                return True
            if raw == "FALSE":
                return False
            raise ValueError(f"row {label!r} must be 'TRUE' or 'FALSE', got {raw!r}")

        def parse_float(label: str) -> float:
            raw = single(label)
            try:
                return float(raw)
            except ValueError as exc:
                raise ValueError(f"row {label!r} requires a numeric value, got {raw!r}") from exc

        def parse_optional_float(label: str) -> float | None:
            raw = single(label)
            if raw.upper() == "NA":
                return None
            try:
                return float(raw)
            except ValueError as exc:
                raise ValueError(
                    f"row {label!r} requires a numeric value or NA, got {raw!r}"
                ) from exc

        def parse_int_token(raw: str, label: str) -> int:
            cleaned = raw.strip()
            try:
                fval = float(cleaned)
            except ValueError as exc:
                raise ValueError(f"row {label!r} requires integer values, got {raw!r}") from exc
            if not np.isfinite(fval) or fval != np.floor(fval):
                raise ValueError(f"row {label!r} requires integer values, got {raw!r}")
            return int(fval)

        num_groups = parse_int_token(single(_ROW_NUM_GROUPS), _ROW_NUM_GROUPS)
        responses = tuple(parse_int_token(v, _ROW_RESPONSES) for v in parsed[_ROW_RESPONSES])
        sample_sizes = tuple(
            parse_int_token(v, _ROW_SAMPLE_SIZES) for v in parsed[_ROW_SAMPLE_SIZES]
        )
        if len(responses) != num_groups or len(sample_sizes) != num_groups:
            raise ValueError(
                "response and sample-size counts must match 'Number of subgroups in the trial'"
            )

        seed_raw = single(_ROW_SEED)
        seed_val = None if seed_raw.upper() == "NA" else parse_int_token(seed_raw, _ROW_SEED)

        group_colors = tuple(c.strip() for c in parsed[_ROW_GROUP_COLORS])
        if len(group_colors) != num_groups:
            raise ValueError("subgroup color count must match 'Number of subgroups in the trial'")
        cluster_colors_raw = tuple(c.strip() for c in parsed[_ROW_CLUSTER_COLORS])
        if len(cluster_colors_raw) != 2:
            raise ValueError("cluster colors row must contain exactly two colors")

        graph = BaCISGraphParameters(
            auto_generated=parse_r_bool(_ROW_AUTO_GRAPH),
            subgroup_colors=group_colors,
            cluster_colors=(cluster_colors_raw[0], cluster_colors_raw[1]),
            prior_color=single(_ROW_PRIOR_COLOR),
            y_max=parse_float(_ROW_YMAX),
        )
        return cls(
            responses=responses,
            sample_sizes=sample_sizes,
            trial_name=parsed[_ROW_TRIAL_NAME][0] if len(parsed[_ROW_TRIAL_NAME]) == 1 else "",
            template_version=version,
            manual_tau1=parse_yes_no(_ROW_MANUAL_TAU1),
            tau1=parse_optional_float(_ROW_TAU1),
            tau2=parse_float(_ROW_TAU2),
            phi_low=parse_float(_ROW_PHI1),
            phi_high=parse_float(_ROW_PHI2),
            tau4=parse_float(_ROW_TAU4),
            alpha=parse_float(_ROW_ALPHA),
            beta=parse_float(_ROW_BETA),
            manual_tauc=parse_yes_no(_ROW_MANUAL_TAUC),
            tauc=parse_optional_float(_ROW_TAUC),
            efficacy_cutoff=parse_float(_ROW_FINAL_CUTOFF),
            native_mc_num=parse_int_token(single(_ROW_MCNUM), _ROW_MCNUM),
            seed=seed_val,
            graph=graph,
        )

    def to_dict(self) -> dict[str, Any]:
        assert self.graph is not None
        return {
            "trial_name": self.trial_name,
            "template_version": self.template_version,
            "responses": list(self.responses),
            "sample_sizes": list(self.sample_sizes),
            "manual_tau1": self.manual_tau1,
            "tau1": self.tau1,
            "tau2": self.tau2,
            "phi_low": self.phi_low,
            "phi_high": self.phi_high,
            "tau4": self.tau4,
            "alpha": self.alpha,
            "beta": self.beta,
            "manual_tauc": self.manual_tauc,
            "tauc": self.tauc,
            "efficacy_cutoff": self.efficacy_cutoff,
            "native_mc_num": self.native_mc_num,
            "seed": self.seed,
            "graph": {
                "auto_generated": self.graph.auto_generated,
                "subgroup_colors": list(self.graph.subgroup_colors),
                "cluster_colors": list(self.graph.cluster_colors),
                "prior_color": self.graph.prior_color,
                "y_max": self.graph.y_max,
            },
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, allow_nan=False) + "\n"

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> BaCISInputTemplate:
        if not isinstance(payload, Mapping):
            raise ValueError("template payload must be a mapping")
        graph_raw = payload.get("graph")
        graph: BaCISGraphParameters | None = None
        if graph_raw is not None:
            if not isinstance(graph_raw, Mapping):
                raise ValueError("graph payload must be a mapping")
            cluster_colors = graph_raw["cluster_colors"]
            if len(cluster_colors) != 2:
                raise ValueError("cluster_colors must contain two entries")
            graph = BaCISGraphParameters(
                auto_generated=graph_raw.get("auto_generated", True),
                subgroup_colors=tuple(graph_raw["subgroup_colors"]),
                cluster_colors=(cluster_colors[0], cluster_colors[1]),
                prior_color=graph_raw.get("prior_color", "darkgray"),
                y_max=graph_raw.get("y_max", 22.0),
            )
        return cls(
            responses=tuple(payload["responses"]),
            sample_sizes=tuple(payload["sample_sizes"]),
            trial_name=payload.get("trial_name", ""),
            template_version=payload.get("template_version", _DEFAULT_TEMPLATE_VERSION),
            manual_tau1=payload.get("manual_tau1", False),
            tau1=payload.get("tau1"),
            tau2=payload.get("tau2", 0.001),
            phi_low=payload.get("phi_low", 0.1),
            phi_high=payload.get("phi_high", 0.3),
            tau4=payload.get("tau4", 0.1),
            alpha=payload.get("alpha", 50.0),
            beta=payload.get("beta", 10.0),
            manual_tauc=payload.get("manual_tauc", False),
            tauc=payload.get("tauc"),
            efficacy_cutoff=payload.get("efficacy_cutoff", 0.92),
            native_mc_num=payload.get("native_mc_num", 1000),
            seed=payload.get("seed", 1234),
            graph=graph,
        )

    @classmethod
    def from_json(cls, text: str) -> BaCISInputTemplate:
        if not isinstance(text, str) or len(text.encode("utf-8")) > _MAX_JSON_BYTES:
            raise ValueError("JSON text exceeds size limit or is not a string")
        payload = json.loads(text)
        if not isinstance(payload, dict):
            raise ValueError("BaCISInputTemplate JSON must be an object")
        return cls.from_dict(payload)


def read_bacis_input_template(source: str | Path) -> BaCISInputTemplate:
    """Read a ``BaCIS_InputTemplate.csv`` file or its archived ``.zip`` bundle."""
    path = Path(source)
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path, "r") as archive:
            csv_members = [
                info
                for info in archive.infolist()
                if not info.is_dir() and info.filename.lower().endswith(".csv")
            ]
            if len(csv_members) != 1:
                raise ValueError("BaCIS ZIP archive must contain exactly one CSV file")
            member = csv_members[0]
            if member.file_size > _MAX_CSV_BYTES:
                raise ValueError("BaCIS CSV inside ZIP exceeds size limit")
            text = archive.read(member).decode("utf-8")
        return BaCISInputTemplate.from_csv(text)
    raw = path.read_bytes()
    if len(raw) > _MAX_CSV_BYTES:
        raise ValueError("BaCIS CSV file exceeds size limit")
    return BaCISInputTemplate.from_csv(raw.decode("utf-8"))


def write_bacis_input_template(template: BaCISInputTemplate, path: str | Path) -> None:
    """Write a ``BaCISInputTemplate`` to a UTF-8 CSV file."""
    if not isinstance(template, BaCISInputTemplate):
        raise TypeError("template must be a BaCISInputTemplate")
    template.write_csv(path)


@dataclass(frozen=True)
class BaCISStudy:
    """Immutable executed BaCIS study with JSON, CSV, and HTML report export.

    Explicitly separates the native template's ``native_mc_num`` metadata from
    this package's multi-chain Python sampler parameters (``draws``,
    ``warmup``, ``chains``, ``seed``) and ``adaptive_weighting`` convention.
    """

    template: BaCISInputTemplate
    adaptive_weighting: Literal["subgroup", "patient"]
    draws: int
    warmup: int
    chains: int
    seed: int | None
    include_dic: bool
    trial: BaCISOneTrialResult
    dic: BaCISClassificationDIC | None

    def revise(
        self,
        *,
        template_changes: Mapping[str, Any] | None = None,
        adaptive_weighting: Literal["subgroup", "patient"] | None = None,
        draws: int | None = None,
        warmup: int | None = None,
        chains: int | None = None,
        seed: int | None = None,
        include_dic: bool | None = None,
    ) -> BaCISStudy:
        """Return a newly executed study with updated template or sampler controls."""
        updated_template = (
            replace(self.template, **dict(template_changes)) if template_changes else self.template
        )
        return run_bacis_study(
            updated_template,
            adaptive_weighting=(
                self.adaptive_weighting if adaptive_weighting is None else adaptive_weighting
            ),
            draws=self.draws if draws is None else draws,
            warmup=self.warmup if warmup is None else warmup,
            chains=self.chains if chains is None else chains,
            seed=self.seed if seed is None else seed,
            include_dic=self.include_dic if include_dic is None else include_dic,
        )

    def summary_csv(self, *, rounded: bool = False) -> str:
        """Return the ten-row BaCIS one-trial summary table as CSV."""
        matrix = self.trial.report_values if rounded else self.trial.values
        buf = io.StringIO()
        writer = csv.writer(buf, lineterminator="\n")
        writer.writerow(["Metric", *(f"Arm {i + 1}" for i in range(self.template.num_subgroups))])
        for label, row in zip(self.trial.row_labels, matrix, strict=True):
            writer.writerow([label, *(format(float(v), ".3f" if rounded else ".15g") for v in row)])
        return buf.getvalue()

    def write_summary_csv(self, path: str | Path, *, rounded: bool = False) -> None:
        """Write the ten-row BaCIS one-trial summary table as UTF-8 CSV."""
        Path(path).write_text(self.summary_csv(rounded=rounded), encoding="utf-8")

    def to_dict(self) -> dict[str, Any]:
        fit = self.trial.fit
        ess = self.trial.equivalent_sample_size
        summary = fit.summary
        result: dict[str, Any] = {
            "schema": "mdanderson_stats.bacis_study.v1",
            "specification": {
                "template": self.template.to_dict(),
                "python_execution": {
                    "adaptive_weighting": self.adaptive_weighting,
                    "draws": self.draws,
                    "warmup": self.warmup,
                    "chains": self.chains,
                    "seed": self.seed,
                    "include_dic": self.include_dic,
                },
            },
            "results": {
                "row_labels": list(self.trial.row_labels),
                "values": self.trial.values.tolist(),
                "report_values": self.trial.report_values.tolist(),
                "classification": {
                    "cutoff": float(fit.classification.cutoff),
                    "precision": float(fit.classification.precision),
                    "high_probability": fit.classification.high_probability.tolist(),
                    "low_probability": fit.classification.low_probability.tolist(),
                    "cluster": fit.classification.cluster.tolist(),
                    "quadrature_error": fit.classification.quadrature_error.tolist(),
                },
                "borrowing": {
                    "posterior_mean": fit.posterior_mean.tolist(),
                    "posterior_sd": fit.posterior_sd.tolist(),
                    "efficacy_probability": fit.efficacy_probability.tolist(),
                    "high_response_probability": fit.high_response_probability.tolist(),
                    "efficacious": fit.efficacious.tolist(),
                    "split_rhat": [
                        None if not np.isfinite(v) else float(v) for v in summary.split_rhat
                    ],
                    "batch_mean_mcse": [
                        None if not np.isfinite(v) else float(v) for v in summary.batch_mean_mcse
                    ],
                },
                "equivalent_sample_size": {
                    "equivalent_sample_size": ess.equivalent_sample_size.tolist(),
                    "posterior_variance": ess.posterior_variance.tolist(),
                    "relative_variance_residual": ess.relative_variance_residual.tolist(),
                    "candidate_roots": [roots.tolist() for roots in ess.candidate_roots],
                },
                "dic": None
                if self.dic is None
                else {
                    "total_dic": float(self.dic.total_dic),
                    "dic": self.dic.dic.tolist(),
                    "mean_deviance": self.dic.mean_deviance.tolist(),
                    "penalty": self.dic.penalty.tolist(),
                },
            },
        }
        return result

    def to_json(self) -> str:
        """Serialize the study specification and numerical summary to JSON."""
        return json.dumps(self.to_dict(), indent=2, allow_nan=False) + "\n"

    def write_json(self, path: str | Path) -> None:
        """Write the study JSON to disk."""
        Path(path).write_text(self.to_json(), encoding="utf-8")

    @classmethod
    def from_json(cls, text: str) -> BaCISStudy:
        """Reconstruct and re-execute a ``BaCISStudy`` from its saved JSON."""
        if not isinstance(text, str) or len(text.encode("utf-8")) > _MAX_JSON_BYTES:
            raise ValueError("JSON text exceeds size limit or is not a string")
        payload = json.loads(text)
        if (
            not isinstance(payload, dict)
            or payload.get("schema") != "mdanderson_stats.bacis_study.v1"
        ):
            raise ValueError("unsupported BaCISStudy JSON schema")
        spec = payload.get("specification")
        if not isinstance(spec, dict):
            raise ValueError("BaCISStudy JSON missing specification block")
        template = BaCISInputTemplate.from_dict(spec["template"])
        exec_cfg = spec.get("python_execution")
        if not isinstance(exec_cfg, dict):
            raise ValueError("BaCISStudy JSON missing python_execution block")
        return run_bacis_study(
            template,
            adaptive_weighting=exec_cfg["adaptive_weighting"],
            draws=exec_cfg["draws"],
            warmup=exec_cfg["warmup"],
            chains=exec_cfg["chains"],
            seed=exec_cfg["seed"],
            include_dic=exec_cfg.get("include_dic", True),
        )

    def to_html(self) -> str:
        """Render a self-contained, escaped HTML summary report."""
        t = self.template
        fit = self.trial.fit
        title = t.trial_name or "BaCIS Study Report"
        groups = t.num_subgroups
        arm_headers = "".join(f"<th>Arm {i + 1}</th>" for i in range(groups))

        trial_rows = []
        for label, row in zip(self.trial.row_labels, self.trial.report_values, strict=True):
            cells = "".join(f"<td>{float(v):.3f}</td>" for v in row)
            trial_rows.append(f"<tr><th>{escape(label)}</th>{cells}</tr>")

        diag_rows = []
        for i in range(groups):
            rhat = fit.summary.split_rhat[i]
            mcse = fit.summary.batch_mean_mcse[i]
            rhat_text = "NA" if not np.isfinite(rhat) else f"{float(rhat):.4f}"
            mcse_text = "NA" if not np.isfinite(mcse) else f"{float(mcse):.6g}"
            diag_rows.append(
                f"<tr><td>Arm {i + 1}</td><td>{int(fit.classification.cluster[i])}</td>"
                f"<td>{rhat_text}</td><td>{mcse_text}</td>"
                f"<td>{float(self.trial.equivalent_sample_size.relative_variance_residual[i]):.3e}</td></tr>"
            )

        dic_section = ""
        if self.dic is not None:
            dic_rows = "".join(
                f"<tr><td>Arm {i + 1}</td><td>{float(self.dic.mean_deviance[i]):.4f}</td>"
                f"<td>{float(self.dic.penalty[i]):.4f}</td><td>{float(self.dic.dic[i]):.4f}</td></tr>"
                for i in range(groups)
            )
            dic_section = (
                "<h2>Stage-1 Classification Model DIC</h2>"
                f"<p>Total DIC: <strong>{float(self.dic.total_dic):.4f}</strong></p>"
                "<table><thead><tr><th>Subgroup</th><th>Mean Deviance</th>"
                f"<th>Penalty (pD)</th><th>DIC</th></tr></thead><tbody>{dic_rows}</tbody></table>"
            )

        tau1_label = (
            f"{t.tau1:.6g} (manual)"
            if t.manual_tau1 and t.tau1 is not None
            else f"NA (auto -> {float(fit.classification.precision):.6g})"
        )
        tauc_label = (
            f"{t.tauc:.6g} (manual)"
            if t.manual_tauc and t.tauc is not None
            else (
                f"NA (auto/{escape(self.adaptive_weighting)} -> "
                f"{float(fit.classification.cutoff):.6g})"
            )
        )

        return (
            "<!DOCTYPE html>\n"
            '<html lang="en"><head><meta charset="utf-8">'
            f"<title>{escape(title)}</title>"
            "<style>body{font-family:system-ui,sans-serif;max-width:960px;"
            "margin:2rem auto;padding:0 1rem;}"
            "table{border-collapse:collapse;width:100%;margin:1rem 0;}"
            "th,td{border:1px solid #ccc;padding:0.4rem 0.6rem;text-align:right;}"
            "th:first-child,td:first-child{text-align:left;}"
            ".note{background:#f6f8fa;border-left:4px solid #0969da;"
            "padding:0.75rem 1rem;margin:1rem 0;}"
            "</style></head><body>"
            f"<h1>{escape(title)}</h1>"
            '<div class="note"><strong>Methodological Note:</strong> '
            f"Native template version {escape(t.template_version)} specifies "
            f"<code>MCNum={t.native_mc_num}</code>; this Python execution ran "
            f"<code>chains={self.chains}</code>, <code>draws={self.draws}</code>, "
            f"<code>warmup={self.warmup}</code>, <code>seed={escape(str(self.seed))}</code>, "
            f"and <code>adaptive_weighting={escape(self.adaptive_weighting)}</code>. "
            "Native JAGS random streams and paper/app discrepancies are not conflated.</div>"
            "<h2>Model Configuration</h2>"
            "<table><tbody>"
            f"<tr><th>Subgroups</th><td>{groups}</td></tr>"
            f"<tr><th>Cluster centers (phi_low, phi_high)</th>"
            f"<td>{t.phi_low:.6g}, {t.phi_high:.6g}</td></tr>"
            f"<tr><th>Classification precision (tau1)</th><td>{tau1_label}</td></tr>"
            f"<tr><th>Latent prior precision (tau2)</th><td>{t.tau2:.6g}</td></tr>"
            f"<tr><th>Classification cutoff (tauc)</th><td>{tauc_label}</td></tr>"
            f"<tr><th>Borrowing hyperpriors (tau4, alpha, beta)</th>"
            f"<td>{t.tau4:.6g}, {t.alpha:.6g}, {t.beta:.6g}</td></tr>"
            f"<tr><th>Efficacy cutoff</th><td>{t.efficacy_cutoff:.6g}</td></tr>"
            "</tbody></table>"
            "<h2>One-Trial Summary Table (Rounded to 3 Decimals)</h2>"
            f"<table><thead><tr><th>Metric</th>{arm_headers}</tr></thead>"
            f"<tbody>{''.join(trial_rows)}</tbody></table>"
            "<h2>Sampler and ESS Diagnostics</h2>"
            "<table><thead><tr><th>Subgroup</th><th>Cluster</th><th>Split R-hat</th>"
            f"<th>Batch-Mean MCSE</th><th>ESS Variance Residual</th></tr></thead>"
            f"<tbody>{''.join(diag_rows)}</tbody></table>"
            f"{dic_section}"
            "</body></html>\n"
        )

    def write_html(self, path: str | Path) -> None:
        """Write the escaped HTML report to disk."""
        Path(path).write_text(self.to_html(), encoding="utf-8")


def run_bacis_study(
    template: BaCISInputTemplate,
    *,
    adaptive_weighting: Literal["subgroup", "patient"] = "subgroup",
    draws: int = 2000,
    warmup: int = 1000,
    chains: int = 2,
    seed: int | None = None,
    include_dic: bool = True,
) -> BaCISStudy:
    """Execute a ``BaCISInputTemplate`` using explicit Python sampler controls.

    ``template.native_mc_num`` is retained as template metadata and never
    reinterpreted as ``draws`` or ``warmup``. When ``seed`` is ``None``,
    ``template.seed`` is used if present.
    """
    if not isinstance(template, BaCISInputTemplate):
        raise TypeError("template must be a BaCISInputTemplate")
    if adaptive_weighting not in ("subgroup", "patient"):
        raise ValueError("adaptive_weighting must be 'subgroup' or 'patient'")
    dic_flag = _check_bool(include_dic, "include_dic")
    effective_seed = template.seed if seed is None else _check_int(seed, "seed", 0, 2_147_483_647)

    trial = bacis_one_trial(
        template.responses,
        template.sample_sizes,
        phi_low=template.phi_low,
        phi_high=template.phi_high,
        classification_precision=template.tau1 if template.manual_tau1 else None,
        classification_cutoff=template.tauc if template.manual_tauc else None,
        adaptive_weighting=adaptive_weighting,
        mean_precision=template.tau4,
        precision_shape=template.alpha,
        precision_rate=template.beta,
        efficacy_cutoff=template.efficacy_cutoff,
        draws=draws,
        warmup=warmup,
        chains=chains,
        seed=effective_seed,
    )
    dic_result = (
        bacis_classification_dic(
            template.responses,
            template.sample_sizes,
            phi_low=template.phi_low,
            phi_high=template.phi_high,
            classification_precision=template.tau1 if template.manual_tau1 else None,
        )
        if dic_flag
        else None
    )
    return BaCISStudy(
        template=template,
        adaptive_weighting=adaptive_weighting,
        draws=int(draws),
        warmup=int(warmup),
        chains=int(chains),
        seed=effective_seed,
        include_dic=dic_flag,
        trial=trial,
        dic=dic_result,
    )
