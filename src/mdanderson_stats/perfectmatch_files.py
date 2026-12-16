"""PerfectMatch v2.1 file parsers, text CEL reader, and verified .pdn / PDNN.log workflow.

File formats and quality-control definitions are recovered from the official
PerfectMatch 2.1 distribution (``Help.pdf``, bundled ``Data/`` reference files,
and ``PerfectMatch.exe``). This module reads/writes native parameter files
(``PDNN-energy-parameter_*.txt``), Affymetrix ``*_probe_tab`` sequence tables,
``Gene-info-*.txt`` annotations, Affymetrix version-3 text ``.CEL`` files, and
``.pdn`` / ``PDNN.log`` outputs.
"""

from __future__ import annotations

import math
import os
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ._validation import FloatArray, count, finite, scalar
from .beta_binomial import _owned
from .pdnn import pdnn_binding_energy
from .pdnn_fit import PDNNParameters

_DINUCLEOTIDES: tuple[str, ...] = (
    "aa",
    "ac",
    "ag",
    "at",
    "ca",
    "cc",
    "cg",
    "ct",
    "ga",
    "gc",
    "gg",
    "gt",
    "ta",
    "tc",
    "tg",
    "tt",
)
_VALID_BASES = frozenset("ACGT")
_DEFAULT_MAX_PROBES = 1_000_000
_DEFAULT_MAX_GENE_ROWS = 500_000
_DEFAULT_MAX_CEL_CELLS = 4_000_000


def _frozen_int(values: ArrayLike) -> NDArray[np.int64]:
    result = np.array(values, dtype=np.int64, copy=True)
    result.setflags(write=False)
    return result


def _write_atomic(path: str | Path, content: str) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary: str | None = None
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
            temporary = stream.name
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, destination)
    except BaseException:
        if temporary is not None:
            try:
                os.unlink(temporary)
            except FileNotFoundError:
                pass
        raise
    return destination


@dataclass(frozen=True)
class PDNNEnergyFile:
    """82-parameter PerfectMatch energy file (``PDNN-energy-parameter_*.txt``).

    Layout matches ``PDNN::read_energy`` in PerfectMatch 2.1:
    16 specific dinucleotide stacking energies (``aa``..``tt``, row-major A,C,G,T),
    16 nonspecific stacking energies, 24 specific position weights (0..23),
    24 nonspecific position weights (0..23), ``log_nonspecific_amount`` (``ln(N*)``),
    and ``log_background`` (``ln(B)``).
    """

    specific_stacking: FloatArray
    nonspecific_stacking: FloatArray
    specific_weights: FloatArray
    nonspecific_weights: FloatArray
    log_nonspecific_amount: float
    log_background: float

    def __post_init__(self) -> None:
        for name, shape in (
            ("specific_stacking", (4, 4)),
            ("nonspecific_stacking", (4, 4)),
            ("specific_weights", (24,)),
            ("nonspecific_weights", (24,)),
        ):
            arr = finite(getattr(self, name), name)
            if arr.shape != shape:
                raise ValueError(f"{name} must have shape {shape}")
            object.__setattr__(self, name, _owned(arr))
        for name in ("log_nonspecific_amount", "log_background"):
            object.__setattr__(self, name, scalar(getattr(self, name), name))

    @property
    def nonspecific_amount(self) -> float:
        """Cross-hybridization constant ``N* = exp(log_nonspecific_amount)``."""
        return float(math.exp(self.log_nonspecific_amount))

    @property
    def background(self) -> float:
        """Uniform background ``B = exp(log_background)``."""
        return float(math.exp(self.log_background))

    def to_pdnn_parameters(self, log_expression: ArrayLike) -> PDNNParameters:
        """Build a :class:`PDNNParameters` instance using these energy parameters."""
        return PDNNParameters(
            specific_stacking=self.specific_stacking,
            nonspecific_stacking=self.nonspecific_stacking,
            specific_weights=self.specific_weights,
            nonspecific_weights=self.nonspecific_weights,
            log_expression=finite(log_expression, "log_expression"),
            log_nonspecific_amount=self.log_nonspecific_amount,
            log_background=self.log_background,
        )


def parse_pdnn_energy_parameters(text: str) -> PDNNEnergyFile:
    """Parse a PerfectMatch ``PDNN-energy-parameter_*.txt`` document."""
    if not isinstance(text, str):
        raise ValueError("energy parameter content must be a string")
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines or not lines[0].lower().startswith("base"):
        raise ValueError("energy parameter file must start with a 'base' header line")
    data_lines = lines[1:]
    if len(data_lines) < 82:
        raise ValueError(
            f"unexpected end of energy parameter file: got {len(data_lines)} values, expected 82"
        )
    if len(data_lines) > 82:
        raise ValueError(
            f"energy parameter file contains {len(data_lines)} data lines; expected 82"
        )

    values = np.empty(82, dtype=np.float64)
    for idx in range(32):
        parts = data_lines[idx].split()
        if len(parts) != 2:
            raise ValueError(f"invalid stacking-energy line {idx + 2}: {data_lines[idx]!r}")
        expected_dinuc = _DINUCLEOTIDES[idx % 16]
        if parts[0].lower() != expected_dinuc:
            raise ValueError(
                f"expected dinucleotide {expected_dinuc!r} at line {idx + 2}, got {parts[0]!r}"
            )
        try:
            values[idx] = float(parts[1])
        except ValueError as exc:
            raise ValueError(f"invalid float on line {idx + 2}: {parts[1]!r}") from exc

    for idx in range(32, 80):
        parts = data_lines[idx].split()
        if len(parts) != 2:
            raise ValueError(f"invalid position-weight line {idx + 2}: {data_lines[idx]!r}")
        expected_pos = (idx - 32) % 24
        try:
            pos = int(parts[0])
            weight = float(parts[1])
        except ValueError as exc:
            raise ValueError(f"invalid position-weight entry on line {idx + 2}") from exc
        if pos != expected_pos:
            raise ValueError(f"expected position {expected_pos} at line {idx + 2}, got {pos}")
        values[idx] = weight

    for idx in (80, 81):
        parts = data_lines[idx].split()
        if len(parts) != 1:
            raise ValueError(f"expected single scalar parameter on line {idx + 2}")
        try:
            values[idx] = float(parts[0])
        except ValueError as exc:
            raise ValueError(f"invalid scalar parameter on line {idx + 2}: {parts[0]!r}") from exc

    if not np.all(np.isfinite(values)):
        raise ValueError("energy parameters must all be finite")

    return PDNNEnergyFile(
        specific_stacking=values[:16].reshape(4, 4),
        nonspecific_stacking=values[16:32].reshape(4, 4),
        specific_weights=values[32:56],
        nonspecific_weights=values[56:80],
        log_nonspecific_amount=float(values[80]),
        log_background=float(values[81]),
    )


def read_pdnn_energy_parameters(path: str | Path) -> PDNNEnergyFile:
    """Read a PerfectMatch ``PDNN-energy-parameter_*.txt`` file from disk."""
    content = Path(path).read_text(encoding="utf-8", errors="strict")
    return parse_pdnn_energy_parameters(content)


def format_pdnn_energy_parameters(parameters: PDNNEnergyFile) -> str:
    """Format a :class:`PDNNEnergyFile` in native PerfectMatch 82-line text format."""
    if not isinstance(parameters, PDNNEnergyFile):
        raise ValueError("parameters must be a PDNNEnergyFile")
    lines = ["base\tenergy"]
    for block in (parameters.specific_stacking.ravel(), parameters.nonspecific_stacking.ravel()):
        for dinuc, val in zip(_DINUCLEOTIDES, block, strict=True):
            lines.append(f"{dinuc}\t{float(val):.6f}")
    for weights in (parameters.specific_weights, parameters.nonspecific_weights):
        for pos, val in enumerate(weights):
            lines.append(f"{pos}\t{float(val):.6f}")
    lines.append(f" {parameters.log_nonspecific_amount:.6f}")
    lines.append(f" {parameters.log_background:.6f}")
    return "\n".join(lines) + "\n"


def write_pdnn_energy_parameters(parameters: PDNNEnergyFile, path: str | Path) -> Path:
    """Atomically write a :class:`PDNNEnergyFile` in native PerfectMatch format."""
    return _write_atomic(path, format_pdnn_energy_parameters(parameters))


@dataclass(frozen=True)
class AffymetrixProbeTable:
    """Parsed Affymetrix ``*_probe_tab`` sequence table."""

    probe_set_names: tuple[str, ...]
    probe_x: NDArray[np.int64]
    probe_y: NDArray[np.int64]
    interrogation_position: NDArray[np.int64]
    sequences: tuple[str, ...]
    target_strandedness: tuple[str, ...]
    unique_probeset_names: tuple[str, ...]
    probeset_indices: NDArray[np.int64]


def parse_affymetrix_probe_tab(
    text: str, *, max_probes: int = _DEFAULT_MAX_PROBES
) -> AffymetrixProbeTable:
    """Parse an Affymetrix tabular probe sequence file (``*_probe_tab``)."""
    if not isinstance(text, str):
        raise ValueError("probe_tab content must be a string")
    if isinstance(max_probes, bool) or not isinstance(max_probes, int) or max_probes < 1:
        raise ValueError("max_probes must be a positive integer")
    lines = text.splitlines()
    nonempty = [line for line in lines if line.strip()]
    if len(nonempty) < 2:
        raise ValueError("probe_tab file must contain a header line and at least one probe row")

    probe_sets: list[str] = []
    xs: list[int] = []
    ys: list[int] = []
    positions: list[int] = []
    seqs: list[str] = []
    strands: list[str] = []
    unique_names: list[str] = []
    name_to_idx: dict[str, int] = {}
    indices: list[int] = []

    for line_no, raw in enumerate(nonempty[1:], start=2):
        parts = raw.split()
        if len(parts) < 5:
            raise ValueError(f"probe_tab line {line_no} has fewer than 5 fields")
        if len(probe_sets) >= max_probes:
            raise ValueError(f"probe_tab exceeds max_probes limit of {max_probes}")
        name = parts[0]
        try:
            px = int(parts[1])
            py = int(parts[2])
            pos = int(parts[3])
        except ValueError as exc:
            raise ValueError(f"invalid integer coordinates on probe_tab line {line_no}") from exc
        if px < 0 or py < 0 or pos < 0:
            raise ValueError(f"negative probe coordinate on probe_tab line {line_no}")
        seq = parts[4].upper()
        if len(seq) != 25 or any(base not in _VALID_BASES for base in seq):
            raise ValueError(f"probe sequence on line {line_no} must be a 25-base A/C/G/T string")
        strand = parts[5] if len(parts) >= 6 else ""
        idx = name_to_idx.get(name)
        if idx is None:
            idx = len(unique_names)
            name_to_idx[name] = idx
            unique_names.append(name)
        probe_sets.append(name)
        xs.append(px)
        ys.append(py)
        positions.append(pos)
        seqs.append(seq)
        strands.append(strand)
        indices.append(idx)

    return AffymetrixProbeTable(
        probe_set_names=tuple(probe_sets),
        probe_x=_frozen_int(xs),
        probe_y=_frozen_int(ys),
        interrogation_position=_frozen_int(positions),
        sequences=tuple(seqs),
        target_strandedness=tuple(strands),
        unique_probeset_names=tuple(unique_names),
        probeset_indices=_frozen_int(indices),
    )


def read_affymetrix_probe_tab(
    path: str | Path, *, max_probes: int = _DEFAULT_MAX_PROBES
) -> AffymetrixProbeTable:
    """Read an Affymetrix ``*_probe_tab`` file from disk."""
    content = Path(path).read_text(encoding="utf-8", errors="strict")
    return parse_affymetrix_probe_tab(content, max_probes=max_probes)


@dataclass(frozen=True)
class PerfectMatchGeneInfo:
    """Parsed PerfectMatch ``Gene-info-*.txt`` tab-delimited annotation table."""

    columns: tuple[str, ...]
    probe_set_names: tuple[str, ...]
    annotations: Mapping[str, tuple[str, ...]]

    def get(self, probeset_name: str) -> tuple[str, ...] | None:
        """Return annotation fields for ``probeset_name``, or ``None`` if absent."""
        return self.annotations.get(probeset_name)


def parse_perfectmatch_gene_info(
    text: str, *, max_rows: int = _DEFAULT_MAX_GENE_ROWS
) -> PerfectMatchGeneInfo:
    """Parse a PerfectMatch ``Gene-info-*.txt`` tab-delimited annotation file.

    Both the 8-column (HG-U95A/Av2, MG-U74Av2) and 11-column (HG-U133A)
    annotation schemas bundled with PerfectMatch are supported. Each row starts
    with the probeset identifier in column 0; remaining tab-separated columns
    are preserved verbatim.
    """
    if not isinstance(text, str):
        raise ValueError("gene info content must be a string")
    if isinstance(max_rows, bool) or not isinstance(max_rows, int) or max_rows < 1:
        raise ValueError("max_rows must be a positive integer")
    raw_lines = [line.rstrip("\r\n") for line in text.splitlines() if line.strip()]
    if not raw_lines:
        raise ValueError("gene info file is empty")
    header_fields = raw_lines[0].split("\t")
    if len(header_fields) < 2:
        raise ValueError("gene info header must be tab-delimited with at least two columns")
    columns = tuple(field.strip() for field in header_fields[1:])
    expected_extra = len(columns)

    names: list[str] = []
    mapping: dict[str, tuple[str, ...]] = {}
    for line_no, line in enumerate(raw_lines[1:], start=2):
        if len(names) >= max_rows:
            raise ValueError(f"gene info file exceeds max_rows limit of {max_rows}")
        fields = line.split("\t")
        name = fields[0].strip()
        if not name:
            raise ValueError(f"empty probeset name on gene info line {line_no}")
        rest = fields[1:]
        if len(rest) < expected_extra:
            rest.extend([""] * (expected_extra - len(rest)))
        elif len(rest) > expected_extra:
            rest = rest[:expected_extra]
        if name not in mapping:
            names.append(name)
            mapping[name] = tuple(rest)

    return PerfectMatchGeneInfo(
        columns=columns,
        probe_set_names=tuple(names),
        annotations=MappingProxyType(mapping),
    )


def read_perfectmatch_gene_info(
    path: str | Path, *, max_rows: int = _DEFAULT_MAX_GENE_ROWS
) -> PerfectMatchGeneInfo:
    """Read a PerfectMatch ``Gene-info-*.txt`` file from disk."""
    content = Path(path).read_text(encoding="utf-8", errors="replace")
    return parse_perfectmatch_gene_info(content, max_rows=max_rows)


@dataclass(frozen=True)
class AffymetrixTextCel:
    """Parsed Affymetrix version-3 text ``.CEL`` array intensity grid.

    ``mean`` (and optional ``stdv`` / ``npixels``) have shape ``(rows, cols)``
    indexed as ``[y, x]``.
    """

    cols: int
    rows: int
    mean: FloatArray
    stdv: FloatArray | None
    npixels: NDArray[np.int64] | None
    header: tuple[tuple[str, str], ...]

    def probe_intensities(
        self,
        probe_x: ArrayLike,
        probe_y: ArrayLike,
        *,
        truncate_int: bool = False,
    ) -> FloatArray:
        """Extract intensities at ``(probe_x, probe_y)`` coordinates.

        Setting ``truncate_int=True`` reproduces ``CELFile::ReadTextCelFile``
        in ``PerfectMatch.exe``, which truncates floating-point ``MEAN`` values
        to integer intensities.
        """
        px = count(probe_x, "probe_x").astype(np.int64)
        py = count(probe_y, "probe_y").astype(np.int64)
        if px.ndim != 1 or py.shape != px.shape or px.size == 0:
            raise ValueError("probe_x and probe_y must be matching nonempty 1D integer arrays")
        if np.any(px >= self.cols) or np.any(py >= self.rows):
            raise ValueError(
                f"probe coordinates out of bounds for CEL grid (cols={self.cols}, rows={self.rows})"
            )
        values = self.mean[py, px]
        if truncate_int:
            values = np.trunc(values)
        return _owned(values)


def parse_affymetrix_text_cel(
    text: str, *, max_cells: int = _DEFAULT_MAX_CEL_CELLS
) -> AffymetrixTextCel:
    """Parse an Affymetrix version-3 text ``.CEL`` file."""
    if not isinstance(text, str):
        raise ValueError("CEL content must be a string")
    if isinstance(max_cells, bool) or not isinstance(max_cells, int) or max_cells < 1:
        raise ValueError("max_cells must be a positive integer")
    lines = text.splitlines()

    header_idx: int | None = None
    for idx, line in enumerate(lines):
        if line.strip() == "[HEADER]":
            header_idx = idx
            break
    if header_idx is None:
        raise ValueError("invalid text CEL file: missing [HEADER] section")

    intensity_idx: int | None = None
    header_pairs: list[tuple[str, str]] = []
    cols: int | None = None
    rows: int | None = None
    for idx in range(header_idx + 1, len(lines)):
        stripped = lines[idx].strip()
        if stripped == "[INTENSITY]":
            intensity_idx = idx
            break
        if stripped.startswith("[") and stripped.endswith("]"):
            continue
        if "=" in stripped:
            key, val = stripped.split("=", 1)
            key_s, val_s = key.strip(), val.strip()
            header_pairs.append((key_s, val_s))
            if key_s == "Cols":
                try:
                    cols = int(val_s)
                except ValueError as exc:
                    raise ValueError(f"invalid Cols value in CEL header: {val_s!r}") from exc
            elif key_s == "Rows":
                try:
                    rows = int(val_s)
                except ValueError as exc:
                    raise ValueError(f"invalid Rows value in CEL header: {val_s!r}") from exc

    if cols is None or rows is None or cols < 1 or rows < 1:
        raise ValueError("invalid text CEL header: Cols and Rows must be positive integers")
    if intensity_idx is None:
        raise ValueError("invalid text CEL file: missing [INTENSITY] section")

    total_cells = cols * rows
    if total_cells > max_cells:
        raise ValueError(f"CEL grid has {total_cells} cells; limit is {max_cells}")

    cursor = intensity_idx + 1
    declared_cells: int | None = None
    has_stdv = False
    has_npixels = False
    while cursor < len(lines):
        stripped = lines[cursor].strip()
        cursor += 1
        if not stripped:
            continue
        if stripped.startswith("NumberCells="):
            try:
                declared_cells = int(stripped.split("=", 1)[1].strip())
            except ValueError as exc:
                raise ValueError("invalid NumberCells in [INTENSITY] section") from exc
        elif stripped.startswith("CellHeader="):
            cols_header = [c.upper() for c in stripped.split("=", 1)[1].split()]
            has_stdv = "STDV" in cols_header
            has_npixels = "NPIXELS" in cols_header
            break
        else:
            cursor -= 1
            break

    if declared_cells is not None and declared_cells != total_cells:
        raise ValueError(f"CEL NumberCells={declared_cells} does not match Cols*Rows={total_cells}")

    mean_grid = np.full((rows, cols), np.nan, dtype=np.float64)
    stdv_grid = np.full((rows, cols), np.nan, dtype=np.float64) if has_stdv else None
    npix_grid = np.zeros((rows, cols), dtype=np.int64) if has_npixels else None
    seen = 0
    while cursor < len(lines) and seen < total_cells:
        stripped = lines[cursor].strip()
        cursor += 1
        if not stripped:
            continue
        if stripped.startswith("["):
            break
        parts = stripped.split()
        if len(parts) < 3:
            raise ValueError(f"malformed CEL intensity row: {stripped!r}")
        try:
            x = int(parts[0])
            y = int(parts[1])
            mean_val = float(parts[2])
        except ValueError as exc:
            raise ValueError(f"invalid numeric entry in CEL intensity row: {stripped!r}") from exc
        if not (0 <= x < cols and 0 <= y < rows) or not math.isfinite(mean_val):
            raise ValueError(f"CEL intensity coordinate or value out of range: {stripped!r}")
        mean_grid[y, x] = mean_val
        if stdv_grid is not None and len(parts) >= 4:
            stdv_val = float(parts[3])
            if not math.isfinite(stdv_val):
                raise ValueError(f"non-finite STDV in CEL row: {stripped!r}")
            stdv_grid[y, x] = stdv_val
        if npix_grid is not None and len(parts) >= 5:
            npix_grid[y, x] = int(parts[4])
        seen += 1

    if seen != total_cells or np.any(np.isnan(mean_grid)):
        raise ValueError(f"incomplete CEL [INTENSITY] section: read {seen} of {total_cells} cells")

    return AffymetrixTextCel(
        cols=cols,
        rows=rows,
        mean=_owned(mean_grid),
        stdv=None if stdv_grid is None else _owned(stdv_grid),
        npixels=None if npix_grid is None else _frozen_int(npix_grid),
        header=tuple(header_pairs),
    )


def read_affymetrix_text_cel(
    path: str | Path, *, max_cells: int = _DEFAULT_MAX_CEL_CELLS
) -> AffymetrixTextCel:
    """Read an Affymetrix version-3 text ``.CEL`` file from disk."""
    content = Path(path).read_text(encoding="utf-8", errors="strict")
    return parse_affymetrix_text_cel(content, max_cells=max_cells)


@dataclass(frozen=True)
class PerfectMatchPDNResult:
    """Verified PerfectMatch 2.1 per-probeset ``.pdn`` and array ``PDNN.log`` outputs.

    Definitions match ``PDNN::Estimate_expression`` and the array fitness pass
    in ``PerfectMatch.exe`` (v2.1):

    - ``ln_n0`` / ``ln_n``: natural-log expression (floored at ``2.0`` when
      ``N_hat <= exp(2.0)``; otherwise ``ln(N_hat) + ln(scaling_factor)``).
    - ``err_t``: ``sqrt(sum(ln(I_i / fitted_i)^2) / max(P_size, 1))`` over
      probes with ``I_i > 1`` and ``r_i > 1``.
    - ``corr``: uncentered cosine similarity
      ``sum(x_i * y_i) / sqrt(sum(x_i^2) * sum(y_i^2))`` where
      ``x_i = ln(max(I_i - B_eff, 10))`` and ``y_i = ln(max(fitted_i - B_eff, 10))``
      over probes with ``I_i > 1`` and ``r_i > 1`` (``0.0`` if denominator squared
      ``<= 1e-12``).
    - ``p_size``: count of probes with ``I_i > 1`` and ``r_i > 1``.
    - ``cross_pm``: ``min(sum(cross_i) / max(sum(fitted_i - B_eff), 0.1), 2.0)``
      over probes with ``I_i > 1``.
    - ``avg_affinity``: ``sum(1 / (1 + exp(E_sp,i))) / max(P_size, 1)`` over
      probes with ``I_i > 1`` and ``r_i > 1``.
    - ``fitness``: array-level ``PDNN.log`` fitness
      ``sqrt(mean_g(mean_{i: I_i > 1}(min(ln(I_i / fitted_fit_i)^2, 3.0))))``.
    """

    file_id: str
    probeset_names: tuple[str, ...]
    ln_n0: FloatArray
    ln_n: FloatArray
    err_t: FloatArray
    corr: FloatArray
    p_size: NDArray[np.int64]
    cross_pm: FloatArray
    avg_affinity: FloatArray
    cross_hyb_const: float
    background: float
    fitness: float
    scaling_factor: float


def perfectmatch_estimate_expression(
    intensities: ArrayLike | AffymetrixTextCel,
    probe_table: AffymetrixProbeTable,
    energy_parameters: PDNNEnergyFile,
    *,
    file_id: str = "array.CEL",
    scaling_factor: float = 1.0,
    use_background: bool = False,
    truncate_cel_int: bool = True,
) -> PerfectMatchPDNResult:
    """Compute PerfectMatch 2.1 ``.pdn`` expression, QC columns, and ``PDNN.log`` fitness.

    By default ``use_background=False`` sets the effective background term
    ``B_eff = 0.0``, matching PerfectMatch 2.1 (Help.pdf §1.2 and
    ``PerfectMatch.exe``, which multiplies ``B`` by ``0.0`` while still
    recording ``exp(log_background)`` in ``PDNN.log``).
    """
    if not isinstance(probe_table, AffymetrixProbeTable):
        raise ValueError("probe_table must be an AffymetrixProbeTable")
    if not isinstance(energy_parameters, PDNNEnergyFile):
        raise ValueError("energy_parameters must be a PDNNEnergyFile")
    if not isinstance(file_id, str) or not file_id.strip():
        raise ValueError("file_id must be a nonempty string")
    scale = scalar(scaling_factor, "scaling_factor")
    if scale <= 0:
        raise ValueError("scaling_factor must be strictly positive")
    if not isinstance(use_background, (bool, np.bool_)):
        raise ValueError("use_background must be boolean")
    if not isinstance(truncate_cel_int, (bool, np.bool_)):
        raise ValueError("truncate_cel_int must be boolean")

    if isinstance(intensities, AffymetrixTextCel):
        signal = intensities.probe_intensities(
            probe_table.probe_x,
            probe_table.probe_y,
            truncate_int=bool(truncate_cel_int),
        )
    else:
        signal = finite(intensities, "intensities")
        if signal.ndim != 1 or signal.size != len(probe_table.sequences):
            raise ValueError("intensities must be a 1D vector matching probe_table length")
    if np.any(signal < 0.0):
        raise ValueError("intensities must be nonnegative")

    n_probes = signal.size
    n_genes = len(probe_table.unique_probeset_names)
    groups = probe_table.probeset_indices

    e_sp = pdnn_binding_energy(
        probe_table.sequences,
        energy_parameters.specific_stacking,
        energy_parameters.specific_weights,
    )
    e_ns = pdnn_binding_energy(
        probe_table.sequences,
        energy_parameters.nonspecific_stacking,
        energy_parameters.nonspecific_weights,
    )
    # 1 / (1 + exp(E)) and log(1 + exp(E)) computed stably in log space.
    log_denom_sp = np.logaddexp(0.0, e_sp)
    aff_sp = np.exp(-log_denom_sp)
    aff_ns = np.exp(-np.logaddexp(0.0, e_ns))

    n_star = energy_parameters.nonspecific_amount
    b_reported = energy_parameters.background
    b_eff = b_reported if use_background else 0.0

    cross = n_star * aff_ns
    residual = signal - cross - b_eff

    # Pass 1 (PDNN::Estimate_expression, 0x40a7d0..0x40a887):
    # Weighted log-expression N_hat over probes with I > 1 and r > 1.
    usable = (signal > 1.0) & (residual > 1.0)
    w = np.zeros(n_probes, dtype=np.float64)
    w_ln = np.zeros(n_probes, dtype=np.float64)
    if np.any(usable):
        ratio = residual[usable] / signal[usable]
        w_u = ratio * ratio
        w[usable] = w_u
        w_ln[usable] = w_u * (log_denom_sp[usable] + np.log(residual[usable]))

    sum_w = np.bincount(groups, weights=w, minlength=n_genes)
    sum_w_ln = np.bincount(groups, weights=w_ln, minlength=n_genes)
    n_hat = np.ones(n_genes, dtype=np.float64)
    pos_w = sum_w > 0.0
    n_hat[pos_w] = np.exp(sum_w_ln[pos_w] / sum_w[pos_w])
    n_hat = np.where(n_hat > 0.0, n_hat, 1.0)

    # Pass 2 (PDNN::Estimate_expression, 0x40a8c3..0x40ab18):
    # Fitted signal floored at 10.0, QC sums.
    fitted = np.maximum(n_hat[groups] * aff_sp + cross + b_eff, 10.0)
    gt1 = signal > 1.0

    sum_fitted_total = np.bincount(
        groups[gt1], weights=(fitted[gt1] - b_eff), minlength=n_genes
    ).astype(np.float64)
    sum_cross = np.bincount(groups[gt1], weights=cross[gt1], minlength=n_genes).astype(np.float64)

    p_size = np.bincount(groups[usable], minlength=n_genes).astype(np.int64)
    denom_p = np.where(p_size > 0, p_size, 1).astype(np.float64)

    sum_err2 = np.zeros(n_genes, dtype=np.float64)
    sum_x2 = np.zeros(n_genes, dtype=np.float64)
    sum_y2 = np.zeros(n_genes, dtype=np.float64)
    sum_xy = np.zeros(n_genes, dtype=np.float64)
    sum_aff = np.zeros(n_genes, dtype=np.float64)

    if np.any(usable):
        g_u = groups[usable]
        err2_u = np.log(signal[usable] / fitted[usable]) ** 2
        x_u = np.log(np.maximum(signal[usable] - b_eff, 10.0))
        y_u = np.log(np.maximum(fitted[usable] - b_eff, 10.0))
        sum_err2 = np.bincount(g_u, weights=err2_u, minlength=n_genes)
        sum_x2 = np.bincount(g_u, weights=x_u * x_u, minlength=n_genes)
        sum_y2 = np.bincount(g_u, weights=y_u * y_u, minlength=n_genes)
        sum_xy = np.bincount(g_u, weights=x_u * y_u, minlength=n_genes)
        sum_aff = np.bincount(g_u, weights=aff_sp[usable], minlength=n_genes)

    err_t = np.sqrt(sum_err2 / denom_p)
    denom_corr_sq = sum_x2 * sum_y2
    corr = np.where(
        denom_corr_sq > 1e-12,
        sum_xy / np.sqrt(np.where(denom_corr_sq > 1e-12, denom_corr_sq, 1.0)),
        0.0,
    )
    cross_pm = np.minimum(sum_cross / np.maximum(sum_fitted_total, 0.1), 2.0)
    avg_aff = sum_aff / denom_p

    exp2 = math.exp(2.0)
    log_scale = math.log(scale)
    ln_n = np.where(n_hat > exp2, np.log(n_hat) + log_scale, 2.0)
    ln_n0 = ln_n.copy()

    # Array-level Fitness (0x40a3d0..0x40a632):
    # Pass A: N_fit = max(sum(r / sqrt(a*I)) / sum(a / sqrt(a*I)), 1.0) over I > 0.
    pos_i = signal > 0.0
    fit_num = np.zeros(n_genes, dtype=np.float64)
    fit_den = np.zeros(n_genes, dtype=np.float64)
    if np.any(pos_i):
        g_p = groups[pos_i]
        inv_sqrt = 1.0 / np.sqrt(aff_sp[pos_i] * signal[pos_i])
        fit_num = np.bincount(g_p, weights=residual[pos_i] * inv_sqrt, minlength=n_genes)
        fit_den = np.bincount(g_p, weights=aff_sp[pos_i] * inv_sqrt, minlength=n_genes)
    n_fit = np.where(fit_den > 0.0, fit_num / np.where(fit_den > 0.0, fit_den, 1.0), 0.0)
    n_fit = np.maximum(n_fit, 1.0)

    # Pass B: capped squared log error (<= 3.0) over I > 1, averaged per probeset then across genes.
    fitted_f = np.maximum(n_fit[groups] * aff_sp + cross + b_eff, 10.0)
    fit_cnt = np.bincount(groups[gt1], minlength=n_genes).astype(np.float64)
    fit_err = np.zeros(n_genes, dtype=np.float64)
    if np.any(gt1):
        e2 = np.minimum(np.log(signal[gt1] / fitted_f[gt1]) ** 2, 3.0)
        fit_err = np.bincount(groups[gt1], weights=e2, minlength=n_genes)
    gene_mse = np.where(fit_cnt > 0.0, fit_err / np.where(fit_cnt > 0.0, fit_cnt, 1.0), 0.0)
    fitness = float(math.sqrt(float(np.sum(gene_mse)) / n_genes)) if n_genes > 0 else 0.0

    return PerfectMatchPDNResult(
        file_id=file_id,
        probeset_names=probe_table.unique_probeset_names,
        ln_n0=_owned(ln_n0),
        ln_n=_owned(ln_n),
        err_t=_owned(err_t),
        corr=_owned(corr),
        p_size=_frozen_int(p_size),
        cross_pm=_owned(cross_pm),
        avg_affinity=_owned(avg_aff),
        cross_hyb_const=n_star,
        background=b_reported,
        fitness=fitness,
        scaling_factor=scale,
    )


def format_pdn_table(result: PerfectMatchPDNResult) -> str:
    """Format a :class:`PerfectMatchPDNResult` in native PerfectMatch 2.1 ``.pdn`` syntax."""
    if not isinstance(result, PerfectMatchPDNResult):
        raise ValueError("result must be a PerfectMatchPDNResult")
    lines = [
        f"file_ID\tProbeset\tlnN0\tlnN-{result.file_id}\terr_T\tcorr\tP_size\tcrossPM\tavg_Affynity"
    ]
    for idx, name in enumerate(result.probeset_names):
        lines.append(
            f"{result.file_id}\t{name}\t {float(result.ln_n0[idx]):5.3f}\t"
            f"{float(result.ln_n[idx]):5.3f}\t{float(result.err_t[idx]):8.3f} \t"
            f"{float(result.corr[idx]):8.4f}\t{int(result.p_size[idx]):d}\t"
            f"{float(result.cross_pm[idx]):5.3f}\t{float(result.avg_affinity[idx]):6.4f}"
        )
    return "\n".join(lines) + "\n"


def write_pdn_file(result: PerfectMatchPDNResult, path: str | Path) -> Path:
    """Atomically write a native PerfectMatch ``.pdn`` file."""
    return _write_atomic(path, format_pdn_table(result))


def parse_pdn_file(text: str) -> PerfectMatchPDNResult:
    """Parse a PerfectMatch ``.pdn`` per-array output file."""
    if not isinstance(text, str):
        raise ValueError("pdn content must be a string")
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if len(lines) < 2:
        raise ValueError("pdn file must contain a header line and at least one probeset row")
    header = lines[0].split("\t")
    if len(header) < 9 or header[0].strip().lower() != "file_id":
        raise ValueError(
            "invalid .pdn header; expected 9 tab-separated columns starting with file_ID"
        )

    file_id = ""
    names: list[str] = []
    ln_n0: list[float] = []
    ln_n: list[float] = []
    err_t: list[float] = []
    corr: list[float] = []
    p_size: list[int] = []
    cross_pm: list[float] = []
    avg_aff: list[float] = []

    for line_no, raw in enumerate(lines[1:], start=2):
        parts = raw.split()
        if len(parts) != 9:
            raise ValueError(f"pdn line {line_no} must contain 9 fields, got {len(parts)}")
        if not file_id:
            file_id = parts[0]
        names.append(parts[1])
        try:
            ln_n0.append(float(parts[2]))
            ln_n.append(float(parts[3]))
            err_t.append(float(parts[4]))
            corr.append(float(parts[5]))
            p_size.append(int(parts[6]))
            cross_pm.append(float(parts[7]))
            avg_aff.append(float(parts[8]))
        except ValueError as exc:
            raise ValueError(f"invalid numeric value on pdn line {line_no}") from exc

    return PerfectMatchPDNResult(
        file_id=file_id,
        probeset_names=tuple(names),
        ln_n0=_owned(ln_n0),
        ln_n=_owned(ln_n),
        err_t=_owned(err_t),
        corr=_owned(corr),
        p_size=_frozen_int(p_size),
        cross_pm=_owned(cross_pm),
        avg_affinity=_owned(avg_aff),
        cross_hyb_const=math.nan,
        background=math.nan,
        fitness=math.nan,
        scaling_factor=1.0,
    )


def read_pdn_file(path: str | Path) -> PerfectMatchPDNResult:
    """Read a PerfectMatch ``.pdn`` file from disk."""
    content = Path(path).read_text(encoding="utf-8", errors="strict")
    return parse_pdn_file(content)


def format_pdnn_log(result: PerfectMatchPDNResult) -> str:
    """Format a single-array ``PDNN.log`` summary line matching PerfectMatch 2.1."""
    if not isinstance(result, PerfectMatchPDNResult):
        raise ValueError("result must be a PerfectMatchPDNResult")
    return (
        f"Summary \t{result.file_id}\tNum genes:\t{len(result.probeset_names)}\t"
        f"Cross-hyb-const:\t{result.cross_hyb_const:8.3f} \t"
        f"Background:\t{result.background:8.3f}\t"
        f"Fitness:\t{result.fitness:8.3f}\t"
        f"Absent genes\t{0:5d}\t"
        f"ScalingFactor:\t{result.scaling_factor:f}\n"
    )


def perfectmatch_fold_change(ln_n1: ArrayLike, ln_n2: ArrayLike) -> FloatArray:
    """Manual §1.3 fold-change conversion ``exp(1.5 * (lnN1 - lnN2))``."""
    a, b = np.broadcast_arrays(finite(ln_n1, "ln_n1"), finite(ln_n2, "ln_n2"))
    scaled = 1.5 * (a - b)
    with np.errstate(over="ignore", under="ignore"):
        result = np.exp(scaled)
    if np.any(~np.isfinite(result)):
        raise ArithmeticError("fold change cannot be represented")
    return _owned(result)
