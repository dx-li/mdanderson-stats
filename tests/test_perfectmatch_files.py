"""Focused tests for PerfectMatch v2.1 file parsers, text CEL, and .pdn / PDNN.log workflow."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from mdanderson_stats.perfectmatch_files import (
    PDNNEnergyFile,
    format_pdn_table,
    format_pdnn_energy_parameters,
    format_pdnn_log,
    parse_affymetrix_probe_tab,
    parse_affymetrix_text_cel,
    parse_pdn_file,
    parse_pdnn_energy_parameters,
    parse_perfectmatch_gene_info,
    perfectmatch_estimate_expression,
    perfectmatch_fold_change,
    read_affymetrix_probe_tab,
    read_affymetrix_text_cel,
    read_pdn_file,
    read_pdnn_energy_parameters,
    read_perfectmatch_gene_info,
    write_pdn_file,
    write_pdnn_energy_parameters,
)

_FIXTURE_PATH = Path(__file__).parent / "fixtures" / "perfectmatch-v21-reference.json"


def _sample_energy_file(
    sp_val: float = 0.1,
    ns_val: float = 0.15,
    sp_w: float = 0.05,
    ns_w: float = 0.05,
    log_ns: float = 6.0,
    log_bg: float = 4.0,
) -> PDNNEnergyFile:
    return PDNNEnergyFile(
        specific_stacking=np.full((4, 4), sp_val),
        nonspecific_stacking=np.full((4, 4), ns_val),
        specific_weights=np.full(24, sp_w),
        nonspecific_weights=np.full(24, ns_w),
        log_nonspecific_amount=log_ns,
        log_background=log_bg,
    )


def _sample_probe_tab_text() -> str:
    return "\n".join(
        [
            "Probe Set Name\tProbe X\tProbe Y\tProbe Interrogation Position\t"
            "Probe Sequence\tTarget Strandedness",
            "geneA_at\t0\t0\t100\tACGTACGTACGTACGTACGTACGTA\tAntisense",
            "geneA_at\t1\t0\t120\tCGTACGTACGTACGTACGTACGTAC\tAntisense",
            "geneA_at\t2\t0\t140\tGTACGTACGTACGTACGTACGTACG\tAntisense",
            "geneB_at\t0\t1\t200\tAAAAAAAAAAAAAAAAAAAAAAAAA\tAntisense",
            "geneB_at\t1\t1\t220\tCCCCCCCCCCCCCCCCCCCCCCCCC\tAntisense",
            "geneB_at\t2\t1\t240\tGGGGGGGGGGGGGGGGGGGGGGGGG\tAntisense",
        ]
    )


def _build_text_cel(grid: np.ndarray) -> str:
    rows, cols = grid.shape
    lines = [
        "[CEL]",
        "Version=3",
        "",
        "[HEADER]",
        f"Cols={cols}",
        f"Rows={rows}",
        "Algorithm=Percentile",
        "",
        "[INTENSITY]",
        f"NumberCells={rows * cols}",
        "CellHeader=X\tY\tMEAN\tSTDV\tNPIXELS",
    ]
    for y in range(rows):
        for x in range(cols):
            lines.append(f"{x}\t{y}\t{float(grid[y, x]):.1f}\t1.5\t25")
    lines.extend(["", "[MASKS]", "NumberCells=0"])
    return "\n".join(lines) + "\n"


def test_energy_parameter_roundtrip_and_help_pdf_constants(tmp_path: Path) -> None:
    fixture = json.loads(_FIXTURE_PATH.read_text(encoding="utf-8"))
    ref = fixture["help_pdf_log_example"]
    params = _sample_energy_file(
        log_ns=ref["log_nonspecific_amount"],
        log_bg=ref["log_background"],
    )
    assert params.nonspecific_amount == pytest.approx(ref["expected_cross_hyb_const"], abs=0.05)
    assert params.background == pytest.approx(ref["expected_background"], abs=0.002)

    out_path = tmp_path / "PDNN-energy-parameter_test.txt"
    assert write_pdnn_energy_parameters(params, out_path) == out_path
    loaded = read_pdnn_energy_parameters(out_path)
    np.testing.assert_allclose(loaded.specific_stacking, params.specific_stacking, atol=1e-6)
    np.testing.assert_allclose(loaded.nonspecific_stacking, params.nonspecific_stacking, atol=1e-6)
    np.testing.assert_allclose(loaded.specific_weights, params.specific_weights, atol=1e-6)
    np.testing.assert_allclose(loaded.nonspecific_weights, params.nonspecific_weights, atol=1e-6)
    assert loaded.log_nonspecific_amount == pytest.approx(params.log_nonspecific_amount, abs=1e-6)
    assert loaded.log_background == pytest.approx(params.log_background, abs=1e-6)
    assert not loaded.specific_stacking.flags.writeable

    pdnn_params = loaded.to_pdnn_parameters([7.0, 8.0])
    assert pdnn_params.log_expression.shape == (2,)


def test_energy_parameter_validation_errors() -> None:
    with pytest.raises(ValueError, match="base"):
        parse_pdnn_energy_parameters("not_header\naa 0.1\n")
    valid_text = format_pdnn_energy_parameters(_sample_energy_file())
    truncated = "\n".join(valid_text.splitlines()[:40])
    with pytest.raises(ValueError, match="expected 82"):
        parse_pdnn_energy_parameters(truncated)
    bad_dinuc = valid_text.replace("aa\t", "zz\t", 1)
    with pytest.raises(ValueError, match="expected dinucleotide 'aa'"):
        parse_pdnn_energy_parameters(bad_dinuc)


def test_probe_tab_and_gene_info_parsers(tmp_path: Path) -> None:
    pt_path = tmp_path / "test_probe_tab"
    pt_path.write_text(_sample_probe_tab_text(), encoding="utf-8")
    table = read_affymetrix_probe_tab(pt_path)
    assert len(table.sequences) == 6
    assert table.unique_probeset_names == ("geneA_at", "geneB_at")
    np.testing.assert_array_equal(table.probeset_indices, [0, 0, 0, 1, 1, 1])
    np.testing.assert_array_equal(table.probe_x, [0, 1, 2, 0, 1, 2])
    np.testing.assert_array_equal(table.probe_y, [0, 0, 0, 1, 1, 1])
    assert not table.probe_x.flags.writeable

    with pytest.raises(ValueError, match="25-base"):
        parse_affymetrix_probe_tab("H\ngene1\t0\t0\t10\tACGTN\tAntisense\n")
    with pytest.raises(ValueError, match="max_probes"):
        parse_affymetrix_probe_tab(_sample_probe_tab_text(), max_probes=3)

    gene_text = (
        "Probe Set Name\tIdentifier\tLocusLink\tName\n"
        "geneA_at\tU12345\t100\tAlpha protein\n"
        "geneB_at\tU67890\t200\tBeta protein\n"
    )
    gi_path = tmp_path / "Gene-info-test.txt"
    gi_path.write_text(gene_text, encoding="utf-8")
    gi = read_perfectmatch_gene_info(gi_path)
    assert gi.columns == ("Identifier", "LocusLink", "Name")
    assert gi.get("geneA_at") == ("U12345", "100", "Alpha protein")
    assert gi.get("missing_at") is None
    with pytest.raises(ValueError, match="empty"):
        parse_perfectmatch_gene_info("   \n")


def test_text_cel_parser_and_truncation(tmp_path: Path) -> None:
    grid = np.array([[100.7, 200.9, 300.2], [400.4, 500.8, 600.1]])
    cel_path = tmp_path / "sample.CEL"
    cel_path.write_text(_build_text_cel(grid), encoding="utf-8")
    cel = read_affymetrix_text_cel(cel_path)
    assert cel.cols == 3 and cel.rows == 2
    assert not cel.mean.flags.writeable
    assert cel.stdv is not None and cel.npixels is not None
    np.testing.assert_allclose(cel.mean, grid)

    raw_vals = cel.probe_intensities([0, 2], [0, 1], truncate_int=False)
    np.testing.assert_allclose(raw_vals, [100.7, 600.1])
    trunc_vals = cel.probe_intensities([0, 2], [0, 1], truncate_int=True)
    np.testing.assert_allclose(trunc_vals, [100.0, 600.0])

    with pytest.raises(ValueError, match="out of bounds"):
        cel.probe_intensities([3], [0])
    with pytest.raises(ValueError, match=r"\[HEADER\]"):
        parse_affymetrix_text_cel("[INTENSITY]\n")
    with pytest.raises(ValueError, match="NumberCells"):
        parse_affymetrix_text_cel(
            "[HEADER]\nCols=2\nRows=2\n[INTENSITY]\nNumberCells=9\nCellHeader=X Y MEAN\n"
        )


def test_perfectmatch_v21_noiseless_recovery_and_pdn_roundtrip(tmp_path: Path) -> None:
    fixture = json.loads(_FIXTURE_PATH.read_text(encoding="utf-8"))
    case = fixture["synthetic_v21_case"]
    # Distinct dinucleotide stacking so affinities vary across probes in each probeset.
    sp = np.linspace(0.05, 0.25, 16).reshape(4, 4)
    ns = np.linspace(0.02, 0.20, 16).reshape(4, 4)
    energy = PDNNEnergyFile(
        specific_stacking=sp,
        nonspecific_stacking=ns,
        specific_weights=np.full(24, case["specific_weight_uniform"]),
        nonspecific_weights=np.full(24, case["nonspecific_weight_uniform"]),
        log_nonspecific_amount=case["log_nonspecific_amount"],
        log_background=case["log_background"],
    )
    table = parse_affymetrix_probe_tab(_sample_probe_tab_text())
    true_ln_n = np.array(case["true_ln_n"], dtype=float)
    n_star = energy.nonspecific_amount

    # Construct exact noiseless V2.1 signals (B_eff = 0.0).
    from mdanderson_stats.pdnn import pdnn_binding_energy

    e_sp = pdnn_binding_energy(table.sequences, energy.specific_stacking, energy.specific_weights)
    e_ns = pdnn_binding_energy(
        table.sequences, energy.nonspecific_stacking, energy.nonspecific_weights
    )
    aff_sp = 1.0 / (1.0 + np.exp(e_sp))
    aff_ns = 1.0 / (1.0 + np.exp(e_ns))
    signals = np.exp(true_ln_n[table.probeset_indices]) * aff_sp + n_star * aff_ns

    cel_grid = np.zeros((2, 3), dtype=float)
    cel_grid[table.probe_y, table.probe_x] = signals
    cel = parse_affymetrix_text_cel(_build_text_cel(cel_grid))

    res = perfectmatch_estimate_expression(
        cel,
        table,
        energy,
        file_id="C1.CEL",
        truncate_cel_int=False,
    )
    assert res.probeset_names == ("geneA_at", "geneB_at")
    np.testing.assert_allclose(res.ln_n, true_ln_n, atol=1e-4)
    np.testing.assert_allclose(res.ln_n0, res.ln_n, atol=1e-12)
    np.testing.assert_allclose(res.err_t, [0.0, 0.0], atol=1e-3)
    np.testing.assert_allclose(res.corr, [1.0, 1.0], atol=1e-5)
    np.testing.assert_array_equal(res.p_size, [3, 3])
    expected_aff = [float(np.mean(aff_sp[:3])), float(np.mean(aff_sp[3:]))]
    np.testing.assert_allclose(res.avg_affinity, expected_aff, rtol=1e-12)
    assert res.fitness < 1e-3
    assert res.cross_hyb_const == pytest.approx(n_star)
    assert res.background == pytest.approx(energy.background)
    assert np.all((res.cross_pm > 0.0) & (res.cross_pm < 1.0))

    pdn_path = tmp_path / "C1.pdn"
    assert write_pdn_file(res, pdn_path) == pdn_path
    parsed = read_pdn_file(pdn_path)
    assert parsed.file_id == "C1.CEL"
    assert parsed.probeset_names == res.probeset_names
    np.testing.assert_allclose(parsed.ln_n, res.ln_n, atol=1e-3)
    np.testing.assert_allclose(parsed.avg_affinity, res.avg_affinity, atol=1e-4)
    np.testing.assert_array_equal(parsed.p_size, res.p_size)

    log_line = format_pdnn_log(res)
    assert "Summary \tC1.CEL\tNum genes:\t2" in log_line
    assert "Cross-hyb-const:" in log_line
    assert "Fitness:" in log_line

    # Verify round-trip via parse_pdn_file on formatted string directly.
    parsed_mem = parse_pdn_file(format_pdn_table(res))
    assert parsed_mem.probeset_names == res.probeset_names


def test_perfectmatch_v21_exclusion_floor_and_fold_change() -> None:
    energy = _sample_energy_file(log_ns=6.0, log_bg=4.0)
    table = parse_affymetrix_probe_tab(_sample_probe_tab_text())
    # geneA: first probe I=1 (skipped), second probe below cross (r <= 1, excluded from P_size),
    # third probe high intensity; geneB: all probes below cross -> P_size=0, lnN floored at 2.0.
    intensities = np.array([1.0, 50.0, 5000.0, 20.0, 25.0, 30.0])
    res = perfectmatch_estimate_expression(intensities, table, energy, file_id="edge.CEL")

    assert int(res.p_size[0]) == 1
    assert int(res.p_size[1]) == 0
    assert float(res.ln_n[1]) == 2.0
    assert float(res.corr[1]) == 0.0
    assert float(res.avg_affinity[1]) == 0.0
    assert float(res.cross_pm[1]) <= 2.0
    assert float(res.cross_pm[0]) > 0.0

    # Manual §1.3: FoldChange = exp(1.5 * (lnN1 - lnN2)).
    fc = perfectmatch_fold_change([12.4, 10.0], [12.0, 10.0])
    np.testing.assert_allclose(fc, [math.exp(0.6), 1.0], rtol=1e-12)
