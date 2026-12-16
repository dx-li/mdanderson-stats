"""Tests for BaCIS input-template I/O and reproducible BaCISStudy workflows."""

from __future__ import annotations

import csv
import io
import zipfile
from pathlib import Path

import numpy as np
import pytest

from mdanderson_stats.bacis_study import (
    BaCISGraphParameters,
    BaCISInputTemplate,
    BaCISStudy,
    read_bacis_input_template,
    run_bacis_study,
    translate_r_color,
    write_bacis_input_template,
)

# Exact schema archived from BaCIS_InputTemplate.zip (v1.0.0.0)
NATIVE_TEMPLATE_CSV = (
    '"Bayesian Hierarchical Classification and Information Sharing for Clinical Trials '
    'with Subgroups and Binary Outcomes v1.0.0.0"\n'
    "\n"
    '"Trial Name (Optional)",""\n'
    '"Number of subgroups in the trial","5"\n'
    '"Number of response","2","3","1","7","8"\n'
    '"Sample size","25","25","25","25","25"\n'
    '"Manually changed tau1?","No"\n'
    '"The precision parameter of subgroups clustering for the classification model (tau1)",NA\n'
    '"The precision prior for the latent variable for the classification (tau2)","0.001"\n'
    '"Center for the low response rate cluster (phi1)","0.1"\n'
    '"Center for the high response rate cluster (phi2)","0.3"\n'
    '"The precision prior for the center of the cluster in the information borrowing model '
    '(tau4)","0.1"\n'
    '"Hyperprior parameter to control the magnitude of information borrowing model (alpha)","50"\n'
    '"Hyperprior parameter to control the magnitude of information borrowing model (beta)","10"\n'
    '"Manually changed tauc?","No"\n'
    '"The cutoff value of the cluster classification (tauc)",NA\n'
    '"The posterior cutoff value of the final inference for each subgroup","0.92"\n'
    '"The number of MCMC sampling iterations","1000"\n'
    '"Random seed value","1234"\n'
    '"Auto Generated Graph Parameters","TRUE"\n'
    '"The color for each subgroup","brown","red","orange","blue","green"\n'
    '"The color for each cluster","magenta","dodgerblue"\n'
    '"The color for prior distribution","darkgray"\n'
    '"The maximum Y-axis value","22"\n'
)


def test_parse_native_template_and_exact_roundtrip(tmp_path: Path) -> None:
    template = BaCISInputTemplate.from_csv(NATIVE_TEMPLATE_CSV)
    assert template.template_version == "1.0.0.0"
    assert template.trial_name == ""
    assert template.num_subgroups == 5
    assert template.responses == (2, 3, 1, 7, 8)
    assert template.sample_sizes == (25, 25, 25, 25, 25)
    assert template.manual_tau1 is False
    assert template.tau1 is None
    assert template.tau2 == 0.001
    assert template.phi_low == 0.1
    assert template.phi_high == 0.3
    assert template.tau4 == 0.1
    assert template.alpha == 50.0
    assert template.beta == 10.0
    assert template.manual_tauc is False
    assert template.tauc is None
    assert template.efficacy_cutoff == 0.92
    assert template.native_mc_num == 1000
    assert template.seed == 1234
    assert template.graph is not None
    assert template.graph.auto_generated is True
    assert template.graph.subgroup_colors == ("brown", "red", "orange", "blue", "green")
    assert template.graph.cluster_colors == ("magenta", "dodgerblue")
    assert template.graph.prior_color == "darkgray"
    assert template.graph.y_max == 22.0

    rendered = template.to_csv()
    assert rendered == NATIVE_TEMPLATE_CSV
    assert BaCISInputTemplate.from_csv(rendered) == template

    csv_path = tmp_path / "BaCIS_InputTemplate.csv"
    write_bacis_input_template(template, csv_path)
    assert read_bacis_input_template(csv_path) == template

    zip_path = tmp_path / "BaCIS_InputTemplate.zip"
    with zipfile.ZipFile(zip_path, "w") as archive:
        archive.writestr("BaCIS_InputTemplate.csv", rendered)
    assert read_bacis_input_template(zip_path) == template


def test_archived_raw_zip_matches_schema_when_present() -> None:
    raw_zip = Path(__file__).resolve().parents[1] / "research/raw/BaCIS/BaCIS_InputTemplate.zip"
    if not raw_zip.exists():
        pytest.skip("ignored research/raw archive not present")
    template = read_bacis_input_template(raw_zip)
    assert template == BaCISInputTemplate.from_csv(NATIVE_TEMPLATE_CSV)


def test_manual_tau1_tauc_and_na_seed_roundtrip() -> None:
    graph = BaCISGraphParameters(
        auto_generated=False,
        subgroup_colors=("green3", "cyan2", "blue"),
        cluster_colors=("darkred", "darkgreen"),
        prior_color="gray",
        y_max=15.5,
    )
    template = BaCISInputTemplate(
        responses=(1, 5, 9),
        sample_sizes=(20, 20, 20),
        trial_name="Basket Phase II <Alpha>",
        manual_tau1=True,
        tau1=12.5,
        manual_tauc=True,
        tauc=0.45,
        alpha=50.0,
        beta=2.0,
        native_mc_num=50_000,
        seed=None,
        graph=graph,
    )
    csv_text = template.to_csv()
    assert '"Manually changed tau1?","Yes"' in csv_text
    assert '"Manually changed tauc?","Yes"' in csv_text
    assert '"Random seed value",NA' in csv_text
    assert BaCISInputTemplate.from_csv(csv_text) == template
    assert BaCISInputTemplate.from_json(template.to_json()) == template
    assert graph.matplotlib_subgroup_colors == ("#00cd00", "#00eeee", "blue")


def test_template_validation_errors() -> None:
    with pytest.raises(ValueError, match="tau1 must be None"):
        BaCISInputTemplate(responses=(2, 3), sample_sizes=(10, 10), manual_tau1=False, tau1=5.0)
    with pytest.raises(ValueError, match="tau1 must be provided"):
        BaCISInputTemplate(responses=(2, 3), sample_sizes=(10, 10), manual_tau1=True, tau1=None)
    with pytest.raises(ValueError, match="tauc must be None"):
        BaCISInputTemplate(responses=(2, 3), sample_sizes=(10, 10), manual_tauc=False, tauc=0.5)
    with pytest.raises(ValueError, match="subgroup_colors length"):
        BaCISInputTemplate(
            responses=(2, 3),
            sample_sizes=(10, 10),
            graph=BaCISGraphParameters(subgroup_colors=("red",)),
        )
    with pytest.raises(ValueError, match="unrecognized"):
        BaCISInputTemplate.from_csv(NATIVE_TEMPLATE_CSV + '"Extra Row","1"\n')
    with pytest.raises(ValueError, match="missing required"):
        BaCISInputTemplate.from_csv(
            '"Bayesian Hierarchical Classification and Information Sharing for Clinical Trials '
            'with Subgroups and Binary Outcomes v1.0.0.0"\n'
            '"Trial Name (Optional)",""\n'
        )
    assert translate_r_color("green3") == "#00cd00"
    assert translate_r_color("cyan2") == "#00eeee"
    assert translate_r_color("dodgerblue") == "dodgerblue"


def test_run_bacis_study_workflow_exports_and_reproducibility(tmp_path: Path) -> None:
    template = BaCISInputTemplate.from_csv(NATIVE_TEMPLATE_CSV)
    # Explicitly run with small Python draws/warmup distinct from native_mc_num=1000.
    study = run_bacis_study(
        template,
        adaptive_weighting="subgroup",
        draws=64,
        warmup=32,
        chains=2,
        seed=153,
        include_dic=True,
    )
    assert study.template.native_mc_num == 1000
    assert study.draws == 64
    assert study.warmup == 32
    assert study.chains == 2
    assert study.seed == 153
    assert study.dic is not None
    assert study.trial.values.shape == (10, 5)
    assert study.trial.values.flags.writeable is False

    # JSON roundtrip reproduces exact numerical results
    json_path = tmp_path / "bacis_study.json"
    study.write_json(json_path)
    restored = BaCISStudy.from_json(json_path.read_text(encoding="utf-8"))
    assert restored.template == study.template
    np.testing.assert_array_equal(restored.trial.values, study.trial.values)
    assert restored.dic is not None and study.dic is not None
    assert restored.dic.total_dic == study.dic.total_dic

    # CSV summary export
    csv_path = tmp_path / "summary.csv"
    study.write_summary_csv(csv_path, rounded=True)
    rows = list(csv.reader(io.StringIO(csv_path.read_text(encoding="utf-8"))))
    assert rows[0] == ["Metric", "Arm 1", "Arm 2", "Arm 3", "Arm 4", "Arm 5"]
    assert len(rows) == 11

    # HTML export escapes trial name and clearly distinguishes native MCNum from Python sampler
    named = study.revise(template_changes={"trial_name": "Trial <A&B>"}, include_dic=False)
    assert named.dic is None
    html_path = tmp_path / "report.html"
    named.write_html(html_path)
    html = html_path.read_text(encoding="utf-8")
    assert "Trial &lt;A&amp;B&gt;" in html
    assert "MCNum=1000" in html
    assert "draws=64" in html
    assert "warmup=32" in html
    assert "chains=2" in html
    assert "Stage-1 Classification Model DIC" not in html
