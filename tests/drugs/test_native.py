"""The datasets' own compound annotations."""

import pandas as pd
from upath import UPath

from data_curation.drugs.ontology.native import broad_stem, read_native


def _read(fmt: str, raw_dir: UPath) -> pd.DataFrame:
    table = read_native(fmt, raw_dir)
    assert table is not None
    return table


def test_gdsc_targets_and_pathway(tmp_dir: UPath) -> None:
    pd.DataFrame(
        {
            "DRUG_ID": [1, 2],
            "DRUG_NAME": ["a", "b"],
            "TARGET": ["EGFR, ERBB2", "DNA alkylating agent"],
            "TARGET_PATHWAY": ["EGFR signaling", "Unclassified"],
        }
    ).to_csv(str(tmp_dir / "compounds.csv"), index=False)
    table = _read("gdsc", tmp_dir).set_index("DRUG_ID")
    assert table.loc["1", "genes"] == ["EGFR", "ERBB2"]
    assert table.loc["1", "pathway"] == "EGFR signaling"
    assert table.loc["2", "pathway"] == ""
    assert table.loc["2", "description"] == "DNA alkylating agent"


def test_ctrpv2_drops_screening_notes(tmp_dir: UPath) -> None:
    pd.DataFrame(
        {
            "master_cpd_id": [7, 8],
            "cpd_name": ["x", "y"],
            "broad_cpd_id": ["BRD-K12345678", "BRD-K87654321"],
            "gene_symbol_of_protein_target": ["FASN;HMGCS1", None],
            "target_or_activity_of_compound": ["inhibitor of FASN", "product of diversity oriented synthesis"],
        }
    ).to_csv(str(tmp_dir / "v20.meta.per_compound.txt"), sep="\t", index=False)
    table = _read("ctrpv2", tmp_dir).set_index("DRUG_ID")
    assert table.loc["7", "genes"] == ["FASN", "HMGCS1"]
    assert table.loc["8", "description"] == ""
    assert table.loc["8", "broad_id"] == "BRD-K87654321"


def test_prism_moa_and_targets(tmp_dir: UPath) -> None:
    pd.DataFrame(
        {
            "broad_id": ["BRD-K11111111-001-01-1", "BRD-K11111111-001-01-1", None],
            "moa": ["EGFR inhibitor, HER2 inhibitor", "EGFR inhibitor, HER2 inhibitor", None],
            "target": ["EGFR, ERBB2", "EGFR, ERBB2", None],
            "name": ["lapatinib", "lapatinib", None],
        }
    ).to_csv(str(tmp_dir / "secondary-screen-replicate-treatment-info.csv"), index=False)
    table = _read("prism", tmp_dir)
    assert table["DRUG_ID"].tolist() == ["BRD-K11111111-001-01-1"]
    assert table.loc[0, "moa_classes"] == ["EGFR inhibitor", "HER2 inhibitor"]
    assert table.loc[0, "broad_id"] == "BRD-K11111111"


def test_formats_without_annotations() -> None:
    assert read_native("beataml", UPath("unused")) is None


def test_broad_stem() -> None:
    assert broad_stem("BRD-K88510285-001-50-9") == "BRD-K88510285"
    assert broad_stem("not a broad id") == ""
