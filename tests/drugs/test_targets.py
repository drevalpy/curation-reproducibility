"""Probes & Drugs target lookup."""

import csv

import pytest
from upath import UPath

from data_curation.drugs.ontology.targets import CLASS_LEVELS, DrugTargets, lookup_keys

SALT = "AAAAAAAAAAAAAA-SALTSALTSA-N"
PARENT = "BBBBBBBBBBBBBB-UHFFFAOYSA-N"
PARENT_STEREO = "BBBBBBBBBBBBBB-STEREOSTER-N"

_KINASE = ["Enzymes", "Kinases (EC 2.7.x.x)", "TK: Tyrosine kinase", "", ""]
_HDAC = ["Enzymes", "Histone deacetylases (HDACs)", "", "", ""]


def _write(path: UPath, rows: list[dict[str, str]]) -> UPath:
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return path


def _target(pdid: str, gene: str, moa: str, levels: list[str], potency: str = "7") -> dict[str, str]:
    return {
        "pdid": pdid,
        "gene_name": gene,
        "moa": moa,
        "data_for_human_target": "1",
        "experimental_probe": "",
        "activity_biochemical": potency,
        "activity_cell": "",
        **dict(zip(CLASS_LEVELS, levels, strict=True)),
    }


@pytest.fixture
def targets(tmp_dir: UPath) -> DrugTargets:
    compounds = _write(
        tmp_dir / "compounds.csv",
        [
            {"pdid": "PD1", "name": "parent-without-targets", "inchikey": PARENT},
            {"pdid": "PD2", "name": "stereo-sibling", "inchikey": PARENT_STEREO},
            {"pdid": "PD3", "name": "substrate-only", "inchikey": "CCCCCCCCCCCCCC-UHFFFAOYSA-N"},
        ],
    )
    target_rows = _write(
        tmp_dir / "targets.csv",
        [
            _target("PD2", "ABL1", "inhibitor", _KINASE, "8"),
            _target("PD2", "KIT", "", _KINASE, "9"),
            _target("PD3", "CYP1A1", "substrate", ["Enzymes", "Cytochrome P450", "", "", ""]),
            _target("PD9", "EGFR", "inhibitor", _KINASE),
            _target("PD9", "HDAC1", "inhibitor", _HDAC),
        ],
    )
    return DrugTargets(compounds, target_rows)


def test_lookup_keys_try_full_keys_before_connectivity_blocks() -> None:
    assert lookup_keys([SALT, PARENT]) == [SALT, PARENT, SALT[:14], PARENT[:14]]


def test_a_salt_finds_the_stereo_sibling_of_its_parent(targets: DrugTargets) -> None:
    annotation = targets.annotate([SALT, PARENT])
    assert annotation["target_gene"] == "ABL1"
    assert annotation["target_gene_all"] == "ABL1|KIT"
    assert annotation["target_class_l2"] == "Kinases (EC 2.7.x.x)"


def test_the_name_needs_a_full_key(targets: DrugTargets) -> None:
    assert targets.name([SALT, PARENT]) == "parent-without-targets"
    assert targets.name([SALT]) == ""


def test_a_substrate_relation_is_not_a_mechanism(targets: DrugTargets) -> None:
    assert targets.annotate(["CCCCCCCCCCCCCC-UHFFFAOYSA-N"])["target_gene"] == ""


def test_classes_for_genes_keep_the_levels_all_genes_share(targets: DrugTargets) -> None:
    assert targets.classes_for_genes(["EGFR", "ABL1"])["target_class_l3"] == "TK: Tyrosine kinase"
    shared = targets.classes_for_genes(["EGFR", "HDAC1", "NOT_A_GENE"])
    assert (shared["target_class_l1"], shared["target_class_l2"]) == ("Enzymes", "")
    assert targets.classes_for_genes(["NOT_A_GENE"])["target_class_l1"] == ""


def test_the_vocabularies(targets: DrugTargets) -> None:
    assert targets.genes == {"ABL1", "KIT", "CYP1A1", "EGFR", "HDAC1"}
    assert targets.moa_vocabulary == {"inhibitor", "substrate"}
