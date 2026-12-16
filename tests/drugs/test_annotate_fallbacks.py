"""Targets and mechanism for drugs Probes & Drugs has no curated target for."""

from typing import cast

import pandas as pd
import pytest
from upath import UPath

from data_curation.drugs.annotate_drugs import (
    NativeAnnotations,
    _apply_manual,
    _mechanism,
    annotation_status,
    fallback_targets,
)
from data_curation.drugs.mapping.annotations import ManualAnnotation
from data_curation.drugs.ontology.hgnc import GeneSymbols
from data_curation.drugs.ontology.repurposing_hub import HubEntry
from data_curation.drugs.ontology.targets import DrugTargets


class _Targets:
    genes = frozenset({"EGFR", "ERBB2", "PLK1"})
    moa_vocabulary = frozenset({"inhibitor", "agonist"})

    def classes_for_genes(self, genes: list[str]) -> dict[str, str]:
        return {f"target_class_l{i}": ("Enzymes" if i == 1 else "") for i in range(1, 6)} if genes else {}


TARGETS = cast(DrugTargets, _Targets())


@pytest.fixture
def symbols(tmp_dir: UPath) -> GeneSymbols:
    path = tmp_dir / "hgnc.tsv"
    rows = [("EGFR", ""), ("ERBB2", "HER2"), ("PLK1", ""), ("USP7", "HAUSP")]
    lines = ["symbol\tstatus\tprev_symbol\talias_symbol", *(f"{s}\tApproved\t\t{a}" for s, a in rows)]
    path.write_text("\n".join(lines) + "\n")
    return GeneSymbols(path)


def test_the_hub_wins_and_a_single_gene_is_the_target(symbols: GeneSymbols) -> None:
    hub = HubEntry("x", ("PLK inhibitor",), ("PLK1",))
    natives = NativeAnnotations(genes={"CTRP": ["EGFR"]})
    columns, source = fallback_targets(hub, natives, TARGETS, symbols)
    assert source == "RepurposingHub"
    assert (columns["target_gene"], columns["target_gene_all"], columns["target_class_l1"]) == (
        "PLK1",
        "PLK1",
        "Enzymes",
    )


def test_several_genes_leave_the_primary_target_unknown_and_unknown_genes_are_dropped(symbols: GeneSymbols) -> None:
    natives = NativeAnnotations(genes={"GDSC": ["HER2", "EGFR", "TTK and microtubules"]})
    columns, source = fallback_targets(None, natives, TARGETS, symbols)
    assert source == "GDSC"
    assert (columns["target_gene"], columns["target_gene_all"]) == ("", "EGFR|ERBB2")


def test_a_gene_probes_and_drugs_does_not_classify_is_still_a_target(symbols: GeneSymbols) -> None:
    columns, source = fallback_targets(None, NativeAnnotations(genes={"CTRP": ["USP7"]}), TARGETS, symbols)
    assert (source, columns["target_gene"]) == ("CTRP", "USP7")


def test_no_known_gene_means_no_target(symbols: GeneSymbols) -> None:
    natives = NativeAnnotations(genes={"GDSC": ["Microtubule stabiliser"]})
    columns, source = fallback_targets(None, natives, TARGETS, symbols)
    assert source == ""
    assert set(columns.values()) == {""}


def test_mechanism_from_the_hub_else_prism() -> None:
    hub = HubEntry("x", ("EGFR inhibitor", "HER2 inhibitor"), ())
    columns, source = _mechanism(hub, NativeAnnotations(), "", {"inhibitor"})
    assert (columns["moa_class"], columns["target_moa"], source) == (
        "EGFR inhibitor|HER2 inhibitor",
        "inhibitor",
        "RepurposingHub",
    )
    columns, source = _mechanism(None, NativeAnnotations(moa_classes=["dopamine receptor agonist"]), "", {"agonist"})
    assert (columns["moa_class"], columns["target_moa"], source) == ("dopamine receptor agonist", "agonist", "PRISM")


def test_a_curated_action_is_kept_and_descriptions_are_labelled() -> None:
    natives = NativeAnnotations(pathways=["Mitosis", "Mitosis"])
    natives.descriptions["CTRP"].append("inhibitor of PLK1")
    natives.descriptions["GDSC"].append("PLK1")
    columns, source = _mechanism(None, natives, "antagonist", {"inhibitor"})
    assert columns["target_moa"] == "antagonist"
    assert columns["target_pathway"] == "Mitosis"
    assert columns["target_description"] == "CTRP: inhibitor of PLK1 | GDSC: PLK1"
    assert source == ""


def _row(**values: str) -> dict[str, str]:
    columns = ["target_gene", "target_gene_all", "target_moa", "target_source", "moa_class"]
    return {column: "" for column in columns} | values


def test_a_manual_annotation_fills_only_what_the_sources_left_empty() -> None:
    manual = ManualAnnotation(("PLK1",), "PLK inhibitor", "ref")
    row = _row()
    assert _apply_manual(row, manual, TARGETS, "") == "Manual"
    assert (row["target_gene"], row["target_source"], row["moa_class"], row["target_moa"]) == (
        "PLK1",
        "Manual",
        "PLK inhibitor",
        "inhibitor",
    )
    row = _row(target_gene="EGFR", target_source="ProbesAndDrugs", moa_class="EGFR inhibitor")
    assert _apply_manual(row, manual, TARGETS, "RepurposingHub") == "RepurposingHub"
    assert (row["target_gene"], row["moa_class"]) == ("EGFR", "EGFR inhibitor")


def _status_row(drug_id: str, name: str, **values: object) -> pd.Series:
    columns = ["target_class_l1", "target_gene_all", "moa_class", "drug_role", "ncit_class"]
    base = {column: "unknown" for column in [*columns, "target_description", "target_pathway"]}
    return pd.Series({**base, "drug_name": name, "is_combination": False, **values}, name=drug_id)


@pytest.mark.parametrize(
    ("drug_id", "name", "values", "status"),
    [
        ("5291", "imatinib", {"target_gene_all": "ABL1"}, "annotated"),
        ("5291", "imatinib", {"target_description": "CTRP: inhibitor of ABL1"}, "dataset_text_only"),
        ("5291", "imatinib", {}, "unannotated"),
        ("54618771", "BRD-K63431240", {}, "undisclosed"),
        ("GDSC_1428", "IAP_5620", {}, "undisclosed"),
        ("GDSC_9", "A + B", {"is_combination": True}, "combination"),
    ],
)
def test_annotation_status(drug_id: str, name: str, values: dict, status: str) -> None:
    assert annotation_status(_status_row(drug_id, name, **values)) == status
