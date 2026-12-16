"""NCIt classes by name."""

from upath import UPath

from data_curation.drugs.ontology.ncit import NcitClasses


def _row(code: str, parents: str, synonyms: str, preferred: str, semantic_type: str) -> str:
    return "\t".join([code, f"<iri#{code}>", parents, synonyms, "definition", preferred, "", semantic_type])


def test_names_match_substance_concepts_only_and_unambiguously(tmp_dir: UPath) -> None:
    path = tmp_dir / "Thesaurus.txt"
    path.write_text(
        "\n".join(
            [
                _row("C1450", "C274", "Platinum Compound", "Platinum Compound", "Pharmacologic Substance"),
                _row("C274", "", "Antineoplastic Agent", "Antineoplastic Agent", "Pharmacologic Substance"),
                _row("C376", "C1450", "Cisplatin|CDDP|cis-platinum", "Cisplatin", "Pharmacologic Substance"),
                _row("C9000", "", "Cisplatin Resistance", "Cisplatin Resistance", "Finding"),
                _row("C1", "", "Duplicate", "Duplicate", "Organic Chemical"),
                _row("C2", "", "Duplicate", "Duplicate", "Organic Chemical"),
                _row("C3", "", "TC-1", "TC-1", "Organic Chemical"),
            ]
        )
        + "\n"
    )
    ncit = NcitClasses(path)
    assert ncit.codes_for_names(["CIS-PLATINUM"]) == ["C376"]
    assert ncit.codes_for_names(["Cisplatin resistance"]) == []
    assert ncit.codes_for_names(["Duplicate", "cisplatin"]) == ["C376"]
    assert ncit.codes_for_names(["TC-1"]) == []
    assert ncit.annotate(["C376"])["ncit_class"] == "Platinum Compound"
