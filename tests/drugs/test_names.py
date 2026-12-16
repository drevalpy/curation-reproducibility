"""Choosing one readable name per drug."""

import pandas as pd
import pytest

from data_curation.drugs.mapping.names import (
    SourceName,
    choose_name,
    choose_names,
    classify,
    disambiguate,
)


@pytest.mark.parametrize(
    ("name", "kind"),
    [
        ("imatinib", "proper"),
        ("Nutlin-3", "proper"),
        ("Obatoclax mesylate", "proper"),
        ("SB-743921", "code"),
        ("AZD6738", "code"),
        ("17-AAG", "code"),
        ("742112-33-0", "cas"),
        ("CHEMBL3188232", "registry"),
        ("RefChem:912039", "registry"),
        ("DTXSID00861532", "registry"),
        ("123829", "registry"),
        ("BRD-K58730230", "broad"),
        ("BRD5586", "broad"),
        ("KH-CB19?", "odd"),
        (
            "1-[4-Amino-7-[3-(2-propyn-1-ylamino)propyl]-5-(4-methylphenyl)-7H-pyrrolo[2,3-d]pyrimidin-6-yl]",
            "systematic",
        ),
        ("", "empty"),
        ("NCI60_001048", "registry"),
        ("CBKinase1_008869", "registry"),
        ("orb1224165", "registry"),
        ("Rneukqlfdmrmov-uhfffaoysa-n", "registry"),
        ("Compound 4", "registry"),
        ("US11572368, Compound 17", "registry"),
        ("C16H18N2O7S", "registry"),
        ("CC1=NN(C(=O)C1=NNc1ccccc1C(=O)O)c1scc(n1)c1ccccc1", "systematic"),
        ("c1ccc2c(c1)(nH)c(n2)CCn1c2ccccc2c2c1cccc2", "systematic"),
        ("2(2CARBAZOL9YLETHYL)BENZIMIDAZOLE", "systematic"),
        ("Alanine,.alpha.-diphenylbenzyl)thio]-, L-", "systematic"),
        ("Pifithrin-.alpha.", "systematic"),
        ("SR-57227A", "code"),
    ],
)
def test_classify(name: str, kind: str) -> None:
    assert classify(name) == kind


def test_a_unii_code_is_recognised_from_the_synonyms() -> None:
    assert classify("85RE35306Z") == "code"
    assert classify("85RE35306Z", frozenset({"85RE35306Z"})) == "registry"


def _sources(*names: str) -> list[SourceName]:
    return [SourceName(name, 1) for name in names]


def test_pubchem_name_shared_with_a_source_is_kept_with_tags_stripped() -> None:
    assert choose_name(["Teniposide [USAN:INN]", "VM-26"], _sources("teniposide")) == "Teniposide"


def test_an_all_caps_pubchem_name_takes_the_source_spelling() -> None:
    assert choose_name(["PACLITAXEL", "Taxol"], _sources("Paclitaxel")) == "Paclitaxel"


def test_a_cas_number_gives_way_to_the_source_name() -> None:
    assert choose_name(["742112-33-0", "AR-12", "OSU-03012"], _sources("AR-12")) == "AR-12"


def test_a_confirmed_source_name_replaces_another_pubchem_name_in_pubchems_spelling() -> None:
    assert choose_name(["Rifampicin", "Rifampin", "RIFAMPIN"], _sources("rifampin")) == "Rifampin"
    synonyms = ["CLOBETASOL PROPIONATE", "Clobetasol propionate"]
    assert choose_name(synonyms, _sources("clobetasol-propionate")) == "Clobetasol propionate"


def test_an_inn_is_not_replaced_by_a_development_code_unless_probes_and_drugs_uses_the_code() -> None:
    assert choose_name(["Binimetinib", "MEK162"], _sources("MEK162")) == "Binimetinib"
    # PubChem's first synonym of Y-27632 is another drug's INN.
    synonyms = ["Ximelegatran", "Y-27632", "Y 27632"]
    assert choose_name(synonyms, _sources("Y-27632"), pd_name="Y-27632") == "Y-27632"


def test_an_all_caps_word_name_is_capitalized_but_a_code_is_not() -> None:
    assert choose_name(["OLEANOLIC ACID"], []) == "Oleanolic acid"
    assert choose_name(["SB-743921"], []) == "SB-743921"
    assert choose_name(["PETCM"], []) == "PETCM"


def test_probes_and_drugs_naming_a_compound_by_its_broad_id_does_not_replace_a_word_name() -> None:
    synonyms = ["8,9-DIHYDROPIPLARTINE", "BRD-K26531177"]
    assert choose_name(synonyms, _sources("BRD-K26531177"), pd_name="BRD-K26531177") == "8,9-dihydropiplartine"


def test_pubchem_spellings_with_odd_characters_are_not_used() -> None:
    assert choose_name(["Ulipristal acetate", "Ulipristal?", "ulipristal"], _sources("ulipristal")) == "ulipristal"


def test_an_unconfirmed_source_name_does_not_replace_a_usable_pubchem_name() -> None:
    assert choose_name(["Fimepinostat", "CUDC-907"], _sources("Gemcitibine")) == "Fimepinostat"


def test_a_source_name_with_a_parenthesised_code_offers_its_parts() -> None:
    synonyms = ["10184653", "Afatinib", "BIBW-2992"]
    assert choose_name(synonyms, _sources("Afatinib (BIBW-2992)")) == "Afatinib"


def test_word_names_beat_codes_then_the_more_used_name_wins() -> None:
    synonyms = ["1234-56-7", "PD-0332991", "palbociclib"]
    sources = [SourceName("PD-0332991", 3), SourceName("palbociclib", 1)]
    assert choose_name(synonyms, sources) == "palbociclib"


def test_without_a_usable_source_name_an_inn_tagged_synonym_wins() -> None:
    assert choose_name(["911417-87-3", "SCHEMBL123", "Belumosudil [INN]"], _sources("911417-87-3")) == "Belumosudil"


def test_then_the_probes_and_drugs_name() -> None:
    assert choose_name(["911417-87-3", "SCHEMBL123"], [], pd_name="KD025") == "KD025"


def test_a_broad_id_is_the_last_resort_before_the_identifier() -> None:
    assert choose_name(["123-45-6"], _sources("BRD-K58730230")) == "BRD-K58730230"
    assert choose_name(["123-45-6"], []) == "123-45-6"


def test_pseudo_ids_keep_their_source_name_verbatim() -> None:
    names = choose_names(["GDSC_1", "10"], {"10": ["aspirin"]}, {"GDSC_1": _sources("Bleomycin (50 uM)")}, {})
    assert names.to_dict() == {"GDSC_1": "Bleomycin (50 uM)", "10": "aspirin"}


def test_a_shared_name_stays_with_the_most_screened_drug_then_the_lowest_id() -> None:
    names = pd.Series({"25102847": "bosutinib", "5328940": "Bosutinib", "GDSC_7": "x", "GDSC_8": "x"})
    assert disambiguate(names).to_dict() == {
        "25102847": "bosutinib (25102847)",
        "5328940": "Bosutinib",
        "GDSC_7": "x",
        "GDSC_8": "x (GDSC_8)",
    }
    assert disambiguate(names, {"25102847": 3, "5328940": 1})["5328940"] == "Bosutinib (5328940)"


def test_a_library_id_gives_way_to_the_sources_broad_id() -> None:
    assert choose_name(["CBKinase1_008869", "BRD9647"], _sources("BRD9647")) == "BRD9647"


def test_a_source_nsc_number_beats_pubchems_vendor_codes() -> None:
    assert choose_name(["orb1224165", "EX-A2113", "NSC 319726"], _sources("NSC319726")) == "NSC319726"


def test_gdscs_bare_nsc_number_becomes_an_nsc_name() -> None:
    assert choose_name(["HTS30752", "STK692644", "NSC729189"], _sources("729189")) == "NSC729189"


def test_pubchem_codes_are_not_used_when_only_word_names_would_do() -> None:
    assert choose_name(["orb1708525", "GLXC-02268"], _sources("SID 26681509")) == "SID 26681509"
