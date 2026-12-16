"""Which PubChem records are one drug: salts and drawings with less stereo."""

from rdkit import Chem

from data_curation.drugs import identity
from data_curation.drugs.identity import Curation, Record, assign_identities, refines, salt_parent

# Alanine: L, D and without stereo, and L-alanine hydrochloride and sodium L-alaninate.
L_ALA, D_ALA, ALA = "C[C@H](N)C(=O)O", "C[C@@H](N)C(=O)O", "CC(N)C(=O)O"
L_ALA_HCL, NA_L_ALA = "C[C@H](N)C(=O)O.Cl", "C[C@H](N)C(=O)[O-].[Na+]"
L_KEY, D_KEY, KEY = "QNAYBMKLOCPYGJ-REOHCLBHSA-N", "QNAYBMKLOCPYGJ-UWTATZPHSA-N", "QNAYBMKLOCPYGJ-UHFFFAOYSA-N"


def _mol(smiles: str) -> Chem.Mol:
    mol = Chem.MolFromSmiles(smiles)
    assert mol is not None
    return mol


class TestSaltParent:
    def test_a_hydrochloride_and_a_sodium_salt_reduce_to_the_parent(self) -> None:
        assert salt_parent(L_ALA_HCL) == L_KEY
        assert salt_parent(NA_L_ALA) == L_KEY

    def test_a_second_drug_is_not_a_counter_ion(self) -> None:
        assert salt_parent("C[C@H](N)C(=O)O.CC(=O)Nc1ccc(O)cc1") is None

    def test_a_metal_is_not_stripped(self) -> None:
        assert salt_parent("N.N.Cl[Pt]Cl") is None

    def test_an_unparsable_smiles_has_no_parent(self) -> None:
        assert salt_parent("not a smiles") is None


class TestRefines:
    def test_a_defined_centre_refines_an_undefined_one(self) -> None:
        assert refines(_mol(L_ALA), _mol(ALA))
        assert not refines(_mol(ALA), _mol(L_ALA))

    def test_the_other_enantiomer_does_not(self) -> None:
        assert not refines(_mol(D_ALA), _mol(L_ALA))


def _records(**records: tuple[str, str, set[str]]) -> list[Record]:
    return [Record(cid, key, smiles, frozenset(names)) for cid, (smiles, key, names) in records.items()]


class TestSalts:
    def test_a_salt_moves_onto_its_free_base_even_with_a_lower_cid(self) -> None:
        records = _records(**{"1": (L_ALA_HCL, "SALTKEY-N", {"x"}), "5": (L_ALA, L_KEY, {"y"})})
        result = assign_identities(records, {}, Curation())
        assert result.canonical == {"1": "5", "5": "5"}
        assert result.rule == {"1": identity.SALT, "5": identity.OWN}

    def test_records_with_one_inchikey_go_to_the_lowest_cid(self) -> None:
        records = _records(**{"10": (L_ALA, L_KEY, set()), "9": (L_ALA, L_KEY, set())})
        result = assign_identities(records, {}, Curation())
        assert result.canonical == {"10": "9", "9": "9"}
        assert result.rule["10"] == identity.SAME_INCHIKEY


class TestStereo:
    def test_a_less_specific_record_moves_where_pubchem_resolves_its_name(self) -> None:
        records = _records(**{"1": (ALA, KEY, {"alanine"}), "2": (L_ALA, L_KEY, {"L-alanine"})})
        result = assign_identities(records, {"alanine": L_KEY}, Curation())
        assert result.canonical["1"] == "2"
        assert result.rule["1"] == identity.STEREO
        assert not result.undecided

    def test_a_name_resolving_to_the_less_specific_record_keeps_two_drugs(self) -> None:
        records = _records(**{"1": (ALA, KEY, {"DL-alanine"}), "2": (L_ALA, L_KEY, {"L-alanine"})})
        result = assign_identities(records, {"DL-alanine": KEY}, Curation())
        assert result.canonical == {"1": "1", "2": "2"}
        assert not result.undecided

    def test_one_dataset_name_on_two_records_merges_them(self) -> None:
        records = _records(**{"1": (ALA, KEY, {"Alanine"}), "2": (L_ALA, L_KEY, {"alanine"})})
        result = assign_identities(records, {}, Curation())
        assert result.canonical["1"] == "2"

    def test_a_pair_nothing_decides_is_reported(self) -> None:
        records = _records(**{"1": (ALA, KEY, {"compound a"}), "2": (L_ALA, L_KEY, {"compound b"})})
        result = assign_identities(records, {}, Curation())
        assert [pair[:2] for pair in result.undecided] == [("1", "2")]

    def test_two_enantiomers_under_one_name_are_reported(self) -> None:
        records = _records(**{"1": (D_ALA, D_KEY, {"alanine"}), "2": (L_ALA, L_KEY, {"alanine"})})
        result = assign_identities(records, {}, Curation())
        assert [pair[:2] for pair in result.undecided] == [("1", "2")]

    def test_two_enantiomers_under_different_names_are_two_drugs(self) -> None:
        records = _records(**{"1": (D_ALA, D_KEY, {"D-alanine"}), "2": (L_ALA, L_KEY, {"L-alanine"})})
        result = assign_identities(records, {}, Curation())
        assert result.canonical == {"1": "1", "2": "2"}
        assert not result.undecided


class TestCuration:
    def test_a_distinct_pair_is_not_merged_or_reported(self) -> None:
        records = _records(**{"1": (ALA, KEY, {"alanine"}), "2": (L_ALA, L_KEY, {"alanine"})})
        result = assign_identities(records, {}, Curation(distinct=frozenset({frozenset({"1", "2"})})))
        assert result.canonical == {"1": "1", "2": "2"}
        assert not result.undecided

    def test_a_same_drug_entry_merges_and_settles_the_pair(self) -> None:
        records = _records(**{"1": (ALA, KEY, {"compound a"}), "2": (L_ALA, L_KEY, {"compound b"})})
        result = assign_identities(records, {}, Curation(same={"1": "2"}))
        assert result.canonical["1"] == "2"
        assert result.rule["1"] == identity.CURATED
        assert not result.undecided

    def test_a_same_drug_entry_moves_the_whole_salt_group(self) -> None:
        records = _records(
            **{"1": (L_ALA_HCL, "SALTKEY-N", set()), "5": (L_ALA, L_KEY, set()), "7": (D_ALA, D_KEY, set())}
        )
        result = assign_identities(records, {}, Curation(same={"1": "7"}))
        assert result.canonical == {"1": "7", "5": "7", "7": "7"}


def test_tautomers_under_one_name_are_one_drug() -> None:
    # 2-hydroxypyridine and 2-pyridone: one compound, two PubChem records.
    records = _records(
        **{
            "1": ("Oc1ccccn1", "UBQKCCHYAOITMY-UHFFFAOYSA-N", {"2-pyridone"}),
            "2": ("O=c1cccc[nH]1", "TWOPYRIDONEKEY-N", {"2-Pyridone"}),
        }
    )
    result = assign_identities(records, {"2-pyridone": "TWOPYRIDONEKEY-N"}, Curation())
    assert result.canonical == {"1": "2", "2": "2"}
    assert result.rule["1"] == identity.SAME_NAME
