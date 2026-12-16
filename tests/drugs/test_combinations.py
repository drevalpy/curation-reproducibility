"""Combination detection from drug names."""

import pytest

from data_curation.drugs.mapping.combinations import is_combination, split_components


@pytest.mark.parametrize(
    ("name", "components"),
    [
        ("JQ-1:UNC0638 (2:1 mol/mol)", ["JQ-1", "UNC0638"]),
        ("navitoclax:gemcitabine (1:1 mol/mol)", ["navitoclax", "gemcitabine"]),
        ("Olaparib(1495) + Temozolomide(1375)", ["Olaparib", "Temozolomide"]),
        ("(+)-JQ1 + vorinostat", ["(+)-JQ1", "vorinostat"]),
        ("BAY-MPS-combo-1 (paclitaxel 5 uM)", ["BAY-MPS1", "Paclitaxel"]),
        ("BAY-MPS-combo 2 (paclitaxel 1 uM)", ["BAY-MPS1", "Paclitaxel"]),
    ],
)
def test_combinations_are_split_into_their_components(name: str, components: list[str]) -> None:
    assert split_components(name) == components


@pytest.mark.parametrize(
    "name", ["JQ1-(+)", "UH-232-(+)", "usniacin-(+)", "atenolol-(+/-)", "(±)-nutlin-3", "imatinib"]
)
def test_an_optical_rotation_is_not_a_separator(name: str) -> None:
    assert not is_combination(name)
