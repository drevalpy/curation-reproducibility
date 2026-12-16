"""Turning the datasets' target names into HGNC symbols."""

import pytest
from upath import UPath

from data_curation.drugs.ontology.hgnc import GeneSymbols

ROWS = [
    # symbol, status, prev_symbol, alias_symbol
    ("PIM1", "Approved", "", ""),
    ("RPS6KA3", "Approved", "", "RSK2|HU-3"),
    ("KMT5A", "Approved", "SETD8", ""),
    ("HDAC1", "Approved", "", "HD1"),
    ("HDAC9", "Approved", "", "HDAC|HD7"),
    ("MAPK8", "Approved", "", "JNK1|JNK"),
    ("MAPK9", "Approved", "", "JNK2"),
    ("GENEA", "Approved", "", "SHARED"),
    ("GENEB", "Approved", "", "SHARED"),
    ("IDH2", "Approved", "", ""),
    ("KRAS", "Approved", "", ""),
    ("DHFR", "Approved", "", ""),
    ("FLT4", "Approved", "", ""),
    ("KIF11", "Approved", "", ""),
    ("OLD1", "Entry Withdrawn", "", "WITHDRAWN"),
]


@pytest.fixture
def symbols(tmp_dir: UPath) -> GeneSymbols:
    path = tmp_dir / "hgnc.tsv"
    lines = ["hgnc_id\tsymbol\tstatus\tprev_symbol\talias_symbol"]
    lines += [f"HGNC:{i}\t{symbol}\t{status}\t{prev}\t{alias}" for i, (symbol, status, prev, alias) in enumerate(ROWS)]
    path.write_text("\n".join(lines) + "\n")
    return GeneSymbols(path)


@pytest.mark.parametrize(
    ("name", "symbol"),
    [
        ("PIM1", "PIM1"),
        ("Pim1", "PIM1"),
        ("RSK2", "RPS6KA3"),
        ("SETD8", "KMT5A"),
        ("KSP", "KIF11"),
        ("IDH2(R140Q)", "IDH2"),
        ("KRAS (G12C)", "KRAS"),
        ("IDH2 R140Q mutant", "IDH2"),
        ("Dihydrofolate reductase (DHFR)", "DHFR"),
        ("VEGFR3/FLT4", "FLT4"),
    ],
)
def test_a_target_name_resolves(symbols: GeneSymbols, name: str, symbol: str) -> None:
    assert symbols.resolve(name) == symbol


@pytest.mark.parametrize("name", ["HDAC", "JNK", "SHARED", "WITHDRAWN", "Microtubule stabiliser"])
def test_families_ambiguous_aliases_and_descriptions_resolve_to_nothing(symbols: GeneSymbols, name: str) -> None:
    assert symbols.resolve(name) is None


def test_resolve_all_keeps_the_order_and_drops_duplicates(symbols: GeneSymbols) -> None:
    assert symbols.resolve_all(["RSK2", "HDAC", "RPS6KA3", "PIM1"]) == ["RPS6KA3", "PIM1"]


def test_only_approved_symbols_are_approved(symbols: GeneSymbols) -> None:
    assert "PIM1" in symbols.approved
    assert "OLD1" not in symbols.approved
