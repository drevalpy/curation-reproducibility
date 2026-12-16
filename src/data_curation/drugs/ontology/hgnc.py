"""Turn the target names the screening datasets write into HGNC gene symbols.

GDSC names targets by protein (``RSK2``, ``ERK1``, ``PI3Kalpha``, ``SETD8``) and CTRP and PRISM by gene
symbols that HGNC has since renamed. :class:`GeneSymbols` resolves a name, in this order:

1. An approved symbol, case-insensitively (``Pim1`` is ``PIM1``).
2. A name in :data:`PROTEIN_NAMES`: GDSC's protein names and typos that HGNC does not list.
3. A previous or alias symbol that HGNC gives to exactly one gene (``SETD8`` is ``KMT5A``), unless it names a
   family: an alias that is also the stem of other symbols (``HDAC`` of ``HDAC1``, ``JNK`` of ``JNK1``) would
   pick one member at random, so it resolves to nothing.
4. For ``outer (inner)``, the inner then the outer part (``Dihydrofolate reductase (DHFR)``); for
   ``VEGFR3/FLT4``, the first part that resolves. A trailing mutation (``KRAS (G12C)``) is dropped.

Anything else (``Microtubule stabiliser``, ``DNA crosslinker``) is a description, not a gene, and resolves to
None. The table is HGNC's complete set, pinned in ``config/sources.yaml`` and fetched by
``download_hgnc``.
"""

import re
from collections import defaultdict

import pandas as pd
from upath import UPath

from data_curation.core import layout

#: Defined here rather than in ``core/layout.py``: every stage, the fits included, depends on that file.
RAW_DIR = layout.RAW / "hgnc"
FILE_NAME = "hgnc_complete_set.tsv"

#: Target names the datasets use that HGNC does not resolve, to the gene they mean.
PROTEIN_NAMES = {
    "BCR-ABL": "ABL1",
    "BRPF1B": "BRPF1",
    "CBP": "CREBBP",
    "CP11A": "CYP11A1",
    "DNAPK": "PRKDC",
    "EG5": "KIF11",
    "FGRF1": "FGFR1",
    "FXR": "NR1H4",
    "IFG1R": "IGF1R",
    "IGFR1": "IGF1R",
    "IR": "INSR",
    "KS6B1": "RPS6KB1",
    "KSP": "KIF11",
    "KSP11": "KIF11",
    "M4K2": "MAP4K2",
    "MCT1": "SLC16A1",
    "MCT4": "SLC16A3",
    "MPS1": "TTK",
    "MRCKB_HUMAN": "CDC42BPB",
    "MTORC1": "MTOR",
    "MTORC2": "MTOR",
    "NIK": "MAP3K14",
    "PI3KALPHA": "PIK3CA",
    "PI3KBETA": "PIK3CB",
    "PI3KDELTA": "PIK3CD",
    "PI3KGAMMA": "PIK3CG",
    "PK3CG": "PIK3CG",
    "PMRT5": "PRMT5",
    "POLYBROMO 1": "PBRM1",
    "PPARDELTA": "PPARD",
    "PROCASPASE-3": "CASP3",
    "PROCASPASE-7": "CASP7",
    "RNA HELICASE A": "DHX9",
    "RON": "MST1R",
    "SIR2": "SIRT1",
    "STEAROYL-COA DESATURASE": "SCD",
    "TAK1": "MAP3K7",
    "VSP34": "PIK3C3",
}

_OUTER_INNER = re.compile(r"^(?P<outer>.+?)\s*\((?P<inner>[^()]+)\)$")
#: A mutation after the gene, ``IDH2(R140Q)``, ``KRAS (G12C)``, ``IDH2 R140Q mutant``.
_MUTATION = re.compile(r"(?:\s*\(\s*|\s+)[A-Z]\d+[A-Z]\)?(?:\s+mutant)?$")
_SUFFIXES = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"


class GeneSymbols:
    """HGNC's approved symbols, with the previous and alias symbols that point at exactly one of them."""

    def __init__(self, path: UPath) -> None:
        """Load HGNC's complete set.

        Args:
            path: Tab-separated, with ``symbol``, ``status``, ``prev_symbol`` and ``alias_symbol``
                (``|``-separated) columns.
        """
        columns = ["symbol", "status", "prev_symbol", "alias_symbol"]
        table = pd.read_csv(str(path), sep="\t", dtype=str, usecols=lambda column: column in columns).fillna("")
        table = table[table["status"] == "Approved"]
        self.approved = frozenset(table["symbol"])
        self._upper = {symbol.upper(): symbol for symbol in self.approved}
        pointing: dict[str, set[str]] = defaultdict(set)
        for symbol, previous, alias in zip(table["symbol"], table["prev_symbol"], table["alias_symbol"], strict=True):
            for other in (*previous.split("|"), *alias.split("|")):
                if other:
                    pointing[other.upper()].add(symbol)
        names = set(self._upper) | set(pointing)
        self._aliases = {
            other: next(iter(symbols))
            for other, symbols in pointing.items()
            if len(symbols) == 1 and other not in self._upper and not _is_stem(other, names)
        }

    def resolve(self, name: str) -> str | None:
        """The approved symbol a target name means, or None if it names no single gene.

        Args:
            name: A target name as a dataset writes it.

        Returns:
            The symbol, or None.
        """
        name = _MUTATION.sub("", name.strip())
        symbol = self._lookup(name.upper())
        if symbol is None and (match := _OUTER_INNER.match(name)):
            symbol = self._lookup(match["inner"].strip().upper()) or self._lookup(match["outer"].strip().upper())
        if symbol is None and "/" in name:
            symbol = next((found for part in name.split("/") if (found := self._lookup(part.strip().upper()))), None)
        return symbol

    def _lookup(self, key: str) -> str | None:
        return self._upper.get(key) or PROTEIN_NAMES.get(key) or self._aliases.get(key)

    def resolve_all(self, names: list[str]) -> list[str]:
        """The distinct symbols of the names that resolve, in order."""
        return list(dict.fromkeys(symbol for symbol in map(self.resolve, names) if symbol))


def _is_stem(name: str, names: set[str]) -> bool:
    """Whether *name* plus one digit or letter is another known name: a family (``HDAC``, ``JNK``, ``PKD``)."""
    return any(f"{name}{suffix}" in names for suffix in _SUFFIXES)
