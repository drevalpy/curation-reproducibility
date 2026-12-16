"""Look up mechanism-of-action classes and targets in the Broad Drug Repurposing Hub.

The Hub curates a mechanism class (``EGFR inhibitor``, ``tubulin polymerization inhibitor``) and the
HGNC symbols of the targets for about 6,800 compounds, many of them the tool compounds the screens use
and that Probes & Drugs has no curated target for. Two files of the pinned 2020-03-24 release are read:
``repurposing_drugs`` (per compound name: ``moa`` and ``target``, ``|``-separated) and
``repurposing_samples`` (per sample: the compound name with its ``broad_id``, ``InChIKey`` and
``pubchem_cid``). The Hub's data are provided for non-commercial use only.

A drug is matched on its own or its parent's InChIKey, then on its CID, then on a Broad ID stem, then
on InChIKey connectivity blocks. A key that leads to two Hub compounds (two stereoisomers with their
own entries) matches neither.
"""

import csv
import logging
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass

from upath import UPath

from data_curation.core import layout

logger = logging.getLogger(__name__)

#: Defined here rather than in ``core/layout.py``: every stage, the fits included, depends on that file.
RAW_DIR = layout.RAW / "repurposing_hub"
DRUGS_FILE = "repurposing_drugs.txt"
SAMPLES_FILE = "repurposing_samples.txt"

_SKELETON_LENGTH = 14


@dataclass(frozen=True)
class HubEntry:
    """The Hub's annotation of one compound."""

    name: str
    moa_classes: tuple[str, ...]
    genes: tuple[str, ...]


def _rows(path: UPath) -> list[dict[str, str]]:
    """Rows of a Hub table; lines starting with ``!`` are its metadata header."""
    with path.open(encoding="utf-8", errors="replace") as fh:
        return list(csv.DictReader((line for line in fh if not line.startswith("!")), delimiter="\t"))


def _split(value: str | None) -> tuple[str, ...]:
    return tuple(sorted({part.strip() for part in (value or "").split("|") if part.strip()}))


class RepurposingHub:
    """The Hub's compounds, indexed by InChIKey, CID and Broad ID."""

    def __init__(self, drugs_path: UPath, samples_path: UPath) -> None:
        """Load the Hub's drug and sample tables.

        Args:
            drugs_path: ``repurposing_drugs_<date>.txt``.
            samples_path: ``repurposing_samples_<date>.txt``.
        """
        self._entries: dict[str, HubEntry] = {}
        for row in _rows(drugs_path):
            moa, genes = _split(row.get("moa")), _split(row.get("target"))
            if row.get("pert_iname") and (moa or genes):
                self._entries[row["pert_iname"]] = HubEntry(row["pert_iname"], moa, genes)

        self._index: dict[str, set[str]] = defaultdict(set)
        for row in _rows(samples_path):
            name = row.get("pert_iname") or ""
            if name not in self._entries:
                continue
            inchikey = (row.get("InChIKey") or "").strip()
            if inchikey:
                self._index[f"key:{inchikey}"].add(name)
                self._index[f"skeleton:{inchikey[:_SKELETON_LENGTH]}"].add(name)
            cid = (row.get("pubchem_cid") or "").strip()
            if cid.isdigit():
                self._index[f"cid:{cid}"].add(name)
            broad_id = (row.get("broad_id") or "").strip()
            if broad_id:
                self._index[f"broad:{broad_id[:13]}"].add(name)

        logger.info("Loaded the Drug Repurposing Hub: %d annotated compounds", len(self._entries))

    def match(self, inchikeys: Iterable[str], cid: str = "", broad_ids: Iterable[str] = ()) -> HubEntry | None:
        """Find the Hub's entry for one drug.

        Args:
            inchikeys: Full InChIKeys of the drug, most specific first (its own, its parent's).
            cid: The drug's PubChem CID, or "".
            broad_ids: Broad compound ID stems (``BRD-K88510285``) the datasets give the drug.

        Returns:
            The entry, or None when no key leads to exactly one Hub compound.
        """
        full = [key for key in inchikeys if key]
        keys = [
            *(f"key:{key}" for key in full),
            *([f"cid:{cid}"] if cid else []),
            *(f"broad:{broad_id}" for broad_id in broad_ids if broad_id),
            *(f"skeleton:{key[:_SKELETON_LENGTH]}" for key in full),
        ]
        for key in keys:
            names = self._index.get(key, set())
            if len(names) == 1:
                return self._entries[next(iter(names))]
            if names:
                logger.debug("Hub key %s is ambiguous: %s", key, sorted(names))
        return None
