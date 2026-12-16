"""Resolve NCI Thesaurus drug classes for compounds.

NCIt is the oncology-specific classification in the stack: it places a drug
under branches such as ``EGFR-targeting Agent`` -> ``Targeted Therapy Agent`` ->
``Antineoplastic Agent``, which the broader chemical ontologies do not express.

Concepts reach us as codes, via PubChem's CID -> NCIt links. PubChem often links a
concept to one record of a drug only (cisplatin's C376 to CID 5460033, not to the
CID the datasets screen), so a drug without a link is matched by name against the
synonyms of the NCIt drug concepts instead; see ``NcitClasses.codes_for_names``.
Codes are resolved to labels and walked upwards through the ``parents`` column of
the NCIt flat file, so a very specific concept still yields a useful coarse grouping.
"""

import csv
import logging
import re
from collections import defaultdict, deque
from collections.abc import Iterable

from upath import UPath

logger = logging.getLogger(__name__)

csv.field_size_limit(10**9)

_MIN_COLUMNS = 8
_CODE, _PARENTS, _SYNONYMS, _PREFERRED, _SEMANTIC_TYPE = 0, 2, 3, 5, 7

# Semantic types of the concepts a drug name may be matched to; genes, diseases and procedures share names
# with drugs often enough ("TC1", "CMK") that matching against them would be noise.
_SUBSTANCE_TYPES = frozenset(
    {
        "Pharmacologic Substance",
        "Organic Chemical",
        "Inorganic Chemical",
        "Antibiotic",
        "Hormone",
        "Vitamin",
        "Element, Ion, or Isotope",
    }
)
# Names shorter than this (normalized) are too ambiguous to match by: "SCS", "TC-1".
_MIN_NAME_LENGTH = 5
_NON_ALNUM = re.compile(r"[^0-9a-z]")

# Broad NCIt branches worth surfacing as a grouping label, most specific first.
# Codes verified against the 26.07e release; labels are the NCIt preferred names.
_BRANCH_PRIORITY = [
    ("C163758", "Targeted Therapy Agent"),
    ("C2189", "Signal Transduction Inhibitor"),
    ("C274", "Antineoplastic Agent"),
    ("C1909", "Pharmacologic Substance"),
    ("C1908", "Drug, Food, Chemical or Biomedical Material"),
]
_MAX_DEPTH = 12


def normalize_name(name: str) -> str:
    """Lowercase a name and drop everything but letters and digits, so spellings compare equal."""
    return _NON_ALNUM.sub("", str(name).lower())


class NcitClasses:
    """Lookup of NCIt concept labels and their ancestor branches."""

    def __init__(self, flat_path: UPath) -> None:
        """Load the NCIt flat-file release.

        Args:
            flat_path: ``Thesaurus.txt`` as extracted from the NCI EVS release.
        """
        self._labels: dict[str, str] = {}
        self._parents: dict[str, list[str]] = defaultdict(list)
        self._by_name: dict[str, set[str]] = defaultdict(set)

        with flat_path.open(encoding="utf-8", errors="replace") as fh:
            for row in csv.reader(fh, delimiter="\t", quoting=csv.QUOTE_NONE):
                if len(row) >= _MIN_COLUMNS:
                    self._add(row)

        logger.info("Loaded NCI Thesaurus: %d concepts, %d substance names", len(self._labels), len(self._by_name))

    def _add(self, row: list[str]) -> None:
        """Index one concept of the flat file: its label, parents and, for a substance, its names."""
        code = row[_CODE]
        self._labels[code] = row[_PREFERRED] or row[_SYNONYMS].split("|")[0]
        self._parents[code] = [p for p in row[_PARENTS].split("|") if p]
        semantic_types = set(row[_SEMANTIC_TYPE].split("|")) if len(row) > _SEMANTIC_TYPE else set()
        if not semantic_types & _SUBSTANCE_TYPES:
            return
        for name in [row[_PREFERRED], *row[_SYNONYMS].split("|")]:
            key = normalize_name(name)
            if len(key) >= _MIN_NAME_LENGTH:
                self._by_name[key].add(code)

    def codes_for_names(self, names: Iterable[str]) -> list[str]:
        """Find the NCIt substance concept a drug's names identify.

        Args:
            names: Names of one drug, in order of preference.

        Returns:
            The code of the first name that matches exactly one substance concept (case, spaces and
            punctuation ignored), as a one-element list; empty when no name matches unambiguously.
        """
        for name in names:
            key = normalize_name(name)
            codes = self._by_name.get(key, set()) if len(key) >= _MIN_NAME_LENGTH else set()
            if len(codes) == 1:
                return list(codes)
        return []

    def _ancestors(self, code: str) -> set[str]:
        """Return the ancestor codes of a concept, breadth-first and depth-capped."""
        seen: set[str] = set()
        queue: deque[tuple[str, int]] = deque((p, 1) for p in self._parents.get(code, []))
        while queue:
            current, depth = queue.popleft()
            if current in seen or depth > _MAX_DEPTH:
                continue
            seen.add(current)
            queue.extend((p, depth + 1) for p in self._parents.get(current, []))
        return seen

    def annotate(self, codes: list[str]) -> dict[str, str]:
        """Resolve NCIt codes into grouping fields.

        Args:
            codes: NCIt codes linked to one compound.

        Returns:
            Dict with ``ncit_code`` (the first resolvable code), ``ncit_class``
            (its immediate classifying parent) and ``ncit_branch`` (the broad
            branch it falls under). Values are empty strings when unresolved.
        """
        empty = {"ncit_code": "", "ncit_class": "", "ncit_branch": ""}
        known = [code for code in codes if code in self._labels]
        if not known:
            return empty

        code = known[0]
        ancestors = set()
        for candidate in known:
            ancestors |= self._ancestors(candidate)

        parents = [self._labels[p] for p in self._parents.get(code, []) if p in self._labels]
        branch = next((label for branch_code, label in _BRANCH_PRIORITY if branch_code in ancestors), "")

        return {
            "ncit_code": code,
            "ncit_class": parents[0] if parents else "",
            "ncit_branch": branch,
        }
