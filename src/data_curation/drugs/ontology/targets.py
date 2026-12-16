"""Resolve target-based drug classification from the Probes & Drugs export.

Probes & Drugs redistributes two target family classifications already flattened
into levels per target, which is what makes multi-resolution grouping possible
without walking a tree ourselves. Its column headers are swapped: the columns
headed ``ChEMBL [LEVEL 1-5]`` hold the IUPHAR/BPS Guide to Pharmacology families
(``Enzymes`` > ``Kinases (EC 2.7.x.x)`` > ``TK: Tyrosine kinase``), and those
headed ``GTOPDB`` hold the ChEMBL protein classification (``Enzyme`` > ``Kinase``
> ``Protein Kinase``). ``target_class_l1``..``l5`` are the Guide to Pharmacology
families, read from the columns headed ``ChEMBL``.

The export lists *every measured* target of a compound, including weak screening
hits. Picking the most potent row outright produces badly wrong annotations
(camptothecin resolves to LMNA, and 3-nitropropionic acid to a helicase). Rows are
therefore gated to those that P&D has curated a mechanism of action for, or that
the compound is a designated chemical probe against. A curated "substrate" or
"cofactor" relation is not a mechanism (indirubin is a CYP1A1 substrate) and does
not pass the gate. Compounds with no such row are left unannotated rather than
being given a plausible-looking guess.

A compound is looked up under several keys, most specific first: its own InChIKey,
its standardized parent's (a salt's free base), then the connectivity block of
each, which matches across stereo forms. P&D often holds one compound under several
records of one connectivity, only some of which carry curated targets, so every
record of a key is considered and the first key with a gated target wins.
"""

import csv
import logging
from collections import Counter, defaultdict
from collections.abc import Iterable

from upath import UPath

logger = logging.getLogger(__name__)

# Some P&D target rows carry very long semicolon-joined gene lists.
csv.field_size_limit(10**9)

#: Guide to Pharmacology family levels; P&D heads them "ChEMBL" (see the module docstring).
CLASS_LEVELS = [f"ChEMBL [LEVEL {i}]" for i in range(1, 6)]
_N_LEVELS = len(CLASS_LEVELS)
_SKELETON_LENGTH = 14

#: Curated relations that say what happens to the compound, not what it does to the target.
_NOT_A_MECHANISM = frozenset({"substrate", "cofactor"})


def _potency(row: dict[str, str]) -> float:
    """Return the strongest reported activity for a target row.

    P&D reports pActivity values, so larger is more potent. Rows without any
    measurement sort last but remain eligible.
    """
    values = []
    for key in ("activity_biochemical", "activity_cell"):
        try:
            values.append(float(row.get(key) or ""))
        except ValueError:
            continue
    return max(values, default=-1.0)


def _moa_tokens(moa: str) -> set[str]:
    return {token.strip() for token in moa.split(";") if token.strip()}


def empty_annotation() -> dict[str, str]:
    """The target fields with nothing resolved."""
    return {
        "target_gene": "",
        "target_gene_all": "",
        "target_moa": "",
        **{f"target_class_l{i}": "" for i in range(1, _N_LEVELS + 1)},
    }


def lookup_keys(inchikeys: Iterable[str]) -> list[str]:
    """Order InChIKeys for lookup: every full key first, then every connectivity block, without repeats.

    Args:
        inchikeys: Full InChIKeys of one compound, most specific first (its own, its parent's).

    Returns:
        The keys to try, in order.
    """
    full = [key for key in inchikeys if key]
    skeletons = [key[:_SKELETON_LENGTH] for key in full]
    return list(dict.fromkeys([*full, *skeletons]))


class DrugTargets:
    """Lookup of Probes & Drugs target classification, keyed by InChIKey."""

    def __init__(self, compounds_path: UPath, targets_path: UPath) -> None:
        """Load the Probes & Drugs compound and target exports.

        Args:
            compounds_path: Compound export with ``inchikey``, ``pdid`` and ``name``.
            targets_path: Target export with the classification levels.
        """
        self._by_key: dict[str, list[dict[str, str]]] = defaultdict(list)
        self._targets: dict[str, list[dict[str, str]]] = defaultdict(list)

        self.moa_vocabulary: set[str] = set()
        self._load_compounds(compounds_path)
        self._gene_paths = self._load_targets(targets_path)

        logger.info(
            "Loaded Probes & Drugs: %d compounds, %d with target rows, %d classified human genes",
            sum(len(rows) for key, rows in self._by_key.items() if len(key) > _SKELETON_LENGTH),
            len(self._targets),
            len(self._gene_paths),
        )

    def _load_compounds(self, path: UPath) -> None:
        """Index every compound record under its InChIKey and its connectivity block, in ``pdid`` order."""
        with path.open(encoding="utf-8", errors="replace") as fh:
            for row in csv.DictReader(fh):
                inchikey = row.get("inchikey")
                if inchikey:
                    self._by_key[inchikey].append(row)
                    self._by_key[inchikey[:_SKELETON_LENGTH]].append(row)
        for compounds in self._by_key.values():
            compounds.sort(key=lambda row: row["pdid"])

    def _load_targets(self, path: UPath) -> dict[str, tuple[str, ...]]:
        """Read the target rows; return each human gene's family path, the one its rows give most often."""
        paths: dict[str, Counter[tuple[str, ...]]] = defaultdict(Counter)
        with path.open(encoding="utf-8", errors="replace") as fh:
            for row in csv.DictReader(fh):
                self._targets[row["pdid"]].append(row)
                self.moa_vocabulary |= _moa_tokens(row.get("moa") or "")
                gene = row.get("gene_name") or ""
                path_levels = tuple(row.get(column) or "" for column in CLASS_LEVELS)
                if gene and row.get("data_for_human_target") == "1" and path_levels[0]:
                    paths[gene][path_levels] += 1
        # Ties go to the lexically first path, so the choice does not depend on row order.
        return {gene: min(counts, key=lambda p: (-counts[p], p)) for gene, counts in paths.items()}

    @property
    def genes(self) -> frozenset[str]:
        """Gene symbols of the classified human targets, the vocabulary native target lists are checked against."""
        return frozenset(self._gene_paths)

    def _primary(self, rows: list[dict[str, str]]) -> dict[str, str] | None:
        """Select the target that best represents the compound's mechanism."""
        candidates = [
            row
            for row in rows
            if row.get("data_for_human_target") == "1"
            and (row.get("experimental_probe") == "1" or bool(_moa_tokens(row.get("moa") or "") - _NOT_A_MECHANISM))
        ]
        if not candidates:
            return None
        return max(candidates, key=lambda row: (row.get("experimental_probe") == "1", _potency(row)))

    def _best(self, inchikeys: Iterable[str]) -> tuple[dict[str, str], dict[str, str]] | None:
        """Find the first key with a gated target: the compound record and its primary target row."""
        for key in lookup_keys(inchikeys):
            found = []
            for compound in self._by_key.get(key, []):
                primary = self._primary(self._targets.get(compound["pdid"], []))
                if primary is not None:
                    found.append((compound, primary))
            if found:
                return max(found, key=lambda pair: (pair[1].get("experimental_probe") == "1", _potency(pair[1])))
        return None

    def name(self, inchikeys: Iterable[str]) -> str:
        """P&D's name for the compound, matched on a full InChIKey only (connectivity matches can be another isomer).

        Args:
            inchikeys: Full InChIKeys of one compound, most specific first.

        Returns:
            The name, or "" when no record has one of the keys.
        """
        for key in inchikeys:
            for compound in self._by_key.get(key, []) if key and len(key) > _SKELETON_LENGTH else []:
                if compound.get("name"):
                    return compound["name"]
        return ""

    def annotate(self, inchikeys: Iterable[str]) -> dict[str, str]:
        """Resolve the target classification of one compound.

        Args:
            inchikeys: Full InChIKeys of the compound, most specific first: its own, then its parent's.

        Returns:
            Dict with ``target_gene``, ``target_gene_all``, ``target_moa`` and
            ``target_class_l1``..``target_class_l5``. Values are empty strings
            where nothing could be resolved.
        """
        best = self._best(inchikeys)
        if best is None:
            return empty_annotation()
        compound, primary = best

        rows = self._targets.get(compound["pdid"], [])
        all_genes = sorted({row["gene_name"] for row in rows if row.get("gene_name")})
        annotation = {
            "target_gene": primary.get("gene_name", ""),
            "target_gene_all": "|".join(all_genes),
            "target_moa": primary.get("moa", ""),
        }
        for index, column in enumerate(CLASS_LEVELS, start=1):
            annotation[f"target_class_l{index}"] = primary.get(column) or ""
        return annotation

    def classes_for_genes(self, genes: Iterable[str]) -> dict[str, str]:
        """Family levels the given targets share, for a target list that comes without a classification.

        Args:
            genes: Target gene symbols of one compound.

        Returns:
            ``target_class_l1``..``l5`` down to the deepest level on which every classified gene agrees;
            the levels below, and all of them when no gene is classified, are empty strings.
        """
        paths = [self._gene_paths[gene] for gene in genes if gene in self._gene_paths]
        shared: dict[str, str] = {f"target_class_l{i}": "" for i in range(1, _N_LEVELS + 1)}
        for index in range(_N_LEVELS):
            values = {path[index] for path in paths}
            if len(values) != 1 or not next(iter(values)):
                break
            shared[f"target_class_l{index + 1}"] = values.pop()
        return shared
