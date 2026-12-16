"""Choose one readable name per drug from the source datasets, PubChem and Probes & Drugs.

PubChem's first synonym is often an identifier rather than a name (a CAS number, a ChEMBL or
DSSTox ID, a Broad ID), sometimes a trade name (``Itrizole``) and occasionally another compound's
name. The datasets' own names are what users of the curated data know, so the rule prefers them
whenever PubChem's name does not agree with any of them, and falls back to PubChem and P&D only
where no source name is usable. Per drug with a CID, the first of these wins:

1. PubChem's name (its first synonym, tags such as ``[INN]`` stripped) if it is usable and some source
   dataset or P&D uses it too. An all-caps PubChem spelling takes the source's spelling.
2. A usable source name that PubChem lists among the CID's synonyms (confirming it names this compound).
   If PubChem's name is a word name, only a word name, or a code P&D also uses.
3. PubChem's name, if usable.
4. A usable source name, unconfirmed.
5. An NSC number a source names the drug by (``NSC23766``).
6. A PubChem synonym tagged as an INN, USAN, BAN or JAN name.
7. P&D's name, if usable.
8. The first PubChem synonym that is a word name (PubChem's codes are mostly vendor catalogue numbers).
9. A Broad ID from the sources.
10. An NSC number from GDSC's bare ``729189`` when PubChem lists ``NSC729189``, else from PubChem.
11. A Broad ID from PubChem.
12. The source name most datasets use, else PubChem's name, whatever they are.

"Usable" means a word name (``imatinib``, ``Nutlin-3``) or a development code (``SB-743921``), not a
registry identifier, CAS number, Broad ID or systematic chemical name. Registry identifiers include the
screening-library and vendor IDs PubChem often lists first (``NCI60_001048``, ``CBKinase1_008869``,
``orb1224165``), InChIKeys and a paper's ``Compound 4``; systematic names include SMILES strings and CAS
index names (``Pifithrin-.alpha.``). Among several source names, word
names beat codes, then the name more datasets use, then the shorter. Source names with a parenthesised
synonym or a comma-separated list (``Axitinib (AG-013736)``, ``Brivanib, BMS-540215``) also offer their
parts. A drug without a CID (a pseudo-ID, every combination) keeps its source name verbatim, since
``Bleomycin (50 uM)`` names a screening arm.

A confirmed source name is written as PubChem spells it (PRISM writes ``clobetasol-propionate``), PubChem's
name replaces a source name only by another word name (never ``Afuresertib hydrochloride`` by its code), and
an all-caps word name is capitalized (``Oleanolic acid``).

Two drugs never share a name: when they would (a salt and its parent under two CIDs, two GDSC IDs of one
compound), the drug screened by the most datasets keeps it, ties going to the lowest ID, and the others get
their ID appended, ``bosutinib (25102847)``.
"""

import logging
import re
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass

import pandas as pd
from rdkit import Chem, rdBase
from upath import UPath

from data_curation.drugs.ontology.ncit import normalize_name
from data_curation.response.harmonize.structures import apply_structures

logger = logging.getLogger(__name__)

PROPER, CODE, BROAD, REGISTRY, CAS, SYSTEMATIC, ODD, EMPTY = (
    "proper",
    "code",
    "broad",
    "registry",
    "cas",
    "systematic",
    "odd",
    "empty",
)
USABLE = frozenset({PROPER, CODE})

_CAS = re.compile(r"\d{2,7}-\d{2}-\d")
_REGISTRY = re.compile(
    r"(?:S?CHEMBL\d+|DTX[SC]ID\d+|RefChem:\d+|CHEBI:\d+|DB\d{5}|ZINC\d+|AKOS\w+|MLS\d+|SMR\d+|NSC[- ]?\d+"
    r"|CID[- ]?\d+|SID[- ]?\d+|BDBM\d+|KBio\w+|HMS\w+|BSPBio_\w+|SPBio_\w+|SPECTRUM\w+|NCGC\d+(?:-\d+)*"
    r"|UNII-\w+|EINECS[ \d-]+|HY-\w+|CS-\w+|MFCD\d+|GTPL\d+|Tox21_\w+|BRN \d+|AC1\w+|STK\d+|CCG-\d+"
    r"|BCP\d+|MolPort-[\d-]+|BIDD:\w+|Prestwick\w*|Opera_ID_\d+|IDI1_\d+|SR-\d+-\d+|EN\d+-\w+|Q\d{4,}"
    r"|Kinome_\d+|Lopac\w*|NCI\d+|DSSTox\w*|s\d{4}|[CD]\d{5}"
    # Screening-library and vendor IDs that PubChem lists first for many probe compounds.
    r"|NCI60_\d+|NCIChal_\d+|NCIMech_\d+|NCIStruc\d*_\d+|HTS\d+|CBKinase\d*_\d+|SpOx\d*_\d+|PK\d+Pur_\d+"
    r"|Oprea\d*_\d+|ChemDiv\d*_\d+|TCMDC-\d+|LSM-\d+|SR-\d{8,}(?:-\d+)?|orb\d+|Pharmakon\d*-\d+|Spectrum_\d+"
    # An InChIKey, a patent's compound number, a paper's "compound 4".
    r"|[A-Z]{14}-[A-Z]{10}-[A-Z]|US\d+, Compound \w+|Compound [\w-]+(?: citrate)?|Antineoplastic-\d+"
    # A molecular formula.
    r"|C\d+H\d+(?:[A-Z][a-z]?\d*)*)",
    re.IGNORECASE,
)
_NSC = re.compile(r"NSC[- ]?(?P<number>\d+)", re.IGNORECASE)
#: CAS index names: inverted (``Alanine, ... thio]-, L-``) or with dotted Greek letters (``Pifithrin-.alpha.``).
_CAS_INDEX = re.compile(r",\s*[DL]-$|,\.|\.(?:alpha|beta|gamma|delta|omega)\.", re.IGNORECASE)
#: A systematic name with its punctuation lost, ``2(2carbazol9ylethyl)benzimidazole``.
_MANGLED = re.compile(r"[a-z]{3,}\d+[a-z]{2,}", re.IGNORECASE)
#: Ring-closure digits after atoms, ``c1ccc2c(c1)``: a SMILES string, also one RDKit cannot parse.
_RING_BONDS = re.compile(r"[BCNOSPcnosp]\d")
_MIN_RING_BONDS = 2
_SMILES_CHARACTERS = re.compile(r"[=#()\[\]@]")
_SMILES_MIN_ATOMS = 6
_BROAD = re.compile(r"BRD-?[A-Z]?\d{4,}(?:-\d+-\d+-\d)?")
_TAG = re.compile(r"\s*\[[^\[\]]*\]$")
_NAME_TAGS = frozenset({"INN", "USAN", "BAN", "JAN"})
_TRAILING_PARENTHESIS = re.compile(r"^(?P<outer>[^()]+?)\s*\((?P<inner>[^()]+)\)$")
_LETTER_RUN = re.compile(r"[A-Za-z]{4,}")
_WORD = re.compile(r"[A-Za-z]{7,}")
_CHEMICAL_TOKEN = re.compile(r"\d+[,\d']*-|\[|\]|yl\b|yl[\s)-]|oxo|amino|methyl|phenyl|carbox|amide|ic acid", re.I)
_SYSTEMATIC_MIN_LENGTH = 25
_SYSTEMATIC_TOKENS = 4
_ALWAYS_SYSTEMATIC_LENGTH = 60


def strip_tags(name: str) -> str:
    """Remove trailing bracketed tags, ``Teniposide [USAN:INN]`` -> ``Teniposide``."""
    previous = None
    name = str(name).strip()
    while previous != name:
        previous, name = name, _TAG.sub("", name).strip()
    return name


def _is_systematic(name: str) -> bool:
    if len(name) > _ALWAYS_SYSTEMATIC_LENGTH or _CAS_INDEX.search(name):
        return True
    if len(name) >= _SYSTEMATIC_MIN_LENGTH and _MANGLED.search(name):
        return True
    if _is_smiles(name):
        return True
    return len(name) >= _SYSTEMATIC_MIN_LENGTH and len(_CHEMICAL_TOKEN.findall(name)) >= _SYSTEMATIC_TOKENS


def _is_smiles(name: str) -> bool:
    if " " in name or not _SMILES_CHARACTERS.search(name):
        return False
    if len(_RING_BONDS.findall(name)) >= _MIN_RING_BONDS and name != name.upper():
        return True
    with rdBase.BlockLogs():
        mol = Chem.MolFromSmiles(name)
    return mol is not None and mol.GetNumAtoms() >= _SMILES_MIN_ATOMS


def _is_proper(name: str) -> bool:
    letters = sum(char.isalpha() for char in name)
    digits = sum(char.isdigit() for char in name)
    return bool(_LETTER_RUN.search(name)) and digits * 2 <= letters


def classify(name: str, unii: frozenset[str] = frozenset()) -> str:
    """Classify a drug name.

    Args:
        name: The name.
        unii: FDA UNII codes of the compound (``85RE35306Z``), which look like development codes and are only
            recognizable because PubChem also lists them as ``UNII-85RE35306Z``.

    Returns:
        One of ``proper``, ``code``, ``broad``, ``registry``, ``cas``, ``systematic``, ``odd`` and ``empty``.
    """
    name = str(name).strip()
    checks = [
        (EMPTY, lambda n: not n or n.lower() in {"unknown", "nan", "none"}),
        (ODD, lambda n: "?" in n or "\ufffd" in n),
        (CAS, lambda n: bool(_CAS.fullmatch(n))),
        (BROAD, lambda n: bool(_BROAD.fullmatch(n))),
        (REGISTRY, lambda n: bool(_REGISTRY.fullmatch(n)) or n.upper() in unii or not any(c.isalpha() for c in n)),
        (SYSTEMATIC, _is_systematic),
        (PROPER, _is_proper),
    ]
    return next((kind for kind, check in checks if check(name)), CODE)


def _parts(name: str) -> list[str]:
    """The name itself plus the parts of a parenthesised synonym or comma-separated list."""
    parts = [name]
    match = _TRAILING_PARENTHESIS.match(name)
    if match:
        parts.extend([match["outer"].strip(), match["inner"].strip()])
    if ", " in name:
        parts.extend(part.strip() for part in name.split(","))
    return [part for part in dict.fromkeys(parts) if part]


def _tagged_name(synonym: str) -> str:
    """The name of a synonym tagged as an official non-proprietary name (``Belumosudil [INN]``), else ""."""
    match = re.fullmatch(r"(?P<name>[A-Za-z][A-Za-z \-]*?)\s*\[(?P<tags>[^\[\]]+)\]", synonym.strip())
    if match and _NAME_TAGS & set(match["tags"].split(":")):
        return match["name"]
    return ""


@dataclass(frozen=True)
class SourceName:
    """A name a source dataset gives a drug, with the number of datasets that use it."""

    name: str
    n_datasets: int


def _best(names: Iterable[SourceName]) -> str:
    ranked = sorted(names, key=lambda s: (classify(s.name) != PROPER, -s.n_datasets, len(s.name), s.name.lower()))
    return ranked[0].name if ranked else ""


@dataclass(frozen=True)
class _Evidence:
    """Everything known about one CID's names, prepared for the rule."""

    current: str
    synonyms: list[str]
    listed: frozenset[str]
    unii: frozenset[str]
    candidates: list[SourceName]
    pd_name: str
    #: PubChem's first spelling of each normalized synonym that is not all upper case.
    spellings: dict[str, str]

    def usable(self, name: str) -> bool:
        return classify(name, self.unii) in USABLE


def _agreed_current(e: _Evidence) -> str:
    """Rule 1: PubChem's name, if a source or P&D uses it too; an all-caps spelling takes a source's same letters."""
    known = {normalize_name(c.name) for c in e.candidates} | ({normalize_name(e.pd_name)} if e.pd_name else set())
    if not e.usable(e.current) or normalize_name(e.current) not in known:
        return ""
    if e.current.isupper():
        spelled = [c.name for c in e.candidates if c.name.lower() == e.current.lower() and not c.name.isupper()]
        return spelled[0] if spelled else e.current
    return e.current


def _confirmed_source(e: _Evidence) -> str:
    """Rule 2: a usable source name PubChem lists among the CID's synonyms, in PubChem's spelling.

    A word name from PubChem (usually the INN, ``Binimetinib``) is not replaced by the development code the
    screens predate it with (``MEK162``), unless Probes & Drugs names the compound by that code too: PubChem's
    first synonym of Y-27632 is ``Ximelegatran``, another drug's INN.
    """
    if classify(e.current, e.unii) == PROPER:
        pd_key = normalize_name(e.pd_name) if e.pd_name else ""
        allowed = [
            c
            for c in e.candidates
            if classify(c.name, e.unii) == PROPER or (e.usable(c.name) and normalize_name(c.name) == pd_key)
        ]
    else:
        allowed = [c for c in e.candidates if e.usable(c.name)]
    best = _best(c for c in allowed if normalize_name(c.name) in e.listed)
    if classify(best) != PROPER:
        return best
    return e.spellings.get(normalize_name(best), best)


def _broad(names: Iterable[str]) -> str:
    return next((name for name in names if classify(name) == BROAD), "")


def _source_nsc(e: _Evidence) -> str:
    """Rule 5: an NSC number a source names the drug by (``NSC23766``)."""
    return next((c.name for c in e.candidates if _NSC.fullmatch(c.name)), "")


def _nsc(e: _Evidence) -> str:
    """Rule 10: an NSC number as ``NSC<number>``, from GDSC's bare number (``729189``) or PubChem's synonyms.

    A bare number counts when PubChem lists it as ``NSC729189``.
    """
    for candidate in e.candidates:
        if candidate.name.isdigit() and normalize_name(f"NSC{candidate.name}") in e.listed:
            return f"NSC{candidate.name}"
    match = next((m for m in map(_NSC.fullmatch, e.synonyms) if m), None)
    return f"NSC{match['number']}" if match else ""


def _fallback(e: _Evidence) -> str:
    """Rule 12: the source name most datasets use, else PubChem's name, whatever they are."""
    return e.candidates[0].name if e.candidates else e.current


_RULES = [
    _agreed_current,
    _confirmed_source,
    lambda e: e.current if e.usable(e.current) else "",
    lambda e: _best(c for c in e.candidates if e.usable(c.name)),
    _source_nsc,
    lambda e: next((name for name in map(_tagged_name, e.synonyms) if name), ""),
    lambda e: e.pd_name if e.pd_name and e.usable(e.pd_name) else "",
    lambda e: next((s for s in map(strip_tags, e.synonyms) if classify(s, e.unii) == PROPER), ""),
    lambda e: _broad(c.name for c in e.candidates),
    _nsc,
    lambda e: _broad(e.synonyms),
    _fallback,
]


def choose_name(synonyms: list[str], sources: list[SourceName], pd_name: str = "") -> str:
    """Choose the name of a drug with a CID; see the module docstring for the rule.

    Args:
        synonyms: PubChem's synonyms of the CID, in PubChem's order.
        sources: Names the source datasets give the drug, most used first.
        pd_name: Probes & Drugs' name of the compound, or "".

    Returns:
        The chosen name; "" only when nothing names the drug at all.
    """
    stripped = [strip_tags(synonym) for synonym in synonyms]
    spellings: dict[str, str] = {}
    for synonym in stripped:
        if not synonym.isupper() and classify(synonym) == PROPER:
            spellings.setdefault(normalize_name(synonym), synonym)
    evidence = _Evidence(
        current=stripped[0] if stripped else "",
        synonyms=synonyms,
        listed=frozenset(normalize_name(synonym) for synonym in stripped),
        unii=frozenset(s[len("UNII-") :].upper() for s in synonyms if s.upper().startswith("UNII-")),
        candidates=[SourceName(part, s.n_datasets) for s in sources for part in _parts(s.name)],
        pd_name=pd_name,
        spellings=spellings,
    )
    name = next((name for name in (rule(evidence) for rule in _RULES) if name), "")
    # "OLEANOLIC ACID" -> "Oleanolic acid"; acronyms ("PETCM") and codes ("SB-743921") keep their capitals.
    if name.isupper() and classify(name) == PROPER and _WORD.search(name):
        return name.capitalize()
    return name


def load_source_drug_names(mapping_dir: UPath, structures: pd.DataFrame) -> dict[str, list[SourceName]]:
    """Collect the names the source datasets give every drug, keyed by canonical drug ID.

    Args:
        mapping_dir: Directory holding the per-dataset drug mapping Parquet files.
        structures: The structure table; drug IDs are rewritten onto canonical IDs before the names
            are collected.

    Returns:
        Per drug ID, its distinct source names with the number of datasets using each, most used first,
        then alphabetically, so the result does not depend on file ordering.

    Raises:
        FileNotFoundError: If there are no mapping files.
    """
    datasets: dict[tuple[str, str], set[str]] = defaultdict(set)
    paths = sorted(mapping_dir.glob("*.parquet"))
    if not paths:
        msg = f"No drug mapping files found in {mapping_dir}"
        raise FileNotFoundError(msg)
    for path in paths:
        frame = pd.read_parquet(str(path))
        frame["pubchem_id"] = frame["pubchem_id"].astype(str)
        frame = apply_structures(frame, structures)
        for drug_id, name in zip(frame["pubchem_id"], frame["DRUG_NAME"].astype(str).str.strip(), strict=True):
            if name:
                datasets[(str(drug_id), name)].add(path.stem)

    names: dict[str, list[SourceName]] = defaultdict(list)
    for (drug_id, name), used_by in datasets.items():
        names[drug_id].append(SourceName(name, len(used_by)))
    return {drug_id: sorted(found, key=lambda s: (-s.n_datasets, s.name)) for drug_id, found in names.items()}


def _id_order(drug_id: str) -> tuple[bool, int, str]:
    return not drug_id.isdigit(), int(drug_id) if drug_id.isdigit() else 0, drug_id


def disambiguate(names: pd.Series, n_datasets: dict[str, int] | None = None) -> pd.Series:
    """Append the drug ID to the names of all but one of the drugs sharing a name (case-insensitively).

    Args:
        names: Drug names indexed by drug ID.
        n_datasets: Number of datasets screening each drug ID. The drug most datasets screen keeps the
            name, ties going to the lowest ID.

    Returns:
        The names, unique across drug IDs.
    """
    counts = n_datasets or {}
    unique = names.copy()
    keys = names.str.lower()
    for _, group in names.groupby(keys):
        if len(group) == 1:
            continue
        ordered = sorted(group.index, key=lambda drug_id: (-counts.get(drug_id, 0), *_id_order(drug_id)))
        logger.info("Name '%s' is shared by %s; %s keeps it", group.iloc[0], ", ".join(ordered), ordered[0])
        for drug_id in ordered[1:]:
            unique[drug_id] = f"{names[drug_id]} ({drug_id})"
    return unique


def choose_names(
    drug_ids: list[str],
    synonyms: dict[str, list[str]],
    sources: dict[str, list[SourceName]],
    pd_names: dict[str, str],
) -> pd.Series:
    """Name every drug.

    Args:
        drug_ids: Canonical drug IDs.
        synonyms: PubChem synonyms per CID.
        sources: Source names per drug ID, from ``load_source_drug_names``.
        pd_names: Probes & Drugs name per drug ID, where it has the compound.

    Returns:
        Unique drug names indexed by drug ID; ``""`` for a drug nothing names.
    """
    chosen = {}
    for drug_id in drug_ids:
        found = sources.get(drug_id, [])
        if drug_id.isdigit():
            chosen[drug_id] = choose_name(synonyms.get(drug_id, []), found, pd_names.get(drug_id, ""))
        else:
            chosen[drug_id] = found[0].name if found else ""
    names = pd.Series(chosen, dtype=str).reindex(drug_ids).fillna("")
    named = names[names != ""]
    n_datasets = {drug_id: max((s.n_datasets for s in found), default=0) for drug_id, found in sources.items()}
    names.loc[named.index] = disambiguate(named, n_datasets)
    logger.info("Named %d of %d drugs", int((names != "").sum()), len(names))
    return names
