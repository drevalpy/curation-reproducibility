"""Decide which PubChem records are one drug: salts, drawings with less stereo, and one dataset name.

``resolve_drug_structures`` gives every drug ID one canonical ID. Besides identical InChIKeys, three kinds of
records name one drug, and this module decides them. Everything here is pure; the stage does the PubChem
requests.

* **Salt.** A record whose other fragments are all inert counter-ions (chloride, mesylate, sodium, water,
  ...) is the same drug as its parent: the datasets dose in µM, so the counter-ion changes nothing. A record
  with any other fragment (a metal, a second drug, an unknown acid) is never stripped.
* **Stereo.** A record that leaves stereo undefined that another record of the same skeleton defines (the
  study drew SN-38 without stereo) is moved onto that record only if PubChem resolves the name the
  dataset used to the more specific record. If the name resolves to the less specific record itself
  (``1-methyl-DL-tryptophan`` is not indoximod), the two are different drugs.
* **One name.** Records of one skeleton that the datasets call by the same name (two drawings of one
  compound, or tautomers PubChem keeps apart, such as the keto and enol forms of PAC-1) are one drug,
  under the record PubChem resolves the name to.

The skeleton ignores stereo and tautomerism. A pair that no rule decides must be decided in
``mapping/equivalences.py``: :func:`assign_identities` reports it as undecided.
"""

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import cache

from rdkit import Chem, rdBase
from rdkit.Chem.MolStandardize import rdMolStandardize

from data_curation.drugs.prism_structures import count_specified_stereo, tautomer_key

#: Identity rules recorded per drug ID, in ``structures.parquet``'s ``identity_rule`` column.
OWN = "own"
SAME_INCHIKEY = "inchikey"
SALT = "salt"
STEREO = "stereo"
SAME_NAME = "same_name"
CURATED = "curated"

#: Counter-ions and solvents that may be stripped from a salt, as neutral molecules.
INERT_FRAGMENTS = {
    "acetic acid": "CC(=O)O",
    "benzenesulfonic acid": "O=S(=O)(O)c1ccccc1",
    "camphorsulfonic acid": "CC1(C)C2CCC1(CS(=O)(=O)O)C(=O)C2",
    "citric acid": "O=C(O)CC(O)(CC(=O)O)C(=O)O",
    "dimethyl sulfoxide": "CS(C)=O",
    "ethanol": "CCO",
    "ethanesulfonic acid": "CCS(=O)(=O)O",
    "fumaric/maleic acid": "O=C(O)C=CC(=O)O",
    "hydrogen bromide": "Br",
    "hydrogen chloride": "Cl",
    "hydrogen fluoride": "F",
    "hydrogen iodide": "I",
    "isethionic acid": "O=S(=O)(O)CCO",
    "lactic acid": "CC(O)C(=O)O",
    "malic acid": "O=C(O)CC(O)C(=O)O",
    "meglumine": "CNCC(O)C(O)C(O)C(O)CO",
    "methanesulfonic acid": "CS(=O)(=O)O",
    "naphthalenedisulfonic acid": "O=S(=O)(O)c1cccc2c(S(=O)(=O)O)cccc12",
    "nitric acid": "O=[N+]([O-])O",
    "oxalic acid": "O=C(O)C(=O)O",
    "phosphoric acid": "O=P(O)(O)O",
    "succinic acid": "O=C(O)CCC(=O)O",
    "sulfuric acid": "O=S(=O)(O)O",
    "tartaric acid": "O=C(O)C(O)C(O)C(=O)O",
    "toluenesulfonic acid": "Cc1ccc(S(=O)(=O)O)cc1",
    "trifluoroacetic acid": "O=C(O)C(F)(F)F",
    "tromethamine": "NC(CO)(CO)CO",
    "water": "O",
}
#: Inert single atoms besides those above: sodium, magnesium, potassium, calcium. Lithium is a drug.
_INERT_ATOMS = frozenset({11, 12, 19, 20})
_SKELETON = 14  # first InChIKey block: connectivity without stereo
_MAX_MATCHES = 1000


def _parse(smiles: str) -> Chem.Mol | None:
    with rdBase.BlockLogs():
        return Chem.MolFromSmiles(smiles) if smiles else None


def _neutral_key(mol: Chem.Mol) -> str:
    with rdBase.BlockLogs():
        return Chem.MolToInchiKey(rdMolStandardize.Uncharger().uncharge(mol)) or ""


@cache
def _inert_skeletons() -> frozenset[str]:
    mols = (_parse(smiles) for smiles in INERT_FRAGMENTS.values())
    return frozenset(_neutral_key(mol)[:_SKELETON] for mol in mols if mol is not None)


def _is_inert(fragment: Chem.Mol) -> bool:
    if fragment.GetNumAtoms() == 1 and fragment.GetAtomWithIdx(0).GetAtomicNum() in _INERT_ATOMS:
        return True
    return _neutral_key(fragment)[:_SKELETON] in _inert_skeletons()


def salt_parent(smiles: str) -> str | None:
    """InChIKey of the drug in a record, with inert counter-ions stripped and charges neutralized.

    Args:
        smiles: The record's SMILES.

    Returns:
        The parent's InChIKey, or None when the SMILES does not parse or holds a fragment other than the
        largest one that is not an inert counter-ion (so the record is not a plain salt).
    """
    mol = _parse(smiles)
    if mol is None:
        return None
    with rdBase.BlockLogs():
        fragments = Chem.GetMolFrags(mol, asMols=True)
    parent = max(fragments, key=lambda fragment: (fragment.GetNumHeavyAtoms(), fragment.GetNumAtoms()))
    key = _neutral_key(parent)
    if not key or _is_inert(parent):
        return None
    if any(_neutral_key(fragment) != key and not _is_inert(fragment) for fragment in fragments):
        return None
    return key


def _parent_mol(smiles: str) -> Chem.Mol | None:
    """The largest fragment, neutralized, with its stereo perceived."""
    mol = _parse(smiles)
    if mol is None:
        return None
    with rdBase.BlockLogs():
        parent = max(Chem.GetMolFrags(mol, asMols=True), key=lambda fragment: fragment.GetNumHeavyAtoms())
        parent = rdMolStandardize.Uncharger().uncharge(parent)
        Chem.AssignStereochemistry(parent, cleanIt=True, force=True)
    return parent


def _centres(mol: Chem.Mol) -> dict[int, str]:
    return dict(Chem.FindMolChiralCenters(mol, includeUnassigned=False, useLegacyImplementation=False))


def _bond_labels(mol: Chem.Mol) -> dict[frozenset[int], Chem.BondStereo]:
    return {
        frozenset((bond.GetBeginAtomIdx(), bond.GetEndAtomIdx())): bond.GetStereo()
        for bond in mol.GetBonds()
        if bond.GetStereo() in (Chem.BondStereo.STEREOE, Chem.BondStereo.STEREOZ)
    }


def refines(specific: Chem.Mol, general: Chem.Mol) -> bool:
    """Whether *specific* defines strictly more stereo than *general* and agrees with all of it.

    Args:
        specific: Parent of the candidate more specific record.
        general: Parent of the candidate less specific record, of the same skeleton.

    Returns:
        True if some atom mapping between the two keeps every R/S centre and E/Z bond that *general*
        defines, and *specific* defines more.
    """
    if count_specified_stereo(specific) <= count_specified_stereo(general):
        return False
    if specific.GetNumHeavyAtoms() != general.GetNumHeavyAtoms():
        return False
    centres, bonds = _centres(general), _bond_labels(general)
    specific_centres, specific_bonds = _centres(specific), _bond_labels(specific)
    with rdBase.BlockLogs():
        matches = specific.GetSubstructMatches(general, uniquify=False, maxMatches=_MAX_MATCHES)
    for match in matches:
        if all(specific_centres.get(match[atom]) == label for atom, label in centres.items()) and all(
            specific_bonds.get(frozenset(match[atom] for atom in pair)) == label for pair, label in bonds.items()
        ):
            return True
    return False


@dataclass(frozen=True)
class Record:
    """One PubChem record of a drug ID in the mapping files.

    Attributes:
        cid: The drug ID.
        inchikey: PubChem's InChIKey of the record.
        smiles: PubChem's isomeric SMILES.
        names: The names the datasets map to this CID.
    """

    cid: str
    inchikey: str
    smiles: str
    names: frozenset[str] = frozenset()


@dataclass
class Identities:
    """Outcome of :func:`assign_identities`.

    Attributes:
        canonical: Every record's canonical CID.
        rule: Every record's identity rule (``own`` for a canonical record).
        undecided: Pairs of canonical CIDs of one skeleton that no rule decides, with the reason.
    """

    canonical: dict[str, str] = field(default_factory=dict)
    rule: dict[str, str] = field(default_factory=dict)
    undecided: list[tuple[str, str, str]] = field(default_factory=list)


def group_key(record: Record) -> str:
    """The identity a record is grouped by: a plain salt's or ion's parent InChIKey, else PubChem's InChIKey."""
    if "." in record.smiles or not record.inchikey.endswith("-N"):
        return salt_parent(record.smiles) or record.inchikey
    return record.inchikey


def _merge_salts(records: list[Record]) -> Identities:
    """Group records by :func:`group_key`; the record that is the parent itself (the free base) is canonical."""
    groups: dict[str, list[Record]] = {}
    for record in records:
        groups.setdefault(group_key(record), []).append(record)
    result = Identities()
    for key, members in groups.items():
        canonical = _free_base(key, members)
        for member in members:
            result.canonical[member.cid] = canonical.cid
            result.rule[member.cid] = _salt_rule(member, canonical)
    return result


def _free_base(key: str, members: list[Record]) -> Record:
    """The lowest CID among the members that are the parent itself, else the lowest CID."""
    free = [member for member in members if member.inchikey == key] or members
    return min(free, key=lambda member: int(member.cid))


def _salt_rule(member: Record, canonical: Record) -> str:
    if member.cid == canonical.cid:
        return OWN
    return SAME_INCHIKEY if member.inchikey == canonical.inchikey else SALT


def _normalize(name: str) -> str:
    """Case, spaces, hyphens and underscores do not tell drugs apart; stereo descriptors such as ``(-)`` do."""
    return re.sub(r"[\s_-]", "", name.lower())


def _shared_names(first: set[str], second: set[str]) -> set[str]:
    """The names of either record that both records are called by, up to :func:`_normalize`."""
    common = {_normalize(name) for name in first} & {_normalize(name) for name in second}
    return {name for name in first | second if _normalize(name) in common}


@dataclass(frozen=True)
class StereoPair:
    """Two canonical records of one skeleton; *specific* refines *general*, or neither refines the other.

    Attributes:
        general: The less specific CID (or the lower one when neither refines the other).
        specific: The more specific CID.
        refined: Whether *specific* refines *general*.
    """

    general: str
    specific: str
    refined: bool


def _skeleton(record: Record) -> str:
    """Connectivity without stereo, tautomer-insensitive: PubChem keeps keto and enol drawings apart."""
    parent = _parent_mol(record.smiles)
    smiles = Chem.MolToSmiles(parent) if parent is not None else ""
    return tautomer_key(smiles) or group_key(record)[:_SKELETON]


def stereo_pairs(records: list[Record], canonical: Mapping[str, str]) -> list[StereoPair]:
    """Pairs of canonical records that share a skeleton and need a decision.

    A pair needs one when one record refines the other, or when the two define different stereo but a
    dataset uses the same name for both.

    Args:
        records: All records.
        canonical: Each record's canonical CID after the salt step.

    Returns:
        The pairs, in CID order.
    """
    by_cid = {record.cid: record for record in records}
    names = _names_by_canonical(records, canonical)
    skeletons: dict[str, list[str]] = {}
    for cid in sorted(set(canonical.values()), key=int):
        skeletons.setdefault(_skeleton(by_cid[cid]), []).append(cid)

    pairs = []
    for cids in skeletons.values():
        mols = {cid: _parent_mol(by_cid[cid].smiles) for cid in cids}
        for i, first in enumerate(cids):
            for second in cids[i + 1 :]:
                pair = _pair(first, second, mols, names)
                if pair is not None:
                    pairs.append(pair)
    return pairs


def _pair(
    first: str, second: str, mols: Mapping[str, Chem.Mol | None], names: Mapping[str, set[str]]
) -> StereoPair | None:
    one, two = mols[first], mols[second]
    if one is None or two is None:
        return None
    if refines(two, one):
        return StereoPair(first, second, refined=True)
    if refines(one, two):
        return StereoPair(second, first, refined=True)
    return StereoPair(first, second, refined=False) if _shared_names(names[first], names[second]) else None


def _names_by_canonical(records: list[Record], canonical: Mapping[str, str]) -> dict[str, set[str]]:
    names: dict[str, set[str]] = {}
    for record in records:
        names.setdefault(canonical[record.cid], set()).update(record.names)
    return names


def names_to_look_up(records: list[Record], canonical: Mapping[str, str], pairs: list[StereoPair]) -> set[str]:
    """The dataset names that decide the pairs, for a PubChem name lookup.

    These are the names both records of a pair are called by, and the names of the less specific record
    of a refined pair.
    """
    names = _names_by_canonical(records, canonical)
    found: set[str] = set()
    for pair in pairs:
        found |= _shared_names(names[pair.general], names[pair.specific])
        if pair.refined:
            found |= names[pair.general]
    return found


@dataclass(frozen=True)
class Curation:
    """Decisions made by hand, from ``mapping/equivalences.py``.

    Attributes:
        same: ``{cid: cid it is the same drug as}``.
        distinct: Pairs of CIDs that are different drugs.
    """

    same: Mapping[str, str] = field(default_factory=dict)
    distinct: frozenset[frozenset[str]] = frozenset()


def assign_identities(
    records: list[Record],
    name_targets: Mapping[str, str | None],
    curation: Curation,
) -> Identities:
    """Give every record its canonical CID.

    Args:
        records: One per CID in the mapping files.
        name_targets: ``{dataset name: group key of the record PubChem resolves it to}`` (see
            :func:`group_key`), None where PubChem has no record, for the names from
            :func:`names_to_look_up`.
        curation: The hand-made decisions; they win over the rules.

    Returns:
        The canonical CID and rule per record, and the pairs left undecided.
    """
    result = _merge_salts(records)
    pairs = stereo_pairs(records, result.canonical)
    by_cid = {record.cid: record for record in records}
    names = _names_by_canonical(records, result.canonical)

    moves: dict[str, dict[str, str]] = {SAME_NAME: {}, STEREO: {}}
    for pair in pairs:
        if frozenset((pair.general, pair.specific)) in curation.distinct:
            continue
        keys = (group_key(by_cid[pair.general]), group_key(by_cid[pair.specific]))
        move = _decide(pair, keys, names, name_targets)
        if move is None:
            result.undecided.append((pair.general, pair.specific, _UNDECIDED[pair.refined]))
        elif move:
            shared = _shared_names(names[pair.general], names[pair.specific])
            moves[SAME_NAME if shared else STEREO].setdefault(*move)

    for rule, found in moves.items():
        _apply(result, found, rule)
    _apply(result, {result.canonical[cid]: target for cid, target in curation.same.items()}, CURATED)
    return result


_UNDECIDED = {
    True: "one record defines less stereo and the dataset names do not decide",
    False: "different stereo under one dataset name",
}


def _decide(
    pair: StereoPair,
    keys: tuple[str, str],
    names: Mapping[str, set[str]],
    name_targets: Mapping[str, str | None],
) -> tuple[str, str] | tuple[()] | None:
    """Decide one pair: ``(from, to)`` to merge, ``()`` for different drugs, None if undecided.

    Records the datasets call by one name are one drug, merged onto the record PubChem gives that name
    (onto the more specific one if PubChem gives neither). Otherwise the less specific record moves onto the
    more specific one if PubChem resolves its name there, and is a different drug if its name resolves to
    itself.
    """
    general, specific = keys
    shared = _shared_names(names[pair.general], names[pair.specific])
    if shared:
        targets = {name_targets.get(name) for name in shared}
        if specific in targets:
            return pair.general, pair.specific
        if general in targets:
            return pair.specific, pair.general
        return (pair.general, pair.specific) if pair.refined else None
    targets = {name_targets.get(name) for name in names[pair.general]}
    if general in targets:
        return ()
    return (pair.general, pair.specific) if specific in targets else None


def _apply(result: Identities, moves: Mapping[str, str], rule: str) -> None:
    """Move every record whose canonical CID is a key of *moves* onto the target's canonical CID."""

    def final(cid: str) -> str:
        seen = set()
        while cid in moves and cid not in seen:
            seen.add(cid)
            cid = result.canonical.get(moves[cid], moves[cid])
        return cid

    for cid, current in list(result.canonical.items()):
        target = final(current)
        if target != current:
            result.canonical[cid] = target
            result.rule[cid] = rule
    moved = set(moves)
    result.undecided = [pair for pair in result.undecided if not {pair[0], pair[1]} & moved]
