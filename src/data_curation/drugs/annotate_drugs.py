"""Build the central drug ontology dictionary for all datasets.

Reads every dataset's drug mapping, takes the union of the drugs they screen,
and annotates each distinct drug once with public classification data:

- Probes & Drugs: curated primary target, its mechanism and the Guide to
  Pharmacology target family (five levels)
- ChEBI: therapeutic roles
- NCI Thesaurus: oncology drug classes, by PubChem's CID link or else by name
- Drug Repurposing Hub: mechanism-of-action class and targets
- The datasets' own compound tables (PRISM, CTRP, GDSC): targets, mechanism,
  GDSC's pathway and the free-text target descriptions
- HGNC: gene symbols for the target names those tables write
- ``mapping/annotations.py``: a few well-known compounds no source covers

Probes & Drugs' target wins where it has one. Otherwise the target list comes
from the first of the Hub, PRISM, CTRP and GDSC that names human genes (their
names resolved to HGNC symbols, ``RSK2`` to ``RPS6KA3``), with ``target_gene`` set
only when that list has a single gene and the family levels set as deep as all
its genes P&D classifies agree. ``target_source`` records which source the target
columns came from. ``annotation_status`` sums up how much is known about a drug.

Every drug is looked up under its own InChIKey and its standardized parent's, so
a salt finds the annotation of its free base. Drugs whose PubChem lookup failed
upstream carry a dataset-prefixed pseudo-ID instead of a CID; they still get the
datasets' own annotations, a name match in NCIt, and the structure-based lookups
when the dataset gave a SMILES. The result is a single parquet keyed by the
response ``var_name``, which ``assemble_mudata`` merges onto the response
modality of each MuData file. ``drug_name`` is chosen by ``mapping/names.py``.

Combination therapies are among those pseudo-IDs by design (a mixture has no
single CID). They are marked ``drug_role = "combination"`` and carry their
component IDs, so they group together instead of joining the genuinely
unannotated compounds.
"""

import json
import logging
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from data_curation.cli._progress import track
from data_curation.core import layout
from data_curation.core.config import dataset_config, processing_config
from data_curation.core.errors import CurationError
from data_curation.drugs.mapping.annotations import MANUAL_ANNOTATIONS, ManualAnnotation
from data_curation.drugs.mapping.combinations import COMBINATION_COLUMNS, load_combination_annotations
from data_curation.drugs.mapping.names import (
    BROAD,
    EMPTY,
    REGISTRY,
    SourceName,
    choose_names,
    classify,
    load_source_drug_names,
)
from data_curation.drugs.ontology import native
from data_curation.drugs.ontology.chebi import ChebiRoles
from data_curation.drugs.ontology.hgnc import FILE_NAME as HGNC_FILE
from data_curation.drugs.ontology.hgnc import RAW_DIR as HGNC_DIR
from data_curation.drugs.ontology.hgnc import GeneSymbols
from data_curation.drugs.ontology.ncit import NcitClasses
from data_curation.drugs.ontology.pubchem import enforce_failure_budget
from data_curation.drugs.ontology.repurposing_hub import DRUGS_FILE, SAMPLES_FILE, HubEntry, RepurposingHub
from data_curation.drugs.ontology.repurposing_hub import RAW_DIR as HUB_DIR
from data_curation.drugs.ontology.synonyms import chebi_id, fetch_synonyms
from data_curation.drugs.ontology.targets import DrugTargets
from data_curation.drugs.prism_structures import parent_inchikey
from data_curation.response.harmonize.structures import (
    apply_structures,
    canonical_components,
    canonical_id_map,
    read_structures,
)

logger = logging.getLogger(__name__)

RAW_DIR = layout.RAW_DRUG_ONTOLOGY
DRUG_MAPPING_DIR = layout.DRUG_MAPPING_DIR
OUTPUT_PATH = layout.DRUG_ONTOLOGY
FAILURES_PATH = OUTPUT_PATH.with_name("pubchem_failures.tsv")

UNKNOWN = "unknown"
COMBINATION_ROLE = "combination"
PROBES_AND_DRUGS, CHEBI, NCIT, HUB, MANUAL = "ProbesAndDrugs", "ChEBI", "NCIt", "RepurposingHub", "Manual"

# Columns that describe the drug's grouping, in increasing specificity.
GROUPING_COLUMNS = [
    "drug_role",
    "ncit_branch",
    "ncit_class",
    "target_pathway",
    "target_class_l1",
    "target_class_l2",
    "target_class_l3",
    "target_class_l4",
    "target_class_l5",
    "moa_class",
    "target_gene",
]
_TARGET_COLUMNS = [
    "target_gene",
    "target_gene_all",
    "target_moa",
    *[f"target_class_l{i}" for i in range(1, 6)],
]
_ALL_COLUMNS = [
    "drug_name",
    "inchikey",
    "chebi_id",
    "ncit_code",
    "drug_role",
    "drug_role_all",
    "ncit_class",
    "ncit_branch",
    *_TARGET_COLUMNS,
    "target_source",
    "moa_class",
    "target_pathway",
    "target_description",
    "annotation_source",
    "annotation_status",
]

#: ``annotation_status`` values; see :func:`annotation_status`.
ANNOTATED, DATASET_TEXT_ONLY, UNDISCLOSED, UNANNOTATED = "annotated", "dataset_text_only", "undisclosed", "unannotated"
#: Columns whose value makes a drug ``annotated``.
_ANNOTATION_COLUMNS = ["target_class_l1", "target_gene_all", "moa_class", "drug_role", "ncit_class"]

# Fail loudly if the target layer collapses, which would indicate an upstream
# schema or release change rather than genuinely unannotatable compounds.
_MIN_TARGET_COVERAGE = 0.30


@dataclass
class NativeAnnotations:
    """What the source datasets' compound tables say about one drug, per source family."""

    genes: dict[str, list[str]] = field(default_factory=dict)
    moa_classes: list[str] = field(default_factory=list)
    descriptions: dict[str, list[str]] = field(default_factory=lambda: defaultdict(list))
    pathways: list[str] = field(default_factory=list)
    broad_ids: list[str] = field(default_factory=list)

    def add(self, source: str, row: Any) -> None:  # noqa: ANN401 - a ``native.COLUMNS`` itertuples row
        """Merge one dataset's annotation of the drug; the first dataset of a source family to list genes wins."""
        if row.genes and source not in self.genes:
            self.genes[source] = list(row.genes)
        self.moa_classes.extend(row.moa_classes)
        if row.description:
            self.descriptions[source].append(row.description)
        if row.pathway:
            self.pathways.append(row.pathway)
        if row.broad_id:
            self.broad_ids.append(row.broad_id)


def collect_drugs(structures: pd.DataFrame) -> dict[str, list[str]]:
    """Collect the canonical drug IDs screened by each dataset, from the drug mappings.

    Read from ``drug_mapping/`` rather than the fitted response files, which carry the same
    drugs but would make the ontology wait for every curve fit.

    Args:
        structures: The structure table; CIDs that share an InChIKey are one drug, listed
            under the lowest of them.

    Returns:
        Mapping of dataset name to its drug IDs.

    Raises:
        FileNotFoundError: If no drug mapping files exist.
    """
    per_dataset: dict[str, list[str]] = {}
    for path in sorted(DRUG_MAPPING_DIR.glob("*.parquet")):
        mapping = apply_structures(pd.read_parquet(str(path)), structures)
        per_dataset[path.stem] = [str(drug_id) for drug_id in mapping["pubchem_id"].unique()]

    if not per_dataset:
        msg = f"No drug mapping files found in {DRUG_MAPPING_DIR}"
        raise FileNotFoundError(msg)

    logger.info(
        "Found %d datasets: %s",
        len(per_dataset),
        ", ".join(f"{name} ({len(drugs)})" for name, drugs in per_dataset.items()),
    )
    return per_dataset


def collect_native(structures: pd.DataFrame) -> dict[str, NativeAnnotations]:
    """Gather the source datasets' own annotations onto canonical drug IDs.

    Args:
        structures: The structure table.

    Returns:
        Per canonical drug ID, the annotations of every dataset that screens it and ships any.
    """
    collected: dict[str, NativeAnnotations] = defaultdict(NativeAnnotations)
    for path in sorted(DRUG_MAPPING_DIR.glob("*.parquet")):
        fmt = dataset_config(path.stem, "response")["format"]
        table = native.read_native(fmt, layout.raw_dir("response", path.stem))
        if table is None:
            continue
        source = native.SOURCES[fmt]
        mapping = apply_structures(pd.read_parquet(str(path)), structures)[["DRUG_ID", "pubchem_id"]]
        mapping["DRUG_ID"] = mapping["DRUG_ID"].astype(str)
        joined = mapping.merge(table, on="DRUG_ID", how="inner")
        for row in joined.itertuples(index=False):
            collected[str(row.pubchem_id)].add(source, row)
        logger.info("%s: %d of %d drugs carry the dataset's own annotation", path.stem, len(joined), len(mapping))
    return collected


def _load_cid_to_ncit() -> dict[str, list[str]]:
    """Load the cached PubChem CID -> NCIt code mapping."""
    payload = json.loads((RAW_DIR / "cid2ncit.json").read_text())
    logger.info("CID -> NCIt mapping retrieved %s", payload.get("retrieved", "unknown"))
    return payload["cid_to_ncit"]


def _joined(values: list[str]) -> str:
    return "|".join(sorted(dict.fromkeys(value for value in values if value)))


def _target_moa(moa_classes: list[str], vocabulary: set[str]) -> str:
    """The action of a mechanism class list: the last words (``inhibitor`` of ``EGFR inhibitor``) P&D also uses."""
    actions = {moa.split()[-1].lower() for moa in moa_classes if moa.split()}
    return ";".join(sorted(actions & vocabulary))


def fallback_targets(
    hub: HubEntry | None, natives: NativeAnnotations, targets: DrugTargets, symbols: GeneSymbols
) -> tuple[dict[str, str], str]:
    """Target columns for a drug P&D has no curated target for, and the source they came from.

    Args:
        hub: The drug's Repurposing Hub entry, if matched.
        natives: The source datasets' annotations of the drug.
        targets: The P&D lookup, for its human gene vocabulary and the family levels of each gene.
        symbols: HGNC's symbols, to resolve the target names the sources write (``RSK2``, ``SETD8``).

    Returns:
        The target columns (empty strings where unresolved) and the source name, "" when no source lists a
        gene.
    """
    candidates = [(HUB, list(hub.genes) if hub else [])]
    candidates += [(source, natives.genes.get(source, [])) for source in (native.PRISM, native.CTRP, native.GDSC)]
    known = targets.genes | symbols.approved
    for source, genes in candidates:
        kept = sorted({gene for gene in symbols.resolve_all(genes) if gene in known})
        if kept:
            columns = {
                "target_gene": kept[0] if len(kept) == 1 else "",
                "target_gene_all": "|".join(kept),
                "target_moa": "",
                **targets.classes_for_genes(kept),
            }
            return columns, source
    return {column: "" for column in _TARGET_COLUMNS}, ""


def _description(natives: NativeAnnotations) -> str:
    parts = [
        f"{source}: {text}"
        for source in (native.CTRP, native.GDSC)
        for text in dict.fromkeys(natives.descriptions.get(source, []))
    ]
    return " | ".join(parts)


@dataclass(frozen=True)
class Sources:
    """The loaded annotation sources."""

    chebi: ChebiRoles
    ncit: NcitClasses
    targets: DrugTargets
    hub: RepurposingHub
    symbols: GeneSymbols
    cid_to_ncit: dict[str, list[str]]


def _load_sources() -> Sources:
    return Sources(
        chebi=ChebiRoles(RAW_DIR / "chebi_compounds.tsv.gz", RAW_DIR / "chebi_relation.tsv.gz"),
        ncit=NcitClasses(RAW_DIR / "Thesaurus.txt"),
        targets=DrugTargets(RAW_DIR / "pd_compounds.csv", RAW_DIR / "pd_targets.csv"),
        hub=RepurposingHub(HUB_DIR / DRUGS_FILE, HUB_DIR / SAMPLES_FILE),
        symbols=GeneSymbols(HGNC_DIR / HGNC_FILE),
        cid_to_ncit=_load_cid_to_ncit(),
    )


def annotate_drug(
    drug_id: str,
    keys: list[str],
    synonyms: list[str],
    natives: NativeAnnotations,
    sources: Sources,
) -> dict[str, str]:
    """Annotate one drug from every source except NCIt by name, which needs the chosen name.

    ``annotation_source`` lists every contributor but NCIt, which ``_annotate`` adds once the name match is done.

    Args:
        drug_id: Canonical drug ID.
        keys: Full InChIKeys of the drug, most specific first; empty for a combination.
        synonyms: PubChem's synonyms of the CID; empty for a pseudo-ID.
        natives: The source datasets' annotations.
        sources: The loaded annotation sources.

    Returns:
        The ontology columns that are known, plus ``annotation_source`` listing who contributed.
    """
    row: dict[str, str] = {"chebi_id": chebi_id(synonyms)}
    row.update(sources.chebi.annotate(row["chebi_id"]))
    row.update(sources.ncit.annotate(sources.cid_to_ncit.get(drug_id, [])))

    row.update(sources.targets.annotate(keys))
    hub = sources.hub.match(keys, drug_id if drug_id.isdigit() else "", natives.broad_ids) if keys else None
    if row["target_gene"] or row["target_class_l1"]:
        row["target_source"] = PROBES_AND_DRUGS
    else:
        columns, row["target_source"] = fallback_targets(hub, natives, sources.targets, sources.symbols)
        row.update(columns)
    moa_columns, moa_source = _mechanism(hub, natives, row["target_moa"], sources.targets.moa_vocabulary)
    row.update(moa_columns)
    manual = MANUAL_ANNOTATIONS.get(drug_id)
    if manual:
        moa_source = _apply_manual(row, manual, sources.targets, moa_source)

    contributors = [row["target_source"], moa_source]
    contributors += [native.GDSC] if row["target_pathway"] else []
    contributors += [source for source in (native.CTRP, native.GDSC) if natives.descriptions.get(source)]
    contributors += [CHEBI] if row["drug_role"] else []
    row["annotation_source"] = "|".join(dict.fromkeys(c for c in contributors if c))
    return row


def _apply_manual(row: dict[str, str], manual: ManualAnnotation, targets: DrugTargets, moa_source: str) -> str:
    """Fill the target and mechanism columns the sources left empty from a hand-made annotation, in place.

    Returns:
        The source of ``moa_class``.
    """
    if not row["target_source"] and manual.genes:
        genes = sorted(manual.genes)
        row.update(
            {
                "target_gene": genes[0] if len(genes) == 1 else "",
                "target_gene_all": "|".join(genes),
                **targets.classes_for_genes(genes),
            }
        )
        row["target_source"] = MANUAL
    if moa_source:
        return moa_source
    row["moa_class"] = manual.moa_class
    row["target_moa"] = row["target_moa"] or _target_moa([manual.moa_class], targets.moa_vocabulary)
    return MANUAL


def _mechanism(
    hub: HubEntry | None, natives: NativeAnnotations, target_moa: str, vocabulary: set[str]
) -> tuple[dict[str, str], str]:
    """The mechanism columns: the Hub's class, else PRISM's copy of it, plus GDSC's pathway and the descriptions.

    Returns:
        ``moa_class``, ``target_moa`` (P&D's if it gave one, else the action of the class), ``target_pathway``
        and ``target_description``, and the source of ``moa_class`` ("" when there is none).
    """
    from_hub = bool(hub and hub.moa_classes)
    moa_classes = list(hub.moa_classes) if hub and from_hub else natives.moa_classes
    columns = {
        "moa_class": _joined(moa_classes),
        "target_moa": target_moa or _target_moa(moa_classes, vocabulary),
        "target_pathway": _joined(natives.pathways),
        "target_description": _description(natives),
    }
    source = (HUB if from_hub else native.PRISM) if moa_classes else ""
    return columns, source


def _lookup_keys(structures: pd.DataFrame, combinations: set[str]) -> dict[str, list[str]]:
    """Full InChIKeys per canonical drug: PubChem's, then the standardized parent of its SMILES; none for a mixture."""
    canonical = structures[structures["pubchem_id"] == structures["canonical_id"]]
    keys = {}
    for drug_id, smiles, inchikey in zip(
        canonical["canonical_id"], canonical["canonical_smiles"], canonical["inchikey"], strict=True
    ):
        if drug_id in combinations:
            keys[drug_id] = []
            continue
        keys[drug_id] = list(dict.fromkeys(key for key in (inchikey, parent_inchikey(smiles)) if key))
    return keys


def _annotate(drug_ids: list[str], structures: pd.DataFrame, failures: list[tuple[str, str]]) -> pd.DataFrame:
    """Annotate every drug ID, returning one row per ID.

    Args:
        drug_ids: Distinct response ``var_names`` across all datasets.
        structures: The structure table, for the InChIKey and SMILES of every drug.
        failures: Collects ``(query, reason)`` for PubChem lookups that failed;
            the affected drugs keep empty (``unknown``) PubChem-derived fields.

    Returns:
        DataFrame indexed by drug ID with the ontology columns.
    """
    cids = sorted({d for d in drug_ids if d.isdigit()}, key=int)
    logger.info("Annotating %d drugs (%d with a PubChem CID)", len(drug_ids), len(cids))

    synonyms = fetch_synonyms(cids, failures)
    sources = _load_sources()
    combinations = _combination_ids(structures)
    keys = _lookup_keys(structures, combinations)
    inchikeys = dict(zip(structures["canonical_id"], structures["inchikey"], strict=True))
    natives = collect_native(structures)
    source_names = load_source_drug_names(DRUG_MAPPING_DIR, structures)

    records = []
    for drug_id in track(drug_ids, "Annotating drugs"):
        row = annotate_drug(
            drug_id,
            keys.get(drug_id, []),
            synonyms.get(drug_id, []),
            natives.get(drug_id, NativeAnnotations()),
            sources,
        )
        records.append({"drug_id": drug_id, "inchikey": inchikeys.get(drug_id, ""), **row})
    frame = pd.DataFrame(records).set_index("drug_id")

    pd_names = {drug_id: sources.targets.name(keys.get(drug_id, [])) for drug_id in drug_ids}
    frame["drug_name"] = choose_names(drug_ids, synonyms, source_names, pd_names)
    _match_ncit_by_name(frame, source_names, combinations, sources.ncit)
    with_ncit = frame["ncit_code"] != ""
    frame.loc[with_ncit, "annotation_source"] = [
        "|".join(filter(None, [contributors, NCIT])) for contributors in frame.loc[with_ncit, "annotation_source"]
    ]

    frame = frame.reindex(columns=_ALL_COLUMNS)
    return frame.fillna("").replace("", UNKNOWN)


def _match_ncit_by_name(
    frame: pd.DataFrame, source_names: dict[str, list[SourceName]], combinations: set[str], ncit: NcitClasses
) -> None:
    """Fill the NCIt columns, in place, of the single agents PubChem links to no NCIt concept, by name."""
    matched = 0
    for drug_id in frame.index[frame["ncit_code"] == ""]:
        if drug_id in combinations:
            continue
        names = [frame.at[drug_id, "drug_name"], *(s.name for s in source_names.get(drug_id, []))]
        codes = ncit.codes_for_names(names)
        if codes:
            for column, value in ncit.annotate(codes).items():
                frame.at[drug_id, column] = value
            matched += 1
    logger.info("Matched %d more drugs to NCIt by name", matched)


def _combination_ids(structures: pd.DataFrame) -> set[str]:
    combinations = _canonical_combinations(load_combination_annotations(DRUG_MAPPING_DIR), structures)
    return set(combinations.index[combinations["is_combination"]])


def _canonical_combinations(combinations: pd.DataFrame, structures: pd.DataFrame) -> pd.DataFrame:
    """Move the combination table onto canonical IDs, a combination row still winning over a single agent."""
    canonical = canonical_id_map(structures)
    moved = combinations.copy()
    moved.index = pd.Index([canonical.get(drug_id, drug_id) for drug_id in moved.index], name=moved.index.name)
    moved["component_pubchem_ids"] = canonical_components(moved["component_pubchem_ids"], canonical)
    moved = moved.sort_values("is_combination", ascending=False, kind="stable")
    return moved[~moved.index.duplicated(keep="first")]


def _add_combination_columns(frame: pd.DataFrame, structures: pd.DataFrame) -> pd.DataFrame:
    """Attach the combination flags from the drug mapping files.

    Combinations have no CID and so no structure-based annotation, but they are a
    known kind of drug rather than an unannotatable one: giving them their own
    ``drug_role`` keeps them out of the ``unknown`` bucket.

    Args:
        frame: Annotated drugs indexed by drug ID.
        structures: The structure table, to put component IDs onto canonical IDs.

    Returns:
        ``frame`` with the combination columns appended and ``drug_role`` set to
        ``"combination"`` for every combination.
    """
    combinations = _canonical_combinations(load_combination_annotations(DRUG_MAPPING_DIR), structures)

    annotated = frame.copy()
    annotated["is_combination"] = False
    annotated["n_components"] = 0
    annotated["component_pubchem_ids"] = ""

    shared = annotated.index.intersection(combinations.index[combinations["is_combination"]])
    annotated.loc[shared, COMBINATION_COLUMNS] = combinations.loc[shared, COMBINATION_COLUMNS]
    annotated.loc[shared, "drug_role"] = COMBINATION_ROLE
    annotated["is_combination"] = annotated["is_combination"].astype(bool)
    annotated["n_components"] = annotated["n_components"].astype(int)

    missing = combinations.index[combinations["is_combination"]].difference(annotated.index)
    if len(missing):
        logger.info("%d mapped combination(s) are not screened in any response file", len(missing))
    logger.info("Marked %d of %d drugs as combinations", len(shared), len(annotated))
    return annotated


def annotation_status(row: pd.Series) -> str:
    """How much is known about one drug.

    Returns:
        ``combination``; ``annotated`` (a target, mechanism, therapeutic role or NCIt class);
        ``dataset_text_only`` (only a dataset's free-text target or GDSC pathway); ``undisclosed`` (nothing,
        and the drug is known only by a screening code: a pseudo-ID, Broad ID or registry number, so no
        public source can describe it); else ``unannotated``.
    """
    if row["is_combination"]:
        return COMBINATION_ROLE
    if any(row[column] != UNKNOWN for column in _ANNOTATION_COLUMNS):
        return ANNOTATED
    if row["target_description"] != UNKNOWN or row["target_pathway"] != UNKNOWN:
        return DATASET_TEXT_ONLY
    named = classify(row["drug_name"]) not in {BROAD, REGISTRY, EMPTY}
    return UNANNOTATED if str(row.name).isdigit() and named else UNDISCLOSED


def _log_coverage(frame: pd.DataFrame, per_dataset: dict[str, list[str]]) -> None:
    """Log annotation coverage overall and per dataset, and enforce a floor.

    Raises:
        CurationError: If the share of drugs with a target classification is below the floor.
    """
    total = len(frame)
    logger.info("--- coverage over %d distinct drugs ---", total)
    for column in [*GROUPING_COLUMNS, "target_gene_all"]:
        known = int((frame[column] != UNKNOWN).sum())
        logger.info("  %-18s %4d (%.0f%%)", column, known, 100 * known / total)

    for status, count in frame["annotation_status"].value_counts().items():
        logger.info("  status %-17s %4d (%.0f%%)", status, count, 100 * count / total)

    logger.info("--- coverage per dataset ---")
    for name, drugs in per_dataset.items():
        subset = frame.reindex(drugs)
        target = int((subset["target_class_l1"] != UNKNOWN).sum())
        role = int((subset["drug_role"] != UNKNOWN).sum())
        moa = int((subset["moa_class"] != UNKNOWN).sum())
        logger.info(
            "  %-12s n=%4d target_class %3d (%.0f%%)  drug_role %3d (%.0f%%)  moa_class %3d (%.0f%%)",
            name,
            len(drugs),
            target,
            100 * target / len(drugs),
            role,
            100 * role / len(drugs),
            moa,
            100 * moa / len(drugs),
        )

    coverage = (frame["target_class_l1"] != UNKNOWN).mean()
    if coverage < _MIN_TARGET_COVERAGE:
        msg = (
            f"Target classification covers only {coverage:.0%} of drugs, below the "
            f"{_MIN_TARGET_COVERAGE:.0%} floor; an upstream source has likely changed"
        )
        raise CurationError(msg)


def main() -> None:
    """Build and write the central drug ontology parquet."""
    structures = read_structures()
    per_dataset = collect_drugs(structures)
    drug_ids = sorted({drug for drugs in per_dataset.values() for drug in drugs})

    failures: list[tuple[str, str]] = []
    frame = _annotate(drug_ids, structures, failures)
    # One synonym lookup per CID; InChIKeys come from the structure table.
    n_lookups = sum(1 for drug_id in drug_ids if drug_id.isdigit())
    enforce_failure_budget(failures, n_lookups, processing_config("pubchem")["max_failure_fraction"], FAILURES_PATH)
    frame = _add_combination_columns(frame, structures)
    frame["annotation_status"] = frame.apply(annotation_status, axis=1)
    _log_coverage(frame, per_dataset)

    for column in GROUPING_COLUMNS:
        frame[column] = frame[column].astype("category")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(str(OUTPUT_PATH))
    logger.info("Wrote %d drug annotations to %s", len(frame), OUTPUT_PATH)
