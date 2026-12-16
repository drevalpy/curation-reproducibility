"""Map drug identifiers to PubChem CIDs via the PubChem REST API.

Supports GDSC (name-based lookup), CTRP (bundled CIDs for v1, SMILES-based
lookup for v2), PDX_Bruna / BeatAML2 (name-based lookup) and the ``standard``
input format (given CIDs, then name lookup). A curated override
(``mapping/overrides.py``, or a standard dataset's ``drug_mapping.cid_overrides``)
replaces the lookup for its name, so it can correct a wrong PubChem hit. Drugs
that cannot be resolved get a dataset-prefixed pseudo-ID so no measurements are
silently dropped. PRISM is mapped by ``map_prism``, which
builds on this module's lookups.

Combination therapies are recognised from their name and deliberately kept as
pseudo-IDs, with their components recorded separately; see
``_drug_combinations``.
"""

import functools
import json
import logging
import re
import time
import urllib.error
from collections.abc import Callable

import pandas as pd
import pubchempy as pcp
from upath import UPath

from data_curation.cli._progress import track
from data_curation.core import layout, standard
from data_curation.core.config import dataset_config, processing_config
from data_curation.core.errors import CurationError
from data_curation.core.paths import find_file
from data_curation.drugs.mapping.combinations import annotate_combinations, is_combination
from data_curation.drugs.mapping.overrides import (
    BEATAML2_CID_OVERRIDES,
    CCLE_CID_OVERRIDES,
    CTRPV2_CID_OVERRIDES,
    PDX_BRUNA_CID_OVERRIDES,
)
from data_curation.drugs.ontology.pubchem import enforce_failure_budget
from data_curation.response.gdsc_tags import library_drug_ids

logger = logging.getLogger(__name__)

_REQUEST_DELAY = 0.25  # seconds between PubChem requests (stay under 5 req/s)
_MAX_ATTEMPTS = 4
_RETRY_BACKOFF = 1.5  # seconds, multiplied by the attempt number

# No dataset screens the same compound more than a handful of times, so a larger
# group sharing one CID means a lookup degenerated (as "nan" once did, absorbing
# 47 GDSC1 drugs into N-acetyl-beta-neuraminic acid) rather than a real replicate.
_MAX_DRUGS_PER_CID = 4

# Columns of the GDSC raw file the mapper needs. Passed to read_csv as a predicate: ty cannot match a list of
# names to pandas' ``SequenceNotStr`` overload of ``usecols``, whereas a callable type-checks.
_GDSC_RAW_COLUMNS = frozenset({"TAG", "DRUG_ID"})

# What a failed lookup can look like. A genuine "no match" is not among these:
# it is a 404 with PubChem's PUGREST.NotFound fault (see _is_no_match). A 400 (BadRequestError) is PubChem
# rejecting the identifier itself, e.g. a PRISM SMILES field listing several
# structures; the answer is as final as a 404, so it is "no match", not a failure.
_LOOKUP_ERRORS = (pcp.PubChemPyError, urllib.error.URLError, OSError)
_NOT_RETRYABLE = (pcp.MethodNotAllowedError, pcp.UnimplementedError)
_NO_MATCH_FAULT = "PUGREST.NotFound"

# GDSC2 and PDX_Bruna name some compounds by their bare NCI number ("123829"), which PubChem knows as "NSC123829".
_NSC_NUMBER = re.compile(r"\d{3,7}")
# A trailing optical-rotation descriptor ("Nutlin-3a (-)") restates the name's stereochemistry.
_TRAILING_ROTATION = re.compile(r"\s*\(\s*[+\-±]\s*\)$")
# "ascorbate (vitamin C)": a name with a synonym in parentheses.
_PARENTHESISED = re.compile(r"^(?P<outer>[^()]+?)\s*\((?P<inner>[^()]+)\)$")
# "Bleomycin (50 uM)": a concentration arm of a compound, which must stay apart from the compound itself.
_CONCENTRATION = re.compile(r"\d\s*[unpm]M\b", re.IGNORECASE)


class _LookupLog:
    """Counts PubChem lookups and the ones that failed, for the failure budget."""

    def __init__(self) -> None:
        self.total = 0
        self.failures: list[tuple[str, str]] = []

    def reset(self) -> None:
        self.total = 0
        self.failures = []


_LOOKUPS = _LookupLog()


def _give_up(identifier: str, namespace: str, attempt: int, exc: Exception) -> bool:
    """Record a failed attempt: back off and return False to retry, or log the failure and return True."""
    if attempt == _MAX_ATTEMPTS or isinstance(exc, _NOT_RETRYABLE):
        logger.warning("PubChem %s lookup for '%s' failed after %d attempt(s): %s", namespace, identifier, attempt, exc)
        _LOOKUPS.failures.append((f"{namespace}:{identifier}", f"{type(exc).__name__}: {exc}"))
        return True
    logger.debug(
        "PubChem %s lookup for '%s' failed (attempt %d/%d), retrying: %s",
        namespace,
        identifier,
        attempt,
        _MAX_ATTEMPTS,
        exc,
    )
    time.sleep(_RETRY_BACKOFF * attempt)
    return False


def _get_compounds(identifier: str, namespace: str) -> list[pcp.Compound]:
    """``pcp.get_compounds`` without its swallowing of 404s, so the caller can tell "no match" from an outage.

    Raises:
        pcp.NotFoundError: On any 404, with PubChem's fault code as ``msg``.
    """
    payload = json.loads(pcp.get(identifier, namespace, "compound", None, "JSON").decode())
    return [pcp.Compound(record) for record in payload.get("PC_Compounds", [])]


def _is_no_match(exc: pcp.NotFoundError) -> bool:
    """Whether a 404 is PubChem's answer "no such compound" (``PUGREST.NotFound``).

    While PubChem is unhealthy it also answers a bare ``404 Not Found`` without that fault code, for names it
    knows (it did for Venetoclax and paclitaxel on 2026-12-16); that is a failed request to retry.
    """
    return str(exc.msg).startswith(_NO_MATCH_FAULT)


def _lookup_pubchem(identifier: str, namespace: str = "name") -> tuple[int | None, str | None]:
    """Query PubChem for a compound, returning (CID, SMILES) or (None, None).

    Transient failures (rate limiting, server busy, network errors, a 404 without
    PubChem's "not found" fault) are retried with a linear backoff. Without this, a
    flaky request silently degrades a resolvable drug into a pseudo-ID that then
    gets baked into the output. A genuine "no match" is not retried. A lookup that
    still fails is recorded in ``_LOOKUPS`` and answered with (None, None) so the
    drug keeps its pseudo-ID; ``main`` then checks the failure budget.
    """
    _LOOKUPS.total += 1
    for attempt in range(1, _MAX_ATTEMPTS + 1):
        try:
            compounds = _get_compounds(identifier, namespace)
        except pcp.BadRequestError as exc:
            logger.info("PubChem rejected %s '%s': %s", namespace, identifier, exc)
            return None, None
        except _LOOKUP_ERRORS as exc:
            if isinstance(exc, pcp.NotFoundError) and _is_no_match(exc):
                return None, None
            if _give_up(identifier, namespace, attempt, exc):
                return None, None
            continue

        if compounds and compounds[0].cid:
            return compounds[0].cid, compounds[0].canonical_smiles
        return None, None

    return None, None


def _code_first(part: str) -> tuple[bool, bool]:
    """Sort key putting single-word development codes (``A-484954``) before descriptions."""
    return " " in part, not any(char.isdigit() for char in part)


def name_variants(drug_name: str) -> list[str]:
    """Spellings of a source name to try when PubChem does not know the name itself.

    Covers bare NCI numbers (``123829`` -> ``NSC123829``), a trailing rotation descriptor
    (``Nutlin-3a (-)`` -> ``Nutlin-3a``), a synonym in parentheses (``ascorbate (vitamin C)``) and
    comma-separated synonym lists (``Brivanib, BMS-540215``; ``eEF2K Inhibitor, A-484954``). Within a
    list, single-word parts with a digit (development codes) are tried before descriptive ones. A name that states a
    concentration (``Bleomycin (50 uM)``) has no variants: it is a separate screening arm of the compound.

    Args:
        drug_name: Drug name as it appears in the raw dataset.

    Returns:
        Distinct variants other than the name itself, in the order to try them.
    """
    name = drug_name.strip()
    if _CONCENTRATION.search(name):
        return []
    variants: list[str] = []
    if _NSC_NUMBER.fullmatch(name):
        variants.append(f"NSC{name}")
    stripped = _TRAILING_ROTATION.sub("", name)
    if stripped != name:
        variants.append(stripped)
    match = _PARENTHESISED.match(stripped)
    if match:
        variants.extend([match["outer"].strip(), match["inner"].strip()])
    if "," in stripped:
        parts = [part.strip() for part in stripped.split(",") if part.strip()]
        variants.extend(sorted(parts, key=_code_first))
    return [variant for variant in dict.fromkeys(variants) if variant and variant != name]


def _resolve_by_name(drug_name: str, synonyms: str) -> tuple[int | None, str | None]:
    """Try to resolve a drug via name, then synonyms, then the name's variants (``name_variants``).

    Combination names are refused: PubChem matches some of them to an unrelated
    single compound, which would conflate a mixture with a real drug.
    """
    if is_combination(drug_name):
        logger.debug("'%s' is a combination, keeping a pseudo-ID", drug_name)
        return None, None

    time.sleep(_REQUEST_DELAY)
    cid, smiles = _lookup_pubchem(drug_name)
    if cid is not None:
        return cid, smiles

    candidates = [synonym.strip() for synonym in synonyms.replace(";", ",").split(",")]
    for candidate in [*candidates, *name_variants(drug_name)]:
        if not candidate:
            continue
        time.sleep(_REQUEST_DELAY)
        cid, smiles = _lookup_pubchem(candidate)
        if cid is not None:
            logger.debug("Resolved '%s' through '%s'", drug_name, candidate)
            return cid, smiles

    return None, None


def _lookup_component(component_name: str) -> int | None:
    """Resolve a combination component name to a CID, for the component fallback."""
    time.sleep(_REQUEST_DELAY)
    cid, _ = _lookup_pubchem(component_name)
    return cid


def _record(drug_id: object, drug_name: str, cid: int | None, smiles: str | None, prefix: str) -> dict:
    """Build one output row, falling back to a pseudo-ID when unresolved.

    A successful mapping logs at debug: with a progress bar reporting the loop's
    position, one line per resolved drug would bury the warnings for the ones
    that failed, which are the only entries an operator needs to look at.
    """
    pubchem_id = str(cid) if cid else f"{prefix}_{drug_id}"
    if cid:
        logger.debug("Mapped '%s' -> CID %s", drug_name, cid)
    else:
        logger.warning("No PubChem match for '%s' (id=%s), using %s", drug_name, drug_id, pubchem_id)
    return {
        "DRUG_ID": drug_id,
        "DRUG_NAME": drug_name,
        "pubchem_id": pubchem_id,
        "canonical_smiles": smiles or "",
    }


def _map_gdsc(raw_dir: UPath) -> pd.DataFrame:
    """Map GDSC drugs by name, restricted to drugs screened in the library arm.

    Restricting to the library arm rather than to any well with a DRUG_ID keeps
    plate controls out; see ``_gdsc_tags``.
    """
    compounds = pd.read_csv(str(raw_dir / "compounds.csv"))

    raw_files = sorted(raw_dir.glob("*public_raw_data*"))
    if raw_files:
        raw_df = pd.read_csv(str(raw_files[0]), usecols=lambda column: column in _GDSC_RAW_COLUMNS)
        compounds = compounds[compounds["DRUG_ID"].isin(library_drug_ids(raw_df))]

    results = []
    for _, row in track(list(compounds.iterrows()), "Mapping GDSC drugs", total=len(compounds)):
        drug_name = str(row["DRUG_NAME"]).strip()
        # 203 of 621 GDSC compounds have no synonyms; str(NaN) would send the
        # literal "nan" to PubChem, which resolves it to an unrelated CID.
        raw_synonyms = row.get("SYNONYMS")
        synonyms = str(raw_synonyms).strip() if pd.notna(raw_synonyms) else ""
        cid, smiles = _resolve_by_name(drug_name, synonyms)
        results.append(_record(row["DRUG_ID"], drug_name, cid, smiles, "GDSC"))

    return pd.DataFrame(results)


def _map_ctrpv1(raw_dir: UPath) -> pd.DataFrame:
    """Map CTRPv1 drugs using the bundled pubchem_cid, falling back to name lookup."""
    informer = pd.read_csv(str(find_file(raw_dir, "*informer_set*")), sep="\t")

    results = []
    for _, row in track(list(informer.iterrows()), "Mapping CTRPv1 drugs", total=len(informer)):
        drug_name = str(row["cpd_name"]).strip()
        raw_cid = row.get("pubchem_cid")
        smiles = row.get("cpd_smiles")
        smiles = str(smiles) if pd.notna(smiles) else ""

        cid: int | None = None
        if pd.notna(raw_cid) and int(raw_cid) > 0:
            cid = int(raw_cid)
            logger.debug("Mapped '%s' -> CID %s (bundled)", drug_name, cid)
        else:
            synonyms = str(row.get("cpd_synonym", "")) if pd.notna(row.get("cpd_synonym")) else ""
            cid, looked_up_smiles = _resolve_by_name(drug_name, synonyms)
            smiles = smiles or (looked_up_smiles or "")

        results.append(_record(drug_name, drug_name, cid, smiles, "CTRP"))

    return pd.DataFrame(results)


def _map_ctrpv2(raw_dir: UPath) -> pd.DataFrame:
    """Map CTRPv2 drugs via SMILES lookup, falling back to name lookup; curated overrides come first."""
    compounds = pd.read_csv(str(find_file(raw_dir, "*meta.per_compound*")), sep="\t")

    results = []
    for _, row in track(list(compounds.iterrows()), "Mapping CTRPv2 drugs", total=len(compounds)):
        master_cpd_id = row["master_cpd_id"]
        drug_name = str(row["cpd_name"]).strip()
        smiles = str(row["cpd_smiles"]).strip() if pd.notna(row.get("cpd_smiles")) else ""

        cid: int | None = CTRPV2_CID_OVERRIDES.get(drug_name)
        # Combinations carry a "." mixture SMILES that PubChem sometimes matches to
        # a single compound, so skip the structure lookup for them entirely.
        if cid is None and smiles and not is_combination(drug_name):
            time.sleep(_REQUEST_DELAY)
            cid, _ = _lookup_pubchem(smiles, namespace="smiles")

        if cid is None:
            cid, _ = _resolve_by_name(drug_name, "")

        results.append(_record(master_cpd_id, drug_name, cid, smiles, "CTRP"))

    return pd.DataFrame(results)


def _map_by_names(
    drug_names: list[str],
    prefix: str,
    overrides: dict[str, int],
) -> pd.DataFrame:
    """Map a list of drug names to PubChem CIDs, honouring curated overrides.

    Args:
        drug_names: Unique drug names as they appear in the raw response data.
        prefix: Prefix for pseudo-IDs of unresolvable drugs.
        overrides: Curated name -> CID map that replaces the lookup for its names.

    Returns:
        DataFrame with DRUG_ID, DRUG_NAME, pubchem_id and canonical_smiles columns.
        DRUG_ID is the raw drug name, which is what the response tables join on.
    """
    results = []
    for drug_name in track(drug_names, f"Mapping {prefix} drugs"):
        cid, smiles = _resolve_with_override(drug_name, overrides)
        results.append(_record(drug_name, drug_name, cid, smiles, prefix))

    return pd.DataFrame(results)


def _resolve_with_override(drug_name: str, overrides: dict[str, int]) -> tuple[int | None, str | None]:
    """Resolve a drug by its curated CID if it has one, otherwise by name.

    The override wins over the lookup so that it can correct a wrong PubChem hit (BeatAML2's
    ``Axitinib (AG-013736)`` resolves by name to a stereo-undefined record of axitinib), not only fill a miss.
    """
    if drug_name in overrides:
        cid = overrides[drug_name]
        time.sleep(_REQUEST_DELAY)
        _, smiles = _lookup_pubchem(str(cid), namespace="cid")
        logger.debug("Mapped '%s' -> CID %s (curated override)", drug_name, cid)
        return cid, smiles
    return _resolve_by_name(drug_name, "")


def _map_ccle(raw_dir: UPath) -> pd.DataFrame:
    """Map the 24 CCLE compounds through the curated override table.

    Barretina et al. name compounds by development code (``AZD6244``, ``TAE684``)
    as often as by generic name, so every one of them is pinned in the override table.
    """
    from data_curation.response.prepare.ccle import DRUG_COLUMN, SUPPLEMENT_PATTERN, read_activity_table

    raw = read_activity_table(find_file(raw_dir, SUPPLEMENT_PATTERN))
    drug_names = sorted(raw[DRUG_COLUMN].dropna().astype(str).str.strip().unique())
    return _map_by_names(drug_names, "CCLE", CCLE_CID_OVERRIDES)


def _map_bruna(raw_dir: UPath) -> pd.DataFrame:
    """Map PDX_Bruna drugs by name from the raw single-agent screen."""
    raw = pd.read_csv(str(find_file(raw_dir, "RawDataDrugsSingleAgents*")), sep="\t")
    drug_names = sorted(raw["DRUG_ID"].dropna().astype(str).unique())
    return _map_by_names(drug_names, "PDX_Bruna", PDX_BRUNA_CID_OVERRIDES)


def _map_beataml(raw_dir: UPath) -> pd.DataFrame:
    """Map BeatAML2 inhibitors by name from the raw inhibitor screen."""
    raw = pd.read_csv(str(find_file(raw_dir, "*raw_inhibitor*")), sep="\t", low_memory=False)
    drug_names = sorted(raw["inhibitor"].dropna().astype(str).unique())
    return _map_by_names(drug_names, "BeatAML2", BEATAML2_CID_OVERRIDES)


def _normalise_name(name: str) -> str:
    return name.strip().lower()


def _drug_mapping_config(dataset: str) -> tuple[dict[str, int], frozenset[str]]:
    """Read a standard dataset's ``drug_mapping`` block: CID overrides and the names never sent to PubChem.

    Raises:
        CurationError: If an override is not an integer CID.
    """
    block = dataset_config(dataset).get("drug_mapping") or {}
    overrides: dict[str, int] = {}
    for name, cid in (block.get("cid_overrides") or {}).items():
        try:
            overrides[str(name)] = int(cid)
        except (TypeError, ValueError) as exc:
            msg = f"{dataset}: drug_mapping.cid_overrides['{name}'] is not an integer CID: {cid!r}"
            raise CurationError(msg) from exc
    no_lookup = frozenset(_normalise_name(str(name)) for name in block.get("no_lookup") or [])
    return overrides, no_lookup


def _given_cid(value: object) -> int | None:
    """Turn a ``pubchem_id`` cell of the drugs file into a CID; missing or non-positive is unknown."""
    cid = pd.to_numeric(value, errors="coerce")
    return None if pd.isna(cid) or cid <= 0 else int(cid)


def _map_standard(raw_dir: UPath, dataset: str) -> pd.DataFrame:
    """Map the drugs of a ``standard`` dataset from its ``drugs.parquet``.

    A given ``pubchem_id`` is used as is. Otherwise ``drug_name`` is looked up,
    unless ``drug_mapping.cid_overrides`` pins its CID, except for names listed
    in ``drug_mapping.no_lookup``: those (in-house codes) are never sent to
    PubChem and keep a pseudo-ID. ``DRUG_ID`` is the native ``drug`` value the
    wells join on; pseudo-IDs are ``<dataset>_<drug>``.

    Raises:
        CurationError: If ``drugs.parquet`` is missing or breaks the contract.
    """
    drugs = standard.read("drugs", raw_dir)
    if drugs is None:  # drugs is not an optional kind; read raises instead
        msg = f"{dataset}: drugs.parquet is missing"
        raise CurationError(msg)
    overrides, no_lookup = _drug_mapping_config(dataset)
    has_cid = "pubchem_id" in drugs.columns
    has_smiles = "smiles" in drugs.columns

    results = []
    for _, row in track(list(drugs.iterrows()), f"Mapping {dataset} drugs", total=len(drugs)):
        drug, name = str(row["drug"]), str(row["drug_name"])
        file_smiles = str(row["smiles"]) if has_smiles else None
        cid = _given_cid(row["pubchem_id"]) if has_cid else None
        smiles: str | None = None
        if cid is not None:
            if not file_smiles:
                _, smiles = _lookup_pubchem(str(cid), namespace="cid")
        elif _normalise_name(name) not in no_lookup:
            cid, smiles = _resolve_with_override(name, overrides)
        results.append(_record(drug, name, cid, file_smiles or smiles, dataset))

    return pd.DataFrame(results, columns=pd.Index(["DRUG_ID", "DRUG_NAME", "pubchem_id", "canonical_smiles"]))


def _component_lookup_skipping(no_lookup: frozenset[str]) -> Callable[[str], int | None]:
    """Return a component resolver that answers the ``no_lookup`` names without asking PubChem."""

    def lookup(component_name: str) -> int | None:
        if _normalise_name(component_name) in no_lookup:
            logger.debug("Combination component '%s' is marked no_lookup, not querying PubChem", component_name)
            return None
        return _lookup_component(component_name)

    return lookup


MAPPERS = {
    "gdsc": _map_gdsc,
    "ctrpv1": _map_ctrpv1,
    "ctrpv2": _map_ctrpv2,
    "ccle": _map_ccle,
    "bruna": _map_bruna,
    "beataml": _map_beataml,
}


def _check_cid_collisions(frame: pd.DataFrame, dataset: str) -> None:
    """Fail if one CID absorbs an implausible number of distinct drugs.

    Re-screened compounds legitimately share a CID, so only distinct names are
    counted. A large group means a lookup is matching unrelated drugs onto one
    compound, which would silently merge their response columns downstream.

    Raises:
        CurationError: If any CID is shared by more than ``_MAX_DRUGS_PER_CID``
            distinct drug names.
    """
    resolved = frame[frame["pubchem_id"].astype(str).str.isdigit()]
    names = resolved["DRUG_NAME"].astype(str).str.strip().str.lower()
    grouped = names.groupby(resolved["pubchem_id"])
    offenders = grouped.nunique()[lambda counts: counts > _MAX_DRUGS_PER_CID]
    if offenders.empty:
        return

    detail = "; ".join(f"CID {cid} <- {sorted(set(grouped.get_group(cid)))}" for cid in offenders.index)
    msg = (
        f"{dataset}: {len(offenders)} PubChem CID(s) absorb more than "
        f"{_MAX_DRUGS_PER_CID} distinct drugs, so a lookup is matching unrelated "
        f"compounds onto one CID: {detail}"
    )
    raise CurationError(msg)


def main(dataset: str) -> None:
    """Map drugs to PubChem CIDs for the given dataset.

    Raises:
        CurationError: If the dataset's response format has no mapper, a CID absorbs
            unrelated drugs, or too many PubChem lookups fail.
    """
    fmt = dataset_config(dataset, "response")["format"]
    if fmt == "prism":
        msg = f"{dataset} is mapped by 'data-curation drugs map-prism', not 'drugs map'"
        raise CurationError(msg)
    if fmt == standard.STANDARD:
        _, no_lookup = _drug_mapping_config(dataset)
        write_mapping(
            dataset,
            functools.partial(_map_standard, dataset=dataset),
            component_lookup=_component_lookup_skipping(no_lookup),
        )
        return
    if fmt not in MAPPERS:
        msg = f"Unknown response format '{fmt}' for dataset {dataset}"
        raise CurationError(msg)
    write_mapping(dataset, MAPPERS[fmt])


def write_mapping(
    dataset: str,
    mapper: Callable[[UPath], pd.DataFrame],
    component_lookup: Callable[[str], int | None] | None = None,
) -> None:
    """Run a mapper over a dataset's raw directory and write the checked mapping table.

    Args:
        dataset: Dataset name.
        mapper: Builds the DRUG_ID / DRUG_NAME / pubchem_id / canonical_smiles frame from the raw directory.
        component_lookup: Resolves a combination component that is not screened as a single agent to a CID;
            defaults to a plain PubChem name lookup.

    Raises:
        CurationError: If a CID absorbs unrelated drugs or too many PubChem lookups fail.
    """
    raw_dir = layout.raw_dir("response", dataset)
    output_path = layout.drug_mapping(dataset)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    _LOOKUPS.reset()
    mapping_df = mapper(raw_dir)
    mapping_df = annotate_combinations(mapping_df, component_lookup or _lookup_component)
    enforce_failure_budget(
        _LOOKUPS.failures,
        _LOOKUPS.total,
        processing_config("pubchem")["max_failure_fraction"],
        output_path.with_name(f"{dataset}_pubchem_failures.tsv"),
    )
    _check_cid_collisions(mapping_df, dataset)

    # Pin an explicit dtype contract before writing so identifiers are stored
    # as strings and never round-trip through Parquet as floats.
    for col in ("DRUG_ID", "pubchem_id", "DRUG_NAME", "component_pubchem_ids"):
        if col in mapping_df.columns:
            mapping_df[col] = mapping_df[col].astype(str)
    if "is_combination" in mapping_df.columns:
        mapping_df["is_combination"] = mapping_df["is_combination"].astype(bool)
    if "n_components" in mapping_df.columns:
        mapping_df["n_components"] = mapping_df["n_components"].astype(int)

    mapping_df.to_parquet(str(output_path), index=False)
    logger.info(
        "Wrote %d drugs (%d unique IDs) to %s",
        len(mapping_df),
        mapping_df["pubchem_id"].nunique(),
        output_path,
    )
