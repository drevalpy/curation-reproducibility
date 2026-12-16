"""PubChem synonym lists of the annotated drugs, cached so names and ChEBI IDs are reproducible.

PubChem's synonym list is where the drug name and the ChEBI cross-reference come from, and it
changes between builds: within two months 3.7% of the drugs got a different first synonym. The
responses are therefore kept in ``pubchem_synonyms_cache.json``, a persistent output that DVC
leaves in place when the stage re-runs, and only CIDs missing from it are fetched. Delete a CID's
entry to fetch it again.
"""

import json
import logging
import time

from upath import UPath

from data_curation.cli._progress import track
from data_curation.core import layout
from data_curation.drugs.ontology.pubchem import _PUG_REST, PubChemUnavailable, _batched, _request

logger = logging.getLogger(__name__)

#: Defined here rather than in ``core/layout.py``: every stage, the fits included, depends on that file.
CACHE_PATH = layout.DRUGS / "pubchem_synonyms_cache.json"

# PubChem asks for no more than 5 requests/s; batching keeps the number of requests low.
_BATCH = 100
_REQUEST_DELAY = 0.25

Synonyms = dict[str, list[str]]


def _read_cache(path: UPath) -> Synonyms:
    return json.loads(path.read_text()) if path.exists() else {}


def _write_cache(path: UPath, cache: Synonyms) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cache, sort_keys=True, indent=0, ensure_ascii=False))


def _parse(payload: dict) -> Synonyms:
    """Extract ``{cid: synonyms}`` from one synonyms response."""
    return {
        str(record["CID"]): [str(synonym) for synonym in record.get("Synonym", [])]
        for record in payload.get("InformationList", {}).get("Information", [])
    }


def fetch_synonyms(cids: list[str], failures: list[tuple[str, str]], cache_path: UPath = CACHE_PATH) -> Synonyms:
    """Look up PubChem's synonym list of each CID, using and extending the cache.

    Args:
        cids: Numeric PubChem CIDs as strings.
        failures: Collects ``(query, reason)`` for every CID of a batch that fails after all retries;
            those CIDs are neither cached nor in the result.
        cache_path: JSON file of previous responses, rewritten after every request so an interrupted
            run resumes where it stopped.

    Returns:
        ``{cid: synonyms}`` for every requested CID that did not fail; an empty list where PubChem has
        no synonyms for the CID.
    """
    cache = _read_cache(cache_path)
    missing = [cid for cid in cids if cid not in cache]
    logger.info("%d CIDs requested, %d cached, %d to fetch", len(cids), len(cids) - len(missing), len(missing))

    for batch in track(_batched(missing, _BATCH), "Fetching PubChem synonyms"):
        try:
            payload = _request(f"{_PUG_REST}/compound/cid/synonyms/JSON", {"cid": ",".join(batch)})
        except PubChemUnavailable as exc:
            failures.extend((f"synonyms:{cid}", str(exc)) for cid in batch)
            continue
        found = _parse(payload)
        cache.update({cid: found.get(cid, []) for cid in batch})
        _write_cache(cache_path, cache)
        time.sleep(_REQUEST_DELAY)

    return {cid: cache[cid] for cid in cids if cid in cache}


def chebi_id(synonyms: list[str]) -> str:
    """The first ChEBI accession among a CID's synonyms, or ""."""
    return next((synonym for synonym in synonyms if synonym.upper().startswith("CHEBI:")), "")
