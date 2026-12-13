"""Keep the replicate-fits table (``response.uns["replicate_fits"]``) on the response's identifiers.

``drevalpy.curation.curate()`` builds the table in ``fit_curves``: one row per dose series of a
(sample, drug) pair, keyed by the native labels that were fitted (``sample_id``/``pubchem_id``
equal ``native_sample``/``native_drug`` there). This module holds the two steps that follow:

* :func:`canonicalize`, in ``harmonize_response``, renames the keys to the canonical sample IDs
  (Cellosaurus accessions for cell lines) and PubChem CIDs. No collapsing happens: when several
  native identifiers map onto one canonical one, each keeps its rows, and
  ``native_sample``/``native_drug`` tell them apart. The replicate hierarchy is renumbered per
  canonical pair, since ``curate()`` numbers it per native pair: two native drugs of one compound
  would otherwise share ``biological_replicate`` numbers for different cultures.
* :func:`restrict`, in ``assemble_mudata`` and ``subsample_toy``, keeps the table aligned with a
  response modality's axes.

drevalpy's ``drevalpy.curation._replicate_fits`` writes the format and
``drevalpy.data._replicate_fits`` reads it.
"""

import pandas as pd

from data_curation.core.layout import SAMPLE_INDEX_NAME

#: Key of the table in ``response.uns``.
KEY = "replicate_fits"

#: Canonical drug column, matching the response ``var`` index name.
DRUG_COLUMN = "pubchem_id"

#: The categorical text column of the pooled-range code, whose three categories are part of the schema.
IC50_RANGE_COLUMN = "ic50_range"


def canonicalize(table: pd.DataFrame, sample_map: pd.Series, drug_map: pd.Series) -> pd.DataFrame:
    """Re-key the table on canonical identifiers and drop rows whose sample or drug is unresolved.

    Args:
        table: The table as ``curate()`` wrote it, keyed by native identifiers.
        sample_map: Canonical sample ID per resolved native sample.
        drug_map: Canonical drug ID per resolved native drug.

    Returns:
        The table with canonical ``sample_id`` and ``pubchem_id``, unresolved rows removed, its
        categorical columns holding only the categories still used.
    """
    samples = table["native_sample"].astype(str).map(sample_map)
    drugs = table["native_drug"].astype(str).map(drug_map)
    keep = (samples.notna() & drugs.notna()).to_numpy()
    out = table.loc[keep].copy()
    out[SAMPLE_INDEX_NAME] = pd.Categorical(samples[keep].astype(str).to_numpy())
    out[DRUG_COLUMN] = pd.Categorical(drugs[keep].astype(str).to_numpy())
    return _without_unused_categories(_renumber(out.reset_index(drop=True)))


def _renumber(table: pd.DataFrame) -> pd.DataFrame:
    """Number the replicate hierarchy per canonical pair, where ``curate()`` numbered it per native pair.

    When several native identifiers map onto one canonical pair, their series would otherwise reuse the
    same ``biological_replicate`` numbers for different cultures. A culture here is a ``culture`` label
    of one native sample (two native samples are two cell stocks); a series without a ``culture`` label
    is one culture per native pair, as ``curate()`` treats it. The numbering follows ``curate()``'s
    rules, so a pair with a single native sample and drug keeps its numbers:

    * ``biological_replicate`` is ``0..m-1`` over the pair's cultures, sorted by native sample and
      ``culture`` (by native drug where unlabelled);
    * ``technical_replicate`` is ``0..k-1`` over a culture's series, sorted by native drug and
      ``series_key``;
    * ``replicate`` is ``0..n-1`` per pair, series in the pooled fit first, then by biological and
      technical replicate.
    """
    if table.empty:
        return table
    native_sample = table["native_sample"].astype(str)
    native_drug = table["native_drug"].astype(str)
    culture = table["culture"].astype("string").fillna("")
    unlabelled = culture == ""
    keys = pd.DataFrame(
        {
            "sample": table[SAMPLE_INDEX_NAME].astype(str),
            "drug": table[DRUG_COLUMN].astype(str),
            "native_sample": native_sample,
            "culture": culture,
            "culture_drug": native_drug.where(unlabelled, ""),
            "native_drug": native_drug,
            "series_key": table["series_key"].astype(str),
            "pooled": ~table["in_pooled_fit"].astype(bool),
        },
        index=table.index,
    )
    pair = ["sample", "drug"]
    culture_key = [*pair, "native_sample", "culture", "culture_drug"]
    keys = keys.sort_values([*culture_key, "native_drug", "series_key"], kind="stable")
    technical = keys.groupby(culture_key, sort=False).cumcount()
    biological = (technical == 0).astype("int64").groupby([keys["sample"], keys["drug"]], sort=False).cumsum() - 1
    keys["biological"], keys["technical"] = biological, technical
    keys = keys.sort_values([*pair, "pooled", "biological", "technical"], kind="stable")
    flat = keys.groupby(pair, sort=False).cumcount()

    out = table.copy()
    out["biological_replicate"] = biological.reindex(table.index).astype(table["biological_replicate"].dtype)
    out["technical_replicate"] = technical.reindex(table.index).astype(table["technical_replicate"].dtype)
    out["replicate"] = flat.reindex(table.index).astype(table["replicate"].dtype)
    return out


def restrict(table: pd.DataFrame, samples: pd.Index, drugs: pd.Index) -> pd.DataFrame:
    """Keep the rows whose canonical sample and drug are in *samples* and *drugs*."""
    keep = table[SAMPLE_INDEX_NAME].astype(str).isin(samples) & table[DRUG_COLUMN].astype(str).isin(drugs)
    return _without_unused_categories(table.loc[keep.to_numpy()].reset_index(drop=True))


def _without_unused_categories(table: pd.DataFrame) -> pd.DataFrame:
    """Drop the categories no row uses any more, except those of ``ic50_range``.

    ``ic50_range`` keeps drevalpy's fixed ordered categories (below, within, above) whichever are used.
    """
    for column in table.columns:
        if column != IC50_RANGE_COLUMN and isinstance(table[column].dtype, pd.CategoricalDtype):
            table[column] = table[column].cat.remove_unused_categories()
    return table
