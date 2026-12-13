"""Process the Cell Model Passports RNA-seq into a standardized AnnData file.

Cell Model Passports re-processed the RNA-seq of the Sanger and the Broad cell lines
together (``rnaseq_merged_<date>.zip``). Its two matrices, RSEM TPM and RSEM expected
counts, have genes as rows and models as columns, under four header rows: the SIDM
model IDs, the model names, the data source (Sanger or Broad), and the names of the
three gene annotation columns (``gene_symbol``, ``ensembl_gene_id``, ``gene_id``).

The TPM file holds log2(TPM + 1) already; it is kept as ``X``, with the expected counts
as the ``counts`` layer. Genes with a missing value in either matrix are dropped: the
missing values are a Sanger-versus-Broad batch artifact, complete or absent per source
block, so imputing them would encode the source. Genes are named by the CMP symbol,
the same as the CMP mutations, CNV and proteomics.
"""

import logging

import anndata as ad
import numpy as np
import pandas as pd
from upath import UPath

from data_curation.cell_lines.sidm_mapping import build_id_to_cellosaurus_map
from data_curation.core.errors import CurationError
from data_curation.core.paths import find_first
from data_curation.omics import COUNT_LAYER
from data_curation.omics.samples import to_sample_anndata

logger = logging.getLogger(__name__)

#: Unit of ``X``, recorded in ``uns["expression_unit"]``.
EXPRESSION_UNIT = "log2_tpm_plus_1"

#: Unit of the counts layer, recorded in ``uns["layer_units"]``.
COUNTS_UNIT = "rsem_expected_count"

#: Header rows of both matrices: SIDM model IDs, model names, data source, annotation column names.
HEADER_ROWS = 4

#: The annotation column holding the gene symbol, which names the genes.
SYMBOL_COLUMN = "gene_symbol"


def _read_matrix(path: UPath) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read one CMP RNA-seq matrix as (gene annotations, genes x SIDM values).

    Raises:
        CurationError: If the header holds no SIDM column, names no ``gene_symbol``
            annotation, or repeats a SIDM ID.
    """
    header = pd.read_csv(str(path), header=None, nrows=HEADER_ROWS, dtype=str, low_memory=False)
    is_sample = header.iloc[0].astype(str).str.fullmatch(r"SIDM\d+").to_numpy()
    if not is_sample.any():
        msg = f"{path} is not a Cell Model Passports RNA-seq matrix: no SIDM column in its first row"
        raise CurationError(msg)
    n_annotations = int(is_sample.argmax())
    names = [str(name) for name in header.iloc[HEADER_ROWS - 1, :n_annotations]]
    sample_ids = [str(sample) for sample in header.iloc[0, n_annotations:]]
    if SYMBOL_COLUMN not in names or len(set(sample_ids)) != len(sample_ids):
        msg = f"{path} lacks a {SYMBOL_COLUMN!r} annotation column or repeats SIDM IDs"
        raise CurationError(msg)

    data = pd.read_csv(str(path), header=None, skiprows=HEADER_ROWS, low_memory=False)
    annotations = data.iloc[:, :n_annotations].astype(str)
    annotations.columns = pd.Index(names)
    values = data.iloc[:, n_annotations:].astype(np.float32)
    values.columns = pd.Index(sample_ids)
    return annotations, values


def process_cmp_transcriptomics(raw_dir: UPath, model_list_path: UPath) -> ad.AnnData:
    """Process the CMP RNA-seq into an AnnData keyed by Cellosaurus accession.

    Args:
        raw_dir: The extracted ``rnaseq_merged`` download, holding the ``*rsem_tpm*`` and
            ``*expected_count*`` CSVs.
        model_list_path: Cell Model Passports ``model_list.csv``, which maps SIDM IDs to accessions.

    Returns:
        AnnData with ``obs`` = Cellosaurus accessions, ``var`` = gene symbols, ``X`` =
        log2(TPM + 1) and the expected counts as the ``counts`` layer.

    Raises:
        CurationError: If a matrix is malformed, or the two do not share genes and samples.
    """
    tpm_annotations, tpm = _read_matrix(find_first(raw_dir, ("*rsem_tpm*", "*tpm*")))
    count_annotations, counts = _read_matrix(find_first(raw_dir, ("*expected_count*", "*read_count*")))
    if list(tpm.columns) != list(counts.columns) or not tpm_annotations.equals(count_annotations):
        msg = f"The TPM and expected-count matrices in {raw_dir} do not share the same genes and samples"
        raise CurationError(msg)

    complete = np.asarray(tpm.notna().to_numpy().all(axis=1) & counts.notna().to_numpy().all(axis=1))
    logger.info("Dropping %d of %d genes with missing values", int((~complete).sum()), len(complete))
    symbols = pd.Index(tpm_annotations.loc[complete, SYMBOL_COLUMN])
    tpm, counts = tpm.loc[complete], counts.loc[complete]
    tpm.index = counts.index = symbols

    ids = build_id_to_cellosaurus_map(model_list_path, "model_id")
    adata = to_sample_anndata(tpm.T, ids, var_name="gene_symbol", layers={COUNT_LAYER: counts.T})
    logger.info("Processed CMP transcriptomics: %d cell lines x %d genes", adata.n_obs, adata.n_vars)
    adata.uns["expression_unit"] = EXPRESSION_UNIT
    adata.uns["layer_units"] = {COUNT_LAYER: COUNTS_UNIT}
    return adata
