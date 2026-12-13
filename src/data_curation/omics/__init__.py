"""Molecular profiles: transcriptomics, methylation, mutations, CNV and proteomics.

Five modalities, each with a ``process_*`` module writing one AnnData per
dataset, plus GDSC's microarray (``process_microarray``). Mutations, CNV and
proteomics come from the shared Cell Model Passports downloads. Methylation comes
from each screen's own release, as in drevalpy v1: GDSC's for GDSC1/2 and the
Broad's CCLE release for CCLE and CTRPv1/v2. Transcriptomics is the CCLE release's
RNA-seq for CCLE and CTRPv1/v2, the Cell Model Passports RNA-seq for GDSC1/2, and
per-dataset downloads for the rest; the readers live in the ``transcriptomics`` and
``methylation`` subpackages. Every processor keys its
matrix by Cellosaurus accession through ``samples.to_sample_anndata``.

``download`` handles raw-file retrieval for any modality, including response.
"""

#: Shared name for the raw-counts AnnData layer of the transcriptomics datasets that
#: have counts (CCLE, Cell Model Passports and the standard format; not the microarrays or the DepMap release).
COUNT_LAYER = "counts"
