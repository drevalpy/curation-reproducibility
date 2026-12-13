"""Process the GDSC1000 microarray of GDSC1/GDSC2 into the ``transcriptomics_microarray`` modality.

GDSC1 and GDSC2 take their gene expression (``transcriptomics``) from the Cell Model
Passports RNA-seq, and keep the GDSC1000 RMA-normalised Affymetrix array, the profile
drevalpy v1 used, as a second expression modality (``gene_expression_microarray`` in the
assembled file). A dataset selects it with ``omics.transcriptomics_microarray: gdsc`` in
``config/sources.yaml``; see ``transcriptomics/gdsc.py`` for the reader.
"""

from data_curation.cell_lines.download_model_list import cmp_model_list_path
from data_curation.core import layout
from data_curation.core.config import omics_source
from data_curation.core.errors import CurationError
from data_curation.omics.transcriptomics.gdsc import process_gdsc_transcriptomics

#: The modality key, in ``config/sources.yaml`` and :data:`data_curation.core.layout.MODALITY_DIRS`.
MODALITY = "transcriptomics_microarray"

#: The shared source with a microarray reader, and the kind of its download it reads.
SOURCE, KIND = "gdsc", "transcriptomics"


def main(dataset: str) -> None:
    """Process the dataset's microarray expression into an AnnData .h5ad file.

    Raises:
        CurationError: If the dataset takes no microarray from the GDSC1000 release.
    """
    source = omics_source(dataset, MODALITY)
    if source != SOURCE:
        msg = f"Dataset '{dataset}' has no {MODALITY} from {SOURCE} (omics.{MODALITY}: {source})"
        raise CurationError(msg)
    adata = process_gdsc_transcriptomics(layout.source_raw(SOURCE, KIND), cmp_model_list_path())
    output_path = layout.omics(MODALITY, dataset)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    adata.write_h5ad(str(output_path))
