"""Download the pinned release of the Broad Drug Repurposing Hub into ``data/01_raw/repurposing_hub/``.

It has a stage of its own, apart from ``download_drug_ontology``, so that adding or bumping it does not
re-download the other classification sources or re-page PubChem's NCIt links.
"""

import logging

from data_curation.core.config import source_config
from data_curation.core.download import download_files
from data_curation.drugs.ontology.repurposing_hub import RAW_DIR

logger = logging.getLogger(__name__)


def main() -> None:
    """Download the Repurposing Hub's drug and sample tables."""
    download_files(source_config("repurposing_hub")["files"], RAW_DIR)
    logger.info("Downloaded the Drug Repurposing Hub to %s", RAW_DIR)
