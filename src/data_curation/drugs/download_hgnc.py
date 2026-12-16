"""Download the pinned HGNC gene set into ``data/01_raw/hgnc/``.

A stage of its own, like ``download_repurposing_hub``, so that bumping it re-downloads nothing else.
"""

import logging

from data_curation.core.config import source_config
from data_curation.core.download import download_files
from data_curation.drugs.ontology.hgnc import RAW_DIR

logger = logging.getLogger(__name__)


def main() -> None:
    """Download HGNC's complete set."""
    download_files(source_config("hgnc")["files"], RAW_DIR)
    logger.info("Downloaded the HGNC gene set to %s", RAW_DIR)
