"""Prepare BeatAML2 drug response data for curve fitting.

Source: Bottomly et al. 2022, Cancer Cell (BeatAML waves 1-4). Samples are
primary AML patient specimens keyed by ``dbgap_subject_id``, not cell lines, so
no Cellosaurus mapping applies and ``harmonize_response`` carries the native ID
straight through.

``normalized_viability`` is a *percentage* (0-100+, tails far above 100), unlike
the fractional viabilities of GDSC/CTRP, so it is divided by 100 here to keep
the intensity scale consistent across datasets.

One series is one inhibitor's dose series in one run, panel, plate and native
replicate. Series of the same run and specimen (``dbgap_dnaseq_sample``,
``dbgap_rnaseq_sample``) are technical replicates; another run or specimen of the
same patient is a biological replicate. The culture is that run and specimen, the plate the run, panel and plate number.
Every well is read out with the MTS assay after 72 h from 10,000 seeded cells (Tyner et al. 2018,
Nature). The table has no screen and no date; ``time_of_read`` stays metadata.
"""

import logging

import pandas as pd
from upath import UPath

from data_curation.core.paths import find_file
from data_curation.response.prepare.wells import SeriesSpec, Wells

logger = logging.getLogger(__name__)

#: Native identifier columns of the raw inhibitor table.
SAMPLE_COLUMN = "dbgap_subject_id"
DRUG_COLUMN = "inhibitor"

#: The raw ``replicate`` column, renamed so it cannot be mistaken for the fitted replicate index.
NATIVE_REPLICATE_COLUMN = "replicate_native"

#: Derived assay conditions, constant for the screen (Tyner et al. 2018, Nature).
ASSAY_COLUMN = "assay_name"
DURATION_COLUMN = "duration_hours"
DENSITY_COLUMN = "cells_seeded"
_ASSAY = "MTS"
_DURATION_H = 72.0
_SEEDING_DENSITY = 10000.0

SPEC = SeriesSpec(
    sample=SAMPLE_COLUMN,
    drug=DRUG_COLUMN,
    key=("run_index", "inhibitor_panel", "plate_num", NATIVE_REPLICATE_COLUMN),
    culture=("run_index", "dbgap_dnaseq_sample", "dbgap_rnaseq_sample"),
    plate=("run_index", "inhibitor_panel", "plate_num"),
    assay=ASSAY_COLUMN,
    duration_h=DURATION_COLUMN,
    seeding_density=DENSITY_COLUMN,
    metadata=("run_index", "inhibitor_panel", "plate_num", "time_of_read", NATIVE_REPLICATE_COLUMN),
)

_PERCENT_SCALE = 100.0


def prepare_beataml(raw_dir: UPath) -> Wells:
    """Rescale BeatAML2's percent viability to a fraction.

    Args:
        raw_dir: Raw response directory for the dataset.

    Returns:
        Wells keyed by ``dbgap_subject_id`` and ``inhibitor``, grouped into series per run, panel, plate and
        native replicate.
    """
    raw_file = find_file(raw_dir, "*raw_inhibitor*")
    logger.info("Reading BeatAML2 viability data from %s", raw_file)
    df = pd.read_csv(str(raw_file), sep="\t", low_memory=False).drop_duplicates()
    df = df.rename(columns={"replicate": NATIVE_REPLICATE_COLUMN})

    df["intensity"] = (df["normalized_viability"] / _PERCENT_SCALE).clip(0, None)
    df["concentration"] = df["well_concentration"]
    df[ASSAY_COLUMN] = _ASSAY
    df[DURATION_COLUMN] = _DURATION_H
    df[DENSITY_COLUMN] = _SEEDING_DENSITY
    return Wells(df[SPEC.columns], SPEC)
